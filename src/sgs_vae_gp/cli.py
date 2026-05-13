from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch

from . import correction
from . import sgs_core as core
from .settings import DATA_ROOT, META_CSV_NAME, OUTPUT_DIR, VALIDATION_MODE, VAL_NUM_RUNS, VAL_HOLDOUT_CPTS, VAL_SUBDIR_NAME


def _resolve_runtime_path(p: str | Path) -> Path:
    p = Path(p)
    if p.is_absolute():
        return p
    return Path(core.PROJECT_ROOT) / p


def _find_meta_csv(data_root: Path, meta_name: str) -> Path:
    candidates = [data_root / meta_name, data_root.parent / meta_name, Path(core.PROJECT_ROOT) / meta_name]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Could not locate metadata CSV '{meta_name}' next to data root or repository root.")


def _eligible_holdout_ids(meta: Dict[str, dict], cpt_map: Dict[str, pd.DataFrame]) -> List[str]:
    keep = []
    for cid in sorted(cpt_map.keys()):
        rec = meta.get(cid, {})
        x, y = rec.get("x"), rec.get("y")
        if x is None or y is None:
            continue
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        if cpt_map[cid] is None or cpt_map[cid].empty:
            continue
        keep.append(cid)
    return keep


def _build_hull(meta: Dict[str, dict]) -> np.ndarray | None:
    pts = []
    for rec in meta.values():
        x, y = rec.get("x"), rec.get("y")
        if x is None or y is None:
            continue
        if np.isfinite(x) and np.isfinite(y):
            pts.append((float(x), float(y)))
    if len(pts) < 3:
        return None
    return core.convex_hull(np.asarray(pts, dtype=float))


def _apply_best_config(best: dict | None) -> None:
    if not best:
        return
    for key, value in best.items():
        if hasattr(core, key):
            setattr(core, key, value)


def _sbt_label_from_ic(ic: float) -> str:
    """Basic Robertson-style Ic grouping used only for validation summaries."""
    try:
        ic = float(ic)
    except Exception:
        return "unclassified"
    if not np.isfinite(ic):
        return "unclassified"
    if ic < 1.31:
        return "SBT1 gravelly sand/sand"
    if ic < 2.05:
        return "SBT2 clean sand to silty sand"
    if ic < 2.60:
        return "SBT3 sand mixtures"
    if ic < 2.95:
        return "SBT4 silt mixtures"
    if ic < 3.60:
        return "SBT5 clay mixtures/clay"
    return "SBT6 organic/fine-grained"


def _metrics_for_frame(df: pd.DataFrame) -> dict:
    obs = pd.to_numeric(df["ln_qc_obs"], errors="coerce").to_numpy(float)
    pred = pd.to_numeric(df["ln_qc_pred"], errors="coerce").to_numpy(float)
    std = pd.to_numeric(df["pred_std"], errors="coerce").to_numpy(float) if "pred_std" in df else None
    mask = np.isfinite(obs) & np.isfinite(pred)
    if std is not None:
        mask = mask & np.isfinite(std)
    obs = obs[mask]
    pred = pred[mask]
    if obs.size == 0:
        return {
            "N": 0, "MAE": np.nan, "RMSE": np.nan, "Bias": np.nan,
            "Coverage_pm1sigma": np.nan, "Coverage_pm2sigma": np.nan
        }
    err = pred - obs
    out = {
        "N": int(obs.size),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "Bias": float(np.mean(err)),
    }
    if std is not None:
        s = np.clip(std[mask], 1e-9, None)
        out["Coverage_pm1sigma"] = float(np.mean(np.abs(err) <= s))
        out["Coverage_pm2sigma"] = float(np.mean(np.abs(err) <= 2.0 * s))
    else:
        out["Coverage_pm1sigma"] = np.nan
        out["Coverage_pm2sigma"] = np.nan
    if "ln_qc_pred_median" in df:
        median_all = pd.to_numeric(df["ln_qc_pred_median"], errors="coerce").to_numpy(float)
        median = median_all[mask]
        med_mask = np.isfinite(median)
        if np.any(med_mask):
            med_err = median[med_mask] - obs[med_mask]
            out["MAE_median"] = float(np.mean(np.abs(med_err)))
            out["RMSE_median"] = float(np.sqrt(np.mean(med_err ** 2)))
            out["Bias_median"] = float(np.mean(med_err))
            if std is not None:
                s_med = np.clip(std[mask][med_mask], 1e-9, None)
                out["Coverage_median_pm1sigma"] = float(np.mean(np.abs(med_err) <= s_med))
                out["Coverage_median_pm2sigma"] = float(np.mean(np.abs(med_err) <= 2.0 * s_med))
    return out


def _write_group_metrics(path: Path, pairs_df: pd.DataFrame, group_cols: list[str]) -> None:
    rows = []
    for keys, grp in pairs_df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {c: k for c, k in zip(group_cols, keys)}
        row.update(_metrics_for_frame(grp))
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def _apply_value_column(cpt_map: Dict[str, pd.DataFrame], value_column: str) -> Dict[str, pd.DataFrame]:
    """Map an alternate CPT variable into the internal ln_qc slot used by the pipeline."""
    if value_column == "ln_qc":
        return cpt_map
    out = {}
    for cid, df in cpt_map.items():
        d = df.copy()
        if value_column == "ln_fs":
            if "fs" not in d.columns:
                continue
            vals = np.log(pd.to_numeric(d["fs"], errors="coerce").clip(lower=1e-9))
        elif value_column == "ln_Rf":
            if "Rf" not in d.columns:
                continue
            vals = np.log(pd.to_numeric(d["Rf"], errors="coerce").clip(lower=1e-9))
        elif value_column in d.columns:
            vals = pd.to_numeric(d[value_column], errors="coerce")
        else:
            raise ValueError(f"Unsupported value column: {value_column}")
        d["ln_qc"] = vals
        d = d[np.isfinite(d["ln_qc"])].reset_index(drop=True)
        if not d.empty:
            out[cid] = d
    return out


def _write_validation_index(base_dir: Path, rows: List[dict]) -> None:
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(base_dir / 'validation_rounds.csv', index=False)
        metrics = {
            'MAE_mean': float(df['MAE'].mean()),
            'MAE_std': float(df['MAE'].std(ddof=1)),
            'RMSE_mean': float(df['RMSE'].mean()),
            'RMSE_std': float(df['RMSE'].std(ddof=1)),
            'Bias_mean': float(df['Bias'].mean()),
            'Bias_std': float(df['Bias'].std(ddof=1)),
            'Coverage_±1.0σ_mean': float(df['Coverage_±1.0σ'].mean()),
            'Coverage_±1.0σ_std': float(df['Coverage_±1.0σ'].std(ddof=1)),
            'Coverage_±2.0σ_mean': float(df['Coverage_±2.0σ'].mean()),
            'Coverage_±2.0σ_std': float(df['Coverage_±2.0σ'].std(ddof=1)),
        }
        for col in df.columns:
            if col in {"round", "holdout_ids"}:
                continue
            vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(float)
            if vals.size == 0:
                continue
            metrics.setdefault(f"{col}_mean", float(np.mean(vals)))
            metrics.setdefault(f"{col}_std", float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0)
            if vals.size >= 2:
                metrics[f"{col}_ci95_halfwidth"] = 1.96 * float(np.std(vals, ddof=1)) / math.sqrt(vals.size)
        with open(base_dir / 'validation_aggregate.json', 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2)


def _predict_holdout_pairs(result: dict, meta: Dict[str, dict], interfaces: List[str], num_layers: int,
                           cpt_map: Dict[str, pd.DataFrame], holdout_ids: Iterable[str],
                           correction_mode: str = "none", correction_weight: float = 0.0,
                           correction_neighbors: int = 32, correction_std_scale: float = 1.0,
                           correction_seed: int = 42, correction_xy_scale: float = 30.0,
                           correction_z_scale: float = 0.25) -> Tuple[List[tuple], List[float], List[dict], List[dict]]:
    pairs = []
    stds = []
    rows = []
    for cid in holdout_ids:
        rec = meta[cid]
        x, y = float(rec['x']), float(rec['y'])
        df = cpt_map[cid]
        for _, r in df.iterrows():
            z = float(r['z'])
            obs = float(r['ln_qc'])
            layer_id = r.get("ID", np.nan)
            layer_id = int(layer_id) if np.isfinite(layer_id) else np.nan
            ic = float(r.get("Ic", np.nan)) if "Ic" in r else np.nan
            sbt = _sbt_label_from_ic(ic)
            pred, median, std = core._predict_summary_ln_qc_at_xyz(
                x, y, z,
                result['layer_valid_idx'], result['X_query'], result['top_surf'], result['bot_surf'],
                result['adjusted_mean_prof'], result['profile_rel']
            )
            if not (np.isfinite(pred) and np.isfinite(median) and np.isfinite(std)):
                continue
            pairs.append((obs, pred))
            stds.append(std)
            rows.append({
                "cpt_id": cid, "x": x, "y": y, "z": z, "layer_id": layer_id,
                "Ic": ic, "sbt_class": sbt, "ln_qc_obs": obs,
                "ln_qc_pred": pred, "ln_qc_pred_median": median, "pred_std": std,
                "abs_err": abs(pred - obs), "abs_err_median": abs(median - obs),
                "method": "GeoVAE-GP",
                "correction_mode": "none",
            })

    if rows and correction_mode in {"local-kriging-blend", "local-neighbor-blend"} and correction_weight > 0.0:
        frame = pd.DataFrame(rows)
        if correction_mode == "local-kriging-blend":
            frame, model_rows = correction.apply_local_kriging_blend(
                frame, meta, interfaces, num_layers, cpt_map, holdout_ids,
                variable="ln_qc", weight=correction_weight,
                num_neighbors=correction_neighbors,
                std_scale=correction_std_scale,
                seed=correction_seed,
            )
        else:
            frame, model_rows = correction.apply_local_neighbor_blend(
                frame, meta, interfaces, num_layers, cpt_map, holdout_ids,
                variable="ln_qc", weight=correction_weight,
                num_neighbors=correction_neighbors,
                xy_scale=correction_xy_scale,
                z_scale=correction_z_scale,
                std_scale=correction_std_scale,
            )
        rows = frame.to_dict(orient="records")
        obs = pd.to_numeric(frame["ln_qc_obs"], errors="coerce").to_numpy(float)
        pred = pd.to_numeric(frame["ln_qc_pred"], errors="coerce").to_numpy(float)
        std = pd.to_numeric(frame["pred_std"], errors="coerce").to_numpy(float)
        mask = np.isfinite(obs) & np.isfinite(pred) & np.isfinite(std)
        pairs = list(zip(obs[mask].tolist(), pred[mask].tolist()))
        stds = std[mask].tolist()
        return pairs, stds, rows, model_rows
    return pairs, stds, rows, []


def run_validation(meta: Dict[str, dict], interfaces: List[str], num_layers: int,
                   cpt_map: Dict[str, pd.DataFrame], output_dir: Path,
                   num_runs: int, holdout_count: int, correction_mode: str = "none",
                   correction_weight: float = 0.0, correction_neighbors: int = 32,
                   correction_std_scale: float = 1.0, start_round: int = 1,
                   correction_xy_scale: float = 30.0, correction_z_scale: float = 0.25) -> None:
    base_dir = output_dir / VAL_SUBDIR_NAME
    base_dir.mkdir(parents=True, exist_ok=True)
    eligible = _eligible_holdout_ids(meta, cpt_map)
    if len(eligible) <= holdout_count:
        raise SystemExit('Not enough CPTs available for holdout validation.')

    hull = _build_hull(meta)
    all_rows = []
    all_pair_rows = []
    all_correction_rows = []
    for round_id in range(int(start_round), int(start_round) + int(num_runs)):
        rng = random.Random(core.SEED + round_id)
        holdout_ids = sorted(rng.sample(eligible, holdout_count))
        train_meta = {k: v for k, v in meta.items() if k not in holdout_ids}
        train_cpt_map = {k: v for k, v in cpt_map.items() if k not in holdout_ids}
        holdout_xy = np.array([[meta[c]['x'], meta[c]['y']] for c in holdout_ids], dtype=float)
        train_xy = np.array([[v['x'], v['y']] for v in train_meta.values()
                             if np.isfinite(v.get('x', np.nan)) and np.isfinite(v.get('y', np.nan))], dtype=float)
        validation_query_xy = np.vstack([train_xy, holdout_xy]) if train_xy.size else holdout_xy

        run_dir = base_dir / f'run_{round_id:02d}'
        result = core.run_pipeline_and_outputs(
            train_meta, interfaces, num_layers, train_cpt_map, str(run_dir),
            hull_poly_for_inner=hull, inner_margin=core.HULL_INNER_MARGIN,
            extra_eval_xy=holdout_xy,
            jitter_surfaces=bool(core.JITTER_SURFACES_IN_VALIDATION),
            jitter_seed=core.SEED + round_id,
            query_xy_override=validation_query_xy,
            write_outputs=False,
        )

        pairs, stds, pair_rows, correction_rows = _predict_holdout_pairs(
            result, meta, interfaces, num_layers, cpt_map, holdout_ids,
            correction_mode=correction_mode,
            correction_weight=correction_weight,
            correction_neighbors=correction_neighbors,
            correction_std_scale=correction_std_scale,
            correction_seed=core.SEED + round_id * 1000,
            correction_xy_scale=correction_xy_scale,
            correction_z_scale=correction_z_scale,
        )
        metrics = core._validation_metrics(pairs, core.VAL_ERROR_BANDS, stds=stds)
        if pair_rows:
            pair_frame_tmp = pd.DataFrame(pair_rows)
            metrics.update({
                k: v for k, v in _metrics_for_frame(pair_frame_tmp).items()
                if k.endswith("_median") or k.startswith("Coverage_median")
            })
        core._write_validation_report(str(run_dir), round_id, holdout_ids, metrics, pair_rows)
        for row in pair_rows:
            row = dict(row)
            row["round"] = round_id
            all_pair_rows.append(row)
        for row in correction_rows:
            row = dict(row)
            row["round"] = round_id
            all_correction_rows.append(row)

        row = {'round': round_id, 'holdout_ids': ', '.join(holdout_ids)}
        row.update(metrics)
        all_rows.append(row)
        end_round = int(start_round) + int(num_runs) - 1
        print(f"[VALIDATION] Round {round_id:02d}/{end_round:02d} -> MAE={metrics['MAE']:.3f}, RMSE={metrics['RMSE']:.3f}, N={metrics['N']}")

    _write_validation_index(base_dir, all_rows)
    if all_pair_rows:
        pairs_df = pd.DataFrame(all_pair_rows)
        pairs_df.to_csv(base_dir / "pairs_all.csv", index=False)
        _write_group_metrics(base_dir / "metrics_by_layer.csv", pairs_df, ["layer_id"])
        _write_group_metrics(base_dir / "metrics_by_sbt.csv", pairs_df, ["sbt_class"])
    if all_correction_rows:
        pd.DataFrame(all_correction_rows).to_csv(base_dir / "correction_variograms.csv", index=False)
    if correction_mode != "none":
        with open(base_dir / "correction_config.json", "w", encoding="utf-8") as f:
            json.dump({
                "correction_mode": correction_mode,
                "correction_weight": float(correction_weight),
                "correction_neighbors": int(correction_neighbors),
                "correction_std_scale": float(correction_std_scale),
                "correction_xy_scale": float(correction_xy_scale),
                "correction_z_scale": float(correction_z_scale),
                "method_label": "GeoVAE-GP-KC" if correction_weight > 0.0 else "GeoVAE-GP",
            }, f, indent=2)
    print(f'[VALIDATION] Saved aggregated results to {base_dir}')


def run_simulation(meta: Dict[str, dict], interfaces: List[str], num_layers: int,
                   cpt_map: Dict[str, pd.DataFrame], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    hull = _build_hull(meta)
    core.run_pipeline_and_outputs(
        meta, interfaces, num_layers, cpt_map, str(output_dir),
        hull_poly_for_inner=hull, inner_margin=core.HULL_INNER_MARGIN,
        extra_eval_xy=None,
    )
    print(f'[SIMULATION] Outputs written to {output_dir}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='GeoVAE-SGS public repository entry point')
    parser.add_argument('--data-root', default=DATA_ROOT, help='Directory containing CPT CSV files')
    parser.add_argument('--meta-csv', default=META_CSV_NAME, help='Metadata CSV file name or path')
    parser.add_argument('--output-dir', default=OUTPUT_DIR, help='Directory for generated outputs')
    parser.add_argument('--mode', choices=['simulate', 'validate', 'both'], default=('validate' if VALIDATION_MODE else 'simulate'))
    parser.add_argument('--validation-runs', type=int, default=VAL_NUM_RUNS)
    parser.add_argument('--validation-start-round', type=int, default=1,
                        help='First validation round index, useful for resuming interrupted runs')
    parser.add_argument('--holdout-cpts', type=int, default=VAL_HOLDOUT_CPTS)
    parser.add_argument('--epochs', type=int, default=None, help='Override VAE epochs for the current run')
    parser.add_argument('--max-realizations', type=int, default=None, help='Override maximum number of realizations')
    parser.add_argument('--min-realizations', type=int, default=None, help='Override minimum number of realizations')
    parser.add_argument('--gp-restarts', type=int, default=None, help='Override final GP optimizer restarts')
    parser.add_argument('--spatial-max-restarts', type=int, default=None, help='Override spatial model-selection GP restarts')
    parser.add_argument('--spatial-cv-folds', type=int, default=None, help='Override spatial model-selection CV folds')
    parser.add_argument('--spatial-kernels', default=None,
                        help='Comma-separated spatial kernels to try, e.g. matern05,rbf')
    parser.add_argument('--seed', type=int, default=None, help='Override random seed')
    parser.add_argument('--no-autotune', action='store_true', help='Disable the lightweight parameter search stage')
    parser.add_argument('--debug', action='store_true', help='Force verbose logging')
    parser.add_argument('--value-column', default='ln_qc',
                        choices=['ln_qc', 'ln_fs', 'ln_Rf'],
                        help='CPT variable mapped into the profile pipeline; ln_fs is a supplementary smoke-test option')
    parser.add_argument('--correction-mode', default='none',
                        choices=['none', 'local-kriging-blend', 'local-neighbor-blend'],
                        help='Optional train-only point-support correction for validation predictions')
    parser.add_argument('--correction-weight', type=float, default=0.0,
                        help='Blend weight assigned to the local kriging correction')
    parser.add_argument('--correction-neighbors', type=int, default=32,
                        help='Number of neighboring training samples used by the local kriging correction')
    parser.add_argument('--correction-std-scale', type=float, default=1.0,
                        help='Multiplicative scale for the blended predictive standard deviation')
    parser.add_argument('--correction-xy-scale', type=float, default=30.0,
                        help='Horizontal scaling length for local-neighbor correction')
    parser.add_argument('--correction-z-scale', type=float, default=0.25,
                        help='Vertical scaling length for local-neighbor correction')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = _resolve_runtime_path(args.data_root)
    if not data_root.exists():
        raise FileNotFoundError(f'Data root does not exist: {data_root}')

    meta_path_candidate = Path(args.meta_csv)
    meta_path = meta_path_candidate if meta_path_candidate.is_absolute() else _find_meta_csv(data_root, args.meta_csv)
    output_dir = _resolve_runtime_path(args.output_dir)

    if args.epochs is not None:
        core.EPOCHS = int(args.epochs)
    if args.max_realizations is not None:
        core.MAX_REALIZATIONS = int(args.max_realizations)
    if args.min_realizations is not None:
        core.MIN_REALIZATIONS = int(args.min_realizations)
    if args.gp_restarts is not None:
        core.GP_N_RESTARTS = int(args.gp_restarts)
    if args.spatial_max_restarts is not None:
        core.SPATIAL_MAX_RESTARTS = int(args.spatial_max_restarts)
    if args.spatial_cv_folds is not None:
        core.SPATIAL_CV_FOLDS = int(args.spatial_cv_folds)
    if args.spatial_kernels:
        core.SPATIAL_KERNELS = tuple(k.strip() for k in args.spatial_kernels.split(",") if k.strip())
    if args.seed is not None:
        core.SEED = int(args.seed)
        random.seed(core.SEED)
        np.random.seed(core.SEED)
        torch.manual_seed(core.SEED)
    if args.debug:
        core.DEBUG = True

    meta, interfaces, num_layers = core.parse_meta(str(meta_path))
    cpt_map = core.load_all_cpts(str(data_root), meta)
    cpt_map = _apply_value_column(cpt_map, args.value_column)
    if not cpt_map:
        raise SystemExit('No CPT profiles could be loaded from the provided data root.')

    hull = _build_hull(meta)
    if core.AUTO_TUNE and not args.no_autotune:
        best = core.autotune(meta, interfaces, num_layers, cpt_map, hull, core.HULL_INNER_MARGIN, out_dir=str(output_dir))
        _apply_best_config(best)

    if args.mode in {'simulate', 'both'}:
        run_simulation(meta, interfaces, num_layers, cpt_map, output_dir / 'full_run')
    if args.mode in {'validate', 'both'}:
        run_validation(
            meta, interfaces, num_layers, cpt_map, output_dir, args.validation_runs, args.holdout_cpts,
            correction_mode=args.correction_mode,
            correction_weight=args.correction_weight,
            correction_neighbors=args.correction_neighbors,
            correction_std_scale=args.correction_std_scale,
            start_round=args.validation_start_round,
            correction_xy_scale=args.correction_xy_scale,
            correction_z_scale=args.correction_z_scale,
        )


if __name__ == '__main__':
    main()
