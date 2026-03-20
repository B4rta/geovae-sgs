from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch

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
        with open(base_dir / 'validation_aggregate.json', 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2)


def _predict_holdout_pairs(result: dict, meta: Dict[str, dict], cpt_map: Dict[str, pd.DataFrame], holdout_ids: Iterable[str]) -> Tuple[List[tuple], List[float], List[list]]:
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
            pred, std = core._predict_mu_std_ln_qc_at_xyz(
                x, y, z,
                result['layer_valid_idx'], result['X_query'], result['top_surf'], result['bot_surf'],
                result['adjusted_mean_prof'], result['profile_rel']
            )
            if not (np.isfinite(pred) and np.isfinite(std)):
                continue
            pairs.append((obs, pred))
            stds.append(std)
            rows.append([cid, x, y, z, obs, pred, std, abs(pred - obs)])
    return pairs, stds, rows


def run_validation(meta: Dict[str, dict], interfaces: List[str], num_layers: int,
                   cpt_map: Dict[str, pd.DataFrame], output_dir: Path,
                   num_runs: int, holdout_count: int) -> None:
    base_dir = output_dir / VAL_SUBDIR_NAME
    base_dir.mkdir(parents=True, exist_ok=True)
    eligible = _eligible_holdout_ids(meta, cpt_map)
    if len(eligible) <= holdout_count:
        raise SystemExit('Not enough CPTs available for holdout validation.')

    hull = _build_hull(meta)
    all_rows = []
    for round_id in range(1, num_runs + 1):
        rng = random.Random(core.SEED + round_id)
        holdout_ids = sorted(rng.sample(eligible, holdout_count))
        train_meta = {k: v for k, v in meta.items() if k not in holdout_ids}
        train_cpt_map = {k: v for k, v in cpt_map.items() if k not in holdout_ids}
        holdout_xy = np.array([[meta[c]['x'], meta[c]['y']] for c in holdout_ids], dtype=float)

        run_dir = base_dir / f'run_{round_id:02d}'
        result = core.run_pipeline_and_outputs(
            train_meta, interfaces, num_layers, train_cpt_map, str(run_dir),
            hull_poly_for_inner=hull, inner_margin=core.HULL_INNER_MARGIN,
            extra_eval_xy=holdout_xy,
            jitter_surfaces=bool(core.JITTER_SURFACES_IN_VALIDATION),
            jitter_seed=core.SEED + round_id,
        )

        pairs, stds, pair_rows = _predict_holdout_pairs(result, meta, cpt_map, holdout_ids)
        metrics = core._validation_metrics(pairs, core.VAL_ERROR_BANDS, stds=stds)
        core._write_validation_report(str(run_dir), round_id, holdout_ids, metrics, pair_rows)

        row = {'round': round_id, 'holdout_ids': ', '.join(holdout_ids)}
        row.update(metrics)
        all_rows.append(row)
        print(f"[VALIDATION] Round {round_id:02d}/{num_runs} -> MAE={metrics['MAE']:.3f}, RMSE={metrics['RMSE']:.3f}, N={metrics['N']}")

    _write_validation_index(base_dir, all_rows)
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
    parser.add_argument('--holdout-cpts', type=int, default=VAL_HOLDOUT_CPTS)
    parser.add_argument('--epochs', type=int, default=None, help='Override VAE epochs for the current run')
    parser.add_argument('--max-realizations', type=int, default=None, help='Override maximum number of realizations')
    parser.add_argument('--seed', type=int, default=None, help='Override random seed')
    parser.add_argument('--no-autotune', action='store_true', help='Disable the lightweight parameter search stage')
    parser.add_argument('--debug', action='store_true', help='Force verbose logging')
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
    if args.seed is not None:
        core.SEED = int(args.seed)
        random.seed(core.SEED)
        np.random.seed(core.SEED)
        torch.manual_seed(core.SEED)
    if args.debug:
        core.DEBUG = True

    meta, interfaces, num_layers = core.parse_meta(str(meta_path))
    cpt_map = core.load_all_cpts(str(data_root), meta)
    if not cpt_map:
        raise SystemExit('No CPT profiles could be loaded from the provided data root.')

    hull = _build_hull(meta)
    if core.AUTO_TUNE and not args.no_autotune:
        best = core.autotune(meta, interfaces, num_layers, cpt_map, hull, core.HULL_INNER_MARGIN, out_dir=str(output_dir))
        _apply_best_config(best)

    if args.mode in {'simulate', 'both'}:
        run_simulation(meta, interfaces, num_layers, cpt_map, output_dir / 'full_run')
    if args.mode in {'validate', 'both'}:
        run_validation(meta, interfaces, num_layers, cpt_map, output_dir, args.validation_runs, args.holdout_cpts)


if __name__ == '__main__':
    main()
