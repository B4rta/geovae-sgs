#!/usr/bin/env python3
"""Select KC settings on a spatially chosen development set and re-score the fixed outer validation.

The reported ten leave-two-CPT-out rounds are treated as an external evaluation
set. Six different CPTs are chosen using coordinates only, grouped into three
development splits, and used to select the local-neighbor correction settings.
No observation from an outer holdout sounding enters the calibration model or
the calibration objective. The selected configuration is then frozen and
applied to the already generated outer-round GeoVAE-GP base predictions.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.cluster import KMeans


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sgs_vae_gp import benchmarking as bench
from sgs_vae_gp import cli
from sgs_vae_gp import correction
from sgs_vae_gp import sgs_core as core
from sgs_vae_gp.settings import DATA_ROOT, META_CSV_NAME


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--meta-csv", default=META_CSV_NAME)
    parser.add_argument("--reviewer-dir", default="validations/reviewer_analysis")
    parser.add_argument("--work-dir", default="outputs/kc_calibration")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--min-realizations", type=int, default=64)
    parser.add_argument("--max-realizations", type=int, default=96)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--weights", default="0,0.25,0.50,0.75,0.90")
    parser.add_argument("--neighbors", default="16,32,48")
    parser.add_argument("--xy-scales", default="20,30,50")
    parser.add_argument("--z-scales", default="0.15,0.25,0.50")
    parser.add_argument("--force-model-runs", action="store_true")
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def number_list(value: str, cast=float) -> list:
    return [cast(token.strip()) for token in value.split(",") if token.strip()]


def parse_holdout_ids(rounds_path: Path) -> set[str]:
    rounds = pd.read_csv(rounds_path)
    ids: set[str] = set()
    for text in rounds["holdout_ids"].dropna().astype(str):
        ids.update(part.strip() for part in text.split(",") if part.strip())
    return ids


def choose_coordinate_only_splits(meta: dict, eligible: list[str], outer_ids: set[str], seed: int) -> tuple[list[list[str]], dict]:
    candidates = sorted(cpt_id for cpt_id in eligible if cpt_id not in outer_ids)
    xy = np.asarray([[meta[cpt_id]["x"], meta[cpt_id]["y"]] for cpt_id in candidates], dtype=float)
    center = np.mean(xy, axis=0)
    scale = np.std(xy, axis=0)
    scale[scale <= 0] = 1.0
    xy_standard = (xy - center) / scale
    model = KMeans(n_clusters=6, random_state=seed, n_init=20).fit(xy_standard)
    selected: list[str] = []
    for cluster_id in range(6):
        members = np.where(model.labels_ == cluster_id)[0]
        distances = np.linalg.norm(xy_standard[members] - model.cluster_centers_[cluster_id], axis=1)
        selected.append(candidates[int(members[int(np.argmin(distances))])])
    selected = sorted(selected)
    pair_order = np.random.RandomState(seed + 91).permutation(len(selected))
    shuffled = [selected[int(i)] for i in pair_order]
    splits = [sorted(shuffled[i : i + 2]) for i in range(0, len(shuffled), 2)]
    manifest = {
        "selection_rule": "Six K-means representatives selected from standardized plan-view coordinates only; outer-evaluation CPT IDs were excluded before selection.",
        "seed": int(seed),
        "candidate_count": len(candidates),
        "selected_ids": selected,
        "splits": splits,
        "outer_holdout_ids_excluded": sorted(outer_ids),
    }
    return splits, manifest


def configure_fixed_model(args: argparse.Namespace) -> None:
    core.SEED = int(args.seed)
    core.LAYER_PROFILE_POINTS = 174
    core.LATENT_DIM = 9
    core.VAE_HIDDEN = 293
    core.KL_WEIGHT = 0.062352834818264306
    core.GP_NOISE_LEVEL = 0.0004413460154094174
    core.EPOCHS = int(args.epochs)
    core.MIN_REALIZATIONS = int(args.min_realizations)
    core.MAX_REALIZATIONS = int(args.max_realizations)
    core.AUTO_TUNE = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)


def run_development_predictions(
    args: argparse.Namespace,
    meta: dict,
    interfaces: list[str],
    num_layers: int,
    cpt_map: dict[str, pd.DataFrame],
    outer_ids: set[str],
    splits: list[list[str]],
    work_dir: Path,
) -> pd.DataFrame:
    cache_path = work_dir / "calibration_base_pairs.csv"
    cached = pd.read_csv(cache_path) if cache_path.exists() and not args.force_model_runs else pd.DataFrame()
    completed_splits = set(pd.to_numeric(cached.get("round", pd.Series(dtype=float)), errors="coerce").dropna().astype(int))
    calibration_meta = {key: value for key, value in meta.items() if key not in outer_ids}
    calibration_cpts = {key: value for key, value in cpt_map.items() if key not in outer_ids}
    hull = cli._build_hull(calibration_meta)
    all_rows: list[dict] = cached.to_dict("records")
    for split_id, holdout_ids in enumerate(splits, 1):
        if split_id in completed_splits:
            print(f"[KC CALIBRATION] Reusing checkpoint for development split {split_id}")
            continue
        train_meta = {key: value for key, value in calibration_meta.items() if key not in holdout_ids}
        train_cpts = {key: value for key, value in calibration_cpts.items() if key not in holdout_ids}
        train_xy = np.asarray(
            [[record["x"], record["y"]] for record in train_meta.values() if np.isfinite(record.get("x", np.nan)) and np.isfinite(record.get("y", np.nan))],
            dtype=float,
        )
        holdout_xy = np.asarray([[calibration_meta[cpt_id]["x"], calibration_meta[cpt_id]["y"]] for cpt_id in holdout_ids], dtype=float)
        query_xy = np.vstack([train_xy, holdout_xy])
        split_dir = work_dir / f"development_split_{split_id:02d}"
        result = core.run_pipeline_and_outputs(
            train_meta,
            interfaces,
            num_layers,
            train_cpts,
            str(split_dir),
            hull_poly_for_inner=hull,
            inner_margin=core.HULL_INNER_MARGIN,
            extra_eval_xy=holdout_xy,
            jitter_surfaces=False,
            jitter_seed=args.seed + split_id,
            query_xy_override=query_xy,
            write_outputs=False,
        )
        _, _, pair_rows, _ = cli._predict_holdout_pairs(
            result,
            calibration_meta,
            interfaces,
            num_layers,
            calibration_cpts,
            holdout_ids,
            correction_mode="none",
            correction_weight=0.0,
        )
        for row in pair_rows:
            row = dict(row)
            row["round"] = split_id
            all_rows.append(row)
        pd.DataFrame(all_rows).to_csv(cache_path, index=False)
        print(f"[KC CALIBRATION] Development split {split_id}: {', '.join(holdout_ids)}; rows={len(pair_rows)}")
    pairs = pd.DataFrame(all_rows)
    pairs.to_csv(cache_path, index=False)
    return pairs


def calibrate_kc(
    base_pairs: pd.DataFrame,
    calibration_meta: dict,
    interfaces: list[str],
    num_layers: int,
    calibration_cpts: dict[str, pd.DataFrame],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    rows: list[dict] = []
    best_key: tuple[float, float, float] | None = None
    best_config: dict | None = None
    best_pairs: pd.DataFrame | None = None
    for neighbors in number_list(args.neighbors, int):
        for xy_scale in number_list(args.xy_scales, float):
            for z_scale in number_list(args.z_scales, float):
                for weight in number_list(args.weights, float):
                    corrected_groups: list[pd.DataFrame] = []
                    for split_id, group in base_pairs.groupby("round", sort=True):
                        holdout_ids = group["cpt_id"].dropna().astype(str).unique().tolist()
                        corrected, _ = correction.apply_local_neighbor_blend(
                            group.drop(columns=["method"], errors="ignore").copy(),
                            calibration_meta,
                            interfaces,
                            num_layers,
                            calibration_cpts,
                            holdout_ids,
                            variable="ln_qc",
                            weight=weight,
                            num_neighbors=neighbors,
                            xy_scale=xy_scale,
                            z_scale=z_scale,
                            std_scale=1.0,
                        )
                        corrected["round"] = int(split_id)
                        corrected_groups.append(corrected)
                    corrected_all = pd.concat(corrected_groups, ignore_index=True)
                    metrics = bench.metric_dict(corrected_all["ln_qc_obs"], corrected_all["ln_qc_pred"], corrected_all["pred_std"])
                    metrics.update(bench.median_metric_dict(corrected_all["ln_qc_obs"], corrected_all["ln_qc_pred_median"], corrected_all["pred_std"]))
                    row = {
                        "correction_weight": float(weight),
                        "correction_neighbors": int(neighbors),
                        "correction_xy_scale": float(xy_scale),
                        "correction_z_scale": float(z_scale),
                        **metrics,
                    }
                    rows.append(row)
                    key = (float(metrics["MAE"]), float(metrics["RMSE"]), abs(float(metrics["Coverage_pm1sigma"]) - 0.6827))
                    if best_key is None or key < best_key:
                        best_key = key
                        best_config = row.copy()
                        best_pairs = corrected_all.copy()
    assert best_config is not None and best_pairs is not None
    summary = pd.DataFrame(rows).sort_values(["MAE", "RMSE", "Coverage_pm1sigma"]).reset_index(drop=True)
    return summary, best_config, best_pairs


def round_metrics(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for round_id, group in pairs.groupby("round", sort=True):
        metrics = bench.metric_dict(group["ln_qc_obs"], group["ln_qc_pred"], group["pred_std"])
        metrics.update(bench.median_metric_dict(group["ln_qc_obs"], group["ln_qc_pred_median"], group["pred_std"]))
        rows.append({"round": int(round_id), "holdout_ids": ", ".join(sorted(group["cpt_id"].dropna().astype(str).unique())), **metrics})
    return pd.DataFrame(rows)


def aggregate_metrics(rounds: pd.DataFrame, pairs: pd.DataFrame) -> dict:
    result: dict[str, object] = {"num_rounds": int(len(rounds)), "total_points": int(len(pairs))}
    for column in ["MAE", "RMSE", "Bias", "Coverage_pm1sigma", "Coverage_pm2sigma"]:
        values = pd.to_numeric(rounds[column], errors="coerce").dropna().to_numpy(float)
        result[column] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0}
    pooled = bench.metric_dict(pairs["ln_qc_obs"], pairs["ln_qc_pred"], pairs["pred_std"])
    pooled.update(bench.median_metric_dict(pairs["ln_qc_obs"], pairs["ln_qc_pred_median"], pairs["pred_std"]))
    result["point_pooled"] = pooled
    return result


def apply_frozen_config_to_outer(
    release_pairs: pd.DataFrame,
    meta: dict,
    interfaces: list[str],
    num_layers: int,
    cpt_map: dict[str, pd.DataFrame],
    config: dict,
) -> pd.DataFrame:
    geo = release_pairs[release_pairs["method"].astype(str).str.contains("GeoVAE", na=False)].copy()
    for target, base in [("ln_qc_pred", "ln_qc_pred_base"), ("ln_qc_pred_median", "ln_qc_pred_median_base"), ("pred_std", "pred_std_base")]:
        if base in geo.columns:
            geo[target] = geo[base]
    corrected_rounds: list[pd.DataFrame] = []
    for round_id, group in geo.groupby("round", sort=True):
        holdout_ids = group["cpt_id"].dropna().astype(str).unique().tolist()
        corrected, _ = correction.apply_local_neighbor_blend(
            group.drop(columns=["method"], errors="ignore").copy(),
            meta,
            interfaces,
            num_layers,
            cpt_map,
            holdout_ids,
            variable="ln_qc",
            weight=float(config["correction_weight"]),
            num_neighbors=int(config["correction_neighbors"]),
            xy_scale=float(config["correction_xy_scale"]),
            z_scale=float(config["correction_z_scale"]),
            std_scale=1.0,
        )
        corrected["round"] = int(round_id)
        corrected_rounds.append(corrected)
    return pd.concat(corrected_rounds, ignore_index=True)


def refresh_reviewer_artifacts(reviewer_dir: Path, work_dir: Path, outer_pairs: pd.DataFrame, outer_rounds: pd.DataFrame) -> None:
    validation_dir = work_dir / "outer_frozen_validation"
    benchmark_dir = work_dir / "released_basic_sgs"
    validation_dir.mkdir(parents=True, exist_ok=True)
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    outer_pairs.to_csv(validation_dir / "pairs_all.csv", index=False)
    outer_rounds.to_csv(validation_dir / "validation_rounds.csv", index=False)
    for name in ["basic_sgs_pairs_ln_qc.csv", "basic_sgs_rounds_ln_qc.csv"]:
        shutil.copy2(reviewer_dir / name, benchmark_dir / name)
    bench.write_review_artifacts(validation_dir, benchmark_dir, reviewer_dir)
    for source_name, target_name in [
        ("method_metrics_by_layer.csv", "geovae_gp_metrics_by_layer.csv"),
        ("method_metrics_by_sbt.csv", "geovae_gp_metrics_by_sbt.csv"),
    ]:
        table = pd.read_csv(reviewer_dir / source_name)
        table = table[table["method"].astype(str).str.contains("GeoVAE", na=False)].drop(columns=["method"])
        table.to_csv(reviewer_dir / target_name, index=False)
    web_dir = reviewer_dir / "figures_web"
    web_dir.mkdir(parents=True, exist_ok=True)
    for png in (reviewer_dir / "figures").glob("*.png"):
        with Image.open(png) as image:
            image.convert("RGB").save(web_dir / f"{png.stem}.jpg", quality=90, optimize=True)


def main() -> None:
    args = parse_args()
    configure_fixed_model(args)
    reviewer_dir = resolve(args.reviewer_dir)
    work_dir = resolve(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    data_root = resolve(args.data_root)
    meta_path = resolve(args.meta_csv)
    if not meta_path.exists():
        meta_path = data_root.parent / args.meta_csv
    meta, interfaces, num_layers = core.parse_meta(str(meta_path))
    cpt_map = core.load_all_cpts(str(data_root), meta)
    outer_ids = parse_holdout_ids(reviewer_dir / "geovae_gp_reviewer_rounds.csv")
    eligible = cli._eligible_holdout_ids(meta, cpt_map)
    splits, split_manifest = choose_coordinate_only_splits(meta, eligible, outer_ids, args.seed)
    split_manifest.update({
        "training_exclusion": "All outer-evaluation holdout CPTs were removed from the development-model training pool.",
        "model_hyperparameters": {"profile_points": 174, "latent_dim": 9, "hidden": 293, "kl_weight": core.KL_WEIGHT, "gp_noise_level": core.GP_NOISE_LEVEL},
    })
    (reviewer_dir / "kc_calibration_splits.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    base_pairs = run_development_predictions(args, meta, interfaces, num_layers, cpt_map, outer_ids, splits, work_dir)
    calibration_meta = {key: value for key, value in meta.items() if key not in outer_ids}
    calibration_cpts = {key: value for key, value in cpt_map.items() if key not in outer_ids}
    sweep, selected, calibrated_pairs = calibrate_kc(base_pairs, calibration_meta, interfaces, num_layers, calibration_cpts, args)
    sweep.to_csv(reviewer_dir / "kc_calibration_sweep.csv", index=False)
    calibrated_pairs.to_csv(reviewer_dir / "kc_calibration_pairs.csv", index=False)
    selected_manifest = {
        "selection_data": "Six coordinate-only development CPTs, disjoint from and excluded together with all reported outer-evaluation holdout CPTs during development-model fitting.",
        "selection_objective": "Minimum pooled development MAE; RMSE and absolute deviation from nominal 68.27% one-sigma coverage were deterministic tie-breakers.",
        "candidate_grid": {
            "weights": number_list(args.weights, float),
            "neighbors": number_list(args.neighbors, int),
            "xy_scales_m": number_list(args.xy_scales, float),
            "z_scales_m": number_list(args.z_scales, float),
        },
        "selected": selected,
    }
    (reviewer_dir / "kc_calibration_selected.json").write_text(json.dumps(selected_manifest, indent=2), encoding="utf-8")

    release_pairs = pd.read_csv(reviewer_dir / "combined_prediction_pairs.csv")
    outer_pairs = apply_frozen_config_to_outer(release_pairs, meta, interfaces, num_layers, cpt_map, selected)
    outer_rounds = round_metrics(outer_pairs)
    outer_pairs.to_csv(reviewer_dir / "geovae_gp_kc_pairs.csv", index=False)
    outer_rounds.to_csv(reviewer_dir / "geovae_gp_reviewer_rounds.csv", index=False)
    (reviewer_dir / "geovae_gp_reviewer_aggregate.json").write_text(
        json.dumps(aggregate_metrics(outer_rounds, outer_pairs), indent=2), encoding="utf-8"
    )
    refresh_reviewer_artifacts(reviewer_dir, work_dir, outer_pairs, outer_rounds)
    correction_config = {
        "correction_mode": "local-neighbor-blend",
        "correction_weight": float(selected["correction_weight"]),
        "correction_neighbors": int(selected["correction_neighbors"]),
        "correction_xy_scale": float(selected["correction_xy_scale"]),
        "correction_z_scale": float(selected["correction_z_scale"]),
        "correction_std_scale": 1.0,
        "method_label": "GeoVAE-GP-KC",
        "selection_manifest": "kc_calibration_selected.json",
        "note": "Configuration selected only on the disjoint development soundings and then frozen for the ten reported outer rounds.",
    }
    (reviewer_dir / "geovae_gp_kc_correction_config.json").write_text(json.dumps(correction_config, indent=2), encoding="utf-8")
    reviewer_manifest = {
        "schema_version": 2,
        "method": "GeoVAE-GP-KC",
        "selection_manifest": "kc_calibration_selected.json",
        "outer_split_metrics": "geovae_gp_reviewer_rounds.csv",
        "outer_pair_predictions": "geovae_gp_kc_pairs.csv",
        "common_support_comparison": "method_metrics_common_support.csv",
        "variance_calibration": "variance_calibration_summary.json",
        "architecture_search": "autotune_results.json",
        "latent_dependence": "latent_correlation_manifest.json",
        "generation_scripts": [
            "scripts/run_kc_calibration.py",
            "scripts/run_latent_dependence_diagnostic.py",
            "scripts/refresh_no_layer_ablation.py",
        ],
        "note": "All paths are repository-relative; no private workstation path is required to interpret the checked-in artifacts.",
    }
    (reviewer_dir / "reviewer_benchmark_manifest.json").write_text(json.dumps(reviewer_manifest, indent=2), encoding="utf-8")
    print("[KC CALIBRATION] Selected configuration:")
    print(json.dumps(selected_manifest, indent=2))
    print("[KC CALIBRATION] Frozen outer metrics:")
    print(outer_rounds.to_string(index=False))


if __name__ == "__main__":
    main()
