#!/usr/bin/env python3
"""Fast train-only sweep for the GeoVAE-GP local kriging correction.

The script reuses an existing GeoVAE validation output and only recomputes the
deterministic correction. It is intended for preliminary tuning before running
a fresh final validation/SGS comparison.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sgs_vae_gp import benchmarking as bench
from sgs_vae_gp import correction
from sgs_vae_gp import sgs_core as core
from sgs_vae_gp.settings import DATA_ROOT, META_CSV_NAME


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def _float_list(value: str) -> list[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def _int_list(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep GeoVAE-GP local correction settings")
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--meta-csv", default=META_CSV_NAME)
    parser.add_argument("--validation-dir", default="outputs/reviewer_validation_median/validation")
    parser.add_argument("--output-dir", default="outputs/correction_sweep")
    parser.add_argument("--weights", default="0.55,0.65,0.75,0.85,0.95")
    parser.add_argument("--neighbors", default="24,32,48")
    parser.add_argument("--std-scales", default="1.0,1.15")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = _resolve(args.data_root)
    meta_path = _resolve(args.meta_csv)
    if not meta_path.exists():
        meta_path = data_root.parent / args.meta_csv
    validation_dir = _resolve(args.validation_dir)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    meta, interfaces, num_layers = core.parse_meta(str(meta_path))
    cpt_map = core.load_all_cpts(str(data_root), meta)
    base = pd.read_csv(validation_dir / "pairs_all.csv")
    rows = []
    best_score = np.inf
    best_pairs = None
    best_cfg = None

    for neighbors in _int_list(args.neighbors):
        for weight in _float_list(args.weights):
            corrected_rounds = []
            for round_id, grp in base.groupby("round", sort=True):
                holdout_ids = grp["cpt_id"].dropna().astype(str).unique().tolist()
                corrected, _ = correction.apply_local_kriging_blend(
                    grp.drop(columns=["method"], errors="ignore").copy(),
                    meta, interfaces, num_layers, cpt_map, holdout_ids,
                    variable="ln_qc",
                    weight=weight,
                    num_neighbors=neighbors,
                    std_scale=1.0,
                    seed=args.seed + int(round_id) * 1000,
                )
                corrected["round"] = int(round_id)
                corrected_rounds.append(corrected)
            pairs = pd.concat(corrected_rounds, ignore_index=True)
            for std_scale in _float_list(args.std_scales):
                eval_pairs = pairs.copy()
                if std_scale != 1.0:
                    eval_pairs["pred_std"] = pd.to_numeric(eval_pairs["pred_std"], errors="coerce") * std_scale
                metrics = bench.metric_dict(eval_pairs["ln_qc_obs"], eval_pairs["ln_qc_pred"], eval_pairs["pred_std"])
                metrics.update(bench.median_metric_dict(
                    eval_pairs["ln_qc_obs"], eval_pairs["ln_qc_pred_median"], eval_pairs["pred_std"]
                ))
                row = {
                    "correction_weight": weight,
                    "correction_neighbors": neighbors,
                    "correction_std_scale": std_scale,
                }
                row.update(metrics)
                rows.append(row)
                score = float(metrics["MAE"])
                if score < best_score:
                    best_score = score
                    best_pairs = eval_pairs
                    best_cfg = row.copy()
                print(
                    f"[SWEEP] k={neighbors}, w={weight:.2f}, std={std_scale:.2f}: "
                    f"MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}, "
                    f"cov1={metrics['Coverage_pm1sigma']:.3f}"
                )

    summary = pd.DataFrame(rows).sort_values(["MAE", "RMSE"]).reset_index(drop=True)
    summary.to_csv(output_dir / "correction_sweep_summary.csv", index=False)
    if best_pairs is not None:
        best_pairs.to_csv(output_dir / "best_corrected_pairs.csv", index=False)
    if best_cfg is not None:
        bench.write_run_manifest(output_dir / "best_correction_config.json", best_cfg)
        print(f"[SWEEP] Best: {best_cfg}")


if __name__ == "__main__":
    main()
