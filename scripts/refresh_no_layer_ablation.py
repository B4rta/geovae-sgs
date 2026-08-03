from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sgs_vae_gp import benchmarking as bench  # noqa: E402
from sgs_vae_gp import correction  # noqa: E402
from sgs_vae_gp import sgs_core as core  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reapply the frozen KC setting to a no-main-layer base validation run."
    )
    parser.add_argument("--no-layer-pairs", required=True)
    parser.add_argument("--reviewer-dir", default="validations/reviewer_analysis")
    parser.add_argument("--meta-csv", default="Sample_data/meta_Projekt.csv")
    parser.add_argument("--data-root", default="Sample_data/csv")
    return parser.parse_args()


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    args = parse_args()
    reviewer_dir = resolve(args.reviewer_dir)
    reviewer_dir.mkdir(parents=True, exist_ok=True)
    selected = json.loads((reviewer_dir / "kc_calibration_selected.json").read_text(encoding="utf-8"))["selected"]
    meta, interfaces, num_layers = core.parse_meta(str(resolve(args.meta_csv)))
    cpt_map = core.load_all_cpts(str(resolve(args.data_root)), meta)
    pairs = pd.read_csv(resolve(args.no_layer_pairs))

    for target, base in [
        ("ln_qc_pred", "ln_qc_pred_base"),
        ("ln_qc_pred_median", "ln_qc_pred_median_base"),
        ("pred_std", "pred_std_base"),
    ]:
        if base in pairs.columns:
            pairs[target] = pairs[base]

    corrected_parts: list[pd.DataFrame] = []
    for round_id, group in pairs.groupby("round", sort=True):
        holdout_ids = group["cpt_id"].dropna().astype(str).unique().tolist()
        corrected, _ = correction.apply_local_neighbor_blend(
            group.drop(columns=["method"], errors="ignore").copy(),
            meta,
            interfaces,
            num_layers,
            cpt_map,
            holdout_ids,
            variable="ln_qc",
            weight=float(selected["correction_weight"]),
            num_neighbors=int(selected["correction_neighbors"]),
            xy_scale=float(selected["correction_xy_scale"]),
            z_scale=float(selected["correction_z_scale"]),
            std_scale=1.0,
        )
        corrected["round"] = int(round_id)
        corrected_parts.append(corrected)
    corrected_all = pd.concat(corrected_parts, ignore_index=True)
    corrected_all.to_csv(reviewer_dir / "geovae_gp_no_layer_kc_pairs.csv", index=False)

    no_layer = bench.metric_dict(corrected_all["ln_qc_obs"], corrected_all["ln_qc_pred"], corrected_all["pred_std"])
    no_layer.update(
        bench.median_metric_dict(
            corrected_all["ln_qc_obs"], corrected_all["ln_qc_pred_median"], corrected_all["pred_std"]
        )
    )
    common = pd.read_csv(reviewer_dir / "method_metrics_common_support.csv")
    layer = common[common["method"].astype(str).str.contains("GeoVAE", na=False)].iloc[0].to_dict()
    metrics = pd.DataFrame(
        [
            {"training_setup": "Layer-wise GeoVAE-GP-KC", **{key: layer[key] for key in no_layer}},
            {"training_setup": "Single full-profile GeoVAE-GP-KC", **no_layer},
        ]
    )
    metrics.to_csv(reviewer_dir / "layer_separation_ablation_metrics.csv", index=False)

    labels = ["Layer-wise", "Single full-profile"]
    colors = ["#1f77b4", "#d95f02"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), dpi=240)
    accuracy = metrics[["MAE", "RMSE"]].to_numpy(float)
    x = np.arange(2)
    width = 0.34
    for column, name, offset in [(0, "MAE", -width / 2), (1, "RMSE", width / 2)]:
        bars = axes[0].bar(x + offset, accuracy[:, column], width, label=name, color=colors[column])
        axes[0].bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Error in ln(qc)")
    axes[0].set_ylim(0, max(accuracy.ravel()) * 1.23)
    axes[0].set_title("Point-pooled accuracy")
    axes[0].legend(frameon=False, fontsize=8)

    coverage = 100.0 * metrics[["Coverage_pm1sigma", "Coverage_pm2sigma"]].to_numpy(float)
    for column, name, offset in [(0, "+/-1 sigma", -width / 2), (1, "+/-2 sigma", width / 2)]:
        bars = axes[1].bar(x + offset, coverage[:, column], width, label=name, color=colors[column])
        axes[1].bar_label(bars, fmt="%.1f%%", fontsize=8, padding=2)
    axes[1].axhline(68.27, color="#555555", linewidth=1, linestyle="--")
    axes[1].axhline(95.45, color="#888888", linewidth=1, linestyle=":")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Empirical coverage (%)")
    axes[1].set_ylim(0, 110)
    axes[1].set_title("Post-hoc uncertainty coverage")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Main-layer separation ablation under the frozen KC setting", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    figure_dir = reviewer_dir / "figures"
    web_dir = reviewer_dir / "figures_web"
    figure_dir.mkdir(parents=True, exist_ok=True)
    web_dir.mkdir(parents=True, exist_ok=True)
    png = figure_dir / "layer_separation_ablation.png"
    fig.savefig(png, bbox_inches="tight")
    plt.close(fig)
    from PIL import Image

    with Image.open(png) as image:
        image.convert("RGB").save(web_dir / "layer_separation_ablation.jpg", quality=90, optimize=True)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
