#!/usr/bin/env python3
"""Quantify cross-dimension dependence in the fitted GeoVAE latent codes.

The public simulator fits one spatial GP per latent coordinate. This diagnostic
does not change that model; it measures the empirical Pearson correlation of
the deterministic encoder means across CPT locations, separately by stratum.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sgs_vae_gp import cli
from sgs_vae_gp import sgs_core as core
from sgs_vae_gp.settings import DATA_ROOT, META_CSV_NAME


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--meta-csv", default=META_CSV_NAME)
    parser.add_argument("--output-dir", default="validations/reviewer_analysis")
    parser.add_argument("--profile-points", type=int, default=174)
    parser.add_argument("--latent-dim", type=int, default=9)
    parser.add_argument("--hidden", type=int, default=293)
    parser.add_argument("--kl-weight", type=float, default=0.062352834818264306)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def safe_corr(z: np.ndarray) -> np.ndarray:
    corr = np.corrcoef(np.asarray(z, dtype=float), rowvar=False)
    corr = np.asarray(corr, dtype=float)
    corr[~np.isfinite(corr)] = 0.0
    np.fill_diagonal(corr, 1.0)
    return corr


def summarize(layer_id: int, z: np.ndarray, corr: np.ndarray) -> dict[str, object]:
    tri_i, tri_j = np.triu_indices(corr.shape[0], k=1)
    values = np.abs(corr[tri_i, tri_j])
    max_index = int(np.argmax(values))
    eigvals = np.clip(np.linalg.eigvalsh(corr), 0.0, None)
    effective_rank = float((eigvals.sum() ** 2) / np.sum(eigvals**2)) if np.sum(eigvals**2) > 0 else np.nan
    return {
        "layer_id": int(layer_id),
        "n_profiles": int(z.shape[0]),
        "latent_dim": int(z.shape[1]),
        "mean_abs_offdiag_r": float(np.mean(values)),
        "median_abs_offdiag_r": float(np.median(values)),
        "p90_abs_offdiag_r": float(np.quantile(values, 0.90)),
        "max_abs_offdiag_r": float(values[max_index]),
        "max_pair": f"z{tri_i[max_index] + 1}-z{tri_j[max_index] + 1}",
        "effective_rank": effective_rank,
    }


def plot_heatmaps(correlations: dict[int, np.ndarray], summaries: pd.DataFrame, output: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(3, 2, figsize=(8.0, 9.4), dpi=240)
    axes_flat = axes.ravel()
    image = None
    for ax, layer_id in zip(axes_flat, sorted(correlations)):
        corr = correlations[layer_id]
        image = ax.imshow(corr, vmin=-1.0, vmax=1.0, cmap="coolwarm", interpolation="nearest")
        ticks = np.arange(corr.shape[0])
        labels = [f"z{i + 1}" for i in ticks]
        ax.set_xticks(ticks, labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(ticks, labels, fontsize=8)
        n_profiles = int(summaries.loc[summaries["layer_id"] == layer_id, "n_profiles"].iloc[0])
        ax.set_title(f"Layer {layer_id} (n = {n_profiles} CPT profiles)", fontsize=11)
    summary_ax = axes_flat[len(correlations)]
    y = np.arange(len(summaries))
    summary_ax.barh(y - 0.17, summaries["median_abs_offdiag_r"], height=0.34, label="Median |r|", color="#4c78a8")
    summary_ax.barh(y + 0.17, summaries["max_abs_offdiag_r"], height=0.34, label="Maximum |r|", color="#e45756")
    summary_ax.set_yticks(y, [f"Layer {x}" for x in summaries["layer_id"]])
    summary_ax.set_xlim(0.0, 1.0)
    summary_ax.set_xlabel("Absolute off-diagonal Pearson correlation")
    summary_ax.set_title("Dependence summary", fontsize=11)
    summary_ax.grid(axis="x", alpha=0.25)
    summary_ax.legend(frameon=False, loc="lower right")
    for ax in axes_flat[len(correlations) + 1 :]:
        ax.axis("off")
    fig.suptitle("Cross-dimension correlation of fitted latent codes", fontsize=14, y=0.995)
    fig.subplots_adjust(left=0.09, right=0.88, bottom=0.06, top=0.92, hspace=0.38, wspace=0.28)
    if image is not None:
        color_ax = fig.add_axes([0.91, 0.38, 0.018, 0.27])
        cbar = fig.colorbar(image, cax=color_ax)
        cbar.set_label("Pearson correlation r")
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = resolve(args.output_dir)
    figure_dir = output_dir / "figures"
    web_dir = output_dir / "figures_web"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    web_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    core.SEED = int(args.seed)

    data_root = resolve(args.data_root)
    meta_path = resolve(args.meta_csv)
    if not meta_path.exists():
        meta_path = data_root.parent / args.meta_csv
    meta, interfaces, num_layers = core.parse_meta(str(meta_path))
    cpt_map = core.load_all_cpts(str(data_root), meta)
    hull = cli._build_hull(meta)
    profiles_ns, _, coords, _, cpt_ids = core.build_layer_datasets(
        meta, interfaces, num_layers, cpt_map, args.profile_points
    )
    models = core.train_vaes(
        profiles_ns,
        coords,
        args.profile_points,
        args.latent_dim,
        args.hidden,
        core.LEARNING_RATE,
        args.epochs,
        args.kl_weight,
        core.EARLY_STOP_PATIENCE,
        hull_poly=hull,
        inner_margin=core.HULL_INNER_MARGIN,
    )
    layer_latents = core.encode_latents_per_layer(models, profiles_ns, coords)

    matrix_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    code_rows: list[dict[str, object]] = []
    correlations: dict[int, np.ndarray] = {}
    for layer_id in sorted(layer_latents):
        z, _ = layer_latents[layer_id]
        if z.shape[0] < 3:
            continue
        corr = safe_corr(z)
        correlations[int(layer_id)] = corr
        summary_rows.append(summarize(int(layer_id), z, corr))
        for i in range(corr.shape[0]):
            for j in range(corr.shape[1]):
                matrix_rows.append({"layer_id": int(layer_id), "latent_i": i + 1, "latent_j": j + 1, "pearson_r": float(corr[i, j])})
        ids = cpt_ids[layer_id]
        for row_index, latent in enumerate(z):
            row: dict[str, object] = {"layer_id": int(layer_id), "cpt_id": str(ids[row_index])}
            row.update({f"z{j + 1}": float(value) for j, value in enumerate(latent)})
            code_rows.append(row)

    summary = pd.DataFrame(summary_rows).sort_values("layer_id").reset_index(drop=True)
    pd.DataFrame(matrix_rows).to_csv(output_dir / "latent_correlation_matrix_by_layer.csv", index=False)
    summary.to_csv(output_dir / "latent_correlation_summary.csv", index=False)
    pd.DataFrame(code_rows).to_csv(output_dir / "latent_codes_by_layer.csv", index=False)

    figure_path = figure_dir / "latent_correlation_heatmaps.png"
    plot_heatmaps(correlations, summary, figure_path)
    image = plt.imread(figure_path)
    plt.imsave(web_dir / "latent_correlation_heatmaps.jpg", image, format="jpg")

    manifest = {
        "diagnostic": "Within-layer Pearson correlation of deterministic VAE encoder means across CPT locations",
        "seed": int(args.seed),
        "device": str(core.device),
        "profile_points": int(args.profile_points),
        "latent_dim": int(args.latent_dim),
        "hidden": int(args.hidden),
        "kl_weight": float(args.kl_weight),
        "epochs_max": int(args.epochs),
        "note": "This diagnostic quantifies the dependence ignored by the current independent-latent-GP approximation; it is not a joint-GP benchmark.",
    }
    (output_dir / "latent_correlation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
