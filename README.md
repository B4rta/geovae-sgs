# GeoVAE-SGS

**GeoVAE-SGS: a profile-VAE plus latent Gaussian-process workflow for CPT-based geostatistical simulation.**

This repository packages the public code, anonymized sample data, validation summaries, and manuscript figures for the GeoVAE-SGS workflow. The method targets CPT datasets with dense vertical sampling and sparse plan-view coverage: each within-stratum CPT segment is resampled to a fixed-length profile, encoded with an MLP variational autoencoder, spatially modelled in latent space with Gaussian processes, and decoded back into conditional `ln(qc)` profiles and voxel-scale fields.

The public repository intentionally contains only a compact, transparent SGS benchmark. It does **not** include the more advanced SGS code from the private test repository; that implementation requires substantially more manual tuning and is not part of this release. The included `Basic SGS` comparison is a reproducible baseline for reviewer benchmarking, not a replacement for a production SGS workflow.

## Method Overview

![GeoVAE-SGS architecture](docs/figures/figure1_architecture.png)

**Figure 1.** Profile-VAE and latent-GP architecture. Each selected stratum is represented as a fixed-length normal-score `ln(qc)` profile, encoded by an MLP VAE, spatially simulated in latent space with one GP per latent dimension, and decoded back to profile space. Ensemble aggregation yields profile means and standard deviations.

![Conditional simulation overview](docs/figures/figure2_conditional_simulation.png)

**Figure 2.** Conditional simulation schematic. Conditioning CPTs are honored at measured locations, while uncertainty is represented by the ensemble spread and residual calibration.

![Validation protocol](docs/figures/figure3_validation_protocol.png)

**Figure 3.** Repeated leave-two-CPT-out validation protocol.

## Repository Layout

```text
geovae-sgs/
|-- Sample_data/                  public anonymized CPT sample data
|-- docs/figures/                 manuscript and reviewer figures
|-- scripts/
|   |-- prepare_public_release.py anonymization workflow template
|   |-- run_reviewer_benchmarks.py basic SGS and reviewer artifact runner
|   |-- run_kc_calibration.py leakage-separated KC selection and frozen outer scoring
|   |-- run_latent_dependence_diagnostic.py cross-dimension latent correlation diagnostic
|   |-- refresh_no_layer_ablation.py frozen-KC stratigraphic ablation refresh
|-- src/sgs_vae_gp/
|   |-- cli.py                    command-line orchestration
|   |-- settings.py               default public configuration
|   |-- sgs_core.py               VAE-GP workflow
|   |-- correction.py             public local correction modules
|   |-- benchmarking.py           basic SGS, SBT metrics, plots, sensitivity
|-- validations/                  bundled manuscript validation summaries
|   |-- reviewer_analysis/        additional revision artifacts
|-- run.py
```

## Data and Privacy

The public sample data are distributed with a global coordinate shift and a very small deterministic perturbation in `ln(qc)` space. This protects the original site geometry while preserving the relative structure needed to reproduce the workflow. The exact private-to-public shift parameters are intentionally not released.

Each profile CSV includes `z`, `qc`, `ln(qc)`, `fs`, `Rf`, `Ic`, and a layer identifier. The `Ic` column supports basic Robertson-style soil behavior type (SBT) grouping in the reviewer analysis.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU acceleration, install the CUDA-enabled PyTorch wheel appropriate for your machine before running the longer validation commands.

## Quick Start

Run a full conditional simulation:

```bash
python run.py --mode simulate
```

Run the VAE-GP validation protocol:

```bash
python run.py --mode validate --validation-runs 10 --holdout-cpts 2
```

The validation command now writes point-level prediction files (`pairs_round_XX.csv` and `pairs_all.csv`) plus layer and SBT summaries. By default, validation uses prediction-only query coordinates rather than exporting a full voxel grid for every fold; this keeps repeated validation practical. Use `simulate` when full-grid `.xyz` and `.ply` outputs are needed.

Useful runtime overrides:

```bash
python run.py --mode validate --validation-runs 10 --epochs 80 --max-realizations 30 --min-realizations 20 --no-autotune
python run.py --mode validate --validation-runs 3 --value-column ln_fs --no-autotune
python run.py --mode validate --validation-runs 10 --seed 2026 --epochs 300 --min-realizations 64 --max-realizations 96 --correction-mode local-neighbor-blend --correction-weight 0.75 --correction-neighbors 32 --correction-xy-scale 50 --correction-z-scale 0.15
```

## Reviewer Benchmark Artifacts

Generate the compact SGS comparison, reliability diagram, residual variogram, profile plots, SBT summaries, and sensitivity table. Both GeoVAE-GP-KC and Basic SGS are evaluated from repeated realizations using predictive mean, predictive median, and ensemble standard deviation:

```bash
python scripts/run_reviewer_benchmarks.py ^
  --rounds-csv outputs/reviewer_validation/validation/validation_rounds.csv ^
  --validation-dir outputs/reviewer_validation/validation ^
  --benchmark-dir outputs/reviewer_benchmark ^
  --reviewer-dir outputs/reviewer_artifacts ^
  --sgs-realizations 96 --sgs-neighbors 24 --run-sensitivity
```

The checked-in reviewer outputs are in `validations/reviewer_analysis/`. The main comparison on the common set of evaluated points is:

| Method | N | MAE mean | RMSE mean | MAE median | RMSE median | Coverage +/-1 std | Coverage +/-2 std |
|---|---:|---:|---:|---:|---:|---:|---:|
| GeoVAE-GP-KC reviewer run | 3886 | 0.489 | 0.630 | 0.489 | 0.631 | 73.7% | 96.9% |
| Basic SGS | 3886 | 0.481 | 0.625 | 0.484 | 0.637 | 60.4% | 90.8% |

The final reviewer run uses the GeoVAE-GP ensemble with a train-only local neighbor correction (KC) for point-support validation. The correction is deliberately simple and public: it blends the GeoVAE-GP mean/median with a layer-wise inverse-distance local estimate from non-held-out CPT samples. It does not use the private advanced SGS code. Under the leakage-separated setting, the compact Basic SGS baseline is slightly better in MAE and RMSE; the repository and manuscript report that result directly rather than claiming universal GeoVAE-GP-KC superiority.

### Leakage-separated KC selection

KC settings are selected on six coordinate-only development CPTs arranged in three fixed pairs. All 19 unique outer-holdout CPTs are excluded both from development-CPT selection and from development-model training. The selected setting is then frozen before the ten reported outer rounds:

- correction weight `w = 0.75`
- `k = 32` nearest training samples
- horizontal scale `50 m`
- vertical scale `0.15 m`

For a target `(x, y, z)`, scaled distance is `d_i = sqrt(((x-x_i)/50)^2 + ((y-y_i)/50)^2 + ((z-z_i)/0.15)^2)`. Neighbor weights are proportional to `1 / d_i`. If `m_G, s_G` are the calibrated GeoVAE-GP mean and standard deviation and `m_L, s_L` are the local weighted mean and spread, then `m_KC = (1-w)m_G + w m_L` and

`s_KC^2 = (1-w)[s_G^2 + (m_G-m_KC)^2] + w[s_L^2 + (m_L-m_KC)^2]`.

Reproduce the selection, frozen outer scoring, and diagnostics with:

```bash
python scripts/run_kc_calibration.py
python scripts/run_latent_dependence_diagnostic.py
python scripts/refresh_no_layer_ablation.py --no-layer-pairs PATH_TO_NO_LAYER_PAIRS_ALL.csv
```

The calibration grid, selected manifest, pair-level predictions, architecture-search table, and latent-code matrices are checked into `validations/reviewer_analysis/`.

### Calibration and latent-dependence diagnostics

Post-hoc variance calibration is fitted only from training-CPT residuals inside each outer round. The scalar is `alpha = clip(sqrt(sum(e^2) / sum(s_ensemble^2)), 1, 3)`, and an XY residual-variance GP map is added in variance space. All 50 layer-round fits reached the upper cap `alpha = 3.0`; calibrated coverage therefore should not be interpreted as intrinsic calibration of the raw VAE-GP ensemble.

The final nine-dimensional encoder also shows non-negligible cross-dimension dependence. Across the five strata, median absolute off-diagonal Pearson correlation is `0.168-0.228`, layer-wise maxima are `0.653-0.785`, and correlation-matrix effective rank is `4.76-5.32` rather than 9. Independent latent GPs remain an explicit approximation and a target for multi-output GP or coregionalization work.

The folder `validations/reviewer_analysis/public_models/` also contains gzip-compressed public full-model `mean_median_std_*.xyz` outputs generated from the anonymized sample data. The very large `.ply` voxel meshes are not checked in because they can be regenerated from the same command and are hundreds of MB.

## Bundled Manuscript Validation

The manuscript validation summaries are stored under `validations/`. Their aggregate performance over 10 repeated leave-two-CPT-out rounds is:

| Metric | Mean | Std. dev. |
|---|---:|---:|
| MAE | 0.490 | 0.082 |
| RMSE | 0.622 | 0.115 |
| Bias | 0.007 | 0.105 |
| Coverage +/-1 std | 73.6% | 7.2% |
| Coverage +/-2 std | 96.9% | 2.5% |

## Important Implementation Notes

- The encoder and decoder are MLPs, not convolutional networks.
- Lateral continuity is introduced by Gaussian processes in latent space.
- The public model fits independent latent GPs; cross-latent dependence is discussed as a limitation and future extension.
- Conditioning is enforced by overwriting decoded profiles at measured CPT coordinates and setting local predictive standard deviation to zero.
- Uncertainty calibration is post-hoc and heuristic: latent-GP ensemble spread is combined with a residual variance map and, for the KC reviewer run, with the spread of the local neighbor correction.
- The basic SGS benchmark is deliberately simple and automatically fitted. Advanced SGS workflows still require manual variogram, anisotropy, neighborhood, and domain tuning.
