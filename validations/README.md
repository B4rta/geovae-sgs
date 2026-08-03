# Validation Summaries

This folder contains the bundled manuscript validation summaries and the additional reviewer-analysis artifacts generated during revision.

## Bundled Manuscript Evaluation

| Round | Holdout CPTs | N | MAE | RMSE | Bias | Cov. +/-1 std | Cov. +/-2 std |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 16_CPT, 35_CPT | 377 | 0.412 | 0.515 | -0.029 | 81.2% | 99.2% |
| 2 | 2_CPT, 57_CPT | 381 | 0.605 | 0.808 | -0.126 | 68.0% | 92.9% |
| 3 | 37_CPT, 50_CPT | 399 | 0.401 | 0.495 | 0.042 | 81.0% | 98.5% |
| 4 | 26_CPT, 30_CPT | 396 | 0.436 | 0.546 | -0.032 | 76.3% | 98.0% |
| 5 | 1_SCPT, 47_CPT | 343 | 0.557 | 0.698 | 0.104 | 68.8% | 96.2% |
| 6 | 12_CPT, 56_CPT | 399 | 0.458 | 0.566 | 0.071 | 80.5% | 99.0% |
| 7 | 18_CPT, 32_CPT | 399 | 0.577 | 0.726 | -0.171 | 61.4% | 95.5% |
| 8 | 14_CPT, 2_SCPT | 400 | 0.388 | 0.509 | -0.000 | 80.8% | 98.8% |
| 9 | 27_CPT, 56_CPT | 399 | 0.491 | 0.606 | 0.187 | 71.2% | 98.5% |
| 10 | 13_CPT, 7_CPT | 393 | 0.577 | 0.755 | 0.028 | 67.2% | 92.6% |

Aggregate:

- MAE = 0.490 +/- 0.082
- RMSE = 0.622 +/- 0.115
- Bias = 0.007 +/- 0.105
- Coverage +/-1 std = 73.6% +/- 7.2%
- Coverage +/-2 std = 96.9% +/- 2.5%

## Reviewer Analysis Folder

`reviewer_analysis/` contains the additional revision outputs:

- `method_metrics_common_support.csv`: GeoVAE-GP-KC vs Basic SGS on the same evaluated points.
- `kc_calibration_splits.json`, `kc_calibration_sweep.csv`, and `kc_calibration_selected.json`: leakage-separated KC development protocol, complete candidate grid, and frozen choice.
- `kc_calibration_pairs.csv` and `geovae_gp_kc_pairs.csv`: development and frozen outer pair-level predictions.
- `autotune_results.json`: complete six-plus-four architecture search and selected model hyperparameters.
- `variance_calibration_summary.json`: training-only calibration formula and alpha/residual-variance diagnostics.
- `latent_correlation_summary.csv`, `latent_correlation_matrix_by_layer.csv`, and `latent_codes_by_layer.csv`: cross-dimension latent-dependence evidence.
- `layer_separation_ablation_metrics.csv`: stratigraphic ablation refreshed under the same frozen KC setting.
- `method_metrics.csv`: ensemble-mean and ensemble-median central prediction metrics, plus coverage from ensemble standard deviation.
- `method_metrics_by_layer.csv`: per-layer MAE/RMSE/bias/coverage.
- `method_metrics_by_sbt.csv`: SBT-grouped metrics using the public `Ic` column.
- `round_metric_ci95.csv`: 95% CI half-widths across validation rounds.
- `reliability_curve.csv`: nominal vs observed uncertainty coverage.
- `spatial_residual_variogram.csv`: residual semivariance by horizontal lag.
- `sensitivity_profile_points_latent_dim.csv`: quick sensitivity grid for profile resampling points and latent dimension.
- `basic_sgs_rounds_ln_fs.csv`: supplementary `ln(fs)` baseline check.
- `figures/`: full-resolution local PNG versions of the reviewer plots.
- `figures_web/`: web-sized JPEG previews of held-out profiles, scatter, reliability, residual variogram, sensitivity, latent correlation, and layer-separation ablation plots.
- `public_models/`: gzip-compressed full-model GeoVAE-GP `mean_median_std_*.xyz` outputs generated from the anonymized public sample data.

The reviewer analysis uses a compact prediction-only GeoVAE-GP rerun with a public train-only local neighbor correction (KC) and a deliberately simple SGS baseline. KC is selected on six coordinate-only development CPTs after excluding all 19 unique outer-holdout CPTs from both development selection and development-model fitting. The selected `w=0.75`, `k=32`, `xy=50 m`, `z=0.15 m` setting is then frozen for the ten reported rounds. Both methods are evaluated from multiple realizations; point summaries include ensemble mean, ensemble median, and ensemble standard deviation. The advanced SGS implementation from the private test repository is not included here.
