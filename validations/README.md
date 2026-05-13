# Validation Summaries

This folder contains the bundled manuscript validation summaries and the additional reviewer-analysis artifacts generated during revision.

## Bundled Manuscript Evaluation

| Round | Holdout CPTs | N | MAE | RMSE | Bias | Cov. +/-1 std | Cov. +/-2 std |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 16_CPT, 35_CPT | 377 | 0.425 | 0.536 | -0.025 | 72.1% | 97.6% |
| 2 | 2_CPT, 57_CPT | 381 | 0.595 | 0.810 | -0.162 | 61.7% | 91.6% |
| 3 | 37_CPT, 50_CPT | 399 | 0.381 | 0.466 | 0.034 | 75.7% | 98.5% |
| 4 | 26_CPT, 30_CPT | 396 | 0.437 | 0.559 | -0.045 | 69.4% | 98.0% |
| 5 | 1_SCPT, 47_CPT | 343 | 0.580 | 0.719 | 0.134 | 61.2% | 96.8% |
| 6 | 12_CPT, 56_CPT | 399 | 0.415 | 0.526 | 0.052 | 74.9% | 98.5% |
| 7 | 18_CPT, 32_CPT | 399 | 0.529 | 0.651 | -0.159 | 62.2% | 94.7% |
| 8 | 14_CPT, 2_SCPT | 400 | 0.356 | 0.472 | 0.018 | 78.2% | 97.8% |
| 9 | 27_CPT, 56_CPT | 399 | 0.486 | 0.607 | 0.183 | 60.9% | 96.5% |
| 10 | 13_CPT, 7_CPT | 393 | 0.571 | 0.746 | 0.026 | 63.4% | 91.9% |

Aggregate:

- MAE = 0.478 +/- 0.087
- RMSE = 0.609 +/- 0.119
- Bias = 0.006 +/- 0.111
- Coverage +/-1 std = 68.0% +/- 6.9%
- Coverage +/-2 std = 96.2% +/- 2.6%

## Reviewer Analysis Folder

`reviewer_analysis/` contains the additional revision outputs:

- `method_metrics_common_support.csv`: GeoVAE-GP-KC vs Basic SGS on the same evaluated points.
- `method_metrics.csv`: ensemble-mean and ensemble-median central prediction metrics, plus coverage from ensemble standard deviation.
- `method_metrics_by_layer.csv`: per-layer MAE/RMSE/bias/coverage.
- `method_metrics_by_sbt.csv`: SBT-grouped metrics using the public `Ic` column.
- `round_metric_ci95.csv`: 95% CI half-widths across validation rounds.
- `reliability_curve.csv`: nominal vs observed uncertainty coverage.
- `spatial_residual_variogram.csv`: residual semivariance by horizontal lag.
- `sensitivity_profile_points_latent_dim.csv`: quick sensitivity grid for profile resampling points and latent dimension.
- `basic_sgs_rounds_ln_fs.csv`: supplementary `ln(fs)` baseline check.
- `figures/`: full-resolution local PNG versions of the reviewer plots.
- `figures_web/`: web-sized JPEG previews of the held-out profile examples, observed-vs-predicted scatter, reliability diagram, residual variogram, and sensitivity plot for lightweight repository review.
- `public_models/`: gzip-compressed full-model GeoVAE-GP `mean_median_std_*.xyz` outputs generated from the anonymized public sample data.

The reviewer analysis uses a compact prediction-only GeoVAE-GP rerun with a public train-only local neighbor correction (KC) and a deliberately simple SGS baseline. Both methods are evaluated from multiple realizations; the point summaries include ensemble mean, ensemble median, and ensemble standard deviation. The advanced SGS implementation from the private test repository is not included here.
