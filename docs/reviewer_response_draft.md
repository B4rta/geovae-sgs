# Reviewer Response Draft

This draft maps the main reviewer requests to changes made in the revised manuscript and public repository.

## Reviewer 4

1. **Novelty relative to prior VAE-GP and deep geostatistical models.**  
   The Introduction and Related Work were expanded to clarify that GeoVAE-SGS is a profile-based VAE workflow for sparse CPT soundings, not a full-field image/grid VAE. Lateral continuity is introduced by latent-space GPs after profile encoding.

2. **Classical SGS comparison.**  
   A compact public SGS baseline was added in `src/sgs_vae_gp/benchmarking.py` and `scripts/run_reviewer_benchmarks.py`. Results are provided in `validations/reviewer_analysis/`, including common-support metrics, per-layer metrics, variogram parameters, and ensemble mean/median/std summaries. The final revised GeoVAE-GP-KC run uses 10 leave-two-CPT-out rounds and at least 64 GeoVAE realizations per round; on common support it gives MAE/RMSE = 0.476/0.617 versus 0.481/0.625 for Basic SGS.

3. **Validation beyond one stratum.**  
   The revised analysis reports metrics across five interpreted layers using the public sample dataset. Layer-wise summaries are in `validations/reviewer_analysis/method_metrics_by_layer.csv`.

4. **Hard conditioning and uncertainty propagation.**  
   The Methods and Discussion were expanded to state that measured CPT profiles overwrite decoded profiles at conditioning coordinates, with local standard deviation set to zero; away from CPTs, latent-GP sampling, residual calibration, and the train-only local correction control uncertainty.

5. **Computational efficiency and scalability.**  
   The revised manuscript distinguishes full-grid simulation from prediction-only validation and reports SGS baseline runtime. It also notes that full-grid GeoVAE-GP costs are dominated by VAE retraining, GP posterior covariance construction, and ensemble decoding; the local KC step is comparatively inexpensive.

6. **References and citation consistency.**  
   The reference list was expanded and formatting was made more consistent. Reviewer-suggested references should still be screened by the authors before final journal submission.

7. **Engineering interpretation.**  
   The Results and Discussion now connect statistical metrics to site-characterization implications, including layer-dependent performance and uncertainty calibration.

## Reviewer 5

1. **SBT classification.**  
   Basic Robertson-style `Ic` grouping was added. SBT metrics are written to `validations/reviewer_analysis/method_metrics_by_sbt.csv`.

2. **Multi-layer validation.**  
   The public sample includes five layers. The reviewer analysis reports results by layer and discusses that the present workflow remains layer-wise rather than a fully coupled stratigraphic model.

3. **Additional CPTu parameter.**  
   A supplementary `ln(fs)` GeoVAE-GP smoke validation and Basic SGS check were added. Outputs are stored as `geovae_gp_ln_fs_*` and `basic_sgs_rounds_ln_fs.csv` under `validations/reviewer_analysis/`.

4. **Held-out CPT profile plots.**  
   Side-by-side held-out profile plots with predicted mean and +/-1 standard deviation are included in `validations/reviewer_analysis/figures/heldout_profile_examples.png`, with lightweight repository previews in `validations/reviewer_analysis/figures_web/`.

5. **SGS benchmark.**  
   A reproducible Basic SGS benchmark was implemented. The public code is intentionally simpler than the private advanced SGS workflow and requires fewer moving parts, but it still exposes variogram ranges, nugget, neighborhood size, number of realizations, predictive mean, predictive median, ensemble standard deviation, and runtime. The final common-support comparison reports GeoVAE-GP-KC MAE/RMSE = 0.476/0.617 and Basic SGS MAE/RMSE = 0.481/0.625.

6. **Horizontal and vertical correlation lengths; sensitivity to P.**  
   Latent-GP horizontal length scales are recorded in run manifests. Basic SGS horizontal and vertical variogram ranges are stored in `basic_sgs_variograms_ln_qc.csv`. A P/latent-dimension sensitivity table and figure are included.

7. **Independent latent GP assumption.**  
   The revised Discussion explicitly treats independent latent GPs as a limitation and identifies multi-output GPs/co-kriging as a future extension.

8. **Algorithmic transparency.**  
   The Methods now include an architecture/hyperparameter table covering profile length, latent dimension, hidden layers, activation, dropout, KL weighting, optimizer, early stopping, GP kernels, ensemble settings, and the final KC settings (32 neighbors, 30 m horizontal scale, 0.25 m vertical scale, 0.90 correction weight).

9. **Extrapolation outside convex hull.**  
   The revised Discussion states that the present leave-two-CPT-out protocol mainly tests interpolation within the site footprint. Extrapolation beyond the convex hull remains a limitation and should be tested separately before field use in sparse layouts.
