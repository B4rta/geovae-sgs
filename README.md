# GeoVAE-SGS

**GeoVAE-SGS: A variational-autoencoder framework for automated geostatistical simulation from CPT data.**

This repository packages the code, sample data, validation summaries, and manuscript assets for the GeoVAE-SGS workflow. The method is designed for cone penetration test (CPT) datasets with dense vertical sampling and sparse plan-view coverage: each within-layer CPT segment is resampled to a fixed-length profile, encoded with a profile VAE, spatially modelled in latent space with Gaussian processes, and decoded back into conditioned 3D voxel-scale `ln(q_c)` fields with uncertainty estimates.

The implementation follows the final manuscript logic: lateral continuity is introduced explicitly through latent-space Gaussian processes rather than convolutional layers; hard conditioning is enforced at measured CPT locations; and predictive variance is post-hoc calibrated from held-out residuals. The paper reports 10 repeated leave-two-CPT-out validation rounds with aggregate performance of **MAE = 0.627 ± 0.056**, **RMSE = 0.807 ± 0.068**, **Bias = 0.023 ± 0.072**, **coverage within ±1σ = 69.0% ± 8.0%**, and **coverage within ±2σ = 91.8% ± 4.6%**. These same round summaries are bundled under [`validations/`](validations/).

## Method overview

![GeoVAE-SGS architecture](docs/figures/figure1_architecture.png)

**Figure 1.** Profile-VAE and latent-GP architecture. Each selected stratum is represented as a fixed-length normal-score `ln(q_c)` profile, encoded by an MLP-based VAE, spatially simulated in latent space with one GP per latent dimension, and decoded back to profile space. Ensemble aggregation yields voxel-wise means and standard deviations.

![Conditional simulation overview](docs/figures/figure2_conditional_simulation.png)

**Figure 2.** Schematic conditioning example. The workflow explicitly honors conditioning CPTs and reports ensemble uncertainty as the standard deviation across conditional realizations.

![Validation protocol](docs/figures/figure3_validation_protocol.png)

**Figure 3.** Validation protocol used in the manuscript: repeated leave-two-CPT-out rounds, training on the remaining soundings, and evaluating predicted distributions at the withheld CPT locations.

## Repository layout

```text
geovae-sgs/
├─ Sample_data/                 # bundled sample dataset used for the public release
│  ├─ csv/                      # per-CPT CSV profiles + duplicate meta CSV
│  ├─ txt/                      # human-readable TXT versions of the same CPT logs
│  └─ meta_Projekt_17.csv       # metadata and layer interfaces
├─ docs/figures/                # manuscript figures used in this README
├─ paper/                       # current manuscript snapshot (.docx)
├─ scripts/
│  └─ prepare_public_release.py # coordinate shift + tiny perturbation helper
├─ src/sgs_vae_gp/
│  ├─ cli.py                    # public entry point / orchestration
│  ├─ settings.py               # default public configuration
│  └─ sgs_core.py               # VAE + GP + conditioning + output logic
├─ validations/                 # manuscript validation summaries (10 rounds)
├─ pyproject.toml
├─ requirements.txt
└─ run.py
```

## Data and privacy

The public sample data included here are distributed in the same spirit as described in the manuscript data-availability statement: a **global coordinate shift** and a **very small stochastic perturbation** are applied to protect site confidentiality while preserving the relative structure required to reproduce the workflow. The helper script in [`scripts/prepare_public_release.py`](scripts/prepare_public_release.py) can be used to anonymize additional exports in the same way.

## Installation

Create a clean environment and install the dependencies:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

The code requires Python 3.10+ and a working PyTorch installation. The current `requirements.txt` uses the generic `torch>=2.1` dependency; if you need a GPU-specific wheel, install the appropriate PyTorch build first and then install the remaining requirements.

## Quick start

Run a full conditioned simulation on the bundled sample data:

```bash
python run.py --mode simulate
```

Outputs are written to `outputs/full_run/` and include:

- `mean_std_layer*.xyz` - voxelized `ln_qc_mean` and `ln_qc_std` per modelled layer
- `mean_std_combined.xyz` - all layers merged into one XYZ file
- `*.ply` voxel meshes colored by the chosen output channel
- `run_manifest.json` - reproducibility metadata for the run
- `autotune_results.json` - selected hyperparameter search results when auto-tuning is enabled

## Reproducing the manuscript validation protocol

The manuscript evaluates **10 repeated leave-two-CPT-out rounds**. To rerun that protocol from this repository:

```bash
python run.py --mode validate --validation-runs 10 --holdout-cpts 2
```

Validation outputs are written under `outputs/validation/`. Each round directory contains:

- `validation_summary_round_XX.txt`
- `pairs_round_XX.csv`
- the generated conditional outputs for that round

An aggregated `validation_rounds.csv` and `validation_aggregate.json` are written to the validation root.

## Sample-data notes

The bundled sample dataset contains **59 CPT / SCPT locations** over a roughly **1.28 km x 0.45 km** area and supports layer-wise modelling using the interfaces stored in `meta_Projekt_17.csv`. Each per-CPT CSV contains `z`, `ln(qc)`, `qc`, and additional derived columns; the TXT files provide a lightweight human-readable mirror of the same profiles.

## Validation summary bundled with the repository

The manuscript round summaries are stored under [`validations/`](validations/). Their aggregate performance is:

| Metric | Mean | Std. dev. |
|---|---:|---:|
| MAE | 0.627 | 0.056 |
| RMSE | 0.807 | 0.068 |
| Bias | 0.023 | 0.072 |
| Coverage ±1σ | 69.0% | 8.0% |
| Coverage ±2σ | 91.8% | 4.6% |

A machine-readable table is also provided in [`validations/validation_rounds.csv`](validations/validation_rounds.csv).

## Important implementation notes

- The encoder and decoder are **MLPs**, not convolutional networks.
- Spatial continuity is introduced by **Gaussian processes in latent space**.
- Conditioning is enforced by **overwriting decoded profiles at measured CPT coordinates** and setting the local predictive standard deviation to zero.
- Uncertainty is calibrated by combining the latent-GP predictive variance with a residual variance map estimated from held-out errors.
- Relative paths are resolved from the **repository root**, which makes the public repo directly runnable from VS Code or a terminal.

## Current public entry points

- `python run.py --mode simulate`
- `python run.py --mode validate --validation-runs 10`
- `python run.py --mode both`

Optional runtime overrides:

```bash
python run.py --mode simulate --epochs 100 --max-realizations 30 --seed 123
```

## Manuscript asset

The final manuscript snapshot used while curating this repository is included at:

- [`paper/GeoVAE_SGS_JGGE_revised.docx`](paper/GeoVAE_SGS_JGGE_revised.docx)

## What was fixed while preparing the public repo

The original ZIP snapshot required a few repository-level fixes before it was fit for public release:

1. the previous `run.py` referenced a non-existent `main()` entry point;
2. relative paths were resolved from the module directory instead of the repository root;
3. the public sample data lived under `Sample_data/`, while the default settings pointed elsewhere;
4. `.gitignore` was too broad and would have hidden tracked CSV / JSON artefacts needed for reproducibility.

These fixes do **not** change the scientific claims of the paper; they make the public repository runnable and auditable.
