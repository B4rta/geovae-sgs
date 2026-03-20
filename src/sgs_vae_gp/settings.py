"""Default configuration for the public GeoVAE-SGS repository.

All relative paths are resolved from the repository root.
Change these values or override them from the CLI when running your own data.
"""

# --------------------------- DATA / OUTPUT ---------------------------
DATA_ROOT      = "./Sample_data/csv"
META_CSV_NAME  = "meta_Projekt_17.csv"
OUTPUT_DIR     = "./outputs"

# --------------------------- GRID / MASK -----------------------------
VOXEL_DX, VOXEL_DY, VOXEL_DZ = 10.0, 10.0, 0.10
HULL_MODE          = "hull"
HULL_INNER_MARGIN  = max(VOXEL_DX, VOXEL_DY) * 1.0

# --------------------------- VAE DEFAULTS ---------------------------
LAYER_PROFILE_POINTS = 128
LATENT_DIM           = 8
VAE_HIDDEN           = 256
EPOCHS               = 300
BATCH_SIZE           = 16
EARLY_STOP_PATIENCE  = 25
LEARNING_RATE        = 1e-3
KL_WEIGHT            = 0.10

KL_ANNEAL_START      = 0.02
KL_ANNEAL_EPOCHS     = 80
DROPOUT_P            = 0.10
WEIGHT_DECAY         = 1e-4
CLIP_GRAD_NORM       = 1.0
USE_AMP              = True
LR_SCHEDULER         = "cosine"

# --------------------------- GP DEFAULTS ----------------------------
GP_N_RESTARTS        = 8
GP_NOISE_LEVEL       = 1e-4
SPATIAL_KERNELS      = ("matern05", "matern15", "matern25", "rbf")
SPATIAL_CV_FOLDS     = 4
SPATIAL_MAX_RESTARTS = 8
SPATIAL_SHARE_HYPERS_ACROSS_DIMS = False

# --------------------------- ENSEMBLE -------------------------------
MAX_REALIZATIONS     = 100
MIN_REALIZATIONS     = 50
REL_TOL              = 0.01
REL_TOL_STRICT       = 0.005
PATIENCE             = 2
STOP_MODE            = "avg+p95"
STORE_MODE           = "none"

# --------------------------- SWITCHES -------------------------------
AUTO_TUNE            = True
PLY_VOXEL_MESH       = True
PLY_COLOR_BY         = "mean"
ALIGN_MEAN_OK        = True
HARD_CONDITION_CPTS  = True
ALIGN_DEPTH_SAMPLES  = 32
EXTRA_EVAL_INNER_ONLY = False
SAVE_AUTOTUNE_JSON   = True

# --------------------------- ROBUSTNESS -----------------------------
NS_WINSOR_QUANTILES    = (0.02, 0.98)
RESID_SMOOTH_WINDOW    = 9
RESID_WINSOR_QUANTILES = (0.05, 0.95)
COVERAGE_SIGMAS        = (1.0, 2.0)

CALIBRATE_STD_ALPHA    = True
ADD_RESIDUAL_VAR_MAP   = True
RESIDUAL_VAR_AGG       = "mean"

JITTER_SURFACES_IN_VALIDATION = False
SURFACE_JITTER_STD            = 0.10

# --------------------------- MISC -----------------------------------
SEED          = 42
DEBUG         = True
NUM_THREADS   = 0

# --------------------------- VALIDATION -----------------------------
VALIDATION_MODE  = False
VAL_NUM_RUNS     = 10
VAL_HOLDOUT_CPTS = 2
VAL_ERROR_BANDS  = (0.05, 0.10, 0.20, 0.30)
VAL_SUBDIR_NAME  = "validation"
