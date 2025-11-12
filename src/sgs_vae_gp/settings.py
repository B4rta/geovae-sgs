# --------------------------- USER CONFIG ---------------------------
DATA_ROOT      = "./Projekt_17_csv_txt_data/csv"           # relative to repo root, or absolute path
META_CSV_NAME  = "meta_Projekt_17.csv"
OUTPUT_DIR     = "./output_folder_sgs_ns_ai_fixed_new_7"   # relative to repo root, or absolute path

# grid / mask
VOXEL_DX, VOXEL_DY, VOXEL_DZ = 10.0, 10.0, 0.10
HULL_MODE     = "hull"   # "hull" or "box"
HULL_INNER_MARGIN = max(VOXEL_DX, VOXEL_DY) * 1.0   # distance (same units as X/Y) to treat as "edge"

# modeling (defaults; may be overridden by AUTO_TUNE)
LAYER_PROFILE_POINTS = 128
LATENT_DIM           = 8
VAE_HIDDEN           = 256
EPOCHS               = 300
BATCH_SIZE           = 16
EARLY_STOP_PATIENCE  = 25
LEARNING_RATE        = 1e-3
KL_WEIGHT            = 0.10

# VAE training stability / regularization (NEW)
KL_ANNEAL_START      = 0.02     # start fraction of KL weight
KL_ANNEAL_EPOCHS     = 80       # epochs to reach full KL_WEIGHT
DROPOUT_P            = 0.10     # dropout inside VAE MLP
WEIGHT_DECAY         = 1e-4     # AdamW weight decay
CLIP_GRAD_NORM       = 1.0      # 0 disables
USE_AMP              = True     # automatic mixed precision when CUDA is available
LR_SCHEDULER         = "cosine" # "none" | "cosine"

# GP (initial; AI selection overrides kernel & angle)
GP_N_RESTARTS        = 8
GP_NOISE_LEVEL       = 1e-4

# realizations / ensemble auto-stop
MAX_REALIZATIONS     = 100
MIN_REALIZATIONS     = 50
REL_TOL              = 0.01        # avg variance rel-change tolerance
REL_TOL_STRICT       = 0.005       # 95th-percentile variance rel-change tolerance
PATIENCE             = 2
STOP_MODE            = "avg+p95"   # "avg" | "avg+p95"
STORE_MODE           = "none"      # "disk" | "ram" | "none"

# switches
AUTO_TUNE            = True
PLY_VOXEL_MESH       = True
PLY_COLOR_BY         = "mean"
ALIGN_MEAN_OK        = True
HARD_CONDITION_CPTS  = True
ALIGN_DEPTH_SAMPLES  = 32
EXTRA_EVAL_INNER_ONLY= True   # ensure extra eval xy (holdouts) are inner points
SAVE_AUTOTUNE_JSON   = True

# AI spatial kernel search (per layer)
SPATIAL_KERNELS            = ("matern05","matern15","matern25","rbf")
SPATIAL_CV_FOLDS           = 4
SPATIAL_MAX_RESTARTS       = 8
SPATIAL_SHARE_HYPERS_ACROSS_DIMS = False   # UNshared by default (per-latent tuning)

# Robust / calibration tweaks
NS_WINSOR_QUANTILES          = (0.02, 0.98)   # slightly tighter tails for stability
RESID_SMOOTH_WINDOW          = 9              # odd integer; smoothing window (depth indices)
RESID_WINSOR_QUANTILES       = (0.05, 0.95)   # winsorize residuals before kriging
COVERAGE_SIGMAS              = (1.0, 2.0)     # report coverage at ±1σ and ±2σ

# --- Uncertainty calibration (NEW) ---
CALIBRATE_STD_ALPHA        = True   # scale per-layer std so that RMSE ≈ predicted σ (unit normal)
ADD_RESIDUAL_VAR_MAP       = True   # GP the depth-aggregated squared residuals over XY and add to variance
RESIDUAL_VAR_AGG           = "mean" # "mean" | "median"  (how to aggregate r^2 across depth per CPT)

# Optional surface uncertainty (applied in validation only by default)
JITTER_SURFACES_IN_VALIDATION = False         # keep OFF for fair cross-pipeline comparisons
SURFACE_JITTER_STD            = 0.10          # std [same units as z]; 0 -> off

# misc
SEED                 = 42
DEBUG                = True
NUM_THREADS          = 0  # 0 = auto: max(1, os.cpu_count()//2) is set in code if 0

# ---------------- Validation controls ----------------
VALIDATION_MODE         = True   # True -> run leave-CPTs-out validation rounds
VAL_NUM_RUNS            = 3      # how many validation rounds
VAL_HOLDOUT_CPTS        = 2      # how many CPTs to omit per round
VAL_ERROR_BANDS         = (0.05, 0.10, 0.20, 0.30)  # abs |err| bands on ln_qc
VAL_SUBDIR_NAME         = "validation"              # outputs under OUTPUT_DIR/validation/run_XX
# -----------------------------------------------------
