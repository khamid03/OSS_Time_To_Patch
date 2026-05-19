"""
config.py - Central configuration for the OSS TTP Survival Analysis Pipeline.

All hyper-parameters live here so that reactive-only mode can patch them at
runtime (main.py::_patch_dirs_for_reactive) without touching any model code.
"""
from pathlib import Path

RANDOM_SEED: int = 42

BASE_DIR      = Path(__file__).parent
DATA_PATH     = BASE_DIR / "cve_enriched_final.csv"
OUTPUT_DIR    = BASE_DIR / "outputs"
MODEL_DIR     = BASE_DIR / "models"
EMBEDDING_DIR = BASE_DIR / "embeddings"
FIGURE_DIR    = BASE_DIR / "figures"

for _d in (OUTPUT_DIR, MODEL_DIR, EMBEDDING_DIR, FIGURE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Columns
DURATION_COL = "ttp_days"
EVENT_COL    = "event"
EMBEDDING_COL = "description"

CATEGORICAL_COLS = [
    "attack_vector", "attack_complexity", "privileges_required",
    "user_interaction", "confidentiality_scope_sc",
    "confidentiality_impact_vc", "integrity_impact_vi",
    "availability_impact_va", "cwe_category",
]
NUMERICAL_COLS = ["cvss_score", "num_platforms", "pre_patched", "cve_year"]

# Embeddings
# Primary: MiniLM is fast, general-purpose, and already cached on most systems.
# Fallback: SecureBERT is cybersecurity-domain fine-tuned; slower but richer.
EMBEDDING_MODEL_PRIMARY  = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_FALLBACK = "ehsanaghaei/SecureBERT"
EMBEDDING_BATCH_SIZE     = 64
EMBEDDING_DIM            = 384   # MiniLM output dim (SecureBERT emits 768)
EMBEDDING_PCA_DIM        = 64    # project down before feeding to survival models

# Duration cap
# Winsorize |TTP| at this value (days).  Rows above the cap are kept but their
# duration is clamped — this prevents one 15-year outlier from stretching the
# time axis and distorting every survival curve.  Set to None to disable.
TTP_MAX_DAYS: int = 730   # 2 years

# Splitting
TEST_YEAR  = 2025   # CVEs from this year onwards go to test
VAL_RATIO  = 0.15
CV_FOLDS   = 5

# Full-dataset model hyperparameters
# Tuned for ~7 000 training rows.

COXPH_PENALIZER = 0.1   # L2 penalty; prevents divergence with correlated OHE cols

RSF_PARAMS = dict(
    n_estimators=200,
    max_depth=10,
    min_samples_split=10,
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

XGB_PARAMS = dict(
    objective="survival:cox",
    eval_metric="cox-nloglik",
    max_depth=5,
    learning_rate=0.05,
    n_estimators=300,
    subsample=0.8,
    colsample_bytree=0.8,
    seed=RANDOM_SEED,
    verbosity=0,
)

DEEPSURV_CFG = dict(
    hidden_dims=[256, 128, 64],
    dropout=0.3,
    lr=1e-3,
    batch_size=128,
    max_epochs=100,
    patience=10,
)

DEEPHIT_CFG = dict(
    num_durations=50,       # discrete time bins
    hidden_dims=[256, 128],
    dropout=0.3,
    lr=1e-3,
    batch_size=128,
    epochs=100,
)

EST_PARAMS = dict(
    n_estimators=100,
    random_state=RANDOM_SEED,
    n_jobs=2,
)

# Reactive-only tuned hyperparameters 
# After filtering pre_patched==0 the training set has only ~200 rows.
# Strategy: shallower trees, stronger regularisation, smaller networks,
# fewer PCA dims, and an earlier test-year cut so we get ~44 test rows
# (2024+) instead of just 20 (2025+) -- essential for reliable metrics.

REACTIVE_TEST_YEAR         = 2024   # more test rows (44 vs 20)
REACTIVE_EMBEDDING_PCA_DIM = 20     # 64 dims for 200 rows => p/n < 3; reduce

REACTIVE_COXPH_PENALIZER   = 10.0  # strong L2 prevents Newton-Raphson NaN on 199 rows / 54 features

REACTIVE_RSF_PARAMS = dict(
    n_estimators=300,       # more trees = lower variance on small data
    max_depth=5,            # shallower to prevent leaf-level overfit
    min_samples_split=15,   # require more evidence per split
    max_features="sqrt",    # consider ~sqrt(n_feat) per split for diversity
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

REACTIVE_XGB_PARAMS = dict(
    objective="survival:cox",
    eval_metric="cox-nloglik",
    max_depth=3,            # shallower for small data
    learning_rate=0.01,     # slower LR compensated by more rounds
    n_estimators=500,
    subsample=0.8,
    colsample_bytree=0.6,   # use fewer features per tree
    reg_alpha=0.5,          # L1 regularisation
    reg_lambda=2.0,         # L2 regularisation
    min_child_weight=5,     # require more observations per leaf
    seed=RANDOM_SEED,
    verbosity=0,
)

REACTIVE_DEEPSURV_CFG = dict(
    hidden_dims=[64, 32],   # right-sized for ~200 samples
    dropout=0.4,
    lr=1e-3,
    batch_size=32,
    max_epochs=200,
    patience=20,
)

REACTIVE_DEEPHIT_CFG = dict(
    num_durations=25,       # fewer bins for small data
    hidden_dims=[64, 32],
    dropout=0.4,
    lr=1e-3,
    batch_size=32,
    epochs=150,
)

REACTIVE_EST_PARAMS = dict(
    n_estimators=200,
    max_depth=5,
    min_samples_split=15,
    max_features="sqrt",
    random_state=RANDOM_SEED,
    n_jobs=2,
)
