"""
features.py - Feature engineering and train/test splitting.

SPLITTING STRATEGY: TEMPORAL (default)
CVEs from year >= 2025 → test set (2635 rows)
Remaining → train/val (6380 rows, 85/15 split)

"""

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    CATEGORICAL_COLS, DURATION_COL, EMBEDDING_PCA_DIM, EVENT_COL,
    NUMERICAL_COLS, RANDOM_SEED, TEST_YEAR, VAL_RATIO,
)

logger = logging.getLogger(__name__)


def build_preprocessor() -> ColumnTransformer:
    """
    sklearn ColumnTransformer:
    - Numerical: impute median → StandardScaler
    - Categorical: impute 'UNKNOWN' → OneHotEncoder (ignore unseen categories)
    """
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        ("ohe",    OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUMERICAL_COLS),
        ("cat", cat_pipe, CATEGORICAL_COLS),
    ], remainder="drop")


def build_feature_matrix(
    df: pd.DataFrame,
    embeddings: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, ColumnTransformer, int]:
    """
    Returns (X, T, E, fitted_preprocessor, emb_dim_used).
    emb_dim_used is the number of embedding columns actually concatenated
    onto X — which differs from embeddings.shape[1] after PCA.  Pass it to
    get_feature_names so the column-name list matches X.shape[1].
    """
    T = df[DURATION_COL].values.astype(float)
    E = df[EVENT_COL].values.astype(bool)

    prep = build_preprocessor()
    X_struct = prep.fit_transform(df)
    logger.info("Structured features: %s", X_struct.shape)

    emb_dim_used = 0
    if embeddings is not None:
        assert len(embeddings) == len(df), "Embedding / DataFrame row mismatch"
        emb = embeddings
        # Optional PCA reduction.  Embeddings are computed without ever seeing
        # the survival target, so fitting PCA on the full set does not leak
        # label information across the temporal split — it is a purely
        # unsupervised projection of the description text.
        if EMBEDDING_PCA_DIM and emb.shape[1] > EMBEDDING_PCA_DIM:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=EMBEDDING_PCA_DIM, random_state=RANDOM_SEED)
            emb = pca.fit_transform(emb)
            logger.info(
                "PCA-reduced embeddings: %d → %d dims (var explained %.2f%%)",
                embeddings.shape[1], emb.shape[1],
                100 * pca.explained_variance_ratio_.sum(),
            )
        X = np.hstack([X_struct, emb])
        emb_dim_used = emb.shape[1]
        logger.info("Full feature matrix (struct + embeddings): %s", X.shape)
    else:
        X = X_struct

    return X, T, E, prep, emb_dim_used


def get_feature_names(prep: ColumnTransformer, emb_dim: int = 0) -> list:
    """Reconstruct feature names from fitted ColumnTransformer."""
    num_names = list(NUMERICAL_COLS)
    try:
        ohe = prep.named_transformers_["cat"].named_steps["ohe"]
        cat_names = list(ohe.get_feature_names_out(CATEGORICAL_COLS))
    except Exception:
        cat_names = []
    names = num_names + cat_names
    if emb_dim > 0:
        names += [f"emb_{i}" for i in range(emb_dim)]
    return names


def temporal_split(df: pd.DataFrame, X: np.ndarray,
                   T: np.ndarray, E: np.ndarray) -> dict:
    """
    Test set: rows where cve_year >= TEST_YEAR (2025+)
    Train/val: everything else, split 85/15
    """
    test_mask  = (df["cve_year"] >= TEST_YEAR).values
    X_te, T_te, E_te = X[test_mask],  T[test_mask],  E[test_mask]
    X_tv, T_tv, E_tv = X[~test_mask], T[~test_mask], E[~test_mask]

    idx = np.arange(len(X_tv))
    i_tr, i_va = train_test_split(idx, test_size=VAL_RATIO, random_state=RANDOM_SEED)

    logger.info("Temporal split (test_year>=%d): train=%d val=%d test=%d",
                TEST_YEAR, len(i_tr), len(i_va), len(X_te))
    return {
        "X_train": X_tv[i_tr], "T_train": T_tv[i_tr], "E_train": E_tv[i_tr],
        "X_val":   X_tv[i_va], "T_val":   T_tv[i_va], "E_val":   E_tv[i_va],
        "X_test":  X_te,       "T_test":  T_te,        "E_test":  E_te,
    }


def sksurv_targets(T: np.ndarray, E: np.ndarray) -> np.ndarray:
    """
    Package (E, T) into scikit-survival structured array.
    dtype: [('event', bool), ('time', float)]
    Required by all sksurv models and metrics.
    """
    return np.array(
        [(bool(e), float(t)) for e, t in zip(E, T)],
        dtype=[("event", bool), ("time", float)],
    )
