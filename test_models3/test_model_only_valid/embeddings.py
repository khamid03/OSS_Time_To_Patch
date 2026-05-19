"""
embeddings.py - CVE description → dense vector embeddings.

Model priority

1. ehsanaghaei/SecureBERT  - cybersecurity-domain BERT (preferred for thesis)
2. sentence-transformers/all-MiniLM-L6-v2  - fast general-purpose fallback

Why embeddings matter for TTP

CVSS metrics are coarse categorical signals.  The free-text description
contains nuanced severity cues ("remote code execution with no authentication",
"requires physical access", "exploits are publicly available") that CVSS does
not capture.  Embedding these descriptions adds a complementary information
channel for all downstream models.

Embeddings are cached to disk so they are only computed once.  GPU is used
automatically if available.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    EMBEDDING_BATCH_SIZE, EMBEDDING_COL, EMBEDDING_DIR,
    EMBEDDING_DIM, EMBEDDING_MODEL_FALLBACK, EMBEDDING_MODEL_PRIMARY,
    RANDOM_SEED,
)

logger = logging.getLogger(__name__)

CACHE_FILE = EMBEDDING_DIR / "description_embeddings.npy"
INDEX_FILE = EMBEDDING_DIR / "embedding_index.csv"    # cve_id → row mapping


def _try_load_model(model_name: str):
    """Attempt to load a SentenceTransformer model; return None on failure."""
    try:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model: %s", model_name)
        return SentenceTransformer(model_name)
    except Exception as exc:
        logger.warning("Could not load %s: %s", model_name, exc)
        return None


def _load_model():
    """Return the best available embedding model."""
    model = _try_load_model(EMBEDDING_MODEL_PRIMARY)
    if model is None:
        logger.info("Falling back to %s", EMBEDDING_MODEL_FALLBACK)
        model = _try_load_model(EMBEDDING_MODEL_FALLBACK)
    if model is None:
        raise RuntimeError(
            "No embedding model available. "
            "Install sentence-transformers: pip install sentence-transformers"
        )
    return model


def generate_embeddings(df: pd.DataFrame, force: bool = False) -> np.ndarray:
    """
    Generate or load cached embeddings for the description column.

    Parameters
    df    : cleaned DataFrame (must contain 'cve_id' and EMBEDDING_COL)
    force : recompute even if cache exists

    Returns
    embeddings : np.ndarray of shape (n_samples, EMBEDDING_DIM)
                 rows are aligned with df index after reset_index(drop=True)
    """
    if CACHE_FILE.exists() and INDEX_FILE.exists() and not force:
        logger.info("Loading cached embeddings from %s", CACHE_FILE)
        cached_emb  = np.load(CACHE_FILE)
        cached_idx  = pd.read_csv(INDEX_FILE)

        # Align to current df order using cve_id
        order = df["cve_id"].map(
            dict(zip(cached_idx["cve_id"], cached_idx["row"]))
        ).values

        if not np.isnan(order).any():
            logger.info("Cache hit — embeddings shape: %s", cached_emb[order.astype(int)].shape)
            return cached_emb[order.astype(int)]
        else:
            logger.warning("Cache index mismatch — recomputing embeddings.")

    model = _load_model()

    texts = df[EMBEDDING_COL].fillna("").tolist()
    logger.info(
        "Encoding %d descriptions (batch_size=%d)…",
        len(texts), EMBEDDING_BATCH_SIZE,
    )

    embeddings = model.encode(
        texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,   # unit-norm → cosine similarity == dot product
    )

    logger.info("Embedding shape: %s  dtype: %s", embeddings.shape, embeddings.dtype)

    # Cache to disk
    np.save(CACHE_FILE, embeddings)
    pd.DataFrame({"cve_id": df["cve_id"].values,
                  "row":    np.arange(len(df))}).to_csv(INDEX_FILE, index=False)
    logger.info("Saved embeddings → %s", CACHE_FILE)

    return embeddings


def embedding_feature_names(dim: int = EMBEDDING_DIM) -> list[str]:
    """Return column names for embedding dimensions."""
    return [f"emb_{i}" for i in range(dim)]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    from preprocess import load_and_clean
    df = load_and_clean()
    emb = generate_embeddings(df, force=True)
    print(f"Embeddings: {emb.shape}  min={emb.min():.4f}  max={emb.max():.4f}")
