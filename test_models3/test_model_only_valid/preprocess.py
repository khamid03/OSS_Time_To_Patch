"""
preprocess.py - Data loading, cleaning, and survival target construction.
WHY |TTP| AND NOT RAW TTP
Raw TTP = fix_datetime - discovery_datetime.
In this dataset, 96.9% of rows have NEGATIVE raw TTP: the GitHub fix commit
was pushed BEFORE the CVE was formally published on cve.org.

This is real and expected in OSS.  The typical timeline is:
  [bug discovered privately]
       ↓ days/weeks
  [developer pushes fix to GitHub]   ← fix_datetime
       ↓ days/weeks
  [CVE record published]             ← discovery_datetime (our fallback)

We use |TTP| = |fix - discovery| as the survival duration.
For pre-patched rows, |TTP| measures how many days before disclosure the
patch was already available (silent patch lag).
For reactive rows, |TTP| measures post-disclosure exposure window.
A binary feature `pre_patched` captures which regime each row belongs to
so models can learn different behaviour for each group.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_PATH, DURATION_COL, EVENT_COL, OUTPUT_DIR, TTP_MAX_DAYS

logger = logging.getLogger(__name__)

# CWE ID → broad vulnerability category
_CWE_CATEGORY = {
    "CWE-79": "injection",  "CWE-89": "injection",  "CWE-78": "injection",
    "CWE-94": "injection",  "CWE-77": "injection",
    "CWE-119":"memory",     "CWE-125":"memory",      "CWE-787":"memory",
    "CWE-476":"memory",     "CWE-416":"memory",      "CWE-415":"memory",
    "CWE-22": "path",       "CWE-23": "path",        "CWE-59": "path",
    "CWE-284":"access",     "CWE-287":"access",      "CWE-306":"access",
    "CWE-732":"access",
    "CWE-200":"disclosure", "CWE-203":"disclosure",
    "CWE-918":"ssrf",
    "CWE-400":"resource",   "CWE-770":"resource",
    "CWE-502":"deserial",
    "CWE-310":"crypto",     "CWE-327":"crypto",
}


def load_and_clean(path: Path = DATA_PATH) -> pd.DataFrame:
    logger.info("Loading %s", path)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    logger.info("Raw: %d rows", len(df))

    # Parse dates — coerce bad values to NaT
    for col in ("discovery_datetime", "fix_datetime"):
        df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")

    # Remove duplicate CVE IDs (keep first)
    before = len(df)
    df = df.drop_duplicates(subset="cve_id", keep="first")
    logger.info("Deduplication removed %d rows", before - len(df))

    # Drop rows where either date is missing
    before = len(df)
    df = df.dropna(subset=["discovery_datetime", "fix_datetime"])
    logger.info("Missing-date removal: %d rows dropped", before - len(df))

    # Compute survival target
    raw_ttp = (df["fix_datetime"] - df["discovery_datetime"]).dt.total_seconds() / 86400
    df["pre_patched"]  = (raw_ttp < 0).astype(int)   # 1 = fix before disclosure
    df[DURATION_COL]   = raw_ttp.abs()                # always >= 0
    df[EVENT_COL]      = 1                            # all events observed

    # Drop exact zero duration (same second — ambiguous, can't compare)
    before = len(df)
    df = df[df[DURATION_COL] > 0].copy()
    logger.info("Zero-duration removal: %d rows dropped", before - len(df))

    # Winsorize extreme durations — clamp, don't drop, to keep all data
    if TTP_MAX_DAYS is not None:
        n_capped = int((df[DURATION_COL] > TTP_MAX_DAYS).sum())
        df[DURATION_COL] = df[DURATION_COL].clip(upper=TTP_MAX_DAYS)
        if n_capped:
            logger.info("Duration cap: clamped %d rows with |TTP| > %d days "
                        "to %d days", n_capped, TTP_MAX_DAYS, TTP_MAX_DAYS)

    # Feature engineering
    df["cve_year"] = (
        df["cve_id"].str.extract(r"CVE-(\d{4})-", expand=False).astype(float)
    )
    first_cwe = df["cwe_type"].str.split("|").str[0].str.strip()
    df["cwe_category"] = first_cwe.map(_CWE_CATEGORY).fillna("other")
    df["num_platforms"] = pd.to_numeric(df["num_platforms"], errors="coerce").fillna(0)
    df["cvss_score"]    = pd.to_numeric(df["cvss_score"], errors="coerce")

    # Fill remaining numeric NaNs with median
    for col in ("cvss_score", "cve_year"):
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    logger.info(
        "Final: %d rows | pre_patched: %d (%.1f%%) | reactive: %d (%.1f%%)\n"
        "  |TTP| min=%.2f  median=%.2f  mean=%.2f  max=%.2f days",
        len(df),
        df["pre_patched"].sum(), df["pre_patched"].mean() * 100,
        (df["pre_patched"] == 0).sum(), (df["pre_patched"] == 0).mean() * 100,
        df[DURATION_COL].min(), df[DURATION_COL].median(),
        df[DURATION_COL].mean(), df[DURATION_COL].max(),
    )

    df.to_csv(OUTPUT_DIR / "dataset_cleaned.csv", index=False)
    return df.reset_index(drop=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    load_and_clean()
