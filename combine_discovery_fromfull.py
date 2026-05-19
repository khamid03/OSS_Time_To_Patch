#!/usr/bin/env python3
"""
Fill missing discovery_datetime in the enriched dataset.

Reads discovery_datetime from cve_results.csv (produced by process_cves.py)
and fills any empty cells in cve_enriched_cleaned1.csv, matching on cve_id.

Usage

    python fill_discovery_dates.py
    python fill_discovery_dates.py --source cve_results.csv --target cve_enriched_cleaned1.csv --output cve_enriched_final.csv
"""

import argparse
import logging
import sys

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def main() -> None:
    p = argparse.ArgumentParser(description="Fill discovery_datetime from process_cves output.")
    p.add_argument("--source", default="cve_results.csv",
                   help="CSV produced by process_cves.py (has cve_id + discovery_datetime).")
    p.add_argument("--target", default="cve_enriched_cleaned1.csv",
                   help="Enriched dataset to fill.")
    p.add_argument("--output", default="cve_enriched_final.csv",
                   help="Output CSV path.")
    args = p.parse_args()

    #Load source (process_cves output)
    logger.info("Loading source: %s", args.source)
    try:
        src = pd.read_csv(args.source, dtype=str, keep_default_na=False,
                          usecols=["cve_id", "discovery_datetime"])
    except FileNotFoundError:
        logger.error("Source file not found: %s", args.source)
        sys.exit(1)
    except ValueError as exc:
        logger.error("Source file missing required columns (cve_id, discovery_datetime): %s", exc)
        sys.exit(1)

    # Drop rows where source has no useful date either
    src = src[src["discovery_datetime"].str.strip() != ""].copy()
    src = src.drop_duplicates(subset="cve_id")
    logger.info("Source: %d rows with a valid discovery_datetime.", len(src))

    #Load target (enriched dataset)
    logger.info("Loading target: %s", args.target)
    try:
        tgt = pd.read_csv(args.target, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        logger.error("Target file not found: %s", args.target)
        sys.exit(1)

    logger.info("Target: %d rows, %d columns.", *tgt.shape)

    if "cve_id" not in tgt.columns:
        logger.error("Target file has no 'cve_id' column.")
        sys.exit(1)
    if "discovery_datetime" not in tgt.columns:
        logger.error("Target file has no 'discovery_datetime' column.")
        sys.exit(1)

    #Identify rows that need filling
    # A row needs filling if it is empty OR if its value fails to parse as a
    # datetime - microsecond formats like "2022-07-13T08:20:14.533000+00:00"
    # can trip up some pandas versions.
    parsed_check = pd.to_datetime(
        tgt["discovery_datetime"], utc=True, errors="coerce"
    )
    needs_fill = parsed_check.isna()  # covers both empty strings and bad formats
    needs_fill_before = needs_fill.sum()
    logger.info("Rows needing discovery_datetime fill (empty or unparseable): %d",
                needs_fill_before)

    #Merge and fill
    merged = tgt.merge(
        src.rename(columns={"discovery_datetime": "_disc_src"}),
        on="cve_id",
        how="left",
    )

    # Overwrite only the rows that needed filling
    fill_mask = needs_fill.values  # same index order after left-join
    merged.loc[fill_mask, "discovery_datetime"] = (
        merged.loc[fill_mask, "_disc_src"].fillna("")
    )

    merged = merged.drop(columns=["_disc_src"])

    #Count after
    parsed_after = pd.to_datetime(
        merged["discovery_datetime"], utc=True, errors="coerce"
    )
    still_bad   = parsed_after.isna().sum()
    filled      = needs_fill_before - still_bad
    logger.info("Rows successfully filled:                  %d", filled)
    logger.info("Rows still unparseable/empty after fill:   %d", still_bad)
    if still_bad > 0:
        logger.warning(
            "%d rows still have no valid discovery_datetime — "
            "their cve_id either didn't appear in source or source also had no date.",
            still_bad,
        )

    #Saving
    merged.to_csv(args.output, index=False, encoding="utf-8")
    logger.info("Saved → %s  (%d rows)", args.output, len(merged))


if __name__ == "__main__":
    main()