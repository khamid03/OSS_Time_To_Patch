#!/usr/bin/env python3
"""
CVE Dataset Processor  (CVSS v3.1 / v3.0 only)

Recursively processes CVE JSON files (CVE Schema 5.x) and writes one CSV
row per file with exactly these columns:

    attack_vector, attack_complexity, attack_requirements,
    privileges_required, user_interaction,
    confidentiality_impact_vc, integrity_impact_vi, availability_impact_va,
    confidentiality_scope_sc, integrity_scope_si, availability_scope_sa,
    cvss_score, cwe_type, num_platforms, description,
    discovery_datetime, fix_datetime, github_reference_url,
    time_to_patch_days, patch_date_indicator

CVSS v4.0 blocks are intentionally ignored.
Fields that have no equivalent in v3.x (AT, SI, SA) are left empty.

Usage
    python process_cves.py
    python process_cves.py -d dataset_cves/ -o out.csv
    python process_cves.py --workers 8 --log-level DEBUG
"""

import argparse
import csv
import json
import logging
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

    class tqdm:  # type: ignore[no-redef]
        def __init__(self, iterable=None, **kwargs):
            self._it = iterable
        def __iter__(self):
            return iter(self._it)
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass
        def update(self, n=1):
            pass



# Logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("cve_processor.log", mode="w"),
    ],
)
logger = logging.getLogger(__name__)



# Data model - column names match exactly what was requested

@dataclass
class CVERecord:
    cve_id: str = ""
    cvss_version: str = ""
    attack_vector: str = ""
    attack_complexity: str = ""
    privileges_required: str = ""
    user_interaction: str = ""
    confidentiality_impact_vc: str = ""   # VC
    integrity_impact_vi: str = ""         # VI
    availability_impact_va: str = ""      # VA
    confidentiality_scope_sc: str = ""    # SC — maps from v3.x "scope" (U/C)
    cvss_score: Optional[float] = None

    #vulnerability metadata
    cwe_type: str = ""                    # pipe-separated if multiple
    num_platforms: int = 0
    description: str = ""

    #patch timing
    discovery_datetime: str = ""          # ISO 8601
    fix_datetime: str = ""               # ISO 8601, empty if unknown
    github_reference_url: str = ""       # first GitHub commit URL in references
    patch_date_indicator: int = 0        # 1 = fix date known, 0 = unknown

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


CSV_COLUMNS = [f.name for f in fields(CVERecord)]


# Safe nested accessor
def _get(obj: Any, *keys, default=None) -> Any:
    cur = obj
    for key in keys:
        if cur is None:
            return default
        try:
            cur = cur[key] if isinstance(key, int) else (
                cur.get(key) if isinstance(cur, dict) else default
            )
        except Exception:
            return default
    return cur if cur is not None else default



#Date helpers

def parse_date(raw: Any) -> Optional[datetime]:
    if not raw:
        return None
    s = str(raw).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%d", "%Y/%m/%d"):
        try:
            dt = datetime.strptime(s, fmt)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def fmt(dt: Optional[datetime]) -> str:
    """
    Format datetime in stable ISO-8601 form without microseconds.

    Example:
        2022-07-13T08:20:14+00:00
    """
    if not dt:
        return ""

    # remove microseconds to avoid pandas parsing issues
    dt = dt.replace(microsecond=0)

    return dt.isoformat()



#GitHub commit URL regex

_GH_COMMIT_RE = re.compile(
    r"https?://github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/commit/(?P<sha>[0-9a-f]{7,40})",
    re.IGNORECASE,
)


def find_github_commit_urls(references: list) -> list:
    urls = []
    for ref in (references or []):
        if not isinstance(ref, dict):
            continue
        url = (ref.get("url") or "").strip()
        if _GH_COMMIT_RE.search(url):
            urls.append(url)
    return urls



#CVSS v3.1 / v3.0 extraction  (v4.0 ignored)

_CVSS_BLANK = dict(
    cvss_version="",
    attack_vector="",
    attack_complexity="",
    privileges_required="",
    user_interaction="",
    confidentiality_impact_vc="",
    integrity_impact_vi="",
    availability_impact_va="",
    confidentiality_scope_sc="",  # maps from v3.x "scope"
    cvss_score=None,
)


def _parse_v3_block(block: dict, version_override: str = "") -> dict:
    """
    Map a cvssV3_1 or cvssV3_0 block onto our column names.

    v3.x has a single 'scope' field (UNCHANGED / CHANGED) which we store in
    confidentiality_scope_sc.  integrity_scope_si and availability_scope_sa
    have no v3.x equivalent and stay empty.
    attack_requirements (AT) is a v4.0-only concept and stays empty.
    """
    if not isinstance(block, dict):
        return dict(_CVSS_BLANK)

    version = (block.get("version") or version_override or "").strip()

    return {
        "cvss_version":             version,
        "attack_vector":            (block.get("attackVector")          or "").strip(),
        "attack_complexity":        (block.get("attackComplexity")       or "").strip(),
        "privileges_required":      (block.get("privilegesRequired")     or "").strip(),
        "user_interaction":         (block.get("userInteraction")        or "").strip(),
        "confidentiality_impact_vc":(block.get("confidentialityImpact")  or "").strip(),
        "integrity_impact_vi":      (block.get("integrityImpact")        or "").strip(),
        "availability_impact_va":   (block.get("availabilityImpact")     or "").strip(),
        "confidentiality_scope_sc": (block.get("scope")                  or "").strip(),
        "cvss_score":               block.get("baseScore"),
    }


def extract_cvss(data: dict) -> dict:
    """
    Search containers.cna.metrics[] then containers.adp[].metrics[] for
    the first cvssV3_1 block (preferred) or cvssV3_0 (fallback).
    cvssV4_0 blocks are silently skipped.
    """
    containers = data.get("containers") or {}
    cna = containers.get("cna") or {}

    sources = [cna.get("metrics") or []]
    for adp in (containers.get("adp") or []):
        if isinstance(adp, dict):
            sources.append(adp.get("metrics") or [])

    v31, v30 = [], []
    for mlist in sources:
        for entry in (mlist or []):
            if not isinstance(entry, dict):
                continue
            if isinstance(entry.get("cvssV3_1"), dict):
                v31.append(entry["cvssV3_1"])
            if isinstance(entry.get("cvssV3_0"), dict):
                v30.append(entry["cvssV3_0"])
            # cvssV4_0 intentionally ignored

    if v31:
        return _parse_v3_block(v31[0])
    if v30:
        return _parse_v3_block(v30[0])
    return dict(_CVSS_BLANK)



#CWE extraction

def extract_cwe(data: dict) -> str:
    problem_types = _get(data, "containers", "cna", "problemTypes", default=[])
    seen = []
    for pt in (problem_types or []):
        if not isinstance(pt, dict):
            continue
        for desc in (pt.get("descriptions") or []):
            if not isinstance(desc, dict):
                continue
            cwe_id = (desc.get("cweId") or "").strip()
            if cwe_id and cwe_id not in seen:
                seen.append(cwe_id)
    return "|".join(seen)


#Platform count

def extract_platform_count(data: dict) -> int:
    affected = _get(data, "containers", "cna", "affected", default=[])
    count = 0
    for product in (affected or []):
        if isinstance(product, dict):
            platforms = product.get("platforms")
            if isinstance(platforms, list):
                count += len(platforms)
    return count


# Description

def extract_description(data: dict) -> str:
    descriptions = _get(data, "containers", "cna", "descriptions", default=[])
    first_any = ""
    for desc in (descriptions or []):
        if not isinstance(desc, dict):
            continue
        lang  = (desc.get("lang") or "").strip().lower()
        value = (desc.get("value") or "").strip()
        if value and not first_any:
            first_any = value
        if value and lang.startswith("en"):
            return value
    return first_any


# Patch timing keywords

_FIX_KEYWORDS = frozenset([
    "fix", "fixed", "patch", "patched", "fixes released",
    "resolved", "remediated", "mitigated",
    "release", "security update", "hotfix", "upgrade",
])
_DISC_KEYWORDS = frozenset([
    "issue discovered", "discovered", "reported",
    "initial report", "found", "identified",
    "vendor notified", "disclosure", "public disclosure",
])


def _is_fix(label: str) -> bool:
    lo = label.lower()
    return any(kw in lo for kw in _FIX_KEYWORDS)


def _is_disc(label: str) -> bool:
    lo = label.lower()
    return any(kw in lo for kw in _DISC_KEYWORDS)

#Patch timing extraction

def extract_patch_timing(data: dict) -> tuple:
    """
    Returns (patch_date_indicator, github_reference_url,
             discovery_datetime_str, fix_datetime_str)

    GitHub URL is always extracted from references if present, regardless
    of whether a timeline fix date exists.
    time_to_patch_days is not calculated here — left to the user.
    """
    cna = _get(data, "containers", "cna", default={})
    if not isinstance(cna, dict):
        return 0, "", "", ""

    timeline   = cna.get("timeline")   or []
    references = cna.get("references") or []

    disc_dts = []
    fix_dts  = []

    for event in timeline:
        if not isinstance(event, dict):
            continue
        label = (event.get("value") or "").strip()
        if not label:
            continue
        dt = parse_date(event.get("time") or event.get("date"))
        if dt is None:
            continue
        if _is_disc(label):
            disc_dts.append(dt)
        elif _is_fix(label):
            fix_dts.append(dt)

    # Fallback discovery date -CVE Schema 5.x field priority when no timeline event:
    #   1. cveMetadata.datePublished  -formal NVD publication date (most reliable)
    #   2. containers.cna.datePublic  -vendor-stated public disclosure date
    #   3. cveMetadata.dateReserved   -absolute last resort (CVE ID reservation date)
    fallback_disc = (
        parse_date(_get(data, "cveMetadata", "datePublished"))
        or parse_date(_get(data, "containers", "cna", "datePublic"))
        or parse_date(_get(data, "cveMetadata", "dateReserved"))
    )

    disc_dt = min(disc_dts) if disc_dts else fallback_disc
    commit_urls = find_github_commit_urls(references)
    github_url  = commit_urls[0] if commit_urls else ""

    if fix_dts:
        fix_dt = min(fix_dts)
        return 1, github_url, fmt(disc_dt), fmt(fix_dt)

    return 0, github_url, fmt(disc_dt), ""


#Per-file processor

def process_file(json_path: Path) -> Optional[CVERecord]:
    try:
        with json_path.open("r", encoding="utf-8", errors="replace") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        logger.warning("Malformed JSON – skipping %s: %s", json_path, exc)
        return None
    except OSError as exc:
        logger.warning("Cannot read – skipping %s: %s", json_path, exc)
        return None

    rec = CVERecord()

    # CVE ID
    try:
        rec.cve_id = (
            _get(data, "cveMetadata", "cveId", default="")
            or _get(data, "CVE_data_meta", "ID", default="")
            or json_path.stem
        )
    except Exception:
        rec.cve_id = json_path.stem

    # CVSS
    try:
        cvss = extract_cvss(data)
        rec.cvss_version             = cvss["cvss_version"]
        rec.attack_vector            = cvss["attack_vector"]
        rec.attack_complexity        = cvss["attack_complexity"]
        rec.privileges_required      = cvss["privileges_required"]
        rec.user_interaction         = cvss["user_interaction"]
        rec.confidentiality_impact_vc= cvss["confidentiality_impact_vc"]
        rec.integrity_impact_vi      = cvss["integrity_impact_vi"]
        rec.availability_impact_va   = cvss["availability_impact_va"]
        rec.confidentiality_scope_sc = cvss["confidentiality_scope_sc"]
        rec.cvss_score               = cvss["cvss_score"]
    except Exception as exc:
        logger.debug("CVSS failed for %s: %s", json_path, exc)

    # CWE
    try:
        rec.cwe_type = extract_cwe(data)
    except Exception as exc:
        logger.debug("CWE failed for %s: %s", json_path, exc)

    # Platforms
    try:
        rec.num_platforms = extract_platform_count(data)
    except Exception as exc:
        logger.debug("Platform count failed for %s: %s", json_path, exc)

    # Description
    try:
        rec.description = extract_description(data)
    except Exception as exc:
        logger.debug("Description failed for %s: %s", json_path, exc)

    # Patch timing
    try:
        (
            rec.patch_date_indicator,
            rec.github_reference_url,
            rec.discovery_datetime,
            rec.fix_datetime,
        ) = extract_patch_timing(data)
    except Exception as exc:
        logger.debug("Patch timing failed for %s: %s", json_path, exc)

    return rec



#File discovery

def discover_json_files(root: Path) -> list:
    files = sorted(root.rglob("*.json"))
    logger.info("Discovered %d JSON files under '%s'", len(files), root)
    return files


def _worker(path: Path) -> tuple:
    return path, process_file(path)



#Main processing function
def run(dataset_root: Path, output_path: Path, workers: int) -> None:
    if not dataset_root.is_dir():
        logger.error("Dataset root does not exist: %s", dataset_root)
        sys.exit(1)

    json_files = discover_json_files(dataset_root)
    if not json_files:
        logger.warning("No JSON files found.")
        return

    total = len(json_files)
    processed = skipped = 0
    logger.info("Processing %d files with %d worker(s)…", total, workers)

    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()

        if workers <= 1:
            for path in tqdm(json_files, desc="Processing", unit="file",
                             disable=not TQDM_AVAILABLE):
                _, rec = _worker(path)
                if rec is not None:
                    writer.writerow(rec.to_dict())
                    processed += 1
                else:
                    skipped += 1
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = {executor.submit(_worker, p): p for p in json_files}
                for fut in tqdm(as_completed(futures), total=total,
                                desc="Processing", unit="file",
                                disable=not TQDM_AVAILABLE):
                    try:
                        _, rec = fut.result()
                        if rec is not None:
                            writer.writerow(rec.to_dict())
                            processed += 1
                        else:
                            skipped += 1
                    except Exception as exc:
                        logger.error("Error for %s: %s", futures[fut], exc)
                        skipped += 1

    logger.info(
        "Done. Processed: %d | Skipped: %d | Output: %s",
        processed, skipped, output_path,
    )


# CLI

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Process CVE 5.x JSON files (CVSS v3.1/v3.0 only) → CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset", "-d", type=Path, default=Path("dataset_cves"),
                   help="Root directory of the CVE dataset.")
    p.add_argument("--output",  "-o", type=Path, default=Path("cve_results.csv"),
                   help="Output CSV file path.")
    p.add_argument("--workers", "-w", type=int,
                   default=max(1, (os.cpu_count() or 4) // 2),
                   help="Parallel worker processes.")
    p.add_argument("--log-level", choices=["DEBUG","INFO","WARNING","ERROR"],
                   default="INFO")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.getLogger().setLevel(getattr(logging, args.log_level))
    if not TQDM_AVAILABLE:
        logger.info("tqdm not installed - pip install tqdm for progress bar.")
    run(dataset_root=args.dataset, output_path=args.output, workers=args.workers)


if __name__ == "__main__":
    main()