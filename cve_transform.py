#!/usr/bin/env python3
"""
Enrich CVE dataset by filling missing fix dates from GitHub commit URLs.

Reads cve_results.csv, finds rows where fix_datetime is empty but
github_reference_url is populated, fetches the committer date via PyGithub
using up to 3 rotating tokens, fills fix_datetime and updates
patch_date_indicator, then writes
cve_results_enriched.csv.

Usage

    GITHUB_TOKENS=ghp_aaa,ghp_bbb,ghp_ccc python enrich_cves.py
    GITHUB_TOKEN=ghp_xxx python enrich_cves.py          # single token fallback
"""

import json
import logging
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from threading import Lock
from typing import List, Optional, Tuple

import pandas as pd
from github import Auth, Github, GithubException, RateLimitExceededException

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False


#Config

INPUT_CSV   = "cve_results.csv"
OUTPUT_CSV  = "cve_results_enriched.csv"
LOG_FILE    = "enrich_cves.log"
MAX_WORKERS = 3          # one per token — keeps things clean
GH_INTERVAL = 1.5        # minimum seconds between calls on the SAME client

_GH_COMMIT_RE = re.compile(
    r"github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/commit/(?P<sha>[0-9a-fA-F]{7,40})",
    re.IGNORECASE,
)


#Logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)



#PyGithub client pool — one Github instance per token, round-robin

class GithubClientPool:
    """
    Holds N Github client instances (one per token) and rotates through them.
    Mirrors the pipeline's approach: per-client rate limiting + GithubException
    handling instead of raw HTTP header inspection.
    """

    def __init__(self, tokens: List[str]) -> None:
        if not tokens:
            raise RuntimeError("No GitHub tokens provided.")
        self._clients       = [Github(auth=Auth.Token(t), retry=0) for t in tokens]
        self._last_call     = [0.0] * len(self._clients)   # last call timestamp per client
        self._blocked_until = [0.0] * len(self._clients)   # rate-limit expiry per client
        self._lock          = Lock()
        self._index         = 0

    def __len__(self) -> int:
        return len(self._clients)

    def check_quotas(self, tokens: List[str]) -> bool:
        """
        Check remaining API quota for every token at startup using a direct
        urllib call to /rate_limit -avoids any PyGithub version differences.
        Returns False if ALL tokens are exhausted so the caller can abort early.
        """
        any_available = False
        for i, token in enumerate(tokens):
            try:
                req = urllib.request.Request(
                    "https://api.github.com/rate_limit",
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Accept": "application/vnd.github+json",
                        "User-Agent": "cve-enricher/1.0",
                    },
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = json.loads(resp.read().decode())

                core      = data["resources"]["core"]
                remaining = core["remaining"]
                reset_dt  = datetime.fromtimestamp(core["reset"], tz=timezone.utc)

                logger.info(
                    "token[%d] — %d requests remaining, resets at %s",
                    i, remaining, reset_dt.isoformat(),
                )
                if remaining == 0:
                    self._blocked_until[i] = core["reset"]
                    logger.warning("token[%d] is already exhausted - will be skipped.", i)
                else:
                    any_available = True
            except Exception as exc:
                logger.error("token[%d] quota check failed: %s", i, exc)
        return any_available

    def _next_available(self) -> Optional[Tuple[int, Github]]:
        """
        Return (index, client) for the next non-rate-limited client,
        or None if all are currently blocked.
        """
        now = time.time()
        with self._lock:
            for _ in range(len(self._clients)):
                i = self._index
                self._index = (self._index + 1) % len(self._clients)
                if self._blocked_until[i] <= now:
                    return i, self._clients[i]
        return None   # all blocked

    def _rate_limit(self, i: int) -> None:
        """
        Enforce per-client minimum interval without holding the lock while sleeping.
        Holding the lock during sleep would serialise ALL threads behind one timer.
        """
        with self._lock:
            gap = GH_INTERVAL - (time.time() - self._last_call[i])
            self._last_call[i] = time.time() + max(gap, 0)
        # Sleep OUTSIDE the lock so other threads can proceed with their own clients
        if gap > 0:
            time.sleep(gap)

    def mark_limited(self, i: int, reset_ts: float) -> None:
        with self._lock:
            self._blocked_until[i] = max(self._blocked_until[i], reset_ts)
        logger.warning(
            "token[%d] rate-limited until %s",
            i,
            datetime.fromtimestamp(reset_ts, tz=timezone.utc).isoformat(),
        )

    def fetch_commit_date(self, owner: str, repo_name: str, sha: str) -> Optional[str]:
        """
        Fetch committer date for a specific commit SHA.
        Rotates through all clients on rate-limit. skips row if all exhausted.
        Returns ISO 8601 string or None.
        """
        tried = set()

        while True:
            result = self._next_available()
            if result is None:
                # All tokens rate-limited - sleep until the earliest one recovers
                with self._lock:
                    earliest = min(self._blocked_until)
                wait = max(earliest - time.time() + 2, 2)
                logger.info(
                    "All tokens rate-limited - sleeping %.0fs for %s/%s@%s.",
                    wait, owner, repo_name, sha,
                )
                time.sleep(wait)
                tried.clear()   # tokens may have recovered - reset tried set
                continue

            i, client = result
            if i in tried:
                # We've rotated through all available tokens without success
                break
            tried.add(i)

            self._rate_limit(i)   # per-client interval, like the pipeline

            try:
                repo   = client.get_repo(f"{owner}/{repo_name}")
                commit = repo.get_commit(sha)

                raw_date = commit.commit.committer.date or commit.commit.author.date
                if raw_date is None:
                    logger.error("No date on commit %s/%s@%s", owner, repo_name, sha)
                    return None

                dt = (
                    raw_date.replace(tzinfo=timezone.utc)
                    if raw_date.tzinfo is None
                    else raw_date.astimezone(timezone.utc)
                )
                return dt.isoformat()

            except RateLimitExceededException:
                try:
                    reset_ts = client.get_rate_limit().core.reset.timestamp()
                except Exception:
                    reset_ts = time.time() + 60
                self.mark_limited(i, reset_ts)
                # loop → try next token

            except GithubException as exc:
                if exc.status == 404:
                    logger.error("Commit not found: %s/%s@%s", owner, repo_name, sha)
                    return None
                if exc.status == 403:
                    try:
                        remaining = client.get_rate_limit().core.remaining
                    except Exception:
                        remaining = -1
                    if remaining == 0:
                        try:
                            reset_ts = client.get_rate_limit().core.reset.timestamp()
                        except Exception:
                            reset_ts = time.time() + 60
                        self.mark_limited(i, reset_ts)
                    else:
                        logger.warning("Forbidden (private/blocked): %s/%s - skipping.", owner, repo_name)
                        return None
                elif exc.status == 429:
                    try:
                        reset_ts = client.get_rate_limit().core.reset.timestamp()
                    except Exception:
                        reset_ts = time.time() + 60
                    self.mark_limited(i, reset_ts)
                else:
                    logger.error(
                        "GitHub error %s for %s/%s@%s: %s",
                        exc.status, owner, repo_name, sha, exc.data,
                    )
                    return None

            except Exception as exc:
                logger.error("Unexpected error for %s/%s@%s: %s", owner, repo_name, sha, exc)
                return None

        logger.error("All tokens exhausted for %s/%s@%s - skipping.", owner, repo_name, sha)
        return None



# URL parser

def parse_commit_url(url: str) -> Optional[Tuple[str, str, str]]:
    """Return (owner, repo, sha) from a GitHub commit URL, or None."""
    if not url or not isinstance(url, str):
        return None
    m = _GH_COMMIT_RE.search(url.strip())
    if not m:
        return None
    return m.group("owner"), m.group("repo").rstrip(".git"), m.group("sha")



# Date helpers

def parse_date(raw) -> Optional[datetime]:
    if not raw or str(raw).strip().lower() in {"", "nan", "none", "null"}:
        return None
    s = str(raw).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None



# Worker (called in thread pool)

def _enrich_row(
    idx: int,
    github_url: str,
    pool: GithubClientPool,
) -> Tuple[int, Optional[str]]:
    """Return (row_index, iso_fix_date_or_None)."""
    parsed = parse_commit_url(github_url)
    if parsed is None:
        logger.warning("Row %d: unparseable GitHub URL: %s", idx, github_url)
        return idx, None

    owner, repo, sha = parsed
    return idx, pool.fetch_commit_date(owner, repo, sha)



#Main enrichment logic

def enrich(df: pd.DataFrame, pool: GithubClientPool) -> pd.DataFrame:
    out = df.copy()

    fix_col = out["fix_datetime"].fillna("").astype(str).str.strip()
    url_col = out["github_reference_url"].fillna("").astype(str).str.strip()

    needs_enrichment = fix_col.eq("") & url_col.ne("")
    target = out[needs_enrichment]

    logger.info("Rows needing GitHub enrichment: %d of %d total.", len(target), len(out))

    if target.empty:
        logger.info("Nothing to enrich.")
    else:
        workers = min(MAX_WORKERS, len(pool), len(target))
        futures = {}

        with ThreadPoolExecutor(max_workers=workers) as executor:
            for idx, _ in target.iterrows():
                futures[executor.submit(_enrich_row, idx, url_col.at[idx], pool)] = idx

            success = fail = 0
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Fetching commit dates",
                disable=not TQDM_AVAILABLE,
            ):
                idx = futures[future]
                try:
                    _, fix_date = future.result()
                    if fix_date:
                        out.at[idx, "fix_datetime"] = fix_date
                        success += 1
                    else:
                        fail += 1
                except Exception as exc:
                    logger.error("Unexpected error on row %d: %s", idx, exc)
                    fail += 1

        logger.info("Enrichment done - success: %d, failed/skipped: %d.", success, fail)

    # Update patch_date_indicator for the rows we attempted to enrich
    for idx in target.index:
        fix_str = str(out.at[idx, "fix_datetime"] or "").strip()
        out.at[idx, "patch_date_indicator"] = 1 if fix_str else 0

    return out

# Entry point
def main() -> None:
    raw    = os.environ.get("GITHUB_TOKENS", "")
    tokens = [t.strip() for t in raw.split(",") if t.strip()]
    if not tokens:
        single = os.environ.get("GITHUB_TOKEN", "").strip()
        if single:
            tokens = [single]

    if not tokens:
        logger.error(
            "No GitHub tokens found. Set GITHUB_TOKENS=ghp_a,ghp_b,ghp_c "
            "or GITHUB_TOKEN=ghp_x and re-run."
        )
        return

    logger.info("GitHub tokens loaded: %d", len(tokens))
    pool = GithubClientPool(tokens)

    logger.info("Checking token quotas...")
    if not pool.check_quotas(tokens):
        logger.error(
            "All tokens are rate-limited. Check the reset times above and re-run after they recover."
        )
        return

    logger.info("Loading %s ...", INPUT_CSV)
    try:
        df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        logger.error("Input file not found: %s", INPUT_CSV)
        return
    except Exception as exc:
        logger.error("Failed to read input: %s", exc)
        return

    logger.info("Loaded %d rows, %d columns.", *df.shape)

    enriched = enrich(df, pool)
    enriched.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    logger.info("Saved enriched dataset -> %s", OUTPUT_CSV)


if __name__ == "__main__":
    main()