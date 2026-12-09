"""Collect issues from Apache JIRA (issues.apache.org) into JSONL shards.

Refactor of the original ``Jira-pipeline.py`` collector into an importable module.

Design notes:
  - Apache runs Jira Server, so the endpoint is /rest/api/2/search (api/2).
  - Anonymous read works for public projects; no token needed.
  - The server caps maxResults; we read the effective value back from the body.
  - Deep startAt pagination degrades past a few thousand rows, so we shard the
    query by month in JQL and paginate only within a shard.
  - ASF returns HTTP 429 when rate limited (usually clears within ~2 minutes);
    limits apply per IP block, so this runs strictly serially.
  - Shards already on disk are skipped, so the collector is resumable.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from datetime import date
from pathlib import Path
from typing import Iterator
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

BASE = "https://issues.apache.org/jira/rest/api/2/search"

# ASF Infra asks that automated clients be identifiable. A generic project name
# keeps the user's personal details out of outbound requests.
USER_AGENT = "asf-jira-research/1.0 (coursework; contact via repository)"

# Whitelist fields explicitly; otherwise every custom field from every project
# bloats the payload several times over.
FIELDS = ",".join([
    "summary", "description", "issuetype", "priority", "status", "resolution",
    "components", "labels", "reporter", "assignee", "created", "updated",
    "resolutiondate", "fixVersions", "versions", "votes", "watches",
])

PAGE_SIZE = 100
BASE_DELAY = 1.5
MAX_RETRIES = 6


def months(start: str, end: str) -> Iterator[tuple[str, str]]:
    """Yield (from, to) half-open month boundaries, inclusive of ``end``'s month."""
    sy, sm = (int(x) for x in start.split("-"))
    ey, em = (int(x) for x in end.split("-"))
    y, m = sy, sm
    while (y, m) <= (ey, em):
        lo = date(y, m, 1)
        hi = date(y + 1, 1, 1) if m == 12 else date(y, m + 1, 1)
        yield lo.isoformat(), hi.isoformat()
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def get_json(url: str) -> dict:
    """GET with retry on 429 and transient 5xx. Serial by design."""
    for attempt in range(MAX_RETRIES):
        req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urlopen(req, timeout=90) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as e:
            if e.code == 429:
                wait = int(e.headers.get("Retry-After") or min(120, 20 * (attempt + 1)))
                print(f"    429, sleeping {wait}s", file=sys.stderr)
                time.sleep(wait)
                continue
            if 500 <= e.code < 600:
                wait = 5 * (attempt + 1) + random.random()
                print(f"    HTTP {e.code}, sleeping {wait:.1f}s", file=sys.stderr)
                time.sleep(wait)
                continue
            body = e.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"HTTP {e.code} for {url}\n{body}") from e
        except (URLError, TimeoutError) as e:
            wait = 5 * (attempt + 1) + random.random()
            print(f"    {e}, sleeping {wait:.1f}s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"gave up after {MAX_RETRIES} attempts: {url}")


def fetch_shard(project: str, lo: str, hi: str, dry_run: bool = False):
    """Return all issues for one project-month; paginate within the shard only."""
    jql = (
        f'project = "{project}" '
        f'AND created >= "{lo}" AND created < "{hi}" '
        f"ORDER BY created ASC"
    )
    issues: list[dict] = []
    start_at, total = 0, None

    while True:
        if dry_run:
            url = BASE + "?" + urlencode({"jql": jql, "maxResults": 0})
            return get_json(url).get("total", 0)

        url = BASE + "?" + urlencode(
            {"jql": jql, "fields": FIELDS, "startAt": start_at, "maxResults": PAGE_SIZE}
        )
        data = get_json(url)
        batch = data.get("issues", [])
        if total is None:
            total = data.get("total", 0)
        issues.extend(batch)

        start_at += max(len(batch), 1)
        if not batch or start_at >= total:
            break
        time.sleep(BASE_DELAY)

    return issues


def fetch(projects: list[str], start: str, end: str, out_dir: str | Path = "data/raw",
          dry_run: bool = False) -> int:
    """Fetch issues for ``projects`` between ``start`` and ``end`` (YYYY-MM)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grand_total = 0

    for project in projects:
        for lo, hi in months(start, end):
            path = out_dir / f"{project}_{lo[:7]}.jsonl"

            if dry_run:
                n = fetch_shard(project, lo, hi, dry_run=True)
                grand_total += n
                print(f"{project} {lo[:7]}: {n} issues")
                time.sleep(BASE_DELAY)
                continue

            if path.exists():  # resumable: an existing shard is left alone
                print(f"{project} {lo[:7]}: skip (exists)")
                continue

            issues = fetch_shard(project, lo, hi)
            # Write to .part then rename, so an interrupted run never leaves a
            # truncated file that the resume check would treat as complete.
            tmp = path.with_suffix(".jsonl.part")
            with open(tmp, "w", encoding="utf-8") as f:
                for it in issues:
                    f.write(json.dumps(it, ensure_ascii=False) + "\n")
            os.replace(tmp, path)

            grand_total += len(issues)
            print(f"{project} {lo[:7]}: {len(issues)} issues -> {path}")
            time.sleep(BASE_DELAY)

    print(f"\ntotal: {grand_total}")
    return grand_total
