"""Clean raw Apache JIRA REST records into compact, model-ready rows.

Refactor of the original ``data/processed/clean_jira.py`` into an importable,
testable module. The text-cleaning rules (stripping JIRA markup, code blocks,
URLs, mentions) are unchanged; they are the crux of turning noisy tracker text
into usable model input.

Each output row keeps:
    key         issue key (e.g. SPARK-12345)
    project     project prefix (SPARK / KAFKA / HADOOP / ZOOKEEPER) — an extra feature
    summary     raw short title
    description cleaned description (markup/URLs stripped, length-capped)
    text        summary + description, cleaned — the model input feature
    components  component names filtered to the top-N — the (multi-)label target
    labels_all  original full component list, for reference
    n_labels    number of kept components
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from jira_nlp.utils import get_logger

log = get_logger("jira_nlp.clean")

# ---- text cleaning regexes (JIRA wiki markup) ----------------------------
_CODE = re.compile(r"\{code[^}]*\}.*?\{code\}", re.S | re.I)
_NOFORMAT = re.compile(r"\{noformat\}.*?\{noformat\}", re.S | re.I)
_QUOTE = re.compile(r"\{quote\}.*?\{quote\}", re.S | re.I)
_BRACES = re.compile(r"\{[^}]*\}")            # leftover {color}, {panel}, etc.
_URL = re.compile(r"https?://\S+")
_LINK = re.compile(r"\[([^|\]]+)\|[^\]]+\]")  # [text|url] -> text
_MENTION = re.compile(r"\[~[^\]]+\]")          # [~username]
# Email addresses: personal data, and no signal for the component label.
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_WS = re.compile(r"\s+")


def clean_text(s: str | None) -> str:
    """Strip JIRA markup, code/quote blocks, links, mentions, URLs and emails."""
    if not s:
        return ""
    s = _CODE.sub(" ", s)
    s = _NOFORMAT.sub(" ", s)
    s = _QUOTE.sub(" ", s)
    s = _LINK.sub(r"\1", s)
    s = _MENTION.sub(" ", s)
    s = _URL.sub(" ", s)
    s = _EMAIL.sub(" ", s)
    s = _BRACES.sub(" ", s)
    s = s.replace("*", " ").replace("#", " ").replace("|", " ")
    s = _WS.sub(" ", s).strip()
    return s


def build_text(summary: str | None, description: str | None,
               max_desc_chars: int = 1500) -> str:
    """The model input for one issue: cleaned summary + ". " + cleaned description.

    Training (:func:`clean_record`) and serving (``jira_nlp.serve``) both call this,
    so a live request is turned into text exactly as the training issues were.
    """
    summary = _EMAIL.sub(" ", summary or "").strip()
    desc = clean_text(description)[:max_desc_chars]
    return clean_text(summary + ". " + desc) if desc else clean_text(summary)


def _iter_records(src: Path) -> Iterable[dict]:
    with open(src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def count_top_labels(src: Path, top_n: int) -> set[str]:
    """First pass: find the ``top_n`` most frequent component labels."""
    counts: Counter[str] = Counter()
    for rec in _iter_records(src):
        for c in rec.get("fields", {}).get("components") or []:
            name = c.get("name")
            if name:
                counts[name] += 1
    top = {name for name, _ in counts.most_common(top_n)}
    log.info("Top %d labels kept: %s", top_n, sorted(top))
    return top


def clean_record(rec: dict, top_labels: set[str], max_desc_chars: int) -> dict | None:
    """Turn one raw record into a cleaned row, or ``None`` if it should be dropped."""
    fields = rec.get("fields", {})
    key = rec.get("key", "")
    project = key.split("-")[0] if key else ""

    all_comps = [c.get("name") for c in (fields.get("components") or [])]
    comps = [c for c in all_comps if c in top_labels]
    if not comps:  # no target label survives the top-N filter
        return None

    summary = _EMAIL.sub(" ", fields.get("summary") or "").strip()
    desc = clean_text(fields.get("description"))[:max_desc_chars]
    text = build_text(summary, fields.get("description"), max_desc_chars)
    if not text:
        return None

    return {
        "key": key,
        "project": project,
        "summary": summary,
        "description": desc,
        "text": text,
        "components": comps,
        "labels_all": all_comps,
        "n_labels": len(comps),
    }


def clean_dataset(
    src: str | Path,
    out_jsonl: str | Path,
    out_csv: str | Path | None = None,
    top_n: int = 15,
    max_desc_chars: int = 1500,
) -> dict:
    """Run the two-pass clean and write JSONL (and optional CSV).

    Returns a small stats dict (kept/dropped counts and label distribution).
    """
    src = Path(src)
    top_labels = count_top_labels(src, top_n)

    rows: list[dict] = []
    kept = dropped = 0
    for rec in _iter_records(src):
        row = clean_record(rec, top_labels, max_desc_chars)
        if row is None:
            dropped += 1
        else:
            rows.append(row)
            kept += 1

    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if out_csv is not None:
        import csv

        out_csv = Path(out_csv)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                ["key", "project", "summary", "description", "text",
                 "components", "labels_all", "n_labels"]
            )
            for r in rows:
                w.writerow([
                    r["key"], r["project"], r["summary"], r["description"],
                    r["text"], "|".join(r["components"]),
                    "|".join(r["labels_all"]), r["n_labels"],
                ])

    dist = Counter(c for r in rows for c in r["components"])
    log.info("Kept %d rows, dropped %d.", kept, dropped)
    return {
        "kept": kept,
        "dropped": dropped,
        "label_distribution": dict(dist.most_common()),
        "project_distribution": dict(Counter(r["project"] for r in rows)),
    }
