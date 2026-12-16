"""Subgroup (fairness) check and project mask, Module Lab 7.

Lab 7 computes Gap = accuracy(A) - accuracy(B) on a subgroup split of the test
set. This module does that for every exported model, on 2 splits:

- source: the issue's ``project`` field, SPARK (A) against KAFKA, HADOOP and
  ZOOKEEPER (B). This is an explicit source field, not a proxy.
- length: issues up to the median length (A, short) against longer issues (B).
  This is a proxy split.

It also counts cross-project errors (a predicted component that does not exist in
the issue's project) and scores each model again with a *project mask*: the
project is known when an issue is filed, so only that project's components are
allowed at prediction time. The mask needs no retraining.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from jira_nlp.config import Config
from jira_nlp.data.dataset import _labels_from_frame, load_dataset
from jira_nlp.utils import get_logger

log = get_logger("jira_nlp.subgroup")

#: Project that forms subgroup A in the source split.
MAJOR_PROJECT = "SPARK"

_TOKEN = re.compile(r"[a-z0-9]+")


def word_count(text: str) -> int:
    """Lower-cased alphanumeric word tokens, the count used in the report."""
    return len(_TOKEN.findall(text.lower()))


def split_frames(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train and test rows of ``df`` in the order :func:`make_split` returns them.

    ``train_test_split`` applies one permutation to every array it is given, so
    splitting the row positions with the same labels and seed reproduces the
    shared split while keeping the other columns (``project``).
    """
    labels = _labels_from_frame(df, cfg)
    pos = np.arange(len(df))
    tr, te = train_test_split(
        pos, test_size=cfg.split.test_size, random_state=cfg.split.random_state,
        stratify=labels if cfg.split.stratify else None,
    )
    out = df.assign(label=labels)
    return out.iloc[tr].reset_index(drop=True), out.iloc[te].reset_index(drop=True)


def allowed_labels(projects: Sequence[str], labels: Sequence[str]) -> dict[str, list[str]]:
    """Components seen for each project in the training data."""
    allowed: dict[str, set[str]] = {}
    for p, y in zip(projects, labels):
        allowed.setdefault(p, set()).add(y)
    return {p: sorted(s) for p, s in allowed.items()}


def masked_predict(classes: Sequence[str], scores: np.ndarray, projects: Sequence[str],
                   allowed: dict[str, list[str]]) -> list[str]:
    """Argmax over the classes allowed for each row's project."""
    col = {c: i for i, c in enumerate(classes)}
    keep = np.zeros(scores.shape, dtype=bool)
    for r, p in enumerate(projects):
        keep[r, [col[c] for c in allowed.get(p, classes) if c in col]] = True
    return [classes[i] for i in np.where(keep, scores, -np.inf).argmax(axis=1)]


def group_gap(correct: np.ndarray, mask_a: np.ndarray, n_boot: int = 1000,
              seed: int = 42) -> dict:
    """Accuracy of A and B, Gap = A - B, and a 95% bootstrap interval for the gap."""
    correct = np.asarray(correct, dtype=float)
    mask_a = np.asarray(mask_a, dtype=bool)
    a, b = correct[mask_a], correct[~mask_a]
    rng = np.random.RandomState(seed)
    boot = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)]
    return {
        "n_a": int(len(a)), "n_b": int(len(b)),
        "acc_a": float(a.mean()), "acc_b": float(b.mean()),
        "gap": float(a.mean() - b.mean()),
        "gap_ci_low": float(np.percentile(boot, 2.5)),
        "gap_ci_high": float(np.percentile(boot, 97.5)),
    }


def cross_project_errors(preds: Sequence[str], projects: Sequence[str],
                         allowed: dict[str, list[str]], mask_a: np.ndarray) -> dict:
    """Predictions outside the issue's own project, counted per subgroup."""
    bad = np.array([y not in allowed.get(p, [y]) for y, p in zip(preds, projects)])
    mask_a = np.asarray(mask_a, dtype=bool)
    return {"cross_a": int(bad[mask_a].sum()), "cross_b": int(bad[~mask_a].sum())}


def score_predictions(model: str, variant: str, y_true: Sequence[str], preds: Sequence[str],
                      projects: Sequence[str], lengths: np.ndarray,
                      allowed: dict[str, list[str]]) -> dict:
    """One row of the subgroup table."""
    y_true, preds = np.asarray(y_true), np.asarray(preds)
    correct = y_true == preds
    src = np.asarray(projects) == MAJOR_PROJECT
    short = lengths <= np.median(lengths)
    row = {"Model": model, "Variant": variant,
           "Accuracy": float(correct.mean()),
           "Macro-F1": float(f1_score(y_true, preds, average="macro", zero_division=0))}
    g = group_gap(correct, src)
    row.update({"n SPARK": g["n_a"], "n other": g["n_b"],
                "Acc SPARK": g["acc_a"], "Acc other": g["acc_b"], "Gap project": g["gap"],
                "Gap project CI low": g["gap_ci_low"], "Gap project CI high": g["gap_ci_high"]})
    c = cross_project_errors(preds, projects, allowed, src)
    row.update({"Cross-project SPARK": c["cross_a"], "Cross-project other": c["cross_b"]})
    g = group_gap(correct, short)
    row.update({"n short": g["n_a"], "n long": g["n_b"],
                "Acc short": g["acc_a"], "Acc long": g["acc_b"], "Gap length": g["gap"],
                "Gap length CI low": g["gap_ci_low"], "Gap length CI high": g["gap_ci_high"]})
    return row


def run_subgroup_check(models: Sequence[str], cfg: Config, artifacts: str | Path,
                       out_dir: str | Path | None = None) -> pd.DataFrame:
    """Score each exported model on both splits, without and with the project mask."""
    from jira_nlp.models.base import load_model

    train, test = split_frames(load_dataset(cfg), cfg)
    allowed = allowed_labels(train["project"], train["label"])
    texts = test[cfg.data.text_field].astype(str).tolist()
    projects = test["project"].tolist()
    lengths = np.array([word_count(t) for t in texts])
    rows = []
    for name in models:
        log.info("Scoring '%s' from %s", name, artifacts)
        out = load_model(Path(artifacts) / name).predict_proba(texts)
        if out is None:
            log.warning("'%s' has no class scores; skipped", name)
            continue
        classes, scores = out
        plain = [classes[i] for i in np.asarray(scores).argmax(axis=1)]
        masked = masked_predict(classes, np.asarray(scores), projects, allowed)
        for variant, preds in (("plain", plain), ("project mask", masked)):
            rows.append(score_predictions(name, variant, test["label"], preds,
                                          projects, lengths, allowed))
    table = pd.DataFrame(rows)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        table.round(4).to_csv(out_dir / "subgroup.csv", index=False)
        info = {"major_project": MAJOR_PROJECT,
                "test_projects": test["project"].value_counts().to_dict(),
                "median_words": float(np.median(lengths)),
                "allowed_components": allowed}
        (out_dir / "split_info.json").write_text(json.dumps(info, indent=2) + "\n")
        log.info("Wrote %s", out_dir / "subgroup.csv")
    return table
