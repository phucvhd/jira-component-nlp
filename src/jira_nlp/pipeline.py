"""High-level orchestration: train one model, or compare several, on the shared split.

This is the glue between the four stages. It never contains model-specific logic —
it loads the canonical split once, then loops over models through the registry,
evaluating each with the same metric suite. That uniformity is the whole point of
the ``BaseTextClassifier`` interface.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from jira_nlp.config import Config
from jira_nlp.data.dataset import DataSplit, load_split
from jira_nlp.evaluation.metrics import (
    ClassificationResult,
    evaluate,
    plot_comparison,
    plot_confusion,
)
from jira_nlp.models.registry import build_model, seeds_for
from jira_nlp.utils import get_logger, set_seed, timer

log = get_logger("jira_nlp.pipeline")


def limit_test_set(split: DataSplit, n: int | None, seed: int = 42) -> DataSplit:
    """Keep a seeded random subset of ``n`` test rows; training data is untouched.

    Every model in one run gets the same subset. Lab 6 drew its 100-issue
    prompting sample this way (``RandomState(42).choice``, no replacement).
    """
    if n is None or n >= len(split.X_test):
        return split
    idx = np.random.RandomState(seed).choice(len(split.X_test), size=n, replace=False)
    return DataSplit(
        X_train=split.X_train,
        X_test=[split.X_test[i] for i in idx],
        y_train=split.y_train,
        y_test=[split.y_test[i] for i in idx],
    )


def run_model(name: str, split: DataSplit, cfg: Config) -> ClassificationResult:
    """Train one model on the split and return its evaluation result."""
    set_seed(cfg.seed)
    model = build_model(name, cfg)
    log.info("Training '%s' on %d docs (%d classes)...", name,
             len(split.X_train), len(split.classes))
    with timer(f"train:{name}"):
        model.fit(split.X_train, split.y_train)
    with timer(f"predict:{name}"):
        preds = model.predict(split.X_test)
    result = evaluate(name, split.y_test, preds)
    log.info("[%s] acc=%.4f  macro-F1=%.4f  weighted-F1=%.4f",
             name, result.accuracy, result.macro_f1, result.weighted_f1)
    return result


METRICS = ["Accuracy", "Macro-F1", "Weighted-F1", "Macro-Precision", "Macro-Recall"]


def summarize_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per model: the mean of each metric over its seeds, plus SDs and the seed count.

    The SD is the sample standard deviation (ddof=1). It is empty for models run once.
    """
    g = runs.groupby("Model", sort=False)
    table = g[METRICS].mean()
    table["Accuracy SD"] = g["Accuracy"].std(ddof=1)
    table["Macro-F1 SD"] = g["Macro-F1"].std(ddof=1)
    table["Seeds"] = g.size()
    table = table.reset_index().sort_values("Macro-F1", ascending=False)
    return table.round(4).reset_index(drop=True)


def compare(
    names: Sequence[str],
    cfg: Config,
    use_sample: bool = False,
    reports_dir: str | Path | None = None,
    eval_limit: int | None = None,
    seeds: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Train and evaluate several models on the one shared split; return a table.

    ``seeds`` repeats each stochastic model once per seed, and the table reports the
    mean and SD. The split never changes with the seed: only weight initialisation,
    dropout and batch order do. Deterministic models and DistilBERT run once, with
    the first seed (see ``registry.seeds_for``).

    With ``reports_dir`` set, writes ``results.csv`` (one row per model),
    ``results_by_seed.csv`` (one row per run), per-class reports, a comparison
    chart and one confusion matrix per model. Per-class reports and confusion
    matrices use each model's first-seed run.
    """
    seeds = list(seeds) if seeds else [cfg.seed]
    split = limit_test_set(load_split(cfg, use_sample=use_sample), eval_limit,
                           seed=cfg.split.random_state)
    log.info("Shared split: %s", split.summary())

    results: list[ClassificationResult] = []   # first-seed run per model
    rows: list[dict] = []                      # every run
    for name in names:
        for i, seed in enumerate(seeds_for(name, seeds)):
            try:
                r = run_model(name, split, dataclasses.replace(cfg, seed=seed))
            except Exception as exc:  # one model failing should not sink the run
                log.error("Model '%s' (seed %d) failed: %s", name, seed, exc)
                continue
            rows.append({**r.as_row(), "Seed": seed})
            if i == 0:
                results.append(r)

    if not rows:
        return pd.DataFrame()
    runs = pd.DataFrame(rows)
    table = summarize_runs(runs)

    if reports_dir is not None:
        reports_dir = Path(reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(reports_dir / "results.csv", index=False)
        runs.to_csv(reports_dir / "results_by_seed.csv", index=False)
        plot_comparison(table, reports_dir / "figures" / "model_comparison.png")
        for r in results:
            plot_confusion(r, reports_dir / "figures" / f"confusion_{r.model}.png")
        # Persist the raw per-class reports for auditability.
        with open(reports_dir / "per_class_reports.json", "w", encoding="utf-8") as f:
            json.dump({r.model: r.per_class_report for r in results}, f, indent=2)
        log.info("Wrote results.csv and figures to %s", reports_dir)

    return table
