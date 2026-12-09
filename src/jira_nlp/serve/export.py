"""Train models on the shared split and save them for serving.

Each model lands in ``<out_dir>/<name>/``: the fitted model (see
``BaseTextClassifier.save``) plus ``meta.json`` with what it was trained on and,
for every model except the LLM strategies, its score on the shared test split.
Training uses the same split, seed and lab settings as ``jira-nlp compare``, so
the API serves the models whose numbers appear in ``reports/``.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from jira_nlp.config import Config
from jira_nlp.data.dataset import load_split
from jira_nlp.evaluation.metrics import evaluate
from jira_nlp.models.registry import LLM_MODELS, build_model
from jira_nlp.utils import get_logger, set_seed

log = get_logger("jira_nlp.export")

DEFAULT_EXPORT_DIR = "artifacts/serve"
META_FILE = "meta.json"


def export_models(names: Sequence[str], cfg: Config, out_dir: str | Path = DEFAULT_EXPORT_DIR,
                  use_sample: bool = False, score_test: bool = True) -> list[dict]:
    """Fit each model on the training split, save it, and return the metadata written."""
    out_dir = Path(out_dir)
    split = load_split(cfg, use_sample=use_sample)
    written = []
    for name in names:
        set_seed(cfg.seed)
        model = build_model(name, cfg)
        log.info("Training '%s' on %d issues...", name, len(split.X_train))
        t0 = time.perf_counter()
        model.fit(split.X_train, split.y_train)
        meta: dict = {
            "model": name,
            "seed": cfg.seed,
            "data": "sample" if use_sample else "full",
            "n_train": len(split.X_train),
            "classes": split.classes,
            "train_seconds": round(time.perf_counter() - t0, 1),
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        # LLM strategies make one generate() call per issue: scoring 6k test issues
        # would take hours, so their test numbers come from `compare --eval-limit`.
        if score_test and name not in LLM_MODELS:
            r = evaluate(name, split.y_test, model.predict(split.X_test))
            meta["test"] = {"n": len(split.y_test), "accuracy": round(r.accuracy, 4),
                            "macro_f1": round(r.macro_f1, 4)}
            log.info("[%s] test acc=%.4f macro-F1=%.4f", name, r.accuracy, r.macro_f1)
        target = model.save(out_dir / name)
        (target / META_FILE).write_text(json.dumps(meta, indent=2) + "\n")
        log.info("Saved '%s' to %s", name, target)
        written.append(meta)
    return written
