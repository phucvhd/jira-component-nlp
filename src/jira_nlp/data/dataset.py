"""Load the cleaned dataset and build the one train/test split shared everywhere.

Every model in this project is trained and evaluated on the partition produced by
:func:`make_split`. Centralising it here is the single most important design
decision for a fair comparison: identical test rows, identical labels, identical
metric. Changing the seed or ratio here changes it for all models at once.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd
from sklearn.model_selection import train_test_split

from jira_nlp.config import Config


@dataclass
class DataSplit:
    """A frozen train/test partition of texts and single labels."""

    X_train: list[str]
    X_test: list[str]
    y_train: list[str]
    y_test: list[str]

    @property
    def classes(self) -> list[str]:
        return sorted(set(self.y_train) | set(self.y_test))

    def summary(self) -> dict[str, int]:
        return {
            "n_train": len(self.X_train),
            "n_test": len(self.X_test),
            "n_classes": len(self.classes),
        }


def load_dataset(cfg: Config, use_sample: bool = False) -> pd.DataFrame:
    """Read the cleaned JSONL into a DataFrame.

    Parameters
    ----------
    use_sample
        Load the small committed sample instead of the full dataset. Handy for
        tests and smoke runs where the full file may be absent.
    """
    path = cfg.data.sample_path if use_sample else cfg.data.clean_path
    resolved = cfg.resolve(path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Dataset not found at {resolved}. Build it with `jira-nlp clean` "
            f"or pass use_sample=True for the committed sample."
        )
    return pd.read_json(resolved, lines=True)


def _labels_from_frame(df: pd.DataFrame, cfg: Config) -> list[str]:
    col = df[cfg.data.label_field]
    if cfg.data.first_component_only:
        # Single-label task: the first component, as used since Module Lab 1.
        return [row[0] for row in col]
    raise NotImplementedError(
        "Multi-label targets are not wired into the shared split yet; "
        "set first_component_only=True."
    )


def make_split(df: pd.DataFrame, cfg: Config) -> DataSplit:
    """Build the canonical stratified train/test split."""
    texts = df[cfg.data.text_field].astype(str).tolist()
    labels = _labels_from_frame(df, cfg)

    stratify = labels if cfg.split.stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=cfg.split.test_size,
        random_state=cfg.split.random_state,
        stratify=stratify,
    )
    return DataSplit(
        X_train=list(X_train),
        X_test=list(X_test),
        y_train=list(y_train),
        y_test=list(y_test),
    )


def load_split(cfg: Config, use_sample: bool = False) -> DataSplit:
    """Convenience: load the dataset and split it in one call."""
    return make_split(load_dataset(cfg, use_sample=use_sample), cfg)
