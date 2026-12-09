"""Shared metric suite and plotting.

Macro-F1 is the headline metric for this project, not accuracy: the label
distribution is dominated by the SQL class, so accuracy flatters any model that
simply does well on the majority. Macro-F1 (and macro-recall) expose how the
small classes are handled, which is where the models actually differ.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


@dataclass
class ClassificationResult:
    """All metrics for one model on one test set."""

    model: str
    accuracy: float
    macro_f1: float
    weighted_f1: float
    macro_precision: float
    macro_recall: float
    per_class_report: dict = field(default_factory=dict, repr=False)
    labels: list[str] = field(default_factory=list, repr=False)
    y_true: list[str] = field(default_factory=list, repr=False)
    y_pred: list[str] = field(default_factory=list, repr=False)

    def as_row(self) -> dict:
        """Flat dict for building a comparison table."""
        return {
            "Model": self.model,
            "Accuracy": round(self.accuracy, 4),
            "Macro-F1": round(self.macro_f1, 4),
            "Weighted-F1": round(self.weighted_f1, 4),
            "Macro-Precision": round(self.macro_precision, 4),
            "Macro-Recall": round(self.macro_recall, 4),
        }


def evaluate(model_name: str, y_true: Sequence, y_pred: Sequence) -> ClassificationResult:
    """Compute the full metric suite for one model."""
    labels = sorted(set(y_true) | set(y_pred))
    return ClassificationResult(
        model=model_name,
        accuracy=accuracy_score(y_true, y_pred),
        macro_f1=f1_score(y_true, y_pred, average="macro", zero_division=0),
        weighted_f1=f1_score(y_true, y_pred, average="weighted", zero_division=0),
        macro_precision=precision_score(y_true, y_pred, average="macro", zero_division=0),
        macro_recall=recall_score(y_true, y_pred, average="macro", zero_division=0),
        per_class_report=classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
        labels=labels,
        y_true=list(y_true),
        y_pred=list(y_pred),
    )


def plot_confusion(result: ClassificationResult, out_path: str | Path,
                   normalize: bool = True) -> Path:
    """Save a confusion-matrix heatmap for one model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = result.labels
    cm = confusion_matrix(result.y_true, result.y_pred, labels=labels)
    if normalize:
        with np.errstate(all="ignore"):
            cm = cm / cm.sum(axis=1, keepdims=True)
            cm = np.nan_to_num(cm)

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix — {result.model}"
                 f"{' (row-normalized)' if normalize else ''}")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def plot_comparison(table, out_path: str | Path) -> Path:
    """Save a grouped bar chart of accuracy vs macro-F1, one pair of bars per model.

    ``table`` is the summary from ``pipeline.summarize_runs``: means, with
    ``Accuracy SD`` / ``Macro-F1 SD`` drawn as error bars where a model ran with
    several seeds.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(table["Model"])
    acc, f1 = list(table["Accuracy"]), list(table["Macro-F1"])
    # NaN SD (a model run once) draws no error bar at all, rather than a zero-height cap.
    sd = lambda col: np.asarray(table[col] if col in table else [np.nan] * len(names), float)
    acc_sd, f1_sd = sd("Accuracy SD"), sd("Macro-F1 SD")
    x = np.arange(len(names))
    w = 0.38

    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(names)), 5))
    ax.bar(x - w / 2, acc, w, yerr=acc_sd, capsize=3, label="Accuracy")
    ax.bar(x + w / 2, f1, w, yerr=f1_sd, capsize=3, label="Macro-F1")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on the shared test split (error bars: SD over seeds)")
    top = lambda v, e: v + (0 if np.isnan(e) else e) + 0.01   # label above the error bar
    for xi in range(len(names)):
        ax.text(xi - w / 2, top(acc[xi], acc_sd[xi]), f"{acc[xi]:.2f}", ha="center", fontsize=7)
        ax.text(xi + w / 2, top(f1[xi], f1_sd[xi]), f"{f1[xi]:.2f}", ha="center", fontsize=7)
    ax.legend()
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path
