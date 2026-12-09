"""The common interface every model implements.

Decoupling the training/evaluation driver from the specific representation and
learning algorithm is what lets the CLI loop over "tfidf_logreg", "lstm",
"distilbert" and so on without knowing anything about them. A model takes raw
text in and returns string labels out; whatever happens in between (sparse
vectors, padded sequences, subword tokenization) is the model's own business.
"""
from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

import numpy as np

#: File a fitted model is pickled to inside its export directory.
MODEL_FILE = "model.pkl"


class BaseTextClassifier(ABC):
    """Fit on (texts, labels); predict string labels for new texts."""

    #: Human-readable name used in reports and the model registry.
    name: str = "base"

    #: Whether this model needs a working PyTorch / transformers install.
    requires_torch: bool = False

    @abstractmethod
    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "BaseTextClassifier":
        ...

    @abstractmethod
    def predict(self, texts: Sequence[str]) -> list[str]:
        ...

    def fit_predict(self, train_texts, train_labels, test_texts) -> list[str]:
        return self.fit(train_texts, train_labels).predict(test_texts)

    # ---- scores (optional) --------------------------------------------------
    def predict_proba(self, texts: Sequence[str]) -> tuple[list[str], np.ndarray] | None:
        """Class names and an ``(n_texts, n_classes)`` score matrix, rows summing to 1.

        ``None`` for models that only produce a label (the generative LLM strategies).
        """
        return None

    # ---- persistence --------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        """Write the fitted model to ``directory`` so it can be served without retraining.

        The default pickles the whole object. Models whose state does not pickle
        cleanly (torch modules built inside a function, Hugging Face weights) adjust
        it with ``__getstate__`` / ``__setstate__`` or override :meth:`_save_extra`.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / MODEL_FILE, "wb") as f:
            pickle.dump(self, f)
        self._save_extra(directory)
        return directory

    def _save_extra(self, directory: Path) -> None:
        """Hook for state kept outside the pickle (e.g. ``save_pretrained`` weights)."""

    def _load_extra(self, directory: Path) -> None:
        """Counterpart of :meth:`_save_extra`, called after unpickling."""


def load_model(directory: str | Path) -> BaseTextClassifier:
    """Load a model written by :meth:`BaseTextClassifier.save`.

    Only load directories you exported yourself: unpickling runs code from the file.
    """
    directory = Path(directory)
    with open(directory / MODEL_FILE, "rb") as f:
        model = pickle.load(f)
    if not isinstance(model, BaseTextClassifier):
        raise TypeError(f"{directory / MODEL_FILE} does not hold a BaseTextClassifier")
    model._load_extra(directory)
    return model


def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax for a 2-D logit matrix."""
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class LabelCodec:
    """Map string labels <-> contiguous integer ids (for the torch models)."""

    def __init__(self, labels: Sequence[str]):
        self.classes = sorted(set(labels))
        self.to_idx = {c: i for i, c in enumerate(self.classes)}
        self.to_label = {i: c for c, i in self.to_idx.items()}

    def __len__(self) -> int:
        return len(self.classes)

    def encode(self, labels: Sequence[str]):
        return [self.to_idx[l] for l in labels]

    def decode(self, idxs) -> list[str]:
        return [self.to_label[int(i)] for i in idxs]
