"""The common interface every model implements.

Decoupling the training/evaluation driver from the specific representation and
learning algorithm is what lets the CLI loop over "tfidf_logreg", "lstm",
"distilbert" and so on without knowing anything about them. A model takes raw
text in and returns string labels out; whatever happens in between (sparse
vectors, padded sequences, subword tokenization) is the model's own business.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence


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
