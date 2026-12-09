"""Tokenize documents into padded integer sequences (Module Lab 4 / 5).

Unlike TF-IDF or averaged embeddings, this representation preserves word order,
which the LSTM and the from-scratch Transformer consume. The vocabulary is built
from the TRAINING texts only — never the test set — to avoid leakage.

Index convention:
    0 = <PAD>, 1 = <UNK>, 2.. = ordinary tokens (most-frequent first)
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")

PAD, UNK = 0, 1


def tokenize(doc: str) -> list[str]:
    return _TOKEN.findall(doc.lower())


class SequenceEncoder:
    """Build a vocab from training texts and encode documents to padded indices."""

    def __init__(self, max_len: int = 120, max_vocab: int | None = None,
                 min_freq: int = 1):
        self.max_len = max_len
        self.max_vocab = max_vocab
        self.min_freq = min_freq
        self.vocab: dict[str, int] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + 2  # +2 for PAD and UNK

    def fit(self, train_texts) -> "SequenceEncoder":
        counts: Counter[str] = Counter()
        for doc in train_texts:
            counts.update(tokenize(doc))
        items = [(w, c) for w, c in counts.most_common() if c >= self.min_freq]
        if self.max_vocab is not None:
            items = items[: self.max_vocab]
        # Reserve 0 and 1 for PAD/UNK; ordinary tokens start at index 2.
        self.vocab = {w: i + 2 for i, (w, _) in enumerate(items)}
        return self

    def _encode_one(self, doc: str) -> list[int]:
        ids = [self.vocab.get(t, UNK) for t in tokenize(doc)][: self.max_len]
        if len(ids) < self.max_len:
            ids = ids + [PAD] * (self.max_len - len(ids))
        return ids

    def transform(self, texts) -> np.ndarray:
        return np.asarray([self._encode_one(d) for d in texts], dtype="int64")

    def fit_transform(self, train_texts) -> np.ndarray:
        return self.fit(train_texts).transform(train_texts)
