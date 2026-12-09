"""Averaged GloVe document vectors (Module Lab 3).

Each document becomes the mean of its tokens' pretrained GloVe vectors. Unknown
tokens are skipped; a document with no known tokens becomes a zero vector. This
is a deliberately simple dense baseline — the lab's finding was that averaging
drowns the rare technical keywords that actually separate the classes, which is
why it underperforms TF-IDF here.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from jira_nlp.utils import get_logger

log = get_logger("jira_nlp.glove")

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(doc: str) -> list[str]:
    return _TOKEN.findall(doc.lower())


def load_glove(path: str | Path, dim: int = 100) -> dict[str, np.ndarray]:
    """Load GloVe vectors from the standard text format into a dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"GloVe file not found at {path}. Download glove.6B from "
            f"https://nlp.stanford.edu/data/glove.6B.zip and unzip the {dim}d file."
        )
    vectors: dict[str, np.ndarray] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            vectors[parts[0]] = np.asarray(parts[1:], dtype="float32")
    log.info("Loaded %d GloVe vectors (dim=%d)", len(vectors), dim)
    return vectors


class GloveVectorizer:
    """Transform documents into averaged GloVe vectors.

    Stateless with respect to the training set (the embeddings are pretrained),
    so ``fit`` is a no-op kept for a sklearn-like interface.
    """

    def __init__(self, embeddings: dict[str, np.ndarray], dim: int = 100):
        self.embeddings = embeddings
        self.dim = dim

    @classmethod
    def from_path(cls, path: str | Path, dim: int = 100) -> "GloveVectorizer":
        return cls(load_glove(path, dim), dim)

    def fit(self, texts, y=None) -> "GloveVectorizer":  # noqa: D401 - sklearn parity
        return self

    def transform(self, texts) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, doc in enumerate(texts):
            vecs = [self.embeddings[t] for t in _tokens(doc) if t in self.embeddings]
            if vecs:
                out[i] = np.mean(vecs, axis=0)
        return out

    def fit_transform(self, texts, y=None) -> np.ndarray:
        return self.fit(texts).transform(texts)
