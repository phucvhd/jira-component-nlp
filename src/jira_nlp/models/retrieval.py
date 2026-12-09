"""Module Lab 6 (Part 4): TF-IDF retrieval with a k-nearest-neighbour vote.

This is the retrieval half of the RAG pipeline used on its own. It embeds the
query and every training issue as TF-IDF vectors, takes the ``k`` most similar
training issues by cosine similarity, and predicts their majority label.

This is vector-space similarity, not keyword lookup. In Lab 6 the plain vote
(0.700 accuracy) was far stronger than feeding the same neighbours to a small
LLM (RAG, 0.100). The retrieval was doing the useful work.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np
from sklearn.metrics.pairwise import linear_kernel

from jira_nlp.features.tfidf import build_tfidf
from jira_nlp.models.base import BaseTextClassifier


class TfidfRetriever:
    """Index a labelled corpus and return the top-k most similar documents."""

    def __init__(self, **tfidf_kwargs):
        self.vectorizer = build_tfidf(**tfidf_kwargs)
        self.corpus: list[str] = []
        self.labels: list[str] = []
        self._matrix = None

    def fit(self, corpus: Sequence[str], labels: Sequence[str]) -> "TfidfRetriever":
        self.corpus, self.labels = list(corpus), list(labels)
        self._matrix = self.vectorizer.fit_transform(self.corpus)
        return self

    def retrieve(self, query: str, k: int = 3) -> list[tuple[str, str, float]]:
        """Return ``(text, label, cosine_similarity)`` for the k nearest documents."""
        sims = linear_kernel(self.vectorizer.transform([query]), self._matrix).ravel()
        top = sims.argsort()[::-1][:k]
        return [(self.corpus[i], self.labels[i], float(sims[i])) for i in top]

    def top_k_indices(self, queries: Sequence[str], k: int, batch: int = 512) -> np.ndarray:
        """Vectorised top-k for many queries (rows: queries, cols: corpus indices)."""
        out = []
        for i in range(0, len(queries), batch):
            sims = linear_kernel(self.vectorizer.transform(list(queries[i:i + batch])),
                                 self._matrix)
            out.append(np.argsort(-sims, axis=1)[:, :k])
        return np.vstack(out) if out else np.empty((0, k), dtype=int)


class TfidfKNN(BaseTextClassifier):
    name = "tfidf_knn"

    def __init__(self, k: int = 3):
        self.k = k
        self.retriever = TfidfRetriever()

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "TfidfKNN":
        self.retriever.fit(texts, labels)
        return self

    def predict(self, texts: Sequence[str]) -> list[str]:
        idx = self.retriever.top_k_indices(list(texts), self.k)
        labels = self.retriever.labels
        # Majority vote; ties go to the nearest neighbour (Counter keeps insertion order).
        return [Counter(labels[j] for j in row).most_common(1)[0][0] for row in idx]

    def predict_proba(self, texts: Sequence[str]):
        """Share of the k neighbours' votes each class gets."""
        classes = sorted(set(self.retriever.labels))
        pos = {c: i for i, c in enumerate(classes)}
        idx = self.retriever.top_k_indices(list(texts), self.k)
        scores = np.zeros((len(idx), len(classes)))
        for r, row in enumerate(idx):
            for j in row:
                scores[r, pos[self.retriever.labels[j]]] += 1.0 / len(row)
        return classes, scores
