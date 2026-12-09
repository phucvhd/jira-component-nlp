"""Module Lab 3 — Averaged GloVe embeddings + Logistic Regression.

Swaps the sparse TF-IDF features for dense, pretrained ones while keeping the
same linear classifier, so any difference comes only from the representation.
The lab's finding: averaging dense vectors underperforms TF-IDF badly here,
because it dilutes the rare technical keywords that carry the class signal and
because much of this corpus is project jargon GloVe never saw.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from sklearn.linear_model import LogisticRegression

from jira_nlp.features.glove import GloveVectorizer
from jira_nlp.models.base import BaseTextClassifier


class GloveLogReg(BaseTextClassifier):
    name = "glove_logreg"

    def __init__(self, glove_path: str | Path, dim: int = 100, max_iter: int = 1000):
        self.vectorizer = GloveVectorizer.from_path(glove_path, dim)
        self.clf = LogisticRegression(max_iter=max_iter)

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "GloveLogReg":
        X = self.vectorizer.transform(list(texts))
        self.clf.fit(X, list(labels))
        return self

    def predict(self, texts: Sequence[str]) -> list[str]:
        X = self.vectorizer.transform(list(texts))
        return list(self.clf.predict(X))

    def predict_proba(self, texts: Sequence[str]):
        X = self.vectorizer.transform(list(texts))
        return list(self.clf.classes_), self.clf.predict_proba(X)
