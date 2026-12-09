"""Module Lab 1 — TF-IDF + Logistic Regression (the project baseline).

Sparse, count-based features into a linear classifier. The vectorizer is fit on
the training texts only, so there is no test leakage. This is the baseline every
other model is measured against.
"""
from __future__ import annotations

from typing import Sequence

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from jira_nlp.features.tfidf import build_tfidf
from jira_nlp.models.base import BaseTextClassifier


class TfidfLogReg(BaseTextClassifier):
    name = "tfidf_logreg"

    def __init__(self, max_iter: int = 1000, **tfidf_kwargs):
        self.pipeline = Pipeline([
            ("tfidf", build_tfidf(**tfidf_kwargs)),
            ("clf", LogisticRegression(max_iter=max_iter)),
        ])

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "TfidfLogReg":
        self.pipeline.fit(list(texts), list(labels))
        return self

    def predict(self, texts: Sequence[str]) -> list[str]:
        return list(self.pipeline.predict(list(texts)))

    def predict_proba(self, texts: Sequence[str]):
        return list(self.pipeline.classes_), self.pipeline.predict_proba(list(texts))

    def top_terms(self, n: int = 10) -> dict[str, list[str]]:
        """Return the highest-weighted terms per class — the model's explanation."""
        vec = self.pipeline.named_steps["tfidf"]
        clf = self.pipeline.named_steps["clf"]
        feats = vec.get_feature_names_out()
        out: dict[str, list[str]] = {}
        for i, cls in enumerate(clf.classes_):
            top = clf.coef_[i].argsort()[::-1][:n]
            out[cls] = [feats[j] for j in top]
        return out
