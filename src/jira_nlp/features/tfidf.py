"""TF-IDF features (Module Lab 1): the one definition every sparse model shares.

TF-IDF weights a term by how often it appears in a document, discounted by how
many documents contain it. Rare, class-specific jargon (``maven``, ``k8s``,
``pyspark``, ``rocksdb``) gets high weight. That is why this representation is
so strong on JIRA components, where one keyword often decides the class.

The baseline, the feedforward net and the retrieval model all build their
vectorizer here. A change to the settings applies to all three at once, which
keeps their comparison fair.
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer

# Course default: sklearn's stock settings (lowercase, word unigrams, l2 norm).
DEFAULT_TFIDF_KWARGS: dict = {}


def build_tfidf(**overrides) -> TfidfVectorizer:
    """Return a fresh, unfitted TF-IDF vectorizer with the project defaults."""
    return TfidfVectorizer(**{**DEFAULT_TFIDF_KWARGS, **overrides})
