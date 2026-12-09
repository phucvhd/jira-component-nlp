"""jira_nlp — a modular NLP pipeline for Apache JIRA component classification.

The package is organised into stages that mirror a standard NLP workflow:

    data      → fetch raw issues, clean them, build a reproducible train/test split
    features  → turn text into vectors (TF-IDF, averaged GloVe, padded sequences)
    models    → a common interface over every approach covered in the course labs
    evaluation→ one metric suite used for every model, so comparisons are fair

Every model implements :class:`jira_nlp.models.base.BaseTextClassifier`, which
decouples the training/evaluation code from the specific representation or
learning algorithm behind each approach.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
