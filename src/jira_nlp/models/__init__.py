"""Model stage: one interface over every approach covered in the course labs.

======================  ====================================  ============
Registry name           Approach                              Module Lab
======================  ====================================  ============
tfidf_logreg            TF-IDF + Logistic Regression          Lab 1
feedforward             Feedforward NN on TF-IDF              Lab 2
glove_logreg            Averaged GloVe + Logistic Regression  Lab 3
lstm                    LSTM sequence classifier              Lab 4
transformer             Transformer encoder (from scratch)    Lab 5
distilbert              Fine-tuned DistilBERT                 Lab 6
tfidf_knn               TF-IDF retrieval, k-NN vote           Lab 6
llm_zero_shot           LLM prompting, zero-shot              Lab 6
llm_few_shot            LLM prompting, few-shot               Lab 6
llm_cot                 LLM prompting, chain-of-thought       Lab 6
rag                     Retrieval-augmented generation        Lab 6
======================  ====================================  ============
"""
from jira_nlp.models.base import BaseTextClassifier, LabelCodec
from jira_nlp.models.registry import (
    ALL_MODELS,
    LIGHT_MODELS,
    LLM_MODELS,
    REGISTRY,
    build_model,
)

__all__ = [
    "BaseTextClassifier",
    "LabelCodec",
    "REGISTRY",
    "ALL_MODELS",
    "LIGHT_MODELS",
    "LLM_MODELS",
    "build_model",
]
