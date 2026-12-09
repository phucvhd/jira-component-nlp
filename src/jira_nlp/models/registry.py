"""Map a model name to a constructed model, wiring in the shared Config.

The registry is the one place that knows which models exist. Adding a new approach
means writing a ``BaseTextClassifier`` and registering a builder here — the CLI,
the comparison driver and the reports all pick it up automatically.
"""
from __future__ import annotations

from typing import Callable

from jira_nlp.config import Config
from jira_nlp.models.base import BaseTextClassifier

# Builders are lazy (they import torch/transformers only when called) so that the
# sklearn-only models stay usable in an environment without a deep-learning stack.


def _tfidf_logreg(cfg: Config) -> BaseTextClassifier:
    from jira_nlp.models.tfidf_logreg import TfidfLogReg

    return TfidfLogReg()


def _feedforward(cfg: Config) -> BaseTextClassifier:
    from jira_nlp.models.feedforward import FeedforwardTfidf

    t = cfg.train
    return FeedforwardTfidf(
        hidden=t.ffn_hidden, dropout=t.ffn_dropout, epochs=t.ffn_epochs,
        batch_size=t.ffn_batch_size, lr=t.ffn_lr, seed=cfg.seed,
    )


def _glove_logreg(cfg: Config) -> BaseTextClassifier:
    from jira_nlp.models.glove_logreg import GloveLogReg

    return GloveLogReg(glove_path=cfg.resolve(cfg.train.glove_path), dim=cfg.train.glove_dim)


def _lstm(cfg: Config) -> BaseTextClassifier:
    from jira_nlp.models.lstm import LSTMModel

    t = cfg.train
    return LSTMModel(
        max_len=t.lstm_max_len, max_vocab=t.lstm_max_vocab,
        embedding_dim=t.lstm_embedding_dim, hidden_dim=t.lstm_hidden_dim,
        epochs=t.lstm_epochs, batch_size=t.lstm_batch_size, lr=t.lstm_lr,
        padding=t.lstm_padding, seed=cfg.seed,
    )


def _transformer(cfg: Config) -> BaseTextClassifier:
    from jira_nlp.models.transformer import TransformerModel

    t = cfg.train
    return TransformerModel(
        max_len=t.tf_max_len, vocab_size=t.tf_vocab_size, embed_dim=t.tf_embed_dim,
        n_heads=t.tf_heads, ff_dim=t.tf_ff_dim, head_hidden=t.tf_head_hidden,
        dropout=t.tf_dropout, epochs=t.tf_epochs, batch_size=t.tf_batch_size,
        lr=t.tf_lr, seed=cfg.seed,
    )


def _distilbert(cfg: Config) -> BaseTextClassifier:
    from jira_nlp.models.bert import DistilBertClassifier

    t = cfg.train
    return DistilBertClassifier(
        model_name=t.bert_model_name, max_len=t.bert_max_len, epochs=t.bert_epochs,
        batch_size=t.bert_batch_size, lr=t.bert_lr, weight_decay=t.bert_weight_decay,
        seed=cfg.seed,
        output_dir=cfg.resolve(cfg.artifacts_dir) / "distilbert",
    )


def _tfidf_knn(cfg: Config) -> BaseTextClassifier:
    from jira_nlp.models.retrieval import TfidfKNN

    return TfidfKNN(k=cfg.train.retrieval_k)


def _llm(strategy: str) -> Callable[[Config], BaseTextClassifier]:
    def build(cfg: Config) -> BaseTextClassifier:
        from jira_nlp.models.prompting import LLMPromptClassifier

        return LLMPromptClassifier(strategy=strategy, model_name=cfg.train.llm_model_name,
                                   k=cfg.train.retrieval_k)

    return build


REGISTRY: dict[str, Callable[[Config], BaseTextClassifier]] = {
    "tfidf_logreg": _tfidf_logreg,
    "feedforward": _feedforward,
    "glove_logreg": _glove_logreg,
    "lstm": _lstm,
    "transformer": _transformer,
    "distilbert": _distilbert,
    "tfidf_knn": _tfidf_knn,
    "llm_zero_shot": _llm("zero_shot"),
    "llm_few_shot": _llm("few_shot"),
    "llm_cot": _llm("cot"),
    "rag": _llm("rag"),
}

# Quick to train on CPU (minutes) with no model downloads. GloVe needs its
# vectors file, so it is not in this list.
LIGHT_MODELS = ["tfidf_logreg", "feedforward", "tfidf_knn"]
# Generative-LLM strategies: run them with --eval-limit (each test row is one generate() call).
LLM_MODELS = ["llm_zero_shot", "llm_few_shot", "llm_cot", "rag"]
ALL_MODELS = list(REGISTRY)

# Seeds change nothing for these: one run gives the exact result.
DETERMINISTIC_MODELS = ["tfidf_logreg", "tfidf_knn", "glove_logreg", *LLM_MODELS]
# Too expensive to repeat per seed: DistilBERT is ~21 min per run on a laptop GPU.
SINGLE_SEED_MODELS = ["distilbert"]


def seeds_for(name: str, seeds: list[int]) -> list[int]:
    """The seeds a model is actually trained with, out of the requested ``seeds``."""
    return seeds[:1] if name in DETERMINISTIC_MODELS or name in SINGLE_SEED_MODELS else seeds


def build_model(name: str, cfg: Config) -> BaseTextClassifier:
    if name not in REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Available: {', '.join(REGISTRY)}")
    return REGISTRY[name](cfg)
