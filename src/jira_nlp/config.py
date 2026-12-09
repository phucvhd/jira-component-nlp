"""Central configuration.

All tunable defaults live here (or in ``configs/default.yaml``) so that the rest
of the code never hard-codes a path, a split ratio, or a random seed. Keeping the
split parameters in one place is what makes every model in this project directly
comparable: they all consume the exact same train/test partition.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

try:  # PyYAML is optional; config files are a convenience, not a requirement.
    import yaml
except Exception:  # pragma: no cover
    yaml = None

# Resolve the project root as two levels above this file (src/jira_nlp/config.py).
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DataConfig:
    """Where data lives and how the canonical split is built."""

    clean_path: str = "data/processed/jira_clean.jsonl"
    sample_path: str = "data/sample/jira_sample.jsonl"
    text_field: str = "text"
    label_field: str = "components"
    # The single-label task used across the labs takes the first component.
    first_component_only: bool = True
    top_n_labels: int = 15
    max_desc_chars: int = 1500


@dataclass
class SplitConfig:
    """The one split shared by every model. Do not change casually."""

    test_size: float = 0.2
    random_state: int = 42
    stratify: bool = True


@dataclass
class TrainConfig:
    """Hyper-parameters for the neural models (mirroring the lab settings)."""

    # Feedforward (Module Lab 2)
    ffn_hidden: int = 256
    ffn_dropout: float = 0.3
    ffn_epochs: int = 10
    ffn_batch_size: int = 128
    ffn_lr: float = 1e-3

    # LSTM (Module Lab 4). max_len 120 covers ~90% of documents; the vocabulary
    # is every training token, uncapped (None), as in the lab.
    lstm_max_len: int = 120
    lstm_max_vocab: int | None = None
    lstm_embedding_dim: int = 32
    lstm_hidden_dim: int = 32
    lstm_epochs: int = 8
    lstm_batch_size: int = 64
    lstm_lr: float = 2e-3
    lstm_padding: str = "post"   # the lab's choice; "pre" is the ablation in the report

    # Transformer from scratch (Module Lab 5): the lecture's reference sizes.
    tf_max_len: int = 100
    tf_vocab_size: int = 10000
    tf_embed_dim: int = 32
    tf_heads: int = 2
    tf_ff_dim: int = 32
    tf_head_hidden: int = 20
    tf_dropout: float = 0.1
    tf_epochs: int = 5
    tf_batch_size: int = 32
    tf_lr: float = 1e-3

    # DistilBERT fine-tuning (Module Lab 6)
    bert_model_name: str = "distilbert-base-uncased"
    bert_max_len: int = 128
    bert_epochs: int = 3
    bert_batch_size: int = 16
    bert_lr: float = 2e-5
    bert_weight_decay: float = 0.01

    # Retrieval and LLM prompting (Module Lab 6)
    retrieval_k: int = 3
    llm_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"

    # GloVe embeddings (Module Lab 3)
    glove_path: str = "glove.6B.100d.txt"
    glove_dim: int = 100


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    seed: int = 42
    artifacts_dir: str = "artifacts"
    reports_dir: str = "reports"

    # ---- path helpers -----------------------------------------------------
    def resolve(self, path: str) -> Path:
        """Resolve a path against the project root unless it is already absolute."""
        p = Path(path)
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    # ---- loading ----------------------------------------------------------
    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "Config":
        """Load config from YAML, falling back to the dataclass defaults.

        Unknown keys are ignored; missing keys keep their default, so a partial
        YAML file (overriding only a couple of values) works as expected.
        """
        cfg = cls()
        if path is None:
            return cfg
        if yaml is None:
            raise RuntimeError("PyYAML is not installed; cannot read a config file.")
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        for section in ("data", "split", "train"):
            if section in raw and isinstance(raw[section], dict):
                sub = getattr(cfg, section)
                for k, v in raw[section].items():
                    if hasattr(sub, k):
                        setattr(sub, k, v)
        for k in ("seed", "artifacts_dir", "reports_dir"):
            if k in raw:
                setattr(cfg, k, raw[k])
        return cfg
