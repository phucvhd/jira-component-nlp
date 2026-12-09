"""Module Lab 6 — Fine-tuning DistilBERT for sequence classification.

A pretrained transformer gets a fresh classification head and is fine-tuned on
the task. Unlike the from-scratch transformer, DistilBERT already knows a great
deal of language from pretraining, so a few epochs on the task data is enough to
beat every earlier model — this is the strongest approach in the project.

Settings follow the lab: max_length 128, lr 2e-5, weight decay 0.01, batch 16,
3 epochs. Fine-tuning is compute-heavy. The lab took 21 minutes on an Apple-silicon
GPU (MPS); on a CPU it takes hours. The device (CUDA, MPS or CPU) is auto-detected.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from jira_nlp.models.base import BaseTextClassifier, LabelCodec, softmax
from jira_nlp.utils import get_logger

log = get_logger("jira_nlp.bert")


class DistilBertClassifier(BaseTextClassifier):
    name = "distilbert"
    requires_torch = True

    def __init__(self, model_name: str = "distilbert-base-uncased", max_len: int = 128,
                 epochs: int = 3, batch_size: int = 16, lr: float = 2e-5,
                 weight_decay: float = 0.01, seed: int = 42,
                 output_dir: str | Path = "artifacts/distilbert"):
        self.model_name = model_name
        self.max_len = max_len
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed
        self.output_dir = str(output_dir)
        self.codec: LabelCodec | None = None
        self.tokenizer = None
        self.model = None

    def _tokenize(self, texts):
        return self.tokenizer(
            list(texts), truncation=True, padding=True, max_length=self.max_len
        )

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "DistilBertClassifier":
        import torch
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )

        self.codec = LabelCodec(labels)
        n_classes = len(self.codec)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=n_classes
        )

        enc = self._tokenize(texts)
        ds = Dataset.from_dict({**enc, "labels": self.codec.encode(labels)})

        # Keep TrainingArguments to version-stable fields only.
        args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=self.epochs,
            per_device_train_batch_size=self.batch_size,
            learning_rate=self.lr,
            weight_decay=self.weight_decay,
            seed=self.seed,
            logging_steps=100,
            save_strategy="no",
            report_to=[],
        )
        trainer = Trainer(model=self.model, args=args, train_dataset=ds)
        trainer.train()
        self.model.eval()
        return self

    def _logits(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        assert self.model is not None and self.codec is not None
        # Trainer already trained on the best device; predict on the same one.
        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model.to(device)
        out = []
        bs = 32
        for i in range(0, len(texts), bs):
            batch = list(texts)[i:i + bs]
            enc = self.tokenizer(batch, truncation=True, padding=True,
                                 max_length=self.max_len, return_tensors="pt").to(device)
            with torch.no_grad():
                out.append(self.model(**enc).logits.float().cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, len(self.codec)))

    def predict(self, texts: Sequence[str]) -> list[str]:
        return self.codec.decode(self._logits(texts).argmax(axis=1))

    def predict_proba(self, texts: Sequence[str]):
        return list(self.codec.classes), softmax(self._logits(texts))

    # The fine-tuned weights go through save_pretrained, not pickle.
    def __getstate__(self):
        state = self.__dict__.copy()
        state["model"] = state["tokenizer"] = None
        return state

    def _save_extra(self, directory: Path) -> None:
        assert self.model is not None
        self.model.save_pretrained(directory / "hf")
        self.tokenizer.save_pretrained(directory / "hf")

    def _load_extra(self, directory: Path) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(directory / "hf")
        self.model = AutoModelForSequenceClassification.from_pretrained(directory / "hf")
        self.model.eval()
