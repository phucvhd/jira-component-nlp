"""Module Lab 6 — Fine-tuning DistilBERT for sequence classification.

A pretrained transformer gets a fresh classification head and is fine-tuned on
the task. Unlike the from-scratch transformer, DistilBERT already knows a great
deal of language from pretraining, so a few epochs on the task data is enough to
beat every earlier model — this is the strongest approach in the project.

Fine-tuning is compute-heavy: on CPU it is slow, so the default epoch/batch
settings are modest. Prefer a GPU (``device`` is auto-detected) when available.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from jira_nlp.models.base import BaseTextClassifier, LabelCodec
from jira_nlp.utils import get_logger

log = get_logger("jira_nlp.bert")


class DistilBertClassifier(BaseTextClassifier):
    name = "distilbert"
    requires_torch = True

    def __init__(self, model_name: str = "distilbert-base-uncased", max_len: int = 128,
                 epochs: int = 3, batch_size: int = 16, lr: float = 2e-5, seed: int = 42,
                 output_dir: str | Path = "artifacts/distilbert"):
        self.model_name = model_name
        self.max_len = max_len
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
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
            seed=self.seed,
            logging_steps=100,
            save_strategy="no",
            report_to=[],
        )
        trainer = Trainer(model=self.model, args=args, train_dataset=ds)
        trainer.train()
        self.model.eval()
        return self

    def predict(self, texts: Sequence[str]) -> list[str]:
        import torch

        assert self.model is not None and self.codec is not None
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)
        preds: list[int] = []
        bs = 32
        for i in range(0, len(texts), bs):
            batch = list(texts)[i:i + bs]
            enc = self.tokenizer(batch, truncation=True, padding=True,
                                 max_length=self.max_len, return_tensors="pt").to(device)
            with torch.no_grad():
                logits = self.model(**enc).logits
            preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
        return self.codec.decode(preds)
