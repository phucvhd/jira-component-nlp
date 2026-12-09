"""Module Lab 2 — Feedforward neural network on TF-IDF features.

Same sparse TF-IDF input as the baseline, so any gain comes from the model, not
the features. One hidden ReLU layer with dropout feeds a softmax over the classes.
The hidden layer can combine words (e.g. "upgrade" + "maven" -> Build), which
lifts the small classes and so raises macro-F1 a little more than accuracy.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from jira_nlp.features.tfidf import build_tfidf
from jira_nlp.models.base import BaseTextClassifier, LabelCodec, softmax
from jira_nlp.utils import get_logger

log = get_logger("jira_nlp.feedforward")


class FeedforwardTfidf(BaseTextClassifier):
    name = "feedforward"
    requires_torch = True

    def __init__(self, hidden: int = 256, dropout: float = 0.3, epochs: int = 10,
                 batch_size: int = 128, lr: float = 1e-3, optimizer: str = "adam",
                 seed: int = 42, max_features: int | None = None):
        self.hidden = hidden
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.optimizer = optimizer
        self.seed = seed
        self.vectorizer = build_tfidf(max_features=max_features)
        self.codec: LabelCodec | None = None
        self.net = None
        self.losses: list[float] = []

    def _build_net(self, in_dim: int, n_classes: int):
        import torch.nn as nn

        return nn.Sequential(
            nn.Linear(in_dim, self.hidden),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden, n_classes),
        )

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "FeedforwardTfidf":
        import torch
        import torch.nn as nn
        import torch.optim as optim

        torch.manual_seed(self.seed)
        self.codec = LabelCodec(labels)
        # Keep the TF-IDF matrix sparse; densify one mini-batch at a time so the
        # full (n_docs x vocab) dense matrix — several GB on real data — is never
        # materialised at once.
        X = self.vectorizer.fit_transform(list(texts))
        y = np.asarray(self.codec.encode(labels))
        yt = torch.tensor(y, dtype=torch.long)

        self.net = self._build_net(X.shape[1], len(self.codec))
        if self.optimizer == "sgd":
            opt = optim.SGD(self.net.parameters(), lr=self.lr)
        else:
            opt = optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()

        n = X.shape[0]
        self.net.train()
        for epoch in range(self.epochs):
            perm = np.random.permutation(n)
            total = 0.0
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                xb = torch.tensor(X[idx].toarray(), dtype=torch.float32)
                opt.zero_grad()
                loss = loss_fn(self.net(xb), yt[idx])
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            avg = total / n
            self.losses.append(avg)
            log.info("epoch %d/%d  loss=%.4f", epoch + 1, self.epochs, avg)
        return self

    def _logits(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        assert self.net is not None and self.codec is not None
        X = self.vectorizer.transform(list(texts))
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, X.shape[0], 512):
                xb = torch.tensor(X[i:i + 512].toarray(), dtype=torch.float32)
                out.append(self.net(xb).cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, len(self.codec)))

    def predict(self, texts: Sequence[str]) -> list[str]:
        return self.codec.decode(self._logits(texts).argmax(axis=1))

    def predict_proba(self, texts: Sequence[str]):
        return list(self.codec.classes), softmax(self._logits(texts))
