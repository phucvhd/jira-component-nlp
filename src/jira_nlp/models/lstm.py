"""Module Lab 4 — LSTM sequence classifier.

The first model that sees word order: documents become padded index sequences,
an embedding layer maps them to vectors, an LSTM reads them step by step, and the
final hidden state is classified. On this dataset it underperforms TF-IDF — the
labels hinge on a few keywords that a bag-of-words separates cleanly, and there
is not enough data for the recurrent model to learn a better representation.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from jira_nlp.features.sequence import SequenceEncoder
from jira_nlp.models.base import BaseTextClassifier, LabelCodec
from jira_nlp.utils import get_logger

log = get_logger("jira_nlp.lstm")


def _make_module(vocab_size: int, embedding_dim: int, hidden_dim: int, n_classes: int):
    import torch.nn as nn

    class LSTMClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
            self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
            self.fc = nn.Linear(hidden_dim, n_classes)

        def forward(self, x):
            emb = self.embedding(x)
            _, (h_n, _) = self.lstm(emb)
            return self.fc(h_n[-1])  # final hidden state -> classes

    return LSTMClassifier()


class LSTMModel(BaseTextClassifier):
    name = "lstm"
    requires_torch = True

    def __init__(self, max_len: int = 120, embedding_dim: int = 32, hidden_dim: int = 32,
                 epochs: int = 5, batch_size: int = 64, lr: float = 1e-3,
                 max_vocab: int | None = 20000, seed: int = 42):
        self.encoder = SequenceEncoder(max_len=max_len, max_vocab=max_vocab)
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.codec: LabelCodec | None = None
        self.net = None

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "LSTMModel":
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.seed)
        self.codec = LabelCodec(labels)
        X = self.encoder.fit_transform(list(texts))
        y = np.asarray(self.codec.encode(labels))

        ds = TensorDataset(torch.tensor(X), torch.tensor(y, dtype=torch.long))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        self.net = _make_module(self.encoder.vocab_size, self.embedding_dim,
                                self.hidden_dim, len(self.codec))
        opt = optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()

        self.net.train()
        for epoch in range(self.epochs):
            total = 0.0
            for xb, yb in loader:
                opt.zero_grad()
                loss = loss_fn(self.net(xb), yb)
                loss.backward()
                opt.step()
                total += loss.item() * len(xb)
            log.info("epoch %d/%d  loss=%.4f", epoch + 1, self.epochs, total / len(ds))
        return self

    def predict(self, texts: Sequence[str]) -> list[str]:
        import torch

        assert self.net is not None and self.codec is not None
        X = torch.tensor(self.encoder.transform(list(texts)))
        self.net.eval()
        with torch.no_grad():
            preds = self.net(X).argmax(dim=1).cpu().numpy()
        return self.codec.decode(preds)
