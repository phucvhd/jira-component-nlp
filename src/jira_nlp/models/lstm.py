"""Module Lab 4 — LSTM sequence classifier.

The first model that sees word order: documents become padded index sequences,
an embedding layer maps them to vectors, an LSTM reads them step by step, and the
final hidden state is classified. On this dataset it underperforms TF-IDF — the
labels hinge on a few keywords that a bag-of-words separates cleanly, and there
is not enough data for the recurrent model to learn a better representation.

Settings follow the lab: an uncapped training vocabulary, 32-d embeddings, a 32-d
LSTM, Adam at lr 2e-3, batch 64, 8 epochs. Unlike the lab notebook, the weights
are seeded before the model is built, so a rerun gives the same numbers.

``padding`` matters more than any hyperparameter. With the lab's post-padding the
median document (~22 tokens) is followed by ~100 PAD steps before the final hidden
state is read, so the signal must survive a long run of padding. ``"pre"`` puts the
padding first, so the final state comes right after the last real token.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from jira_nlp.features.sequence import SequenceEncoder
from jira_nlp.models.base import BaseTextClassifier, LabelCodec, softmax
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
                 epochs: int = 8, batch_size: int = 64, lr: float = 2e-3,
                 max_vocab: int | None = None, padding: str = "post", seed: int = 42):
        self.encoder = SequenceEncoder(max_len=max_len, max_vocab=max_vocab, padding=padding)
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

    def _logits(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        assert self.net is not None and self.codec is not None
        X = torch.tensor(self.encoder.transform(list(texts)))
        self.net.eval()
        with torch.no_grad():
            return self.net(X).cpu().numpy()

    def predict(self, texts: Sequence[str]) -> list[str]:
        return self.codec.decode(self._logits(texts).argmax(axis=1))

    def predict_proba(self, texts: Sequence[str]):
        return list(self.codec.classes), softmax(self._logits(texts))

    # The module class is defined inside _make_module, so it cannot be pickled:
    # store its weights and rebuild it on load.
    def __getstate__(self):
        state = self.__dict__.copy()
        if self.net is not None:
            state["net"] = None
            state["_net_state"] = {k: v.cpu() for k, v in self.net.state_dict().items()}
        return state

    def __setstate__(self, state):
        weights = state.pop("_net_state", None)
        self.__dict__.update(state)
        if weights is not None:
            self.net = _make_module(self.encoder.vocab_size, self.embedding_dim,
                                    self.hidden_dim, len(self.codec))
            self.net.load_state_dict(weights)
            self.net.eval()
