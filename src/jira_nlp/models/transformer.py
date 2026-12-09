"""Module Lab 5 — Transformer encoder classifier, trained from scratch.

Self-attention lets every token attend to every other in one step, instead of the
LSTM's sequential pass. One encoder block (multi-head attention + feedforward,
with residual connections and layer norm) sits on top of a token + position
embedding, then mean-pooling and a small head produce the class logits.

The lab used Keras's ``TextVectorization`` + ``MultiHeadAttention``; this repo
reimplements the same architecture in PyTorch so the whole project stays on one
framework. Trained from scratch on ~24k documents it roughly matches the TF-IDF
baseline — there is not enough data for attention to pay off without pretraining
(which is exactly what Module Lab 6's DistilBERT brings).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from jira_nlp.features.sequence import SequenceEncoder
from jira_nlp.models.base import BaseTextClassifier, LabelCodec
from jira_nlp.utils import get_logger

log = get_logger("jira_nlp.transformer")


def _make_module(vocab_size, max_len, embed_dim, n_heads, ff_dim, n_classes, dropout):
    import torch
    import torch.nn as nn

    class TransformerClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.token_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.pos_emb = nn.Embedding(max_len, embed_dim)
            layer = nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=n_heads, dim_feedforward=ff_dim,
                dropout=dropout, batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=1)
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(embed_dim, n_classes)

        def forward(self, x):
            positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
            pad_mask = x == 0  # True where padded, so attention ignores it
            h = self.token_emb(x) + self.pos_emb(positions)
            h = self.encoder(h, src_key_padding_mask=pad_mask)
            # Mean-pool over non-pad positions.
            mask = (~pad_mask).unsqueeze(-1).float()
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            return self.fc(self.dropout(pooled))

    return TransformerClassifier()


class TransformerModel(BaseTextClassifier):
    name = "transformer"
    requires_torch = True

    def __init__(self, max_len: int = 100, vocab_size: int = 10000, embed_dim: int = 32,
                 n_heads: int = 2, ff_dim: int = 32, dropout: float = 0.1,
                 epochs: int = 5, batch_size: int = 64, lr: float = 1e-3, seed: int = 42):
        self.encoder = SequenceEncoder(max_len=max_len, max_vocab=vocab_size - 2)
        self.max_len = max_len
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.ff_dim = ff_dim
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.codec: LabelCodec | None = None
        self.net = None

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "TransformerModel":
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

        self.net = _make_module(self.encoder.vocab_size, self.max_len, self.embed_dim,
                                self.n_heads, self.ff_dim, len(self.codec), self.dropout)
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
