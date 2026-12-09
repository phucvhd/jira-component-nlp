"""Module Lab 5: Transformer encoder classifier, trained from scratch.

Self-attention lets every token look at every other token in one step, instead of
the LSTM's left-to-right pass. One encoder block (multi-head self-attention, then
a feedforward net, each with a residual connection and LayerNorm) sits on a token
embedding. Average pooling over the sequence and a small head give the logits.

This is a PyTorch port of the Lab 5 Keras model, kept faithful layer by layer so
the repo reproduces the lab rather than a different model:

    Embedding(10000, 32)                       no positional embedding, no padding mask
    MultiHeadAttention(heads=2, key_dim=32)    Keras: each head is 32-d, not 32/2
      -> Dropout(0.1) -> residual -> LayerNorm(eps=1e-6)      (post-LN)
    Dense(32, relu) -> Dense(32)
      -> Dropout(0.1) -> residual -> LayerNorm(eps=1e-6)
    GlobalAveragePooling1D -> Dropout(0.1) -> Dense(20, relu) -> Dropout(0.1) -> Dense(15)

Two lab choices worth knowing about. The embedding has no position information, so
attention sees the tokens as an unordered set. Pooling also averages over the
padding positions, because the Keras Embedding was built without ``mask_zero``.
Both are kept as in the lab. Weights use Keras' initializers (Glorot-uniform
kernels, zero biases, uniform(-0.05, 0.05) embeddings) and Keras' Adam epsilon.
Trained from scratch on 24k issues it roughly matches the TF-IDF baseline.
Pretraining (DistilBERT, Lab 6) is what moves past it.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from jira_nlp.features.sequence import SequenceEncoder
from jira_nlp.models.base import BaseTextClassifier, LabelCodec, softmax
from jira_nlp.utils import get_logger

log = get_logger("jira_nlp.transformer")


def _make_module(vocab_size, embed_dim, n_heads, ff_dim, head_hidden, n_classes, dropout):
    import torch
    import torch.nn as nn

    class KerasStyleMHA(nn.Module):
        """Keras MultiHeadAttention: separate q/k/v projections of ``key_dim`` per head."""

        def __init__(self):
            super().__init__()
            self.h, self.d = n_heads, embed_dim          # key_dim = embed_dim
            self.q = nn.Linear(embed_dim, n_heads * embed_dim)
            self.k = nn.Linear(embed_dim, n_heads * embed_dim)
            self.v = nn.Linear(embed_dim, n_heads * embed_dim)
            self.o = nn.Linear(n_heads * embed_dim, embed_dim)

        def forward(self, x):
            b, t, _ = x.shape
            split = lambda z: z.view(b, t, self.h, self.d).transpose(1, 2)  # (b, h, t, d)
            q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
            att = torch.softmax(q @ k.transpose(-2, -1) / self.d ** 0.5, dim=-1)
            out = (att @ v).transpose(1, 2).reshape(b, t, self.h * self.d)
            return self.o(out)

    class TransformerClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim)
            self.att = KerasStyleMHA()
            self.ffn = nn.Sequential(nn.Linear(embed_dim, ff_dim), nn.ReLU(),
                                     nn.Linear(ff_dim, embed_dim))
            self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
            self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)
            self.drop1, self.drop2 = nn.Dropout(dropout), nn.Dropout(dropout)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, head_hidden),
                                      nn.ReLU(), nn.Dropout(dropout),
                                      nn.Linear(head_hidden, n_classes))
            self._keras_init()

        def _keras_init(self):
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Embedding):
                    nn.init.uniform_(m.weight, -0.05, 0.05)

        def forward(self, x):
            h = self.embedding(x)
            h = self.norm1(h + self.drop1(self.att(h)))     # residual, then norm (post-LN)
            h = self.norm2(h + self.drop2(self.ffn(h)))
            return self.head(h.mean(dim=1))                 # average over all positions

    return TransformerClassifier()


class TransformerModel(BaseTextClassifier):
    name = "transformer"
    requires_torch = True

    def __init__(self, max_len: int = 100, vocab_size: int = 10000, embed_dim: int = 32,
                 n_heads: int = 2, ff_dim: int = 32, head_hidden: int = 20,
                 dropout: float = 0.1, epochs: int = 5, batch_size: int = 32,
                 lr: float = 1e-3, seed: int = 42):
        # Keras' TextVectorization counts "" and [UNK] inside max_tokens, hence -2.
        self.encoder = SequenceEncoder(max_len=max_len, max_vocab=vocab_size - 2,
                                       tokenizer="keras")
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.ff_dim = ff_dim
        self.head_hidden = head_hidden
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

        self.net = _make_module(self.encoder.vocab_size, self.embed_dim, self.n_heads,
                                self.ff_dim, self.head_hidden, len(self.codec), self.dropout)
        opt = optim.Adam(self.net.parameters(), lr=self.lr, eps=1e-7)  # Keras' default eps
        loss_fn = nn.CrossEntropyLoss()

        for epoch in range(self.epochs):
            self.net.train()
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
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 512):
                out.append(self.net(X[i:i + 512]).cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, len(self.codec)))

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
            self.net = _make_module(self.encoder.vocab_size, self.embed_dim, self.n_heads,
                                    self.ff_dim, self.head_hidden, len(self.codec),
                                    self.dropout)
            self.net.load_state_dict(weights)
            self.net.eval()
