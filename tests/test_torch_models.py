"""Tiny fit/predict checks for the PyTorch models. Skipped when torch is not installed (CI core job)."""
import pytest

torch = pytest.importorskip("torch")

from jira_nlp.models.lstm import LSTMModel  # noqa: E402
from jira_nlp.models.transformer import TransformerModel, _make_module  # noqa: E402

X = ["spark sql join slow", "kafka streams state store", "sql parser bug", "streams topology"] * 5
Y = ["SQL", "streams", "SQL", "streams"] * 5


@pytest.mark.parametrize("model", [
    LSTMModel(max_len=8, epochs=2, batch_size=4),
    TransformerModel(max_len=8, vocab_size=50, epochs=2, batch_size=4),
])
def test_sequence_models_fit_and_predict(model):
    preds = model.fit(X, Y).predict(X)
    assert len(preds) == len(X) and set(preds) <= {"SQL", "streams"}


def test_transformer_matches_keras_lab_shapes():
    net = _make_module(vocab_size=50, embed_dim=32, n_heads=2, ff_dim=32, head_hidden=20,
                       n_classes=15, dropout=0.1)
    # Keras key_dim=32 per head: q/k/v project 32 -> 2*32, the output projects back to 32.
    assert net.att.q.weight.shape == (64, 32) and net.att.o.weight.shape == (32, 64)
    assert net.head[1].out_features == 20
    out = net(torch.zeros(3, 8, dtype=torch.long))
    assert out.shape == (3, 15)


def test_seeded_runs_are_identical():
    a = TransformerModel(max_len=8, vocab_size=50, epochs=1, batch_size=4, seed=7).fit(X, Y)
    b = TransformerModel(max_len=8, vocab_size=50, epochs=1, batch_size=4, seed=7).fit(X, Y)
    for pa, pb in zip(a.net.parameters(), b.net.parameters()):
        assert torch.equal(pa, pb)


@pytest.mark.parametrize("model", [
    LSTMModel(max_len=8, epochs=1, batch_size=4),
    TransformerModel(max_len=8, vocab_size=50, epochs=1, batch_size=4),
])
def test_sequence_models_save_load_roundtrip(model, tmp_path):
    from jira_nlp.models.base import load_model

    model.fit(X, Y)
    loaded = load_model(model.save(tmp_path / model.name))
    assert loaded.predict(X) == model.predict(X)
    classes, scores = loaded.predict_proba(X)
    assert classes == ["SQL", "streams"] and scores.shape == (len(X), 2)
