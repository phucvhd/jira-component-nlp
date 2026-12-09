"""Saving/loading models and the HTTP API, on the committed sample (no torch needed)."""
import numpy as np
import pytest

from jira_nlp.config import Config
from jira_nlp.data.clean import build_text
from jira_nlp.models.base import load_model
from jira_nlp.models.prompting import LLMPromptClassifier
from jira_nlp.models.retrieval import TfidfKNN
from jira_nlp.models.tfidf_logreg import TfidfLogReg

X = ["spark sql join slow", "kafka streams state store", "sql parser bug", "streams topology"] * 5
Y = ["SQL", "streams", "SQL", "streams"] * 5


@pytest.mark.parametrize("model", [TfidfLogReg(), TfidfKNN(k=3)])
def test_save_load_roundtrip_keeps_predictions(model, tmp_path):
    model.fit(X, Y)
    loaded = load_model(model.save(tmp_path / model.name))
    assert loaded.predict(X) == model.predict(X)
    classes, scores = loaded.predict_proba(X)
    assert classes == ["SQL", "streams"]
    assert np.allclose(scores.sum(axis=1), 1.0)
    assert [classes[i] for i in scores.argmax(axis=1)] == loaded.predict(X)


def test_llm_pickle_drops_the_generator(tmp_path):
    clf = LLMPromptClassifier(strategy="zero_shot", generate_fn=lambda p, **kw: "SQL").fit(X, Y)
    assert clf.predict_proba(X) is None
    loaded = load_model(clf.save(tmp_path / "llm"))
    assert loaded._generate is None and loaded.classes == ["SQL", "streams"]


def test_build_text_matches_training_cleaning():
    text = build_text("Join is slow", "{code}SELECT 1{code} see [docs|http://x.org] bob@x.org")
    assert text == "Join is slow. see docs"
    assert build_text("Only a title", None) == "Only a title"


# ---- API --------------------------------------------------------------------
fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from jira_nlp.serve.app import create_app  # noqa: E402
from jira_nlp.serve.export import export_models  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    out = tmp_path_factory.mktemp("serve")
    export_models(["tfidf_logreg", "tfidf_knn"], Config(), out_dir=out, use_sample=True)
    return TestClient(create_app(out))


BODY = {"summary": "Consumer poll hangs after rebalance",
        "description": "The KafkaConsumer stops fetching records.", "top_k": 3}


def test_predict_endpoint_returns_ranked_components(client):
    r = client.post("/predict/tfidf_logreg", json=BODY)
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "tfidf_logreg" and body["lab"] == 1
    assert len(body["top_k"]) == 3 and body["top_k"][0]["component"] == body["component"]
    scores = [s["score"] for s in body["top_k"]]
    assert scores == sorted(scores, reverse=True)
    assert body["input_text"].startswith("Consumer poll hangs after rebalance.")


def test_each_model_has_its_own_route(client):
    paths = client.get("/openapi.json").json()["paths"]
    for name in ["tfidf_logreg", "feedforward", "lstm", "transformer", "distilbert", "rag"]:
        assert f"/predict/{name}" in paths


def test_unexported_model_is_503_with_a_hint(client):
    r = client.post("/predict/lstm", json=BODY)
    assert r.status_code == 503 and "jira-nlp export --models lstm" in r.json()["detail"]


def test_validation_and_compare(client):
    assert client.post("/predict/tfidf_logreg", json={"summary": ""}).status_code == 422
    r = client.post("/compare", json=BODY).json()
    assert [p["model"] for p in r["predictions"]] == ["tfidf_logreg", "tfidf_knn"]
    assert "lstm" in r["missing"] and "rag" not in r["missing"]
    status = {m["name"]: m for m in client.get("/models").json()}
    assert status["tfidf_logreg"]["exported"] and status["tfidf_logreg"]["test"]["n"] > 0
    assert not status["distilbert"]["exported"]
