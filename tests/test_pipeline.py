"""End-to-end smoke tests on the committed sample dataset."""
from jira_nlp.config import Config
from jira_nlp.data.dataset import load_dataset, make_split
from jira_nlp.evaluation.metrics import evaluate
from jira_nlp.models.tfidf_logreg import TfidfLogReg


def _cfg() -> Config:
    return Config()


def test_split_is_deterministic():
    cfg = _cfg()
    df = load_dataset(cfg, use_sample=True)
    a = make_split(df, cfg)
    b = make_split(df, cfg)
    assert a.X_test == b.X_test            # same seed -> same split
    assert a.summary()["n_classes"] >= 2


def test_tfidf_logreg_runs_on_sample():
    cfg = _cfg()
    split = make_split(load_dataset(cfg, use_sample=True), cfg)
    model = TfidfLogReg().fit(split.X_train, split.y_train)
    preds = model.predict(split.X_test)
    assert len(preds) == len(split.y_test)
    res = evaluate("tfidf_logreg", split.y_test, preds)
    assert 0.0 <= res.accuracy <= 1.0
    assert 0.0 <= res.macro_f1 <= 1.0


def test_metrics_perfect_prediction():
    res = evaluate("oracle", ["a", "b", "a"], ["a", "b", "a"])
    assert res.accuracy == 1.0
    assert res.macro_f1 == 1.0
