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


def test_summarize_runs_mean_sd_and_seed_count():
    import math

    import pandas as pd

    from jira_nlp.pipeline import METRICS, summarize_runs

    row = lambda m, f1: {"Model": m, **{k: f1 for k in METRICS}}
    runs = pd.DataFrame([row("lstm", 0.30), row("lstm", 0.40), row("tfidf_logreg", 0.59)])
    t = summarize_runs(runs).set_index("Model")
    assert t.loc["lstm", "Macro-F1"] == 0.35 and t.loc["lstm", "Seeds"] == 2
    assert abs(t.loc["lstm", "Macro-F1 SD"] - 0.0707) < 1e-4       # sample SD of 0.30, 0.40
    assert math.isnan(t.loc["tfidf_logreg", "Macro-F1 SD"])          # one run: no SD
    assert list(t.index) == ["tfidf_logreg", "lstm"]                  # sorted by macro-F1


def test_seeds_for_skips_deterministic_and_expensive_models():
    from jira_nlp.models.registry import seeds_for

    assert seeds_for("lstm", [42, 43, 44]) == [42, 43, 44]
    assert seeds_for("tfidf_logreg", [42, 43, 44]) == [42]
    assert seeds_for("distilbert", [42, 43, 44]) == [42]


def test_compare_with_seeds_on_sample(tmp_path):
    from jira_nlp.pipeline import compare

    table = compare(["tfidf_logreg", "tfidf_knn"], _cfg(), use_sample=True,
                    reports_dir=tmp_path, seeds=[42, 43])
    assert set(table["Seeds"]) == {1}                 # deterministic: run once
    assert (tmp_path / "results_by_seed.csv").exists()
    assert (tmp_path / "figures" / "model_comparison.png").exists()
