"""Retrieval, prompting and RAG (Module Lab 6), tested with a stub LLM: no download needed."""
from jira_nlp.config import Config
from jira_nlp.data.dataset import DataSplit, load_dataset, make_split
from jira_nlp.models.prompting import (
    DISPLAY_NAMES,
    LLMPromptClassifier,
    build_aliases,
    parse_label,
)
from jira_nlp.models.retrieval import TfidfKNN, TfidfRetriever
from jira_nlp.pipeline import limit_test_set

CLASSES = ["Build", "build", "SQL", "streams"]


def test_retriever_returns_most_similar_first():
    r = TfidfRetriever().fit(
        ["spark sql join optimizer", "kafka streams state store", "maven build plugin"],
        ["SQL", "streams", "Build"],
    )
    hits = r.retrieve("sql join is slow", k=2)
    assert hits[0][1] == "SQL"
    assert hits[0][2] >= hits[1][2]


def test_tfidf_knn_runs_on_sample():
    cfg = Config()
    split = make_split(load_dataset(cfg, use_sample=True), cfg)
    preds = TfidfKNN(k=3).fit(split.X_train, split.y_train).predict(split.X_test)
    assert len(preds) == len(split.X_test)
    assert set(preds) <= set(split.y_train)


def test_aliases_skip_ambiguous_raw_names():
    aliases = build_aliases(CLASSES, DISPLAY_NAMES)
    # "build" is a raw name for two classes once case is ignored, so neither class gets it as an alias.
    assert ("Build", "build") not in aliases and ("build", "build") not in aliases
    assert ("Build", "spark build") in aliases
    assert ("streams", "kafka streams") in aliases and ("streams", "streams") in aliases


def test_parse_label_first_and_last_mention():
    aliases = build_aliases(CLASSES, DISPLAY_NAMES)
    assert parse_label("SQL, not Kafka Streams", aliases) == "SQL"
    assert parse_label("maybe SQL... final answer: Kafka Streams", aliases, last=True) == "streams"
    assert parse_label("Hadoop/Kafka build", aliases) == "build"
    assert parse_label("no idea", aliases) is None


def _stub_split() -> DataSplit:
    X = ["spark sql join", "kafka streams topology", "sql parser bug", "streams state store"]
    y = ["SQL", "streams", "SQL", "streams"]
    return DataSplit(X_train=X, X_test=X, y_train=y, y_test=y)


def test_llm_classifier_with_stub_generator_and_majority_fallback():
    split = _stub_split()
    # The stub answers from keywords in the prompt's last line (the issue) and gives up otherwise.
    def fake_generate(prompt, max_new_tokens=15):
        issue = prompt.rsplit("Text:", 1)[-1].lower()
        return "Kafka Streams" if "streams" in issue else "unsure"

    for strategy in ("zero_shot", "few_shot", "cot", "rag"):
        clf = LLMPromptClassifier(strategy=strategy, generate_fn=fake_generate)
        preds = clf.fit(split.X_train, split.y_train).predict(split.X_test)
        assert preds[1] == "streams" and preds[3] == "streams"
        # Unparseable answers fall back to the training majority (SQL and streams tie: first seen wins).
        assert clf.n_unparseable == 2
        assert preds[0] == clf.majority


def test_limit_test_set_is_seeded_and_keeps_train():
    split = DataSplit(X_train=["a"], X_test=[str(i) for i in range(50)],
                      y_train=["x"], y_test=[str(i) for i in range(50)])
    a, b = limit_test_set(split, 10), limit_test_set(split, 10)
    assert a.X_test == b.X_test and len(a.X_test) == 10
    assert a.X_test == a.y_test            # rows stay aligned with labels
    assert a.X_train == split.X_train
    assert limit_test_set(split, None) is split
