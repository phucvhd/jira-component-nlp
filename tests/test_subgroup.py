"""Subgroup check and project mask (Module Lab 7)."""
import numpy as np

from jira_nlp.config import Config
from jira_nlp.data.dataset import load_dataset, make_split
from jira_nlp.evaluation.subgroup import (
    allowed_labels,
    cross_project_errors,
    group_gap,
    masked_predict,
    split_frames,
    word_count,
)


def test_split_frames_matches_shared_split():
    cfg = Config()
    df = load_dataset(cfg, use_sample=True)
    split = make_split(df, cfg)
    train, test = split_frames(df, cfg)
    assert test["text"].tolist() == split.X_test
    assert test["label"].tolist() == split.y_test
    assert train["label"].tolist() == split.y_train


def test_allowed_labels_per_project():
    allowed = allowed_labels(["SPARK", "KAFKA", "SPARK", "KAFKA"], ["SQL", "streams", "Build", "streams"])
    assert allowed == {"SPARK": ["Build", "SQL"], "KAFKA": ["streams"]}


def test_masked_predict_only_picks_own_project():
    classes = ["Build", "SQL", "streams"]
    scores = np.array([[0.1, 0.2, 0.7],     # SPARK issue, best score on a Kafka class
                       [0.6, 0.3, 0.1]])    # KAFKA issue, best score on a Spark class
    allowed = {"SPARK": ["Build", "SQL"], "KAFKA": ["streams"]}
    assert masked_predict(classes, scores, ["SPARK", "KAFKA"], allowed) == ["SQL", "streams"]


def test_cross_project_errors_counted_per_group():
    allowed = {"SPARK": ["SQL"], "KAFKA": ["streams"]}
    preds = ["streams", "SQL", "SQL", "streams"]
    projects = ["SPARK", "SPARK", "KAFKA", "KAFKA"]
    mask_a = np.array([True, True, False, False])
    assert cross_project_errors(preds, projects, allowed, mask_a) == {"cross_a": 1, "cross_b": 1}


def test_group_gap_sign_and_interval():
    correct = np.array([1, 1, 1, 0, 0, 0, 1, 0])
    mask_a = np.array([True, True, True, True, False, False, False, False])
    g = group_gap(correct, mask_a, n_boot=200)
    assert (g["n_a"], g["n_b"]) == (4, 4)
    assert g["gap"] == 0.75 - 0.25
    assert g["gap_ci_low"] <= g["gap"] <= g["gap_ci_high"]


def test_word_count_ignores_punctuation():
    assert word_count("Fix NPE in Spark-SQL, v3.5!") == 7
