# jira-component-nlp

[![CI](https://github.com/phucvhd/jira-component-nlp/actions/workflows/ci.yml/badge.svg)](https://github.com/phucvhd/jira-component-nlp/actions/workflows/ci.yml)

Predict which **component** an Apache JIRA issue belongs to from its text. The repo is a modular NLP pipeline with every method from the IE 7500 (Applied NLP) labs: TF-IDF, feedforward networks, GloVe embeddings, LSTM, Transformer, fine-tuned DistilBERT (BERT), LLM prompting and RAG. All of them run on one shared train/test split, so their scores can be compared directly.

**Full results and analysis: [`reports/model_comparison.md`](reports/model_comparison.md)**

## Results at a glance

30,318 issues from SPARK, KAFKA, HADOOP and ZOOKEEPER, 15 component classes, scored on a stratified 6,064-issue test split. Macro-F1 is the headline metric because the classes are imbalanced (SQL is 37%).

| Approach | Lab | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Fine-tuned DistilBERT | 6 | **0.751** | **0.641** |
| Feedforward NN on TF-IDF | 2 | 0.719 | 0.637 |
| TF-IDF + Logistic Regression (baseline) | 1 | 0.702 | 0.589 |
| Transformer encoder, from scratch | 5 | 0.668 | 0.586 |
| TF-IDF retrieval, 3-NN vote | 6 | 0.641 | 0.539 |
| LSTM | 4 | 0.571 | 0.341 |
| Averaged GloVe + Logistic Regression | 3 | 0.478 | 0.318 |
| LLM prompting / RAG, Qwen2.5-0.5B (100-issue sample) | 6 | 0.04–0.21 | 0.006–0.088 |

The TF-IDF, feedforward, 3-NN and GloVe rows were produced by this pipeline. The other rows are the numbers recorded in the lab notebooks; those models are implemented here too but take hours to train on a CPU. The report says which is which and shows per-class scores and confusion matrices.

**Main finding:** the labels depend on keywords (`maven`, `k8s`, `pyspark`, `rocksdb`), so sparse TF-IDF features are hard to beat. Pretrained DistilBERT is best, but only 0.004 macro-F1 above a feedforward net that trains in under a minute.

## Pipeline

```
 fetch ──▶ clean ──▶ split ──▶ features ──▶ model ──▶ evaluate ──▶ reports/
 (REST)   (markup   (80/20,   TF-IDF        11 models    one metric    results.csv
           strip)   seed 42)  GloVe         one          suite         figures/
                              sequences     interface
```

```
src/jira_nlp/
├── config.py            all defaults in one place (also configs/default.yaml)
├── pipeline.py          train / compare driver; contains no model-specific code
├── cli.py               `jira-nlp` command line
├── data/
│   ├── fetch.py         Apache JIRA REST collector (sharded by month, resumable, rate-limit aware)
│   ├── clean.py         JIRA markup / code / URL stripping, top-N label filter
│   └── dataset.py       loading + the one canonical stratified split
├── features/
│   ├── tfidf.py         shared TF-IDF definition                      (Lab 1)
│   ├── glove.py         averaged pretrained GloVe vectors             (Lab 3)
│   └── sequence.py      train-only vocab + padded index sequences     (Lab 4/5)
├── models/
│   ├── base.py          BaseTextClassifier: fit(texts, labels) / predict(texts)
│   ├── registry.py      name → model builder
│   ├── tfidf_logreg.py  TF-IDF + Logistic Regression                  (Lab 1)
│   ├── feedforward.py   MLP on TF-IDF, PyTorch                        (Lab 2)
│   ├── glove_logreg.py  GloVe average + Logistic Regression           (Lab 3)
│   ├── lstm.py          embedding → LSTM → final hidden state         (Lab 4)
│   ├── transformer.py   token+position embedding → encoder block      (Lab 5)
│   ├── bert.py          DistilBERT fine-tuning, Hugging Face Trainer  (Lab 6)
│   ├── retrieval.py     TF-IDF cosine retrieval, k-NN vote            (Lab 6)
│   └── prompting.py     zero-shot / few-shot / CoT / RAG with an LLM  (Lab 6)
└── evaluation/
    └── metrics.py       accuracy, macro/weighted F1, per-class report, plots
```

Design choices:

- **One interface.** Every model takes raw text and returns string labels. Sparse vectors, padded sequences and subword tokens stay inside the model, so the driver, CLI and reports treat all 11 models the same way.
- **One split.** [`data/dataset.py`](src/jira_nlp/data/dataset.py) builds the only train/test partition. Every model sees the same test rows and is scored by the same metric code.
- **No test leakage.** TF-IDF vocabularies, sequence vocabularies and retrieval indexes are fit on the training texts only. A unit test checks this.
- **Heavy dependencies load lazily.** Torch and transformers are imported only when a model that needs them is built, so the sklearn models run on a minimal install.
- **Fails per model.** If one model crashes, `compare` logs the error and finishes the others.

## Quickstart

```bash
git clone https://github.com/phucvhd/jira-component-nlp.git
cd jira-component-nlp
pip install -e ".[dev]"            # core: TF-IDF, retrieval, tests
pip install -e ".[deep,dev]"       # adds torch + transformers for the neural models
```

```bash
jira-nlp models                                        # list models and groups
jira-nlp compare --models light --sample               # 10-second smoke run on the committed sample
jira-nlp compare --models light --save                 # full data → reports/results.csv + figures
jira-nlp train --model distilbert --save --reports reports/bert
jira-nlp compare --models llm --eval-limit 100         # prompting + RAG on a seeded 100-issue sample
```

Model groups for `--models`:

| Group | Models |
|---|---|
| `light` | `tfidf_logreg`, `feedforward`, `tfidf_knn` |
| `llm` | `llm_zero_shot`, `llm_few_shot`, `llm_cot`, `rag` |
| `all` | every model except the LLM strategies |

`glove_logreg` needs [`glove.6B.100d.txt`](https://nlp.stanford.edu/data/glove.6B.zip) (331 MB, not committed). Put it in the repo root, or set `train.glove_path` in a config file and pass it with `--config`. Every hyperparameter is in [`configs/default.yaml`](configs/default.yaml).

## Data

| Path | In git | What |
|---|---|---|
| `data/processed/jira_clean.jsonl` | yes (23 MB) | the model-ready dataset, 30,318 rows |
| `data/sample/jira_sample.jsonl` | yes | 450 rows, 30 per class, for tests and smoke runs |
| `data/sample/raw_sample.jsonl` | yes | 60 raw REST records (user fields removed) for testing `clean` |
| `data/raw/` | no | the raw monthly shards (~470 MB) |

To rebuild from scratch:

```bash
jira-nlp fetch --projects SPARK KAFKA HADOOP ZOOKEEPER --start 2020-01 --end 2026-08 --out data/raw
cat data/raw/*.jsonl > data/processed/jira_issues_all.jsonl
jira-nlp clean --src data/processed/jira_issues_all.jsonl --out data/processed/jira_clean.jsonl
```

The collector reads anonymously from the public `issues.apache.org` API, one request at a time, backs off on HTTP 429, and skips shards already on disk.

## Adding a model

1. Subclass `BaseTextClassifier` in `src/jira_nlp/models/` and implement `fit(texts, labels)` and `predict(texts)`.
2. Register a builder in [`models/registry.py`](src/jira_nlp/models/registry.py).

`jira-nlp compare --models <name>` then trains it on the shared split, and the report outputs include it.

## Tests

```bash
pytest
```

The 18 tests cover text cleaning and email redaction (unit and end to end on raw records), sequence encoding and leakage, split determinism, metrics, retrieval, LLM output parsing, and all four prompting strategies against a stub LLM. They need no GPU or model download. CI runs them on Python 3.10 and 3.12, plus a CLI smoke run.

## Repository contents

- [`reports/`](reports): the consolidated comparison, figures, raw metrics, the Checkpoint 2 report and the EDA reports (PDF)
- [`notebooks/`](notebooks): the original lab notebooks (Checkpoint, Labs 4–6) the modules were refactored from

## License

MIT. Issue data comes from the public [Apache JIRA](https://issues.apache.org/jira) and belongs to the Apache Software Foundation and its contributors.
