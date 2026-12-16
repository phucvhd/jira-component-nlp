# jira-component-nlp

[![CI](https://github.com/phucvhd/jira-component-nlp/actions/workflows/ci.yml/badge.svg)](https://github.com/phucvhd/jira-component-nlp/actions/workflows/ci.yml)

Every Apache JIRA issue is filed under a **component** (SQL, Kafka Streams, Build...), and the component decides which maintainers see it. This project predicts the component from the issue's title and description. It compares every technique from the IE 7500 (Applied NLP) Module Labs on one dataset, one train/test split and one metric: a TF-IDF baseline, a feedforward network, static GloVe embeddings, an LSTM, a Transformer trained from scratch, fine-tuned DistilBERT, and LLM prompting and retrieval (RAG). The techniques live in one modular Python package (`src/jira_nlp`) with a `jira-nlp` command line. The original lab notebooks are kept alongside it and run top to bottom.

**Full results and analysis: [`reports/model_comparison.md`](reports/model_comparison.md). Final report: [`reports/final.pdf`](reports/final.pdf)**

## Results

Test set: 6,064 issues, a stratified 20% split with `random_state=42`. Macro-F1 is the headline metric because the 15 classes are imbalanced: SQL is 33% of issues, Kafka `consumer` 0.5%.

| Technique | Lab | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Fine-tuned DistilBERT | 6 | **0.749** | 0.638 |
| Feedforward network on TF-IDF | 2 | 0.719 ± 0.001 | **0.639 ± 0.002** |
| TF-IDF + Logistic Regression (baseline) | 1 | 0.702 | 0.589 |
| Transformer encoder, from scratch | 5 | 0.668 ± 0.003 | 0.575 ± 0.010 |
| TF-IDF retrieval, 3-NN vote | 6 | 0.641 | 0.539 |
| Averaged GloVe + Logistic Regression | 3 | 0.478 | 0.318 |
| LSTM | 4 | 0.478 ± 0.077 | 0.225 ± 0.104 |
| *Majority class (always SQL)* | – | *0.333* | *0.033* |
| LLM prompting and RAG, Qwen2.5-0.5B (100-issue sample) | 6 | 0.040–0.210 | 0.006–0.088 |

± is the SD over 5 seeds for the models with random initialisation. The other models are deterministic, except DistilBERT, which ran once because a run takes 18 minutes on a GPU. Every number comes from `make reproduce` and `make reproduce-llm`.

**Main findings** (details in [the report](reports/model_comparison.md)):

- **The two winners split the metrics.** DistilBERT wins accuracy and 10 of 15 classes. On macro-F1 it ties with a feedforward net on TF-IDF that trains in 43 seconds on a CPU, because DistilBERT gets no Kafka `consumer` issue right (31 test issues).
- **Keywords decide most labels.** Terms like `maven`, `k8s`, `pyspark` and `rocksdb` carry the signal, so sparse TF-IDF features beat dense GloVe averages by 0.27 macro-F1 and beat both from-scratch sequence models.
- **Smaller projects get a different kind of error, and the project field fixes it.** Kafka, Hadoop and ZooKeeper issues are 11% of the test set. Every model sends some of them to a Spark component (DistilBERT 72 of 670, GloVe 445). Allowing only the components of the issue's own project removes these errors without retraining and raises every model's macro-F1 by 0.03–0.10; the feedforward net then leads DistilBERT on macro-F1, 0.681 vs 0.665 ([subgroup check](reports/model_comparison.md#subgroup-check-and-project-mask-lab-7)).
- **The LSTM's weak score is mostly a padding artefact.** Padding before the text instead of after it raises its macro-F1 from 0.225 ± 0.104 to 0.504 ± 0.031 ([ablation](reports/model_comparison.md#ablation-lstm-padding-direction)).

![Accuracy and macro-F1 for every model](reports/figures/model_comparison.png)

## Dataset

| | |
|---|---|
| Source | Public [Apache JIRA REST API](https://issues.apache.org/jira/rest/api/2/search), read anonymously |
| Projects and dates | SPARK, KAFKA, HADOOP, ZOOKEEPER; issues created January 2020 to August 2026 |
| Raw size | 43,411 issues in 320 monthly JSON Lines shards (~470 MB, not in git) |
| Model-ready size | **30,318 issues**, [`data/processed/jira_clean.jsonl`](data/processed/jira_clean.jsonl) (23 MB, in git) |
| Input | `text`: summary + description, JIRA markup / code blocks / URLs / mentions / emails stripped, description capped at 1,500 characters |
| Label | the issue's first component, among the 15 most frequent (an issue with none of them is dropped) |
| Balance (label = first component) | SQL 10,093 (33.3%), Spark Core 3,434 (11.3%), Connect 3,045 (10.0%) ... Tests 439 (1.4%), Kafka `consumer` 156 (0.5%): a 65:1 ratio. Always predicting SQL scores 0.333 accuracy |

Each line of `jira_clean.jsonl` is one issue: `key`, `project`, `summary`, `description`, `text`, `components` (the label list), `labels_all` (the components before the top-15 filter) and `n_labels`.

## Reproducing from scratch

Tested on Python 3.12 (macOS, Apple M1 Pro, 16 GB). [`requirements.txt`](requirements.txt) pins the exact versions that produced every number here.

**1. Environment**

```bash
git clone https://github.com/phucvhd/jira-component-nlp.git
cd jira-component-nlp
python3.12 -m venv .venv && source .venv/bin/activate
make setup          # pip install -r requirements.txt, then this package
make test           # 43 tests, no GPU or model download needed
```

**2. GloVe vectors** (only the GloVe model and notebook 01 need them)

```bash
make glove          # downloads glove.6B.zip (822 MB), keeps glove.6B.100d.txt (331 MB) in the repo root
```

**3. Results tables and figures**

```bash
make reproduce      # every model on the full data, 5 seeds → reports/results.csv, results_by_seed.csv, figures/
make ablation-lstm  # LSTM padding ablation → reports/ablations/
make reproduce-llm  # prompting + RAG on the 100-issue sample → reports/llm/
jira-nlp export --models all   # save the seed-42 models to artifacts/serve/
make subgroup       # Lab 7 subgroup gaps + project mask → reports/subgroup/
```

**4. Lab notebooks**

```bash
make notebooks      # re-executes all four notebooks top to bottom, in place
```

The notebooks find the data from the repo root, so they also run from Jupyter started in `notebooks/` or in the repo root.

The dataset is already in git, so steps 1–4 do not need the JIRA API. To rebuild it from the API, see [Rebuilding the dataset](#rebuilding-the-dataset).

### Compute and downloads

Measured on the machine above. Everything except DistilBERT runs on a CPU in minutes.

| What | Time | Downloads | Notes |
|---|---:|---|---|
| TF-IDF + LR, 3-NN | <15 s | none | |
| Feedforward | 43 s per seed | none | |
| GloVe + LR | <15 s (+ load) | GloVe 6B, 822 MB zip | |
| LSTM | 64 s per seed | none | |
| Transformer from scratch | 43 s per seed | none | |
| **DistilBERT fine-tuning** | **18 min on Apple MPS** | ~270 MB model | several hours on CPU only; use a GPU (CUDA or MPS) |
| **LLM prompting + RAG** | 16 min on CPU (`make reproduce-llm`) | ~1 GB (Qwen2.5-0.5B-Instruct) | one generation per issue, hence the 100-issue sample |
| `make reproduce` (all of the above, 5 seeds) | 31 min | | |
| All four notebooks (`make notebooks`) | 40 min | DistilBERT + Qwen + GloVe | notebook 04 takes 37 of them |

## Where each technique lives

| Lab | Technique | Notebook | Module | `--models` name |
|---|---|---|---|---|
| 1 | TF-IDF + Logistic Regression | [`01_checkpoint`](notebooks/01_checkpoint_tfidf_ffn_glove.ipynb) | [`tfidf_logreg.py`](src/jira_nlp/models/tfidf_logreg.py) | `tfidf_logreg` |
| 2 | Feedforward network on TF-IDF | [`01_checkpoint`](notebooks/01_checkpoint_tfidf_ffn_glove.ipynb) | [`feedforward.py`](src/jira_nlp/models/feedforward.py) | `feedforward` |
| 3 | Averaged GloVe + Logistic Regression | [`01_checkpoint`](notebooks/01_checkpoint_tfidf_ffn_glove.ipynb) | [`glove_logreg.py`](src/jira_nlp/models/glove_logreg.py) | `glove_logreg` |
| 4 | LSTM | [`02_lab4_lstm`](notebooks/02_lab4_lstm.ipynb) | [`lstm.py`](src/jira_nlp/models/lstm.py) | `lstm` |
| 5 | Transformer from scratch | [`03_lab5_transformer`](notebooks/03_lab5_transformer.ipynb) (Keras) | [`transformer.py`](src/jira_nlp/models/transformer.py) (PyTorch port) | `transformer` |
| 6 | Fine-tuned DistilBERT | [`04_lab6`](notebooks/04_lab6_finetune_prompting_rag.ipynb) | [`bert.py`](src/jira_nlp/models/bert.py) | `distilbert` |
| 6 | Zero-shot / few-shot / chain-of-thought | [`04_lab6`](notebooks/04_lab6_finetune_prompting_rag.ipynb) | [`prompting.py`](src/jira_nlp/models/prompting.py) | `llm_zero_shot`, `llm_few_shot`, `llm_cot` |
| 6 | TF-IDF retrieval (3-NN) and RAG | [`04_lab6`](notebooks/04_lab6_finetune_prompting_rag.ipynb) | [`retrieval.py`](src/jira_nlp/models/retrieval.py), [`prompting.py`](src/jira_nlp/models/prompting.py) | `tfidf_knn`, `rag` |
| 7 | Subgroup check and project mask | – | [`subgroup.py`](src/jira_nlp/evaluation/subgroup.py) | `jira-nlp subgroup` |

Notebook 01 is the Checkpoint 2 notebook, which covers Labs 1–3 on the shared split. The modules use the lab hyperparameters, set in [`configs/default.yaml`](configs/default.yaml). Where a module departs from its notebook, the module's docstring says how and why: GloVe tokenization, the Transformer's framework, and seeding.

## Pipeline

```
 fetch ──▶ clean ──▶ split ──▶ features ──▶ model ──▶ evaluate ──▶ reports/
 (REST)   (markup   (80/20,   TF-IDF        11 models    one metric    results.csv
           strip)   seed 42)  GloVe         one          suite         figures/
                              sequences     interface
```

```
src/jira_nlp/
├── config.py            all defaults in one place (mirrored in configs/default.yaml)
├── pipeline.py          train / compare driver; no model-specific code
├── cli.py               `jira-nlp` command line
├── data/
│   ├── fetch.py         Apache JIRA REST collector (sharded by month, resumable, rate-limit aware)
│   ├── clean.py         JIRA markup / code / URL / email stripping, top-N label filter
│   └── dataset.py       loading + the one canonical stratified split
├── features/
│   ├── tfidf.py         shared TF-IDF definition
│   ├── glove.py         averaged pretrained GloVe vectors
│   └── sequence.py      train-only vocabulary + padded index sequences
├── models/
│   ├── base.py          BaseTextClassifier: fit / predict / predict_proba / save, load_model
│   ├── registry.py      name → model builder
│   └── ...              one module per technique (table above)
├── evaluation/
│   └── metrics.py       accuracy, macro/weighted F1, per-class report, plots
└── serve/
    ├── export.py        train on the shared split, save model + meta.json
    └── app.py           FastAPI app: one POST /predict/<model> per model
```

Design choices:

- **One interface.** Every model takes raw text and returns string labels. Sparse vectors, padded sequences and subword tokens stay inside the model, so the driver, CLI and reports treat all 11 models the same way.
- **One split.** [`data/dataset.py`](src/jira_nlp/data/dataset.py) builds the only train/test partition. Every model sees the same test rows and is scored by the same metric code.
- **No test leakage.** TF-IDF vocabularies, sequence vocabularies and retrieval indexes are fit on the training texts only. A unit test checks this.
- **Seeded.** Weights are seeded before each model is built, so a rerun gives the same numbers. A test checks this for the Transformer.
- **Heavy dependencies load lazily.** Torch and transformers are imported only when a model needs them, so the sklearn models run on a minimal install.

## CLI

```bash
jira-nlp models                                   # list models and groups
jira-nlp compare --models light --sample          # smoke run on the committed 450-row sample
jira-nlp compare --models lstm transformer --save --reports reports/seq
jira-nlp train --model distilbert --save --reports reports/bert
jira-nlp compare --models llm --eval-limit 100    # LLM strategies on a seeded 100-issue sample
jira-nlp subgroup --models distilbert feedforward # subgroup gaps + project mask for exported models
```

Groups for `--models`: `light` (`tfidf_logreg`, `feedforward`, `tfidf_knn`), `llm` (the four LLM strategies), `all` (every model except the LLM strategies). Pass `--config my.yaml` to override any value in [`configs/default.yaml`](configs/default.yaml). To add a model, subclass `BaseTextClassifier` and register a builder in [`models/registry.py`](src/jira_nlp/models/registry.py).

## HTTP API (demo)

Each technique has its own endpoint. Train and save the models once, then start the server:

```bash
pip install -e ".[serve]"                              # FastAPI + uvicorn (already in requirements.txt)
jira-nlp export --models all llm                       # every model; DistilBERT alone is ~20 min on MPS
jira-nlp serve                                         # http://127.0.0.1:8000/docs
```

Or, from a source checkout with no install, start it with every model loaded and warmed up (about 25 s, 1.7 GB RAM with the LLM strategies):

```bash
python main.py                    # all 11 models on http://127.0.0.1:8000/docs
python main.py --no-llm           # skip the 4 LLM strategies
python main.py --export-missing   # train and save any model that is not exported yet first
```

`jira-nlp export --models light lstm transformer` is enough for a quick demo (about 3 minutes on a laptop CPU). Models are saved under `artifacts/serve/<model>/` (git-ignored) together with `meta.json`, which records the training data and the model's accuracy and macro-F1 on the shared test split. Training uses the same split, seed and settings as `jira-nlp compare`, so the served models are the ones in the results table. A model that has not been exported answers `503` with the command that exports it.

| Method | Path | What it does |
|---|---|---|
| `POST` | `/predict/<model>` | One model. `<model>` is any name from `jira-nlp models`: `tfidf_logreg`, `feedforward`, `glove_logreg`, `lstm`, `transformer`, `distilbert`, `tfidf_knn`, `llm_zero_shot`, `llm_few_shot`, `llm_cot`, `rag` |
| `POST` | `/compare` | Every exported model on the same issue (`?include_llm=true` adds the LLM strategies) |
| `GET` | `/models` | Which models are exported and loaded, with their test scores |
| `GET` | `/health` | Liveness check |
| `GET` | `/docs` | Swagger UI to try every endpoint from the browser |

**Postman:** import [`postman/jira-component-nlp.postman_collection.json`](postman/jira-component-nlp.postman_collection.json) (File → Import). It has one request per endpoint, grouped by lab, plus `/compare` on 4 example issues. Set the `baseUrl` collection variable if the server is not on `http://localhost:8000`. `python postman/make_collection.py` regenerates it from the model list.

The body is the issue as the reporter wrote it. JIRA markup is allowed: the server cleans it with the same function as the training data, and returns the cleaned text so you can see what the model read.

```bash
curl -s -X POST localhost:8000/predict/lstm -H 'Content-Type: application/json' -d '{
  "summary": "KafkaConsumer.poll() blocks forever after a group rebalance",
  "description": "After upgrading the client to 3.7, consumers in a group stop fetching records when a new member joins.",
  "top_k": 3
}'
```

```json
{
  "model": "lstm",
  "lab": 4,
  "component": "clients",
  "top_k": [
    {"component": "clients", "score": 0.4697},
    {"component": "streams", "score": 0.4181},
    {"component": "consumer", "score": 0.0528}
  ],
  "raw_output": null,
  "latency_ms": 8.0,
  "input_text": "KafkaConsumer.poll() blocks forever after a group rebalance. After upgrading the client to 3.7, consumers in a group stop fetching records when a new member joins."
}
```

`top_k` holds softmax scores for the neural models, class probabilities for logistic regression and the neighbours' vote share for `tfidf_knn`. The LLM strategies return only a label, plus the generated text in `raw_output`; their first request loads Qwen2.5-0.5B and takes a few seconds. Exported models are pickles, so only load directories you exported yourself.

## Rebuilding the dataset

```bash
jira-nlp fetch --projects SPARK KAFKA HADOOP ZOOKEEPER --start 2020-01 --end 2026-08 --out data/raw
cat data/raw/*.jsonl > data/processed/jira_issues_all.jsonl
make clean-data
```

The collector reads anonymously from `issues.apache.org`, one request at a time, backs off on HTTP 429, and skips shards already on disk. Issues keep changing upstream, so a fresh fetch will not match the committed snapshot exactly.

| Path | In git | What |
|---|---|---|
| `data/processed/jira_clean.jsonl` | yes (23 MB) | the model-ready snapshot used for every result |
| `data/sample/jira_sample.jsonl` | yes | 450 rows, 30 per class, for tests and smoke runs |
| `data/sample/raw_sample.jsonl` | yes | 60 raw REST records (user fields removed) for testing `clean` |
| `data/raw/` | no | the raw monthly shards |

## Tests

```bash
make test
```

The 27 tests cover text cleaning and email redaction (unit and end to end on raw records), tokenization, sequence encoding and leakage, split determinism, metrics, multi-seed summaries, retrieval, LLM output parsing, all four prompting strategies against a stub LLM, and the PyTorch models (including the Keras-matching Transformer shapes and seeding). CI runs them on Python 3.10 and 3.12. The PyTorch tests are skipped there because CI installs only the core dependencies.

## Repository contents

- [`reports/`](reports): the consolidated comparison, figures, raw metrics, the Checkpoint 2 report and the EDA reports (PDF)
- [`notebooks/`](notebooks): the lab notebooks the modules were refactored from
- [`configs/default.yaml`](configs/default.yaml): every hyperparameter
- [`requirements.txt`](requirements.txt): exact dependency versions

## License

MIT. Issue data comes from the public [Apache JIRA](https://issues.apache.org/jira) and belongs to the Apache Software Foundation and its contributors.
