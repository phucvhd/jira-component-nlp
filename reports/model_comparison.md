# Model comparison: Apache JIRA component classification

IE 7500 Applied NLP. This report brings together every technique from Module Labs 1–6 on one task, one split and one metric. Every number below was produced by this repository (`make reproduce`, `make reproduce-llm`, `make ablation-lstm`). The raw outputs sit next to this file.

## Task and data

- **Input:** issue summary + description, cleaned of JIRA markup, code blocks, URLs, mentions and email addresses (`text`).
- **Label:** the issue's first component, 15 classes (the 15 most frequent components).
- **Data:** 30,318 issues from SPARK, KAFKA, HADOOP and ZOOKEEPER, created January 2020 to August 2026 (`data/processed/jira_clean.jsonl`).
- **Split:** 80/20 stratified, `random_state=42`, giving **24,254 train / 6,064 test**. Every model uses this split ([`data/dataset.py`](../src/jira_nlp/data/dataset.py)).
- **Imbalance:** SQL is 33.3% of issues and Kafka `consumer` 0.5%, a 65:1 ratio. Always predicting SQL gives 0.333 accuracy.
- **Headline metric:** macro-F1, which weighs all 15 classes equally. Accuracy mostly measures the large classes.
- **Seeds:** models with random initialisation (feedforward, LSTM, Transformer) were trained with 5 seeds (42–46). Their rows report mean ± sample SD. TF-IDF + LR, 3-NN, GloVe + LR and the LLM strategies are deterministic, so one run is exact. DistilBERT ran once (seed 42) because one run takes 18 minutes on a laptop GPU.

## Results

### Full test set (6,064 issues)

| Technique | Lab | Accuracy | Macro-F1 | Weighted-F1 | Seeds |
|---|---|---:|---:|---:|---:|
| Fine-tuned DistilBERT | 6 | **0.749** | 0.638 | **0.742** | 1 |
| Feedforward network on TF-IDF | 2 | 0.719 ± 0.001 | **0.639 ± 0.002** | 0.714 | 5 |
| TF-IDF + Logistic Regression (baseline) | 1 | 0.702 | 0.589 | 0.689 | – |
| Transformer encoder, from scratch | 5 | 0.668 ± 0.003 | 0.575 ± 0.010 | 0.662 | 5 |
| TF-IDF retrieval, 3-NN vote | 6 | 0.641 | 0.539 | 0.635 | – |
| Averaged GloVe 100d + Logistic Regression | 3 | 0.478 | 0.318 | 0.433 | – |
| LSTM | 4 | 0.478 ± 0.077 | 0.225 ± 0.104 | 0.417 | 5 |
| *Majority class (always SQL)* | – | *0.333* | *0.033* | *0.167* | – |

![Accuracy and macro-F1 for every model, with SD over seeds](figures/model_comparison.png)

Sources: [`results.csv`](results.csv) (one row per model), [`results_by_seed.csv`](results_by_seed.csv) (every run), [`per_class_reports.json`](per_class_reports.json). The majority-class row is computed from the test labels.

### Generative LLM strategies (100-issue sample)

Each test issue costs one `generate()` call, so these strategies were scored on a seeded sample of 100 test issues: `RandomState(42)`, the same sample Lab 6 used, selected with `--eval-limit 100`. Issue text is cut to 400 characters for the prompt. The generator is **Qwen2.5-0.5B-Instruct** with greedy decoding. Compare these rows with each other and with the reference rows, not with the full-test table.

| Technique | Accuracy | Macro-F1 | Unparseable answers | Source |
|---|---:|---:|---:|---|
| Fine-tuned DistilBERT (reference) | 0.780 | 0.672 | – | notebook 04 |
| TF-IDF + Logistic Regression (reference) | 0.740 | 0.654 | – | `reports/llm/` |
| TF-IDF retrieval, 3-NN vote | 0.690 | 0.513 | – | `reports/llm/` |
| *Majority class (always SQL)* | *0.340* | *0.036* | – | |
| Chain-of-thought prompting | 0.210 | 0.088 | 4 | `reports/llm/` |
| Few-shot prompting (1 example per class) | 0.140 | 0.079 | 10 | `reports/llm/` |
| RAG (TF-IDF top-3 as context) | 0.100 | 0.065 | 0 | `reports/llm/` |
| Zero-shot prompting | 0.040 | 0.006 | 0 | `reports/llm/` |

The repo's prompting module reproduces notebook 04 exactly: every score and every unparseable count. An unparseable answer falls back to the majority class.

### Ablation: LSTM padding direction

The labs padded sequences *after* the text, and the LSTM classifies from its final hidden state. The median document is about 22 tokens and sequences are 120 long, so that final state is read after about 100 padding steps. The ablation moves the padding *before* the text and changes nothing else ([`configs/ablation_lstm_prepad.yaml`](../configs/ablation_lstm_prepad.yaml)).

| LSTM padding | Accuracy | Macro-F1 | Macro-F1, worst / best seed |
|---|---:|---:|---|
| After the text (lab setting) | 0.478 ± 0.077 | 0.225 ± 0.104 | 0.078 / 0.331 |
| Before the text | **0.637 ± 0.025** | **0.504 ± 0.031** | 0.449 / 0.524 |

Every pre-padded seed beats the best post-padded seed. Outputs are in [`ablations/`](ablations).

## Per-class F1 (full test set, seed 42 for the seeded models)

| Class | Test support | TF-IDF + LR | Feedforward | 3-NN | GloVe + LR | LSTM | Transformer | DistilBERT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SQL | 2019 | 0.787 | 0.821 | 0.778 | 0.628 | 0.762 | 0.782 | **0.851** |
| Spark Core | 687 | 0.589 | 0.587 | 0.502 | 0.240 | 0.324 | 0.517 | **0.626** |
| Connect | 609 | 0.662 | 0.674 | 0.595 | 0.418 | 0.460 | 0.640 | **0.723** |
| PySpark | 566 | 0.645 | 0.638 | 0.554 | 0.387 | 0.564 | 0.601 | **0.679** |
| Build (Spark) | 382 | **0.701** | 0.680 | 0.633 | 0.569 | 0.612 | 0.651 | 0.689 |
| Kubernetes | 296 | 0.658 | **0.720** | 0.599 | 0.178 | 0.371 | 0.639 | **0.720** |
| streams (Kafka) | 290 | 0.823 | 0.878 | 0.734 | 0.309 | 0.536 | 0.786 | **0.904** |
| Structured Streaming | 217 | 0.667 | 0.704 | 0.565 | 0.209 | 0.506 | 0.644 | **0.724** |
| clients (Kafka) | 213 | 0.737 | 0.787 | 0.599 | 0.402 | 0.400 | 0.719 | **0.819** |
| Documentation | 212 | 0.570 | 0.608 | 0.484 | 0.332 | 0.075 | 0.576 | **0.679** |
| Project Infra | 205 | 0.627 | **0.653** | 0.561 | 0.362 | 0.353 | 0.531 | 0.628 |
| build (Hadoop/Kafka) | 136 | 0.595 | 0.550 | 0.445 | 0.208 | 0.000 | 0.539 | **0.664** |
| Pandas API on Spark | 113 | 0.581 | **0.705** | 0.628 | 0.432 | 0.000 | 0.609 | 0.630 |
| Tests | 88 | 0.191 | **0.307** | 0.296 | 0.098 | 0.000 | 0.218 | 0.235 |
| consumer (Kafka) | 31 | 0.000 | **0.244** | 0.109 | 0.000 | 0.000 | 0.062 | 0.000 |

![DistilBERT confusion matrix](figures/confusion_distilbert.png)

Confusion matrices for every model are in [`figures/`](figures).

## Findings

1. **Two different winners.** DistilBERT has the best accuracy (0.749, +0.030 over the feedforward net) and the best F1 on 10 of the 15 classes. On macro-F1, though, it ties with the feedforward network: 0.638 vs 0.639 ± 0.002, a gap smaller than one seed SD. Its gains on the large classes are cancelled by the small ones. It gets no Kafka `consumer` issue right (31 in test), and on `Tests` (88) it scores 0.235 against the feedforward net's 0.307. The feedforward net is the best model on `consumer` (0.244), where the baseline, GloVe, the LSTM and DistilBERT all score 0. It also trains in 43 seconds on a CPU, against 18 minutes on a GPU for DistilBERT. Pretraining buys accuracy on the head of the distribution, not on the tail.
2. **The labels depend on keywords, so sparse features are hard to beat.** The baseline's top terms per class are rare technical words (`maven` for Build, `k8s` for Kubernetes, `pyspark`, `rocksdb` for Structured Streaming). TF-IDF gives them high weight. Averaging GloVe vectors dilutes them with common words, and much project jargon is not in GloVe's vocabulary at all. That costs 0.271 macro-F1 against the baseline. A hidden layer on the same TF-IDF features adds 0.050, from combining keywords (e.g. "upgrade" + "maven" → Build).
3. **Word order only helps with pretraining.** Trained from scratch, both sequence models score below the bag-of-words baseline: the Transformer at 0.575 and the LSTM at 0.225. With 24k issues they cannot learn a representation that beats keyword counts. DistilBERT starts from pretrained language knowledge, and that is why it pulls ahead on accuracy.
4. **The LSTM's weak score comes mostly from padding, not from recurrence.** Padding before the text more than doubles its macro-F1 (0.225 → 0.504) and cuts the seed SD from 0.104 to 0.031. After post-padding, the useful signal has to survive about 100 padding steps before the final state is read. Some seeds never learn to carry it through: seed 45 reaches 0.357 accuracy, barely above always predicting SQL. Even pre-padded, the LSTM stays below the baseline (0.504 vs 0.589). The Transformer has no such bottleneck: it averages over every position instead of reading one final state.
5. **A small LLM cannot learn these labels from a prompt.** Every prompting strategy with Qwen2.5-0.5B scores below always guessing SQL: at best 0.210 accuracy, against 0.340. Few-shot examples and chain-of-thought help a little over zero-shot (0.040). The labels are project-specific (`streams` vs `Structured Streaming`, Spark `Build` vs Hadoop `build`), and a 0.5B model cannot infer their boundaries from names and one example each. RAG is the clearest result. Given the same three retrieved neighbours, a plain majority vote scores 0.690 while the LLM scores 0.100. Retrieval did the useful work, and the generation step threw it away.
6. **Remaining errors come from overlapping labels.**
   - Kafka `consumer` is mostly predicted as `clients`. The consumer is part of the client library, and the baseline's single highest-weighted term for `clients` is `consumer` itself. With about 7× more issues (213 vs 31 in test), `clients` claims the shared vocabulary.
   - `Tests`, `Spark Core` and `Documentation` issues often go to `SQL`. They are often about SQL code, and the label records which part of the project the change touched, not what the issue is about.
   - Spark `Build` and Hadoop/Kafka `build` are confused with each other, as expected from their names.

## Reproducibility notes

- Seeded runs are deterministic on CPU. Running the 5-seed comparison twice gave identical numbers for every model and seed.
- The repo modules use the lab hyperparameters ([`configs/default.yaml`](../configs/default.yaml)). The Lab 5 Transformer was written in Keras. [`transformer.py`](../src/jira_nlp/models/transformer.py) is a layer-by-layer PyTorch port with Keras' initialisers and tokenizer.
- **The re-executed notebooks match the repo:**

  | Model | Notebook (seed 42) | Repo |
  |---|---|---|
  | TF-IDF + LR | 0.702 / 0.589 | same |
  | Feedforward | 0.719 / 0.638 | 0.719 / 0.637 at seed 42 |
  | DistilBERT | 0.749 / 0.638 | 0.749 / 0.638 |
  | Transformer, Keras vs PyTorch port | 0.678 / 0.593 | 0.668 / 0.568 at seed 42; 0.575 ± 0.010 over 5 seeds |

- **Numbers that changed from the original lab submissions**, and why:
  - **LSTM:** 0.571 / 0.341 in Lab 4. That notebook seeded the training loop but not the weight initialisation, so its number was one draw from the distribution above. Seeded with 42, the same notebook now gives 0.488 / 0.250.
  - **GloVe:** 0.448 / 0.287 in the labs. The labs split on whitespace, so `join.` or `(Spark)` kept their punctuation and missed GloVe. The repo's tokenizer (`[a-z0-9]+`) finds more known words.
  - **Email addresses** were removed from 11 of the 30,318 issues before publishing (personal data, and no signal for the label). This moves scores by at most 0.002.

## Reproducing

See the [README](../README.md#reproducing-from-scratch): `make setup`, `make glove`, `make reproduce` (31 minutes on an Apple M1 Pro, 18 of them DistilBERT on the GPU), `make reproduce-llm`, `make ablation-lstm`, `make notebooks`.

## Other reports in this folder

- [`checkpoint_consolidated_report.pdf`](checkpoint_consolidated_report.pdf): Checkpoint 2, Labs 1–3 on the shared split, with reflection.
- [`eda_apache_jira_issues.pdf`](eda_apache_jira_issues.pdf), [`eda_jira_issues_all.pdf`](eda_jira_issues_all.pdf): exploratory data analysis of the collected issues.
