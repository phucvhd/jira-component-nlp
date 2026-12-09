# Model comparison: Apache JIRA component classification

IE 7500 Applied NLP. This report brings together every approach from Module Labs 1–6 on one task, one split and one metric.

## Task and data

- **Input:** issue summary + description, cleaned of JIRA markup, code blocks, URLs and mentions (`text`).
- **Target:** the issue's first component, 15 classes (top 15 component labels).
- **Data:** 30,318 issues from SPARK, KAFKA, HADOOP and ZOOKEEPER (`data/processed/jira_clean.jsonl`).
- **Split:** 80/20 stratified, `random_state=42`, giving **24,254 train / 6,064 test**. Every model uses this split ([`data/dataset.py`](../src/jira_nlp/data/dataset.py)).
- **Headline metric:** macro-F1. SQL is 37% of the data, so accuracy rewards doing well on the majority class. Macro-F1 weighs all 15 classes equally.

## Results

### Full test set (6,064 issues)

| Approach | Lab | Accuracy | Macro-F1 | Source |
|---|---|---:|---:|---|
| Fine-tuned DistilBERT | 6 | **0.751** | **0.641** | lab notebook |
| Feedforward NN on TF-IDF (Adam) | 2 | 0.719 | 0.637 | **this repo, live** |
| TF-IDF + Logistic Regression (baseline) | 1 | 0.702 | 0.589 | **this repo, live** |
| Transformer encoder, from scratch | 5 | 0.668 | 0.586 | lab notebook |
| TF-IDF retrieval, 3-NN vote | 6 | 0.641 | 0.539 | **this repo, live** |
| LSTM | 4 | 0.571 | 0.341 | lab notebook |
| Averaged GloVe 100d + Logistic Regression | 3 | 0.478 | 0.318 | **this repo, live** |

![Accuracy and macro-F1 of the live models](figures/model_comparison.png)

### Generative LLM strategies (100-issue sample)

Each test issue is one `generate()` call, so Lab 6 scored these on a seeded sample of 100 test issues (`RandomState(42)`, the same sample as `--eval-limit 100`). The generator was **Qwen2.5-0.5B-Instruct**. Compare these rows with each other and with the reference rows below, not with the full-test table.

| Approach | Accuracy | Macro-F1 | Source |
|---|---:|---:|---|
| Fine-tuned DistilBERT (reference) | 0.740 | 0.650 | lab notebook |
| TF-IDF + Logistic Regression (reference) | 0.740 | 0.654 | **this repo, live** |
| TF-IDF retrieval, 3-NN vote | 0.690 | 0.513 | **this repo, live** (lab: 0.700 / 0.521) |
| Chain-of-thought prompting | 0.210 | 0.088 | lab notebook |
| Few-shot prompting (1 example per class) | 0.140 | 0.079 | lab notebook |
| RAG (TF-IDF top-3 as context) | 0.100 | 0.065 | lab notebook |
| Zero-shot prompting | 0.040 | 0.006 | lab notebook |

**Live** rows were produced by this pipeline, and `results.csv`, `per_class_reports.json` and every figure come from them. **Lab notebook** rows are the numbers recorded in the notebooks in [`notebooks/`](../notebooks). Those models are implemented in this repo and runnable (see *Reproducing*), but were not re-trained here because they need hours on a CPU.

The live numbers agree with the labs: TF-IDF matches exactly (0.702 / 0.589), and the feedforward net is within seed noise (lab: 0.720 / 0.639). Three things moved, and the reasons are known:

- **GloVe** went up from 0.448 / 0.287. The lab split on whitespace, so `join.` or `(Spark)` kept their punctuation and missed GloVe. The repo's tokenizer (`[a-z0-9]+`) finds more known words. The conclusion still holds: GloVe is far below TF-IDF.
- **Email addresses** were removed from 11 of the 30,318 issues before publishing (personal data, and no signal for the label). This changes the live scores by at most 0.002.
- **3-NN** on the sample is 0.690 vs 0.700. The lab cut each test text to 400 characters before retrieval and broke vote ties alphabetically. The repo uses the full text and breaks ties by the nearest neighbour.

## Per-class F1 (live models, full test set)

| Class | Test support | TF-IDF + LR | Feedforward | 3-NN | GloVe + LR |
|---|---:|---:|---:|---:|---:|
| SQL | 2019 | 0.787 | **0.821** | 0.778 | 0.628 |
| Spark Core | 687 | **0.589** | 0.587 | 0.502 | 0.240 |
| Connect | 609 | 0.662 | **0.674** | 0.595 | 0.418 |
| PySpark | 566 | **0.645** | 0.638 | 0.554 | 0.387 |
| Build (Spark) | 382 | **0.701** | 0.680 | 0.633 | 0.569 |
| Kubernetes | 296 | 0.658 | **0.720** | 0.599 | 0.178 |
| streams (Kafka) | 290 | 0.823 | **0.878** | 0.734 | 0.309 |
| Structured Streaming | 217 | 0.667 | **0.704** | 0.565 | 0.209 |
| clients (Kafka) | 213 | 0.737 | **0.787** | 0.599 | 0.402 |
| Documentation | 212 | 0.570 | **0.608** | 0.484 | 0.332 |
| Project Infra | 205 | 0.627 | **0.653** | 0.561 | 0.362 |
| build (Hadoop/Kafka) | 136 | **0.595** | 0.550 | 0.445 | 0.208 |
| Pandas API on Spark | 113 | 0.581 | **0.705** | 0.628 | 0.432 |
| Tests | 88 | 0.191 | **0.307** | 0.296 | 0.098 |
| consumer (Kafka) | 31 | 0.000 | **0.244** | 0.109 | 0.000 |

![Feedforward confusion matrix](figures/confusion_feedforward.png)

Confusion matrices for every live model are in [`figures/`](figures).

## Findings

1. **Pretraining wins, but by little.** Fine-tuned DistilBERT is best (macro-F1 0.641), only 0.004 above the feedforward net on TF-IDF (0.637). The feedforward net trains in under a minute on a CPU, so for this task it is close to the best choice once cost is counted.
2. **The labels depend on keywords, so sparse features are hard to beat.** The baseline's top terms per class are rare technical words (`maven`, `k8s`, `pyspark`, `rocksdb`). TF-IDF gives them high weight. Averaging GloVe vectors dilutes them with common words, and much project jargon is not in GloVe's vocabulary at all. The result is the largest drop in the table (−0.27 macro-F1 vs the baseline).
3. **Word order did not help without pretraining.** The LSTM (0.341) and the from-scratch Transformer (0.586) both scored below the bag-of-words baseline. Attention matched the baseline where recurrence did not, but neither learned more than keyword counts from 24k issues. DistilBERT starts from pretrained language knowledge, and that is why it beat them.
4. **A small LLM cannot learn these labels from a prompt.** Prompting Qwen2.5-0.5B stays at or below 0.21 accuracy, below always guessing SQL. The labels are project-specific (`streams` vs `Structured Streaming`, Spark `Build` vs Hadoop `build`) and cannot be inferred from the label names. RAG was worse than plain 3-NN voting on the same retrieved neighbours (0.100 vs 0.700 accuracy). Retrieval did the useful work, and the LLM step lost it.
5. **Remaining errors come from overlapping labels.**
   - Kafka `consumer` (31 test issues) is mostly predicted as `clients`. The consumer is part of the client library, and the baseline's single highest-weighted term for `clients` is `consumer` itself. With about 7× more issues (213 vs 31 in test), `clients` claims the shared vocabulary.
   - `Tests`, `Spark Core` and `Documentation` issues often go to `SQL`. They are often about SQL code, and the label records which part of the project the change touched, not what the issue is about.
   - Spark `Build` and Hadoop/Kafka `build` are confused with each other, as expected from their names.

   Any next model has to improve on these three overlaps.

## Reproducing

```bash
pip install -e ".[deep,dev]"

# Live rows of this report: about 2 minutes on a laptop CPU.
# GloVe needs glove.6B.100d.txt; set train.glove_path in a config file to point to it.
jira-nlp compare --models tfidf_logreg feedforward tfidf_knn glove_logreg --save --reports reports

# Lab-notebook rows: implemented here, slow on CPU (DistilBERT takes hours without a GPU)
jira-nlp compare --models lstm transformer distilbert --save --reports reports/heavy

# Generative strategies on the 100-issue sample (downloads Qwen2.5-0.5B-Instruct)
jira-nlp compare --models llm tfidf_knn --eval-limit 100 --save --reports reports/llm
```

## Other reports in this folder

- [`checkpoint_consolidated_report.pdf`](checkpoint_consolidated_report.pdf): Checkpoint 2, Labs 1–3 on the shared split, with reflection.
- [`eda_apache_jira_issues.pdf`](eda_apache_jira_issues.pdf), [`eda_jira_issues_all.pdf`](eda_jira_issues_all.pdf): exploratory data analysis of the collected issues.
- `results.csv`, `per_class_reports.json`: the raw outputs of the live run above.
