.PHONY: help setup glove test sample reproduce reproduce-llm ablation-lstm subgroup notebooks clean-data

PY ?= python3
NOTEBOOKS := $(wildcard notebooks/*.ipynb)

help:
	@echo "setup          Install the exact pinned environment (Python 3.12) + this package"
	@echo "glove          Download GloVe 6B and unzip the 100d vectors into the repo root (822 MB zip)"
	@echo "test           Run the unit tests"
	@echo "sample         10-second smoke run on the committed sample"
	@echo "reproduce      Train every model on the full data and rewrite reports/, 5 seeds (31 min; DistilBERT needs a GPU/MPS)"
	@echo "reproduce-llm  Prompting + RAG on the 100-issue sample, into reports/llm/ (16 min; downloads Qwen2.5-0.5B)"
	@echo "ablation-lstm  LSTM with pre- vs post-padding, 5 seeds each, into reports/ablations/ (11 min)"
	@echo "subgroup       Lab 7 subgroup gaps + project mask for the exported models, into reports/subgroup/ (2 min; needs jira-nlp export --models all first)"
	@echo "notebooks      Re-execute every lab notebook top to bottom, in place (40 min)"
	@echo "clean-data     Rebuild the clean dataset from raw (needs data/processed/jira_issues_all.jsonl)"

setup:
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e . --no-deps

glove:
	curl -L -o glove.6B.zip https://nlp.stanford.edu/data/glove.6B.zip
	unzip -o glove.6B.zip glove.6B.100d.txt
	rm glove.6B.zip

test:
	$(PY) -m pytest

sample:
	jira-nlp compare --models light --sample

reproduce:
	jira-nlp compare --models all --seeds 42 43 44 45 46 --save --reports reports

reproduce-llm:
	jira-nlp compare --models llm tfidf_logreg tfidf_knn --eval-limit 100 --save --reports reports/llm

ablation-lstm:
	jira-nlp compare --models lstm --seeds 42 43 44 45 46 --save --reports reports/ablations/lstm_post_padding
	jira-nlp compare --models lstm --seeds 42 43 44 45 46 --config configs/ablation_lstm_prepad.yaml \
		--save --reports reports/ablations/lstm_pre_padding

subgroup:
	jira-nlp subgroup --artifacts artifacts/serve --reports reports/subgroup

notebooks:
	for nb in $(NOTEBOOKS); do \
		$(PY) -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $$nb || exit 1; \
	done

clean-data:
	jira-nlp clean --src data/processed/jira_issues_all.jsonl \
		--out data/processed/jira_clean.jsonl --csv data/processed/jira_clean.csv
