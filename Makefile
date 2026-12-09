.PHONY: help install install-deep test clean compare-light compare-all sample

help:
	@echo "install       Install the package (light deps only)"
	@echo "install-deep  Install with torch/transformers for the deep models"
	@echo "test          Run the unit tests"
	@echo "sample        Smoke-test the pipeline on the committed sample"
	@echo "compare-light Train+compare the light models, save report (full data)"
	@echo "compare-all   Train+compare every model, save report (slow; needs deep deps)"
	@echo "clean-data    Rebuild the clean dataset from raw (needs data/processed/jira_issues_all.jsonl)"

install:
	pip install -e .

install-deep:
	pip install -e ".[deep,dev]"

test:
	pytest

sample:
	jira-nlp compare --models light --sample

compare-light:
	jira-nlp compare --models light --save --reports reports

compare-all:
	jira-nlp compare --models all --save --reports reports

clean-data:
	jira-nlp clean --src data/processed/jira_issues_all.jsonl \
		--out data/processed/jira_clean.jsonl --csv data/processed/jira_clean.csv
