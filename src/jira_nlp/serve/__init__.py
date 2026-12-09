"""Serving stage: export trained models once, then answer HTTP requests with them.

    jira-nlp export --models light lstm      # train on the shared split, save to artifacts/serve/
    jira-nlp serve                           # FastAPI on http://127.0.0.1:8000/docs

Each model gets its own endpoint, ``POST /predict/<model>``, taking a JSON body
with the issue's ``summary`` and ``description``.
"""
from jira_nlp.serve.export import DEFAULT_EXPORT_DIR, export_models

__all__ = ["DEFAULT_EXPORT_DIR", "export_models"]
