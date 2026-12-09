"""FastAPI app: one prediction endpoint per model.

    POST /predict/<model>   {"summary": "...", "description": "..."}  -> predicted component
    POST /compare           the same body, answered by every exported model
    GET  /models            which models are exported, with their test scores
    GET  /docs              interactive Swagger UI

Models are read from the export directory (``jira-nlp export``) the first time
they are asked for and then kept in memory. The request text goes through the
same cleaning as the training data (``build_text``), and the response echoes the
cleaned text so a demo can show what the model actually read.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from jira_nlp.config import Config
from jira_nlp.data.clean import build_text
from jira_nlp.models.base import MODEL_FILE, BaseTextClassifier, load_model
from jira_nlp.models.registry import ALL_MODELS, LLM_MODELS
from jira_nlp.serve.export import DEFAULT_EXPORT_DIR, META_FILE

# name -> (lab, title, one-line description) shown in /docs and /models.
MODEL_INFO: dict[str, tuple[int, str, str]] = {
    "tfidf_logreg": (1, "TF-IDF + logistic regression",
                     "Sparse word weights into a linear classifier. The project baseline."),
    "feedforward": (2, "Feedforward network on TF-IDF",
                    "One 256-unit ReLU layer with dropout on the same TF-IDF features."),
    "glove_logreg": (3, "Averaged GloVe + logistic regression",
                     "Mean of frozen GloVe 6B 100-d word vectors into a linear classifier."),
    "lstm": (4, "LSTM, trained from scratch",
             "Embedding + 1 LSTM layer read left to right; post-padding as in the lab."),
    "transformer": (5, "Transformer encoder, trained from scratch",
                    "1 self-attention block (2 heads), mean pooling, small dense head."),
    "distilbert": (6, "DistilBERT, fine-tuned",
                   "Pretrained 66M-parameter encoder fine-tuned for 3 epochs."),
    "tfidf_knn": (6, "TF-IDF 3-nearest-neighbour vote",
                  "Majority label of the 3 most similar training issues (cosine on TF-IDF)."),
    "llm_zero_shot": (6, "LLM prompting, zero-shot",
                      "Qwen2.5-0.5B-Instruct is given the 15 class names and the issue."),
    "llm_few_shot": (6, "LLM prompting, few-shot",
                     "Qwen2.5-0.5B-Instruct sees 1 labelled training example per class first."),
    "llm_cot": (6, "LLM prompting, chain-of-thought",
                "Qwen2.5-0.5B-Instruct reasons step by step; the last class it names wins."),
    "rag": (6, "Retrieval-augmented generation",
            "Qwen2.5-0.5B-Instruct sees the 3 most similar training issues and their labels."),
}
assert set(MODEL_INFO) == set(ALL_MODELS), "every registered model needs an endpoint entry"

EXAMPLE_ISSUE = {
    "summary": "KafkaConsumer.poll() blocks forever after a group rebalance",
    "description": ("After upgrading the client to 3.7, consumers in a group stop fetching "
                    "records when a new member joins. poll() never returns and nothing is "
                    "logged, while the heartbeat thread keeps running."),
    "top_k": 3,
}


# ---- schemas ----------------------------------------------------------------
class IssueIn(BaseModel):
    """An issue as the reporter wrote it."""

    model_config = {"json_schema_extra": {"examples": [EXAMPLE_ISSUE]}}

    summary: str = Field(..., min_length=1, description="The issue title.")
    description: str | None = Field(
        None, description="The issue body. JIRA wiki markup is allowed and is cleaned "
                          "the same way as the training data.")
    top_k: int = Field(3, ge=1, le=15, description="How many ranked components to return.")


class ComponentScore(BaseModel):
    component: str
    score: float


class Prediction(BaseModel):
    model: str
    lab: int
    component: str = Field(..., description="The predicted first component.")
    top_k: list[ComponentScore] | None = Field(
        None, description="Ranked components with scores (softmax, class probability or "
                          "k-NN vote share). None for the generative LLM strategies.")
    raw_output: str | None = Field(None, description="The LLM's generated text (LLM "
                                                     "strategies only).")
    latency_ms: float


class PredictionResponse(Prediction):
    input_text: str = Field(..., description="The cleaned text the model read.")


class CompareResponse(BaseModel):
    input_text: str
    predictions: list[Prediction]
    missing: list[str] = Field(..., description="Models with no export, skipped.")


class ModelStatus(BaseModel):
    name: str
    lab: int
    title: str
    description: str
    endpoint: str
    exported: bool
    loaded: bool
    test: dict | None = Field(None, description="Accuracy and macro-F1 on the shared test "
                                                "split, measured at export time.")


# ---- model store ------------------------------------------------------------
class ModelStore:
    """Load exported models on first use and keep them in memory."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._models: dict[str, BaseTextClassifier] = {}
        self._locks = {name: threading.Lock() for name in ALL_MODELS}

    def exported(self, name: str) -> bool:
        return (self.root / name / MODEL_FILE).is_file()

    def meta(self, name: str) -> dict | None:
        path = self.root / name / META_FILE
        return json.loads(path.read_text()) if path.is_file() else None

    def is_loaded(self, name: str) -> bool:
        return name in self._models

    def get(self, name: str) -> BaseTextClassifier:
        if name not in self._models:
            if not self.exported(name):
                raise HTTPException(503, detail=(
                    f"Model '{name}' has not been exported. "
                    f"Run: jira-nlp export --models {name}"))
            with self._locks[name]:
                if name not in self._models:
                    self._models[name] = load_model(self.root / name)
        return self._models[name]

    def predict(self, name: str, text: str, top_k: int) -> Prediction:
        model = self.get(name)
        t0 = time.perf_counter()
        # One request at a time per model: the LLM wrapper keeps per-call state.
        with self._locks[name]:
            scores = model.predict_proba([text])
            if scores is None:
                component = model.predict([text])[0]
                ranked = None
                raw = (getattr(model, "last_outputs", None) or [None])[0]
            else:
                classes, matrix = scores
                order = matrix[0].argsort()[::-1]
                component = classes[order[0]]
                ranked = [ComponentScore(component=classes[i], score=round(float(matrix[0, i]), 4))
                          for i in order[:top_k]]
                raw = None
        return Prediction(model=name, lab=MODEL_INFO[name][0], component=component,
                          top_k=ranked, raw_output=raw,
                          latency_ms=round((time.perf_counter() - t0) * 1000, 1))


# ---- app --------------------------------------------------------------------
def create_app(artifacts_dir: str | Path | None = None, preload: bool = False,
               cfg: Config | None = None) -> FastAPI:
    cfg = cfg or Config()
    store = ModelStore(cfg.resolve(str(artifacts_dir or DEFAULT_EXPORT_DIR)))

    app = FastAPI(
        title="JIRA component classifier",
        version="1.0.0",
        description=("Predict the first JIRA component of an Apache issue from its summary "
                     "and description. Each course technique has its own endpoint. Models are "
                     "trained once with `jira-nlp export` and loaded on first use."),
    )
    app.state.store = store

    def to_text(issue: IssueIn) -> str:
        text = build_text(issue.summary, issue.description, cfg.data.max_desc_chars)
        if not text:
            raise HTTPException(422, detail="The summary and description are empty after cleaning.")
        return text

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/docs")

    @app.get("/health", tags=["service"])
    def health() -> dict:
        return {"status": "ok", "exported": [n for n in ALL_MODELS if store.exported(n)]}

    @app.get("/models", tags=["service"], response_model=list[ModelStatus])
    def models() -> list[ModelStatus]:
        out = []
        for name in ALL_MODELS:
            lab, title, desc = MODEL_INFO[name]
            meta = store.meta(name) or {}
            out.append(ModelStatus(name=name, lab=lab, title=title, description=desc,
                                   endpoint=f"/predict/{name}", exported=store.exported(name),
                                   loaded=store.is_loaded(name), test=meta.get("test")))
        return out

    @app.post("/compare", tags=["service"], response_model=CompareResponse,
              summary="Every exported model on the same issue")
    def compare(issue: IssueIn, include_llm: bool = False) -> CompareResponse:
        """Run every exported model. LLM strategies are skipped unless `include_llm=true`,
        because each one takes seconds per issue."""
        text = to_text(issue)
        names = [n for n in ALL_MODELS if include_llm or n not in LLM_MODELS]
        ready = [n for n in names if store.exported(n)]
        return CompareResponse(
            input_text=text,
            predictions=[store.predict(n, text, issue.top_k) for n in ready],
            missing=[n for n in names if n not in ready],
        )

    def make_endpoint(name: str):
        def endpoint(issue: IssueIn) -> PredictionResponse:
            text = to_text(issue)
            pred = store.predict(name, text, issue.top_k)
            return PredictionResponse(**pred.model_dump(), input_text=text)

        endpoint.__name__ = f"predict_{name}"
        return endpoint

    for name in ALL_MODELS:
        lab, title, desc = MODEL_INFO[name]
        app.add_api_route(
            f"/predict/{name}", make_endpoint(name), methods=["POST"],
            response_model=PredictionResponse, summary=title, description=desc,
            tags=[f"Lab {lab}"], operation_id=f"predict_{name}",
        )

    if preload:
        for name in ALL_MODELS:
            if store.exported(name) and name not in LLM_MODELS:
                store.get(name)
    return app
