"""Module Lab 6 (Parts 2-4): classify with a generative LLM, without fine-tuning.

Four strategies share one ``generate(prompt) -> str`` backend:

    zero_shot   the label set and the issue, nothing else
    few_shot    one labelled training example per class before the issue
    cot         ask the model to reason step by step, then read the final answer
    rag         retrieve the k most similar training issues (TF-IDF) as context

Free-text output is mapped back to a class by alias matching (:func:`parse_label`).
Unparseable answers fall back to the training-set majority class, and the count
is kept in ``n_unparseable`` so the failure rate is visible.

Lab 6 ran these with Qwen2.5-0.5B-Instruct on a 100-issue sample. All four
scored far below the TF-IDF baseline. A 0.5B model cannot learn 15 fine-grained,
project-specific labels from a prompt. Use ``--eval-limit`` to keep runs short.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from typing import Callable, Sequence

import numpy as np

from jira_nlp.models.base import BaseTextClassifier
from jira_nlp.models.retrieval import TfidfRetriever
from jira_nlp.utils import get_logger

log = get_logger("jira_nlp.prompting")

# Readable names for the prompt. The raw labels collide ("Build" for Spark vs
# "build" for Hadoop/Kafka) or are too terse ("clients") for a model to use.
DISPLAY_NAMES = {
    "Build": "Spark Build",
    "build": "Hadoop/Kafka build",
    "Connect": "Spark Connect",
    "clients": "Kafka clients",
    "consumer": "Kafka consumer",
    "streams": "Kafka Streams",
}

STRATEGIES = ("zero_shot", "few_shot", "cot", "rag")


# ---- prompt templates (verbatim from the lab) -------------------------------
def zero_shot_prompt(text: str, class_names: Sequence[str]) -> str:
    options = " or ".join(class_names)
    return f'Classify the following text as {options}.\n\nText: "{text}"\nAnswer:'


def few_shot_prompt(text: str, examples: Sequence[tuple[str, str]],
                    class_names: Sequence[str]) -> str:
    options = " or ".join(class_names)
    shots = "\n\n".join(f'Text: "{t}"\nAnswer: {lab}' for t, lab in examples)
    return f'Classify each text as {options}.\n\n{shots}\n\nText: "{text}"\nAnswer:'


def cot_prompt(text: str, class_names: Sequence[str]) -> str:
    options = " or ".join(class_names)
    return (f'Classify the following text as {options}. '
            f'Think through your reasoning step by step, then give your final answer.\n\n'
            f'Text: "{text}"\nReasoning:')


def rag_prompt(text: str, retrieved_docs: Sequence[str], class_names: Sequence[str]) -> str:
    options = " or ".join(class_names)
    context = "\n".join(f"- {doc}" for doc in retrieved_docs)
    return (f'Here are some related examples:\n{context}\n\n'
            f'Using these examples as context, classify the following text as {options}.\n\n'
            f'Text: "{text}"\nAnswer:')


# ---- output parsing ---------------------------------------------------------
def build_aliases(classes: Sequence[str], display: dict[str, str]) -> list[tuple[str, str]]:
    """(class, alias) pairs to search for in generated text.

    Each class matches its display name. Its raw name also matches, but only when
    the raw name is unique ignoring case, so "build" does not match both Build
    classes.
    """
    lower_raw = [c.lower() for c in classes]
    aliases = []
    for c in classes:
        name = display.get(c, c).lower()
        aliases.append((c, name))
        if c.lower() != name and lower_raw.count(c.lower()) == 1:
            aliases.append((c, c.lower()))
    return aliases


def parse_label(output: str, aliases: Sequence[tuple[str, str]], last: bool = False) -> str | None:
    """Return the class whose alias appears first (or last) in ``output``.

    Ties at the same position go to the longer alias, so "Spark Build" beats
    "build". Use ``last=True`` for chain-of-thought, where the answer comes at
    the end.
    """
    out = output.lower()
    hits = []
    for cls, alias in aliases:
        pos = out.rfind(alias) if last else out.find(alias)
        if pos >= 0:
            key = -(pos + len(alias)) if last else pos
            hits.append((key, -len(alias), cls))
    return min(hits)[2] if hits else None


# ---- generation backend -----------------------------------------------------
@lru_cache(maxsize=None)
def make_hf_generator(model_name: str = "Qwen/Qwen2.5-0.5B-Instruct") -> Callable[..., str]:
    """Greedy local generation with a Hugging Face causal LM.

    Cached per model name, so the 4 strategies share one copy of the weights.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()

    def generate(prompt: str, max_new_tokens: int = 15) -> str:
        import torch

        inputs = tok(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.eos_token_id, do_sample=False)
        # Decode only the new tokens, not the echoed prompt.
        return tok.decode(out[0][inputs["input_ids"].shape[1]:],
                          skip_special_tokens=True).strip()

    return generate


class LLMPromptClassifier(BaseTextClassifier):
    """Prompt a generative LLM for a label. "Training" only picks examples or builds an index."""

    requires_torch = True

    def __init__(self, strategy: str = "zero_shot",
                 model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
                 generate_fn: Callable[..., str] | None = None,
                 k: int = 3, max_chars: int = 400, shot_chars: int = 150, seed: int = 0):
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
        self.strategy = strategy
        self.name = f"llm_{strategy}" if strategy != "rag" else "rag"
        self.model_name = model_name
        self._generate = generate_fn
        self.k = k
        self.max_chars = max_chars
        self.shot_chars = shot_chars
        self.seed = seed
        self.classes: list[str] = []
        self.majority: str | None = None
        self.examples: list[tuple[str, str]] = []
        self.retriever: TfidfRetriever | None = None
        self.n_unparseable = 0
        #: Raw generations from the last ``predict`` call, kept for inspection.
        self.last_outputs: list[str] = []

    def _display(self, c: str) -> str:
        return DISPLAY_NAMES.get(c, c)

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "LLMPromptClassifier":
        self.classes = sorted(set(labels))
        self.majority = Counter(labels).most_common(1)[0][0]
        self.aliases = build_aliases(self.classes, DISPLAY_NAMES)
        self.class_names = [self._display(c) for c in self.classes]

        if self.strategy == "few_shot":
            rng = np.random.RandomState(self.seed)
            y = np.asarray(labels)
            self.examples = [
                (texts[rng.choice(np.where(y == c)[0])][: self.shot_chars], self._display(c))
                for c in self.classes
            ]
            rng.shuffle(self.examples)
        if self.strategy == "rag":
            self.retriever = TfidfRetriever().fit(texts, labels)
        if self._generate is None:
            self._generate = make_hf_generator(self.model_name)
        return self

    # The generator is a closure over the loaded LLM: drop it from the pickle and
    # load the model again on the first predict after unpickling.
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_generate"] = None
        return state

    def _prompt(self, text: str) -> str:
        if self.strategy == "zero_shot":
            return zero_shot_prompt(text, self.class_names)
        if self.strategy == "few_shot":
            return few_shot_prompt(text, self.examples, self.class_names)
        if self.strategy == "cot":
            return cot_prompt(text, self.class_names)
        hits = self.retriever.retrieve(text, k=self.k)
        docs = [f'"{d[: self.shot_chars]}" -> {self._display(lab)}' for d, lab, _ in hits]
        return rag_prompt(text, docs, self.class_names)

    def predict(self, texts: Sequence[str]) -> list[str]:
        if self._generate is None:
            self._generate = make_hf_generator(self.model_name)
        cot = self.strategy == "cot"
        preds, self.n_unparseable, self.last_outputs = [], 0, []
        for t in texts:
            out = self._generate(self._prompt(t[: self.max_chars]),
                                 max_new_tokens=100 if cot else 15)
            self.last_outputs.append(out)
            # Short answers: read the first line. CoT: scan everything, take the last mention.
            p = parse_label(out if cot else out.split("\n")[0], self.aliases, last=cot)
            if p is None:
                self.n_unparseable += 1
                p = self.majority
            preds.append(p)
        log.info("[%s] unparseable outputs: %d/%d", self.name, self.n_unparseable, len(texts))
        return preds
