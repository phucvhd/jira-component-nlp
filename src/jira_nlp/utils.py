"""Small cross-cutting helpers: seeding, logging, timing."""
from __future__ import annotations

import logging
import os
import random
import time
from contextlib import contextmanager

import numpy as np

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str = "jira_nlp") -> logging.Logger:
    """Return a configured logger, attaching a stream handler exactly once."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def set_seed(seed: int = 42) -> None:
    """Seed every RNG we rely on, so a run is reproducible.

    Torch is seeded only if it is importable, keeping the sklearn-only models
    usable without a torch install.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


@contextmanager
def timer(label: str, logger: logging.Logger | None = None):
    """Context manager that logs how long a block took."""
    log = logger or get_logger()
    start = time.perf_counter()
    yield
    log.info("%s took %.2fs", label, time.perf_counter() - start)
