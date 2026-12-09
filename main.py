"""Start the demo API with every model loaded and warmed up.

    python main.py                    # all 11 models, http://127.0.0.1:8000/docs
    python main.py --no-llm           # skip the 4 LLM strategies (saves ~1 GB RAM)
    python main.py --export-missing   # train and save any model not exported yet first
    python main.py --port 9000 --host 0.0.0.0

Runs from a source checkout: no install needed. Models come from artifacts/serve/
(written by `jira-nlp export`). Before the server opens, each model answers one
example issue, so the first real request is as fast as the rest.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from jira_nlp.config import Config  # noqa: E402
from jira_nlp.data.clean import build_text  # noqa: E402
from jira_nlp.models.registry import ALL_MODELS, LLM_MODELS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--artifacts", default="artifacts/serve")
    parser.add_argument("--no-llm", action="store_true", help="do not load the LLM strategies")
    parser.add_argument("--export-missing", action="store_true",
                        help="train and save models that are not exported yet "
                             "(DistilBERT takes ~20 min on a laptop GPU)")
    args = parser.parse_args()

    try:
        import uvicorn

        from jira_nlp.serve.app import EXAMPLE_ISSUE, create_app
    except ImportError:
        print("The API needs FastAPI and uvicorn: pip install fastapi uvicorn", file=sys.stderr)
        return 2

    cfg = Config()
    artifacts = cfg.resolve(args.artifacts)
    wanted = [m for m in ALL_MODELS if not (args.no_llm and m in LLM_MODELS)]
    missing = [m for m in wanted if not (artifacts / m / "model.pkl").is_file()]
    if missing and args.export_missing:
        from jira_nlp.serve.export import export_models

        print(f"Exporting {len(missing)} missing model(s): {', '.join(missing)}")
        export_models(missing, cfg, out_dir=artifacts)
        missing = []
    if missing:
        print(f"Not exported, their endpoints will answer 503: {', '.join(missing)}\n"
              f"  Export them with: python main.py --export-missing")

    app = create_app(artifacts, cfg=cfg)
    store = app.state.store
    text = build_text(EXAMPLE_ISSUE["summary"], EXAMPLE_ISSUE["description"])
    print(f"Loading {len(wanted) - len(missing)} model(s)...")
    for name in wanted:
        if name in missing:
            continue
        t0 = time.perf_counter()
        pred = store.predict(name, text, top_k=1)   # load + one warm-up prediction
        print(f"  {name:<15} ready in {time.perf_counter() - t0:5.1f}s  "
              f"(example issue -> {pred.component})")

    print(f"\nAPI docs: http://{args.host}:{args.port}/docs")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
