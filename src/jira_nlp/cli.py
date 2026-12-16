"""Command-line entry point: ``jira-nlp <command>``.

Commands
--------
clean     Clean raw JIRA JSONL into the model-ready dataset.
fetch     Collect raw issues from the Apache JIRA REST API.
train     Train and evaluate a single model on the shared split.
compare   Train several models and write a comparison table + chart.
export    Train models on the shared split and save them for the API.
serve     Start the HTTP API (one POST /predict/<model> endpoint per model).
subgroup  Subgroup gaps and the project mask for exported models (Lab 7).
models    List the available models.
"""
from __future__ import annotations

import argparse
import sys

from jira_nlp.config import Config
from jira_nlp.models.registry import ALL_MODELS, LIGHT_MODELS, LLM_MODELS

# Named groups accepted by `compare --models`. "all" leaves out the LLM
# strategies: they need --eval-limit, or they make one generate() call per test row.
MODEL_GROUPS = {
    "light": LIGHT_MODELS,
    "llm": LLM_MODELS,
    "all": [m for m in ALL_MODELS if m not in LLM_MODELS],
}
from jira_nlp.utils import get_logger

log = get_logger("jira_nlp.cli")


def _load_cfg(args) -> Config:
    return Config.load(args.config) if getattr(args, "config", None) else Config()


def cmd_clean(args) -> int:
    from jira_nlp.data.clean import clean_dataset

    stats = clean_dataset(
        src=args.src, out_jsonl=args.out, out_csv=args.csv,
        top_n=args.top_n, max_desc_chars=args.max_desc_chars,
    )
    print(f"Kept {stats['kept']} rows, dropped {stats['dropped']}.")
    print("Label distribution:")
    for name, c in stats["label_distribution"].items():
        print(f"  {c:6d}  {name}")
    print("Project distribution:", stats["project_distribution"])
    return 0


def cmd_fetch(args) -> int:
    from jira_nlp.data.fetch import fetch

    fetch(args.projects, args.start, args.end, out_dir=args.out, dry_run=args.dry_run)
    return 0


def cmd_train(args) -> int:
    from jira_nlp.pipeline import compare

    cfg = _load_cfg(args)
    table = compare([args.model], cfg, use_sample=args.sample,
                    reports_dir=args.reports if args.save else None,
                    eval_limit=args.eval_limit, seeds=args.seeds)
    print(table.to_string(index=False))
    return 0


def _expand_models(requested: list[str] | None) -> list[str] | None:
    """Expand group names; print an error and return None if a name is unknown."""
    names: list[str] = []
    for n in requested or ["light"]:
        names.extend(m for m in MODEL_GROUPS.get(n, [n]) if m not in names)
    unknown = [n for n in names if n not in ALL_MODELS]
    if unknown:
        print(f"Unknown model(s): {', '.join(unknown)}. Run `jira-nlp models`.", file=sys.stderr)
        return None
    return names


def cmd_compare(args) -> int:
    from jira_nlp.pipeline import compare

    cfg = _load_cfg(args)
    names = _expand_models(args.models)
    if names is None:
        return 2
    llm = [n for n in names if n in LLM_MODELS]
    if llm and args.eval_limit is None:
        log.warning("LLM models %s run one generate() call per test row; "
                    "consider --eval-limit 100.", llm)
    table = compare(names, cfg, use_sample=args.sample,
                    reports_dir=args.reports if args.save else None,
                    eval_limit=args.eval_limit, seeds=args.seeds)
    print(table.to_string(index=False))
    return 0


def cmd_export(args) -> int:
    from jira_nlp.serve.export import export_models

    names = _expand_models(args.models)
    if names is None:
        return 2
    for meta in export_models(names, _load_cfg(args), out_dir=args.out,
                              use_sample=args.sample, score_test=not args.no_score):
        test = meta.get("test")
        score = (f"acc={test['accuracy']:.3f}  macro-F1={test['macro_f1']:.3f}"
                 if test else "not scored")
        print(f"  {meta['model']:<15} {meta['train_seconds']:>7.1f}s  {score}")
    print(f"Saved to {args.out}/. Start the API with: jira-nlp serve --artifacts {args.out}")
    return 0


def cmd_serve(args) -> int:
    try:
        import uvicorn
        from jira_nlp.serve.app import create_app
    except ImportError:
        print("The API needs FastAPI and uvicorn: pip install -e '.[serve]'", file=sys.stderr)
        return 2
    app = create_app(args.artifacts, preload=args.preload, cfg=_load_cfg(args))
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def cmd_subgroup(args) -> int:
    from jira_nlp.evaluation.subgroup import run_subgroup_check

    table = run_subgroup_check(args.models, _load_cfg(args), args.artifacts,
                               out_dir=args.reports)
    cols = ["Model", "Variant", "Accuracy", "Macro-F1", "Gap project",
            "Cross-project other", "Gap length"]
    print(table[cols].round(3).to_string(index=False))
    return 0


def cmd_models(args) -> int:
    print("Available models:")
    for name in ALL_MODELS:
        tag = ("light" if name in LIGHT_MODELS
               else "LLM, use --eval-limit" if name in LLM_MODELS
               else "glove file" if name == "glove_logreg"
               else "heavy: torch/transformers")
        print(f"  {name:<15} {tag}")
    print("Groups for `compare --models`: " + ", ".join(MODEL_GROUPS))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="jira-nlp", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    pc = sub.add_parser("clean", help="clean raw JIRA JSONL into model-ready rows")
    pc.add_argument("--src", required=True, help="raw jira_issues_all.jsonl")
    pc.add_argument("--out", default="data/processed/jira_clean.jsonl")
    pc.add_argument("--csv", default=None, help="also write a CSV to this path")
    pc.add_argument("--top-n", type=int, default=15)
    pc.add_argument("--max-desc-chars", type=int, default=1500)
    pc.set_defaults(func=cmd_clean)

    pf = sub.add_parser("fetch", help="collect raw issues from Apache JIRA")
    pf.add_argument("--projects", nargs="+", required=True)
    pf.add_argument("--start", required=True, help="YYYY-MM inclusive")
    pf.add_argument("--end", required=True, help="YYYY-MM inclusive")
    pf.add_argument("--out", default="data/raw")
    pf.add_argument("--dry-run", action="store_true")
    pf.set_defaults(func=cmd_fetch)

    pt = sub.add_parser("train", help="train and evaluate one model")
    pt.add_argument("--model", required=True, choices=ALL_MODELS)
    pt.add_argument("--config", default=None)
    pt.add_argument("--sample", action="store_true", help="use the small committed sample")
    pt.add_argument("--save", action="store_true", help="write results to --reports")
    pt.add_argument("--reports", default="reports")
    pt.add_argument("--eval-limit", type=int, default=None,
                    help="evaluate on a seeded random subset of N test rows")
    pt.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="repeat a stochastic model once per seed; report mean and SD")
    pt.set_defaults(func=cmd_train)

    pcmp = sub.add_parser("compare", help="compare several models on the shared split")
    pcmp.add_argument("--models", nargs="+", default=None,
                      help="model names and/or groups: light, llm, all (default: light)")
    pcmp.add_argument("--config", default=None)
    pcmp.add_argument("--sample", action="store_true")
    pcmp.add_argument("--save", action="store_true")
    pcmp.add_argument("--reports", default="reports")
    pcmp.add_argument("--eval-limit", type=int, default=None,
                      help="evaluate on a seeded random subset of N test rows")
    pcmp.add_argument("--seeds", type=int, nargs="+", default=None,
                      help="repeat stochastic models once per seed; report mean and SD "
                           "(deterministic models and DistilBERT run once)")
    pcmp.set_defaults(func=cmd_compare)

    pe = sub.add_parser("export", help="train models and save them for the API")
    pe.add_argument("--models", nargs="+", default=None,
                    help="model names and/or groups: light, llm, all (default: light)")
    pe.add_argument("--out", default="artifacts/serve")
    pe.add_argument("--config", default=None)
    pe.add_argument("--sample", action="store_true", help="train on the small committed sample")
    pe.add_argument("--no-score", action="store_true",
                    help="skip scoring each model on the test split")
    pe.set_defaults(func=cmd_export)

    ps = sub.add_parser("serve", help="start the HTTP API")
    ps.add_argument("--artifacts", default="artifacts/serve", help="directory from `export`")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8000)
    ps.add_argument("--config", default=None)
    ps.add_argument("--preload", action="store_true",
                    help="load every exported non-LLM model at startup")
    ps.set_defaults(func=cmd_serve)

    pg = sub.add_parser("subgroup", help="subgroup gaps and project mask (Lab 7)")
    pg.add_argument("--models", nargs="+",
                    default=["tfidf_logreg", "feedforward", "glove_logreg",
                             "lstm", "transformer", "distilbert"],
                    help="exported models with class scores (tfidf_knn is left out: "
                         "argmax over its 3 votes breaks ties differently from predict)")
    pg.add_argument("--artifacts", default="artifacts/serve", help="directory from `export`")
    pg.add_argument("--reports", default="reports/subgroup")
    pg.add_argument("--config", default=None)
    pg.set_defaults(func=cmd_subgroup)

    pm = sub.add_parser("models", help="list available models")
    pm.set_defaults(func=cmd_models)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
