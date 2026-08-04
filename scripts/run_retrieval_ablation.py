#!/usr/bin/env python3
"""Preflight, execute, or inspect the retrieval-only benchmark-v2 ablation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.retrieval_ablation import (  # noqa: E402
    DEFAULT_CASES,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PLAN,
    DEFAULT_PRIVATE_ROOT,
    DEFAULT_QUESTIONS,
    RetrievalAblationError,
    build_retrieval_ablation_context,
    execute_retrieval_ablation,
    retrieval_ablation_preflight,
    retrieval_ablation_status,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "execute", "status"))
    parser.add_argument("--private-root", type=Path, default=ROOT / DEFAULT_PRIVATE_ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT / DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--plan", type=Path, default=ROOT / DEFAULT_PLAN)
    parser.add_argument("--cases", type=Path, default=ROOT / DEFAULT_CASES)
    parser.add_argument("--questions", type=Path, default=ROOT / DEFAULT_QUESTIONS)
    parser.add_argument(
        "--authorize-model-downloads",
        action="store_true",
        help="allow Sentence Transformers model downloads when not cached",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="require both embedding models to exist in the local model cache",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "status":
        print(json.dumps(retrieval_ablation_status(args.output_root), indent=2, sort_keys=True))
        return 0
    try:
        context = build_retrieval_ablation_context(
            repository_root=ROOT,
            private_root=args.private_root,
            output_root=args.output_root,
            plan_path=args.plan,
            cases_path=args.cases,
            questions_path=args.questions,
        )
        if args.command == "preflight":
            print(json.dumps(retrieval_ablation_preflight(context), indent=2, sort_keys=True))
            return 0
        if args.authorize_model_downloads == args.offline:
            raise RetrievalAblationError(
                "choose exactly one of --authorize-model-downloads or --offline"
            )
        result = execute_retrieval_ablation(context, offline=args.offline)
    except (RetrievalAblationError, OSError, ValueError) as exc:
        print(f"Retrieval ablation {args.command} failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
