#!/usr/bin/env python3
"""Preflight, execute, or inspect stratified multi-reference BERTScore evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.bertscore_eval import (  # noqa: E402
    DEFAULT_BASELINE_ROOT,
    DEFAULT_CASES,
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_QUESTIONS,
    DEFAULT_REFERENCES,
    BertScoreEvaluationError,
    bertscore_preflight,
    bertscore_status,
    build_bertscore_context,
    execute_bertscore,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "execute", "status"))
    parser.add_argument("--baseline-root", type=Path, default=ROOT / DEFAULT_BASELINE_ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT / DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--config", type=Path, default=ROOT / DEFAULT_CONFIG)
    parser.add_argument("--cases", type=Path, default=ROOT / DEFAULT_CASES)
    parser.add_argument("--questions", type=Path, default=ROOT / DEFAULT_QUESTIONS)
    parser.add_argument("--references", type=Path, default=ROOT / DEFAULT_REFERENCES)
    parser.add_argument(
        "--authorize-model-download",
        action="store_true",
        help="allow Hugging Face model download when the pinned model is not cached",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="require the BERTScore model to be available in the local Hugging Face cache",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "status":
        print(json.dumps(bertscore_status(args.output_root), indent=2, sort_keys=True))
        return 0
    try:
        context = build_bertscore_context(
            repository_root=ROOT,
            baseline_root=args.baseline_root,
            output_root=args.output_root,
            config_path=args.config,
            cases_path=args.cases,
            questions_path=args.questions,
            references_path=args.references,
        )
        if args.command == "preflight":
            print(json.dumps(bertscore_preflight(context), indent=2, sort_keys=True))
            return 0
        if args.authorize_model_download == args.offline:
            raise BertScoreEvaluationError(
                "choose exactly one of --authorize-model-download or --offline"
            )
        result = execute_bertscore(context, offline=args.offline)
    except BertScoreEvaluationError as exc:
        print(f"BERTScore {args.command} failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
