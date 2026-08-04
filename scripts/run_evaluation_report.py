#!/usr/bin/env python3
"""Preflight, generate, or inspect the consolidated Tasks 1-7 evaluation report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.reporting import (  # noqa: E402
    DEFAULT_BASELINE_ROOT,
    DEFAULT_BERTSCORE_ROOT,
    DEFAULT_CASES,
    DEFAULT_END_TO_END_ROOT,
    DEFAULT_MANUAL_ROOT,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PRIVATE_ROOT,
    DEFAULT_QUESTIONS,
    DEFAULT_RETRIEVAL_ROOT,
    EvaluationReportError,
    build_evaluation_report_context,
    evaluation_report_preflight,
    evaluation_report_status,
    generate_evaluation_report,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "generate", "status"))
    parser.add_argument("--private-root", type=Path, default=ROOT / DEFAULT_PRIVATE_ROOT)
    parser.add_argument("--baseline-root", type=Path, default=ROOT / DEFAULT_BASELINE_ROOT)
    parser.add_argument("--bertscore-root", type=Path, default=ROOT / DEFAULT_BERTSCORE_ROOT)
    parser.add_argument("--manual-root", type=Path, default=ROOT / DEFAULT_MANUAL_ROOT)
    parser.add_argument("--retrieval-root", type=Path, default=ROOT / DEFAULT_RETRIEVAL_ROOT)
    parser.add_argument("--end-to-end-root", type=Path, default=ROOT / DEFAULT_END_TO_END_ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT / DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--cases", type=Path, default=ROOT / DEFAULT_CASES)
    parser.add_argument("--questions", type=Path, default=ROOT / DEFAULT_QUESTIONS)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "status":
        print(json.dumps(evaluation_report_status(args.output_root), indent=2, sort_keys=True))
        return 0

    context = build_evaluation_report_context(
        repository_root=ROOT,
        private_root=args.private_root,
        baseline_root=args.baseline_root,
        bertscore_root=args.bertscore_root,
        manual_root=args.manual_root,
        retrieval_root=args.retrieval_root,
        end_to_end_root=args.end_to_end_root,
        output_root=args.output_root,
        cases_path=args.cases,
        questions_path=args.questions,
    )
    try:
        if args.command == "preflight":
            result = evaluation_report_preflight(context)
        else:
            result = generate_evaluation_report(context)
    except (EvaluationReportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Evaluation report {args.command} failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
