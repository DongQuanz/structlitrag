#!/usr/bin/env python3
"""Preflight, execute, score, recover, or inspect Task 6 end-to-end ablations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.baseline import load_pricing_policy  # noqa: E402
from src.evaluation.end_to_end_ablation import (  # noqa: E402
    DEFAULT_BERTSCORE_CONFIG,
    DEFAULT_BERTSCORE_REFERENCES,
    DEFAULT_CASES,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PLAN,
    DEFAULT_PRIVATE_ROOT,
    DEFAULT_QUESTIONS,
    DEFAULT_RETRIEVAL_PLAN,
    DEFAULT_RETRIEVAL_ROOT,
    EndToEndAblationError,
    build_end_to_end_ablation_context,
    diagnose_end_to_end_ablation,
    end_to_end_ablation_preflight,
    end_to_end_ablation_status,
    execute_end_to_end_ablation,
    recover_end_to_end_ablation,
    score_end_to_end_ablation,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("preflight", "execute", "status", "diagnose", "recover", "score"),
    )
    parser.add_argument("--private-root", type=Path, default=ROOT / DEFAULT_PRIVATE_ROOT)
    parser.add_argument("--retrieval-root", type=Path, default=ROOT / DEFAULT_RETRIEVAL_ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT / DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--plan", type=Path, default=ROOT / DEFAULT_PLAN)
    parser.add_argument("--retrieval-plan", type=Path, default=ROOT / DEFAULT_RETRIEVAL_PLAN)
    parser.add_argument("--cases", type=Path, default=ROOT / DEFAULT_CASES)
    parser.add_argument("--questions", type=Path, default=ROOT / DEFAULT_QUESTIONS)
    parser.add_argument("--bertscore-config", type=Path, default=ROOT / DEFAULT_BERTSCORE_CONFIG)
    parser.add_argument(
        "--bertscore-references",
        type=Path,
        default=ROOT / DEFAULT_BERTSCORE_REFERENCES,
    )
    parser.add_argument("--pricing", type=Path)
    parser.add_argument("--authorize-provider-calls", action="store_true")
    parser.add_argument("--authorize-model-download", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--acknowledge-possible-charge", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "status":
        print(json.dumps(end_to_end_ablation_status(args.output_root), indent=2, sort_keys=True))
        return 0
    if args.command == "diagnose":
        print(json.dumps(diagnose_end_to_end_ablation(args.output_root), indent=2, sort_keys=True))
        return 0
    if args.command == "recover":
        try:
            result = recover_end_to_end_ablation(
                args.output_root,
                acknowledge_possible_charge=args.acknowledge_possible_charge,
            )
        except (EndToEndAblationError, OSError, PermissionError, RuntimeError, ValueError) as exc:
            print(f"Task 6 recovery failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.pricing is None:
        print("--pricing is required for Task 6 preflight, execute, and score", file=sys.stderr)
        return 2
    try:
        pricing = load_pricing_policy(args.pricing)
        context = build_end_to_end_ablation_context(
            repository_root=ROOT,
            private_root=args.private_root,
            retrieval_root=args.retrieval_root,
            output_root=args.output_root,
            plan_path=args.plan,
            retrieval_plan_path=args.retrieval_plan,
            cases_path=args.cases,
            questions_path=args.questions,
            pricing_policy=pricing,
        )
        if args.command == "preflight":
            result = end_to_end_ablation_preflight(context)
        elif args.command == "execute":
            result = execute_end_to_end_ablation(
                context,
                authorized=args.authorize_provider_calls,
            )
        else:
            if args.authorize_model_download == args.offline:
                raise EndToEndAblationError(
                    "choose exactly one of --authorize-model-download or --offline"
                )
            result = score_end_to_end_ablation(
                context,
                config_path=args.bertscore_config,
                references_path=args.bertscore_references,
                offline=args.offline,
            )
    except (EndToEndAblationError, OSError, PermissionError, RuntimeError, ValueError) as exc:
        print(f"Task 6 {args.command} failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
