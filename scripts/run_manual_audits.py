#!/usr/bin/env python3
"""Prepare, review, summarize, or inspect frozen benchmark manual audits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.manual_audit import (  # noqa: E402
    DEFAULT_BASELINE_ROOT,
    DEFAULT_CASES,
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PRIVATE_ROOT,
    DEFAULT_QUESTIONS,
    ManualAuditError,
    build_manual_audit_context,
    manual_audit_preflight,
    manual_audit_status,
    pending_audit_units,
    prepare_manual_audit,
    record_manual_decision,
    summarize_manual_audits,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("preflight", "prepare", "review", "status", "summarize"),
    )
    parser.add_argument("--baseline-root", type=Path, default=ROOT / DEFAULT_BASELINE_ROOT)
    parser.add_argument("--private-root", type=Path, default=ROOT / DEFAULT_PRIVATE_ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT / DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--config", type=Path, default=ROOT / DEFAULT_CONFIG)
    parser.add_argument("--cases", type=Path, default=ROOT / DEFAULT_CASES)
    parser.add_argument("--questions", type=Path, default=ROOT / DEFAULT_QUESTIONS)
    parser.add_argument("--annotator-id")
    parser.add_argument(
        "--seed",
        help="optional private hexadecimal randomization seed; generated locally when omitted",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="maximum pending units to review in this session; 0 means no limit",
    )
    return parser


def _context(args: argparse.Namespace):
    return build_manual_audit_context(
        repository_root=ROOT,
        baseline_root=args.baseline_root,
        private_root=args.private_root,
        output_root=args.output_root,
        config_path=args.config,
        cases_path=args.cases,
        questions_path=args.questions,
    )


def _print_unit(unit: dict[str, object], index: int, total: int) -> None:
    print("\n" + "=" * 88)
    print(
        f"[{index}/{total}] {unit['blind_id']} | {unit['audit_kind']} | "
        f"{unit['criterion_id']} | {unit['dimension']}"
    )
    print("-" * 88)
    print("CANDIDATE")
    print(str(unit["candidate"]))
    evidence = unit.get("evidence", [])
    if evidence:
        print("\nEVIDENCE")
        for number, value in enumerate(evidence, 1):
            if not isinstance(value, dict):
                continue
            print(
                f"\n[{number}] paper={value.get('paper_id')} "
                f"chunk={value.get('chunk_id')}"
            )
            print(str(value.get("text", "")))
    else:
        print("\nEVIDENCE: not applicable for this rubric item")


def _review(args: argparse.Namespace) -> dict[str, object]:
    pending = list(pending_audit_units(args.output_root))
    if not pending:
        return manual_audit_status(args.output_root)
    limit = len(pending) if args.limit <= 0 else min(args.limit, len(pending))
    processed = 0
    for index, unit in enumerate(pending[:limit], 1):
        _print_unit(unit, index, limit)
        kind = str(unit["audit_kind"])
        if kind == "human_rubric":
            print("\nChoose: [s]trong, [a]dequate, [w]eak, [u]njudged, [q]uit")
            choice = input("> ").strip().lower()
            if choice == "q":
                break
            if choice == "s":
                judgment, label, reason = "pass", "strong", None
            elif choice == "a":
                judgment, label, reason = "pass", "adequate", None
            elif choice == "w":
                judgment, label, reason = "fail", "weak", None
            elif choice == "u":
                judgment, label = "unjudged", "unjudged"
                reason = input("Stable reason code [annotator_skipped]: ").strip()
                reason = reason or "annotator_skipped"
            else:
                print("Invalid choice; leaving this item pending.")
                continue
        else:
            print("\nChoose: [p]ass, [f]ail, [u]njudged, [q]uit")
            choice = input("> ").strip().lower()
            if choice == "q":
                break
            if choice == "p":
                judgment, label, reason = "pass", None, None
            elif choice == "f":
                judgment, label, reason = "fail", None, None
            elif choice == "u":
                judgment, label = "unjudged", None
                reason = input("Stable reason code [annotator_skipped]: ").strip()
                reason = reason or "annotator_skipped"
            else:
                print("Invalid choice; leaving this item pending.")
                continue
        record_manual_decision(
            args.output_root,
            blind_id=str(unit["blind_id"]),
            judgment=judgment,
            rubric_label=label,
            reason_code=reason,
        )
        processed += 1
    result = dict(manual_audit_status(args.output_root))
    result["processed_this_session"] = processed
    return result


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.command == "status":
            result = manual_audit_status(args.output_root)
        elif args.command == "review":
            result = _review(args)
        elif args.command == "summarize":
            result = summarize_manual_audits(args.output_root)
        else:
            context = _context(args)
            if args.command == "preflight":
                result = manual_audit_preflight(context)
            else:
                if not args.annotator_id:
                    raise ManualAuditError("prepare requires --annotator-id")
                result = prepare_manual_audit(
                    context,
                    annotator_id=args.annotator_id,
                    seed_hex=args.seed,
                )
    except (ManualAuditError, OSError, ValueError) as exc:
        print(f"Manual audit {args.command} failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
