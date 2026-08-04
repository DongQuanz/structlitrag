#!/usr/bin/env python3
"""Preflight, execute, recover, or inspect the frozen benchmark-v2 baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.baseline import (  # noqa: E402
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PRIVATE_ROOT,
    baseline_preflight,
    build_frozen_baseline_context,
    diagnose_baseline_output,
    execute_frozen_baseline,
    load_pricing_policy,
    reconcile_retained_baseline_output,
    recover_failed_baseline_output,
    terminal_summary,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("preflight", "execute", "reconcile", "status", "diagnose", "recover"),
    )
    parser.add_argument("--private-root", type=Path, default=ROOT / DEFAULT_PRIVATE_ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT / DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--pricing", type=Path)
    parser.add_argument("--authorize-provider-calls", action="store_true")
    parser.add_argument("--acknowledge-possible-charge", action="store_true")
    return parser


def _terminal_records(output_root: Path):
    from src.evaluation.runner import TerminalRecord

    return tuple(
        TerminalRecord.from_json(path.read_bytes())
        for path in sorted(output_root.glob("runner-terminal-*.json"))
    )


def _expected_item_count(output_root: Path) -> int | None:
    plan_path = output_root / "runner-plan.json"
    if not plan_path.is_file():
        return None
    value = json.loads(plan_path.read_text(encoding="utf-8"))
    items = value.get("items") if isinstance(value, dict) else None
    return len(items) if isinstance(items, list) else None


def main() -> int:
    args = _parser().parse_args()
    if args.command == "status":
        print(
            json.dumps(
                terminal_summary(
                    _terminal_records(args.output_root),
                    expected_item_count=_expected_item_count(args.output_root),
                ),
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "diagnose":
        print(json.dumps(diagnose_baseline_output(args.output_root), indent=2, sort_keys=True))
        return 0
    if args.command == "recover":
        try:
            result = recover_failed_baseline_output(
                args.output_root,
                acknowledge_possible_charge=args.acknowledge_possible_charge,
            )
        except (OSError, PermissionError, RuntimeError, ValueError) as exc:
            print(f"Baseline recovery failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.pricing is None:
        print("--pricing is required for preflight, reconcile, and execute", file=sys.stderr)
        return 2
    try:
        pricing = load_pricing_policy(args.pricing)
        context = build_frozen_baseline_context(
            repository_root=ROOT,
            private_root=args.private_root,
            output_root=args.output_root,
            pricing_policy=pricing,
        )
        if args.command == "preflight":
            print(json.dumps(baseline_preflight(context), indent=2, sort_keys=True))
            return 0
        if args.command == "reconcile":
            records = reconcile_retained_baseline_output(context)
            print(
                json.dumps(
                    terminal_summary(
                        records,
                        expected_item_count=len(context.plan.items),
                    ),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        records = execute_frozen_baseline(
            context,
            authorized=args.authorize_provider_calls,
        )
    except (OSError, PermissionError, RuntimeError, ValueError) as exc:
        print(f"Baseline {args.command} failed: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            terminal_summary(
                records,
                expected_item_count=len(context.plan.items),
            ),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
