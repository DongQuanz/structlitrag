#!/usr/bin/env python3
"""Preflight, execute, resume, or inspect the frozen benchmark-v2 baseline."""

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
    execute_frozen_baseline,
    load_pricing_policy,
    terminal_summary,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "execute", "status"))
    parser.add_argument("--private-root", type=Path, default=ROOT / DEFAULT_PRIVATE_ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT / DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--pricing", type=Path, required=True)
    parser.add_argument("--authorize-provider-calls", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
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
    if args.command == "execute":
        records = execute_frozen_baseline(
            context,
            authorized=args.authorize_provider_calls,
        )
        print(json.dumps(terminal_summary(records), indent=2, sort_keys=True))
        return 0

    terminals = []
    for path in sorted(args.output_root.glob("runner-terminal-*.json")):
        from src.evaluation.runner import TerminalRecord

        terminals.append(TerminalRecord.from_json(path.read_bytes()))
    print(json.dumps(terminal_summary(tuple(terminals)), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
