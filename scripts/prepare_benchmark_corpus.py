#!/usr/bin/env python3
"""Prepare or validate the private exact-five review benchmark corpus/index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluation import BenchmarkSuiteV2
from src.evaluation.corpus_readiness import (
    DEFAULT_CREATED_AT,
    DirectoryArtifactReader,
    ZipArtifactReader,
    prepare_benchmark_corpus,
    validate_prepared_benchmark_corpus,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = ROOT / "benchmark" / "cases_v2.json"
DEFAULT_QUESTIONS = ROOT / "benchmark" / "questions_v2.json"
DEFAULT_PRIVATE_ROOT = ROOT / "data" / "evaluation" / "benchmark-v2"
DEFAULT_RECEIPT = ROOT / "artifacts" / "evaluation" / "benchmark-v2-corpus-readiness.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare the local-only exact-five benchmark corpus/index from an existing "
            "StructLitRAG runtime directory or owner-provided archive."
        )
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source-root", type=Path)
    source.add_argument("--source-zip", type=Path)
    parser.add_argument("--zip-prefix", default="")
    parser.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE_ROOT)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--created-at", default=DEFAULT_CREATED_AT)
    parser.add_argument("--validate-only", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    suite = BenchmarkSuiteV2.from_paths(args.cases, args.questions)
    if args.validate_only:
        prepared = validate_prepared_benchmark_corpus(
            suite=suite,
            private_root=args.private_root,
        )
    else:
        if args.source_root is None and args.source_zip is None:
            raise SystemExit("one of --source-root or --source-zip is required")
        reader = (
            DirectoryArtifactReader(args.source_root)
            if args.source_root is not None
            else ZipArtifactReader(args.source_zip, args.zip_prefix)
        )
        prepared = prepare_benchmark_corpus(
            suite=suite,
            reader=reader,
            private_root=args.private_root,
            receipt_path=args.receipt,
            created_at=args.created_at,
        )
    summary = {
        "readiness_id": prepared.receipt["readiness_id"],
        "suite_id": prepared.receipt["suite_id"],
        "paper_set_id": prepared.receipt["paper_set_id"],
        "corpus_id": prepared.corpus_manifest.corpus_id,
        "index_id": prepared.index_manifest.index_id,
        "paper_count": len(prepared.corpus_manifest.papers),
        "chunk_count": prepared.index_manifest.chunk_count,
        "execution_ready": prepared.receipt["validation"]["execution_ready"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
