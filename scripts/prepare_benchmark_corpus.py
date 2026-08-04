#!/usr/bin/env python3
"""Prepare, reacquire, or validate the private exact-five benchmark corpus/index."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation import BenchmarkSuiteV2  # noqa: E402
from src.evaluation.corpus_acquisition import (  # noqa: E402
    BenchmarkCorpusAcquisitionError,
    acquire_benchmark_corpus,
)
from src.evaluation.corpus_readiness import (  # noqa: E402
    BenchmarkCorpusPreparationError,
    DEFAULT_CREATED_AT,
    DirectoryArtifactReader,
    PreparedBenchmarkCorpus,
    ZipArtifactReader,
    compare_benchmark_readiness_authority,
    prepare_benchmark_corpus,
    validate_benchmark_readiness_receipt,
    validate_prepared_benchmark_corpus,
)

DEFAULT_CASES = ROOT / "benchmark" / "cases_v2.json"
DEFAULT_QUESTIONS = ROOT / "benchmark" / "questions_v2.json"
DEFAULT_PRIVATE_ROOT = ROOT / "data" / "evaluation" / "benchmark-v2"
DEFAULT_RECEIPT = ROOT / "artifacts" / "evaluation" / "benchmark-v2-corpus-readiness.json"
DEFAULT_APP_CACHE = ROOT / "data" / "cache" / "topic-workspaces" / "pdf-cache"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source-root", type=Path)
    source.add_argument("--source-zip", type=Path)
    source.add_argument(
        "--from-app-cache",
        nargs="?",
        type=Path,
        const=DEFAULT_APP_CACHE,
        metavar="PATH",
        help=(
            "rebuild from PDFs already downloaded by the web app; the default is "
            "data/cache/topic-workspaces/pdf-cache"
        ),
    )
    source.add_argument(
        "--download-arxiv",
        action="store_true",
        help="download the five exact versioned PDFs from arXiv and rebuild locally",
    )
    parser.add_argument("--zip-prefix", default="")
    parser.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE_ROOT)
    parser.add_argument(
        "--receipt",
        type=Path,
        default=DEFAULT_RECEIPT,
        help="tracked content-free readiness authority; this file is validated, never overwritten",
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--created-at", default=DEFAULT_CREATED_AT)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def _require_tracked_receipt(
    *,
    suite: BenchmarkSuiteV2,
    prepared: PreparedBenchmarkCorpus,
    path: Path,
) -> dict[str, object]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BenchmarkCorpusPreparationError(
            "tracked benchmark readiness receipt is unavailable or invalid"
        ) from exc
    if not isinstance(raw, dict):
        raise BenchmarkCorpusPreparationError(
            "tracked benchmark readiness receipt must contain an object"
        )
    expected = validate_benchmark_readiness_receipt(suite=suite, value=raw)
    comparison = compare_benchmark_readiness_authority(
        suite=suite,
        prepared=prepared.receipt,
        tracked=expected,
    )
    comparison_path = prepared.private_root / "authority-comparison.json"
    comparison_path.write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return dict(comparison)


def main() -> int:
    args = _parser().parse_args()
    try:
        suite = BenchmarkSuiteV2.from_paths(args.cases, args.questions)
        selected_sources = sum(
            value is not None and value is not False
            for value in (
                args.source_root,
                args.source_zip,
                args.from_app_cache,
                args.download_arxiv,
            )
        )
        if args.validate_only:
            if selected_sources:
                raise BenchmarkCorpusPreparationError(
                    "--validate-only cannot be combined with a preparation source"
                )
            prepared = validate_prepared_benchmark_corpus(
                suite=suite,
                private_root=args.private_root,
            )
        elif args.from_app_cache is not None or args.download_arxiv:
            prepared = acquire_benchmark_corpus(
                suite=suite,
                private_root=args.private_root,
                receipt_path=None,
                created_at=args.created_at,
                application_cache=args.from_app_cache,
                download=args.download_arxiv,
                progress=not args.no_progress,
            )
        else:
            if args.source_root is None and args.source_zip is None:
                raise BenchmarkCorpusPreparationError(
                    "choose --download-arxiv, --from-app-cache, --source-root, or --source-zip"
                )
            reader = (
                DirectoryArtifactReader(args.source_root)
                if args.source_root is not None
                else ZipArtifactReader(args.source_zip, args.zip_prefix)
            )
            prepared = prepare_benchmark_corpus(
                suite=suite,
                reader=reader,
                private_root=args.private_root,
                receipt_path=None,
                created_at=args.created_at,
            )
        comparison = _require_tracked_receipt(
            suite=suite, prepared=prepared, path=args.receipt
        )
    except (BenchmarkCorpusAcquisitionError, BenchmarkCorpusPreparationError) as exc:
        print(f"Benchmark corpus preparation failed: {exc}", file=sys.stderr)
        return 2
    summary = {
        "readiness_id": prepared.receipt["readiness_id"],
        "suite_id": prepared.receipt["suite_id"],
        "paper_set_id": prepared.receipt["paper_set_id"],
        "corpus_id": prepared.corpus_manifest.corpus_id,
        "index_id": prepared.index_manifest.index_id,
        "paper_count": len(prepared.corpus_manifest.papers),
        "chunk_count": prepared.index_manifest.chunk_count,
        "execution_ready": prepared.receipt["validation"]["execution_ready"],
        "private_root": str(prepared.private_root),
        "tracked_authority": comparison,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
