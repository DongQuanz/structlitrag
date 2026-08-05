"""CLI entry point for dimension-aware synthesis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from src.application.orchestrator import run_dimension
from src.application.progress import ProgressEvent
from src.retrieval.retriever import VALID_DIMENSIONS

DEFAULT_INDEX_DIR = "data/index"
DEFAULT_CHUNKS_PATH = "data/chunks/chunks.json"
DEFAULT_OUTPUT_DIR = "data/synthesis"


def _configure_console_output() -> None:
    """Keep CLI output printable when a Windows console uses a legacy encoding."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(errors="backslashreplace")


def _output_path(output_dir: str, topic: str, dimension: str) -> Path:
    safe_topic = "_".join(topic.strip().split())
    return Path(output_dir) / f"{safe_topic}_{dimension}.json"


def _count_papers(chunks: list[dict[str, Any]]) -> int:
    return len({chunk.get("paper_id") for chunk in chunks if chunk.get("paper_id")})


def _print_progress(event: ProgressEvent) -> None:
    if event.state == "started":
        labels = {
            "retrieval": (f"\n[1/3] Retrieving chunks for dimension '{event.dimension}'..."),
            "extraction": "\n[2/3] Extracting per-paper summaries (Claude Haiku)...",
            "synthesis": "\n[3/3] Synthesizing cross-paper paragraph (Claude Sonnet)...",
        }
        label = labels.get(event.stage)
        if label is not None:
            print(label)
    elif event.stage == "retrieval" and event.state == "completed":
        print(f"      Retrieved {event.item_count or 0} chunks.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="StructLitRAG - Dimension Query")
    parser.add_argument(
        "--topic",
        required=True,
        help="Research topic, e.g. 'vision transformer'",
    )
    parser.add_argument(
        "--dimension",
        required=True,
        choices=VALID_DIMENSIONS,
        help=f"One of: {VALID_DIMENSIONS}",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Chunks per dimension (default: 5)",
    )
    parser.add_argument(
        "--index-dir",
        default=DEFAULT_INDEX_DIR,
        help=f"FAISS index directory (default: {DEFAULT_INDEX_DIR})",
    )
    parser.add_argument(
        "--chunks",
        default=DEFAULT_CHUNKS_PATH,
        help=f"Chunks JSON path (default: {DEFAULT_CHUNKS_PATH})",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save output JSON (default: {DEFAULT_OUTPUT_DIR})",
    )
    return parser.parse_args()


def main() -> None:
    _configure_console_output()
    args = parse_args()

    result = run_dimension(
        topic=args.topic,
        dimension=args.dimension,
        index_dir=args.index_dir,
        chunks_path=args.chunks,
        top_k=args.top_k,
        progress_callback=_print_progress,
    )
    synthesis = result["synthesis"]

    if result["status"] in {"degraded", "failed"}:
        reason = result["fallback_reason"] or "unspecified_synthesis_failure"
        print(
            f"WARNING: synthesis result is {result['status']} ({reason}); "
            "the normal 150-200-word synthesis contract was not satisfied.",
            file=sys.stderr,
        )

    print("\n" + "=" * 60)
    print(f"SYNTHESIS - {args.dimension.upper()} | Topic: {args.topic}")
    print("=" * 60)
    print(synthesis)
    print("=" * 60)

    out_file = _output_path(args.output_dir, args.topic, args.dimension)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with out_file.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    print(f"\nSaved -> {out_file}")


if __name__ == "__main__":
    main()
