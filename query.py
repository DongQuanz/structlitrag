"""CLI entry point for Sprint 2 dimension-aware synthesis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from src.application.provenance import PROVENANCE_AVAILABLE, build_retrieval_snapshot
from src.retrieval.retriever import VALID_DIMENSIONS, retrieve
from src.synthesis.synthesizer import extract_per_paper, synthesize_dimension

DEFAULT_INDEX_DIR = "data/index"
DEFAULT_CHUNKS_PATH = "data/chunks/chunks.json"
DEFAULT_OUTPUT_DIR = "data/synthesis"


def _output_path(output_dir: str, topic: str, dimension: str) -> Path:
    safe_topic = "_".join(topic.strip().split())
    return Path(output_dir) / f"{safe_topic}_{dimension}.json"


def _count_papers(chunks: list[dict[str, Any]]) -> int:
    return len({chunk.get("paper_id") for chunk in chunks if chunk.get("paper_id")})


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
    args = parse_args()

    print(f"\n[1/3] Retrieving top-{args.top_k} chunks for dimension '{args.dimension}'...")
    chunks = retrieve(
        topic=args.topic,
        dimension=args.dimension,
        index_dir=args.index_dir,
        chunks_path=args.chunks,
        top_k=args.top_k,
    )
    print(f"      Retrieved {len(chunks)} chunks from {_count_papers(chunks)} papers.")
    retrieval_snapshot = build_retrieval_snapshot(chunks)

    print("\n[2/3] Extracting per-paper summaries (Claude Haiku)...")
    paper_summaries = extract_per_paper(
        chunks,
        dimension=args.dimension,
        retrieval_snapshot=retrieval_snapshot,
    )

    print("\n[3/3] Synthesizing cross-paper paragraph (Claude Sonnet)...")
    synthesis_outcome = synthesize_dimension(
        paper_summaries,
        dimension=args.dimension,
        topic=args.topic,
    )
    synthesis = synthesis_outcome["synthesis"]

    if synthesis_outcome["status"] in {"degraded", "failed"}:
        reason = synthesis_outcome["fallback_reason"] or "unspecified_synthesis_failure"
        print(
            f"WARNING: synthesis result is {synthesis_outcome['status']} ({reason}); "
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

    result = {
        "topic": args.topic,
        "dimension": args.dimension,
        "top_k": args.top_k,
        "n_papers": len(paper_summaries),
        "provenance_status": PROVENANCE_AVAILABLE,
        "retrieval_snapshot": retrieval_snapshot,
        "paper_summaries": paper_summaries,
        "citation_registry": synthesis_outcome["citation_registry"],
        "synthesis": synthesis,
        "status": synthesis_outcome["status"],
        "generation_mode": synthesis_outcome["generation_mode"],
        "contract_compliant": synthesis_outcome["contract_compliant"],
        "fallback_reason": synthesis_outcome["fallback_reason"],
        "warnings": synthesis_outcome["warnings"],
        "citations_validated": synthesis_outcome["citations_validated"],
        "validation_failures": synthesis_outcome["validation_failures"],
        "observed_word_count": synthesis_outcome["observed_word_count"],
        "observed_sentence_count": synthesis_outcome["observed_sentence_count"],
        "observed_citations": synthesis_outcome["observed_citations"],
        "unknown_citations": synthesis_outcome["unknown_citations"],
        "citation_validation_details": synthesis_outcome["citation_validation_details"],
        "model_stages": synthesis_outcome["model_stages"],
    }
    with out_file.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    print(f"\n✅ Saved → {out_file}")


if __name__ == "__main__":
    main()
