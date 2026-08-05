"""
Dimension-aware retrieval module for StructLitRAG.

This module retrieves relevant chunks for a given research topic and
literature-review dimension using a prebuilt FAISS index.
"""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from src.retrieval.query_policy import (
    DIMENSION_QUERIES as DIMENSION_QUERIES,
)
from src.retrieval.query_policy import (
    VALID_DIMENSIONS,
    build_dimension_query,
)
from src.retrieval.ranking_policy import (
    prioritize_results_candidates,
    results_evidence_score,
)

try:
    from src.retrieval.indexer import MODEL_NAME, load_index
except ModuleNotFoundError:
    MODEL_NAME = "all-MiniLM-L6-v2"
    load_index = None


logger = logging.getLogger(__name__)

# Compatibility alias for accepted tests and downstream callers.
_build_query = build_dimension_query

MAX_CHUNKS_PER_PAPER = 2
DEFAULT_SEARCH_K = 50

REQUIRED_OUTPUT_KEYS = [
    "chunk_id",
    "paper_id",
    "title",
    "authors",
    "year",
    "text",
    "score",
]
REQUIRED_METADATA_KEYS = ("chunk_id", "paper_id", "title", "authors", "year")

# Compatibility aliases for accepted tests and downstream callers.
_results_evidence_score = results_evidence_score
_prioritize_results_candidates = prioritize_results_candidates


def _load_texts(chunks_path: str) -> dict[str, str]:
    """
    Load original chunk text from validated chunk records.

    Args:
        chunks_path: Path to chunks.json.

    Returns:
        Mapping from chunk_id to text.

    Raises:
        FileNotFoundError: If chunks_path does not exist.
        ValueError: If chunks.json does not contain a list.
    """
    path = Path(chunks_path)
    if not path.exists():
        raise FileNotFoundError(f"chunks file not found: {chunks_path}")

    with path.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list):
        raise ValueError("chunks file must contain a list of chunk dictionaries")

    id_to_text = {}
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue

        chunk_id = chunk.get("chunk_id")
        text = chunk.get("text", "")

        if not chunk_id:
            continue

        if text is None:
            text = ""

        id_to_text[str(chunk_id)] = str(text)

    return id_to_text


def _embed_query(query: str) -> np.ndarray:
    """
    Embed a single query using the same embedding model as the indexer.

    Returns:
        A float32 numpy array with shape (1, embedding_dim).
    """
    # The current implementation reloads the model for each retrieve() call.
    # The application may cache this model in a process-local runtime registry.
    model = SentenceTransformer(MODEL_NAME)

    query_vector = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    return query_vector.astype("float32")


def _load_faiss_index(index_dir: str) -> tuple[Any, list[dict]]:
    """
    Load FAISS index and metadata through indexer.load_index().

    This keeps retriever compatible with the R1 indexer interface.
    """
    if load_index is None or not callable(load_index):
        raise ImportError(
            "src.retrieval.indexer.load_index is not available yet. "
            "Please merge/implement R1 indexer.py before running retrieve()."
        )

    return load_index(index_dir)


def _build_output_chunk(meta: dict, text: str, score: float) -> dict:
    """
    Merge metadata, original text, and FAISS score into output schema.
    """
    chunk = dict(meta)
    chunk["text"] = text
    chunk["score"] = float(score)

    for key in REQUIRED_OUTPUT_KEYS:
        if key not in chunk:
            logger.warning(
                "Output chunk missing key: %s (chunk_id=%s)",
                key,
                chunk.get("chunk_id"),
            )
            chunk[key] = None

    return chunk


def retrieve(
    topic: str,
    dimension: str,
    index_dir: str = "data/index",
    chunks_path: str = "data/chunks/chunks.json",
    top_k: int = 5,
    search_k: int = DEFAULT_SEARCH_K,
) -> list[dict]:
    """
    Retrieve top-k chunks for a topic and literature-review dimension.

    Search runs wider than top_k, then applies deduplication so one paper
    contributes at most MAX_CHUNKS_PER_PAPER chunks.

    Args:
        topic: Research topic.
        dimension: One of Problem, Method, Dataset, Results, Limitations.
        index_dir: Directory containing index.faiss and metadata.json.
        chunks_path: Path to original chunks.json with text.
        top_k: Number of final chunks to return.
        search_k: Number of FAISS candidates to inspect before dedup.

    Returns:
        List of chunk dictionaries with metadata, text, and score.

    Raises:
        ValueError: If topic, dimension, top_k, or search_k is invalid.
        FileNotFoundError: If chunks_path or index files are missing.
        ImportError: If R1 indexer.load_index is not available.
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, received: {top_k}")

    if search_k <= 0:
        raise ValueError(f"search_k must be > 0, received: {search_k}")

    query = _build_query(topic=topic, dimension=dimension)

    index, metadata = _load_faiss_index(index_dir)

    if index.ntotal == 0:
        logger.warning("FAISS index is empty")
        return []

    id_to_text = _load_texts(chunks_path)
    query_vector = _embed_query(query)
    candidate_count = min(max(search_k, top_k), index.ntotal)
    scores, indices = index.search(query_vector, candidate_count)

    candidates: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()

    for score, index_position in zip(scores[0], indices[0]):
        if index_position < 0:
            continue

        if index_position >= len(metadata):
            logger.warning(
                "FAISS index position %s is out of metadata range",
                index_position,
            )
            continue

        meta = metadata[int(index_position)]
        missing_keys = [key for key in REQUIRED_METADATA_KEYS if meta.get(key) is None]
        if missing_keys:
            logger.warning(
                "Skipping metadata item missing required keys %s at index position %s",
                ", ".join(missing_keys),
                index_position,
            )
            continue

        chunk_id = meta.get("chunk_id")
        paper_id = meta.get("paper_id")

        if not chunk_id or not paper_id:
            logger.warning("Skipping metadata item missing chunk_id or paper_id")
            continue

        chunk_id_key = str(chunk_id)
        if chunk_id_key in seen_chunk_ids:
            logger.warning("Skipping duplicate chunk_id=%s", chunk_id)
            continue

        text = id_to_text.get(chunk_id_key, "")
        if not text:
            logger.warning("Text not found for chunk_id=%s", chunk_id)

        chunk = _build_output_chunk(meta=meta, text=text, score=float(score))
        candidates.append(chunk)

        seen_chunk_ids.add(chunk_id_key)

    ranked_candidates = (
        _prioritize_results_candidates(candidates) if dimension == "Results" else candidates
    )
    results: list[dict[str, Any]] = []
    paper_count: dict[str, int] = {}
    for chunk in ranked_candidates:
        paper_id_key = str(chunk["paper_id"])
        if paper_count.get(paper_id_key, 0) >= MAX_CHUNKS_PER_PAPER:
            continue

        results.append(chunk)
        paper_count[paper_id_key] = paper_count.get(paper_id_key, 0) + 1
        if len(results) >= top_k:
            break

    if dimension == "Results":
        results.sort(key=lambda chunk: float(chunk["score"]), reverse=True)

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="StructLitRAG dimension retriever")
    parser.add_argument("--topic", required=True, help="Research topic")
    parser.add_argument("--dimension", required=True, choices=VALID_DIMENSIONS)
    parser.add_argument("--index-dir", default="data/index")
    parser.add_argument("--chunks", default="data/chunks/chunks.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--search-k", type=int, default=DEFAULT_SEARCH_K)

    args = parser.parse_args()

    retrieved_chunks = retrieve(
        topic=args.topic,
        dimension=args.dimension,
        index_dir=args.index_dir,
        chunks_path=args.chunks,
        top_k=args.top_k,
        search_k=args.search_k,
    )

    print(f"Retrieved {len(retrieved_chunks)} chunks")
    for i, chunk in enumerate(retrieved_chunks, 1):
        print(
            f"[{i}] score={chunk['score']:.4f} "
            f"paper_id={chunk.get('paper_id')} "
            f"chunk_id={chunk.get('chunk_id')} "
            f"title={str(chunk.get('title', ''))[:80]}"
        )
