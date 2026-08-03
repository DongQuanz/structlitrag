"""
Dimension-aware retrieval module for StructLitRAG Sprint 2.

This module retrieves relevant chunks for a given research topic and
literature-review dimension using a prebuilt FAISS index.
"""

import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from src.dimensions import CANONICAL_DIMENSIONS

try:
    from src.retrieval.indexer import MODEL_NAME, load_index
except ModuleNotFoundError:
    MODEL_NAME = "all-MiniLM-L6-v2"
    load_index = None


logger = logging.getLogger(__name__)

DIMENSION_QUERIES: dict[str, str] = dict(
    zip(
        CANONICAL_DIMENSIONS,
        (
            "{topic}: research problem, challenge, motivation, gap in literature",
            "{topic}: proposed method, model architecture, algorithm, approach",
            "{topic}: dataset, benchmark, evaluation data, corpus, experimental setup",
            (
                "{topic}: experimental results, quantitative performance metrics, accuracy, "
                "SOTA benchmark comparison, ablation study, improvement, outperforms baseline"
            ),
            "{topic}: limitations, future work, weaknesses, drawbacks, scope",
        ),
        strict=True,
    )
)

VALID_DIMENSIONS = list(CANONICAL_DIMENSIONS)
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

_MIN_RESULTS_EVIDENCE_SCORE = 3
_RESULTS_EVIDENCE_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\b(?:results?|findings?)\b", flags=re.IGNORECASE), 1),
    (re.compile(r"\b(?:experiments?|experimental|evaluation)\b", flags=re.IGNORECASE), 1),
    (re.compile(r"\b(?:table|tab\.)\s*\d+\b", flags=re.IGNORECASE), 3),
    (
        re.compile(
            r"\b(?:accuracy|Accuracy|precision|Precision|recall|Recall|F1|mAP|AP50|AP75|"
            r"mIoU|IoU|AUC|BLEU|ROUGE|throughput|Throughput)\b"
        ),
        2,
    ),
    (
        re.compile(
            r"\b(?:outperform(?:s|ed|ing)?|improv(?:e|es|ed|ing|ement|ements)|"
            r"achiev(?:e|es|ed|ing)|higher|lower)\b",
            flags=re.IGNORECASE,
        ),
        2,
    ),
    (
        re.compile(
            r"\b\d+(?:\.\d+)?\s*(?:%|±|fps|imgs/sec)\b",
            flags=re.IGNORECASE,
        ),
        2,
    ),
)


def _build_query(topic: str, dimension: str) -> str:
    """
    Build a dimension-aware search query from topic and dimension.

    Args:
        topic: Research topic, e.g. "vision transformer".
        dimension: One of VALID_DIMENSIONS.

    Returns:
        A semantic query string.

    Raises:
        ValueError: If topic is empty or dimension is invalid.
    """
    if not topic or not topic.strip():
        raise ValueError("topic cannot be empty")

    if dimension not in DIMENSION_QUERIES:
        raise ValueError(f"Invalid dimension '{dimension}'. Choose from: {VALID_DIMENSIONS}")

    return DIMENSION_QUERIES[dimension].format(topic=topic.strip())


def _load_texts(chunks_path: str) -> dict[str, str]:
    """
    Load original chunk text from Sprint 1 chunks.json.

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
    # Sprint 2 accepts reloading the model per retrieve() call.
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


def _results_evidence_score(text: str) -> int:
    """Score explicit experimental-result signals without inventing semantic evidence."""
    return sum(weight for pattern, weight in _RESULTS_EVIDENCE_PATTERNS if pattern.search(text))


def _prioritize_results_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stably prefer candidates with explicit Results signals over method-only text."""
    return sorted(
        candidates,
        key=lambda chunk: (
            _results_evidence_score(str(chunk.get("text", ""))) >= _MIN_RESULTS_EVIDENCE_SCORE,
            _results_evidence_score(str(chunk.get("text", ""))),
            float(chunk["score"]),
        ),
        reverse=True,
    )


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
