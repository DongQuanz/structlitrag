"""
Token-based chunking utilities for the StructLitRAG ingestion pipeline.

This module converts cleaned academic text into fixed-size overlapping
token chunks. Each chunk maintains the required metadata and a char_offset
field for traceability during retrieval and synthesis.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import tiktoken

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_ENCODING_NAME = "cl100k_base"
_DEFAULT_CHUNK_SIZE = 512
_DEFAULT_OVERLAP = 64

_REQUIRED_CHUNK_KEYS = {
    "chunk_id",
    "paper_id",
    "title",
    "authors",
    "year",
    "chunk_index",
    "total_chunks",
    "text",
    "token_count",
    "char_offset",
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _get_encoder() -> tiktoken.Encoding:
    """
    Return the tokenizer used for chunking.

    The encoder is cached so the ingestion pipeline does not recreate it for
    every document. The cl100k_base encoding is a practical default for
    Claude style RAG pipelines and ensures the document is split
    accurately by tokens.
    """
    return tiktoken.get_encoding(_ENCODING_NAME)


def _validate_chunk_config(chunk_size: int, overlap: int) -> None:
    """Validate chunking parameters before any expensive tokenization work."""
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    if not isinstance(overlap, int) or overlap < 0:
        raise ValueError("overlap must be a non-negative integer.")

    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be strictly smaller than chunk_size ({chunk_size})."
        )


def _first_non_empty(*values: Any, default: str = "") -> str:
    """Return the first non-empty value converted to a stripped string."""
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return default


def _normalise_authors(value: Any) -> list[str]:
    """
    Convert author metadata into a list of strings.

    The search stage may provide authors as a list of strings, a joined
    string, or author-like objects. Keeping this field stable avoids downstream
    JSON serialization and vector indexing issues.
    """
    if value is None:
        return []

    if isinstance(value, str):
        if ";" in value:
            parts = value.split(";")
        elif " and " in value:
            parts = value.split(" and ")
        else:
            parts = [value]
        return [part.strip() for part in parts if part.strip()]

    if isinstance(value, (list, tuple, set)):
        authors: list[str] = []
        for item in value:
            if item is None:
                continue
            name = getattr(item, "name", None)
            authors.append(str(name if name is not None else item).strip())
        return [author for author in authors if author]

    text = str(value).strip()
    return [text] if text else []


def _normalise_year(value: Any) -> int | None:
    """
    Convert year-like metadata into an integer or None.

    Supports integers, numeric strings, and date or datetime-like objects
    exposing a year attribute. This ensures temporal filters work correctly
    during the retrieval phase.
    """
    if value is None:
        return None

    year_attr = getattr(value, "year", None)
    if isinstance(year_attr, int):
        return year_attr

    try:
        year = int(str(value).strip()[:4])
    except (TypeError, ValueError):
        return None

    return year if 1900 <= year <= 2100 else None


def _build_metadata(
    parsed: dict[str, Any],
    paper_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Merge parser output and document metadata into a stable chunk metadata object.

    The paper_id from the parsed object is preferred because it comes from the local
    file name used by the ingestion cache. Bibliographic fields are taken from
    paper_meta when available.
    """
    meta = paper_meta or {}

    paper_id = _first_non_empty(
        parsed.get("paper_id"),
        meta.get("paper_id"),
        meta.get("id"),
        meta.get("arxiv_id"),
        default="unknown_paper",
    )
    title = _first_non_empty(meta.get("title"), parsed.get("title"), default="")
    authors = _normalise_authors(meta.get("authors", parsed.get("authors")))
    year = _normalise_year(
        meta.get("year")
        or meta.get("published")
        or meta.get("published_date")
        or meta.get("updated")
        or parsed.get("year")
    )

    return {
        "paper_id": paper_id,
        "title": title,
        "authors": authors,
        "year": year,
    }


def _estimate_char_offset(full_text: str, chunk_text: str, search_from: int) -> int:
    """
    Estimate the starting character offset of a decoded token chunk.

    Token windows do not directly expose character offsets. The function first
    searches forward from the previous chunk position, then falls back to a
    global search. If no exact match is found, it returns a monotonic fallback
    offset for debugging and source tracing.
    """
    if not chunk_text:
        return max(search_from, 0)

    safe_start = max(search_from, 0)
    index = full_text.find(chunk_text, safe_start)
    if index != -1:
        return index

    index = full_text.find(chunk_text)
    if index != -1:
        return index

    return safe_start


def _assert_required_chunk_keys(chunk: dict[str, Any]) -> None:
    """Catch accidental schema regressions while developing the ingestion code."""
    missing = _REQUIRED_CHUNK_KEYS - chunk.keys()
    if missing:
        raise RuntimeError(f"Generated chunk is missing required keys: {sorted(missing)}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def chunk_text(
    parsed: dict[str, Any] | None,
    paper_meta: dict[str, Any] | None,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    overlap: int = _DEFAULT_OVERLAP,
) -> list[dict[str, Any]]:
    """
    Split parsed academic text into fixed-size overlapping token chunks.

    Uses a sliding window strategy: each successive chunk starts chunk_size minus
    overlap tokens after the previous one, so adjacent chunks share overlap
    tokens of context. The encoding is initialised on first use and cached
    across calls for better throughput.

    Args:
        parsed: Output from the text parsing stage. Expected keys include
            paper_id, full_text and is_scanned.
        paper_meta: Bibliographic metadata dict. Typical keys include
            id, title, authors and year or published.
        chunk_size: Maximum number of tokens per chunk. Defaults to 512.
        overlap: Number of shared tokens between adjacent chunks. Defaults to 64.

    Returns:
        A list of chunk dictionaries. Each chunk contains the core metadata
        fields needed for indexing: chunk_id, paper_id, title, authors, year,
        chunk_index, total_chunks, text, token_count, and char_offset.

    Raises:
        ValueError: If chunk_size or overlap is invalid.
    """
    _validate_chunk_config(chunk_size, overlap)

    if parsed is None:
        logger.warning("chunk_text received parsed=None; returning no chunks.")
        return []

    if parsed.get("is_scanned") is True:
        logger.info("Skipping scanned document: %s", parsed.get("paper_id", "unknown_paper"))
        return []

    full_text = str(parsed.get("full_text") or "").strip()
    if not full_text:
        logger.info(
            "Skipping document with empty full_text: %s", parsed.get("paper_id", "unknown_paper")
        )
        return []

    encoder = _get_encoder()
    tokens = encoder.encode(full_text)
    total_tokens = len(tokens)
    if total_tokens == 0:
        logger.info("Tokenizer produced zero tokens: %s", parsed.get("paper_id", "unknown_paper"))
        return []

    metadata = _build_metadata(parsed, paper_meta)
    step = chunk_size - overlap

    chunks: list[dict[str, Any]] = []
    search_from = 0

    for chunk_index, start in enumerate(range(0, total_tokens, step)):
        end = min(start + chunk_size, total_tokens)
        token_slice = tokens[start:end]
        text = encoder.decode(token_slice)
        char_offset = _estimate_char_offset(full_text, text, search_from)
        search_from = max(char_offset + 1, char_offset + len(text) - overlap)

        chunk = {
            "chunk_id": f"{metadata['paper_id']}_chunk_{chunk_index:04d}",
            "paper_id": metadata["paper_id"],
            "title": metadata["title"],
            "authors": metadata["authors"],
            "year": metadata["year"],
            "chunk_index": chunk_index,
            "total_chunks": 0,  # Filled after all chunks are generated
            "text": text,
            "token_count": len(token_slice),
            "char_offset": char_offset,
        }
        _assert_required_chunk_keys(chunk)
        chunks.append(chunk)

        if end == total_tokens:
            break

    total_chunks = len(chunks)
    for chunk in chunks:
        chunk["total_chunks"] = total_chunks

    logger.info(
        "Chunked paper_id=%s into %d chunks (%d tokens, chunk_size=%d, overlap=%d).",
        metadata["paper_id"],
        total_chunks,
        total_tokens,
        chunk_size,
        overlap,
    )
    return chunks
