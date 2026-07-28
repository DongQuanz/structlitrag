"""Shared structural contract for persisted ingestion chunks."""

from __future__ import annotations

from typing import Any

REQUIRED_CHUNK_KEYS = frozenset(
    {
        "chunk_id",
        "paper_id",
        "title",
        "authors",
        "year",
        "chunk_index",
        "total_chunks",
        "text",
        "token_count",
    }
)


def validate_chunks(chunks: list[dict[str, Any]]) -> None:
    """Validate the chunk schema shared by indexing and manifest lifecycles."""
    if not isinstance(chunks, list):
        raise ValueError("chunks must be a list of chunk dictionaries.")

    seen_chunk_ids: set[str] = set()
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Chunk[{index}] must be a dictionary.")

        missing_keys = REQUIRED_CHUNK_KEYS - set(chunk)
        if missing_keys:
            raise ValueError(f"Chunk[{index}] missing required keys: {sorted(missing_keys)}")

        chunk_id = chunk["chunk_id"]
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(f"Chunk[{index}].chunk_id must be a non-empty string.")
        if chunk_id in seen_chunk_ids:
            raise ValueError(f"Duplicate chunk_id found: {chunk_id}")
        seen_chunk_ids.add(chunk_id)

        paper_id = chunk["paper_id"]
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise ValueError(f"Chunk[{index}].paper_id must be a non-empty string.")

        title = chunk["title"]
        if not isinstance(title, str):
            raise ValueError(f"Chunk[{index}].title must be a string.")

        authors = chunk["authors"]
        if not isinstance(authors, list) or any(
            not isinstance(author, str) or not author.strip() for author in authors
        ):
            raise ValueError(f"Chunk[{index}].authors must be a list of non-empty strings.")

        year = chunk["year"]
        if year is not None and type(year) is not int:
            raise ValueError(f"Chunk[{index}].year must be an integer or null.")

        chunk_index = chunk["chunk_index"]
        if type(chunk_index) is not int or chunk_index < 0:
            raise ValueError(f"Chunk[{index}].chunk_index must be a non-negative integer.")

        total_chunks = chunk["total_chunks"]
        if type(total_chunks) is not int or total_chunks <= 0:
            raise ValueError(f"Chunk[{index}].total_chunks must be a positive integer.")

        text = chunk["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Chunk[{index}].text must be a non-empty string.")

        token_count = chunk["token_count"]
        if type(token_count) is not int or token_count <= 0:
            raise ValueError(f"Chunk[{index}].token_count must be a positive integer.")
