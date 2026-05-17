"""
Unit tests for the token-based chunking module.

These tests focus on chunk schema, token-window behavior, metadata stability,
edge cases, and configuration validation. Synthetic text is used so the test
suite stays fast, deterministic, and independent of external files.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import tiktoken

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
# Allows the test file to be executed from the project root, the tests folder,
# or an IDE without breaking absolute imports.

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.indexing.chunker import chunk_text  # noqa: E402

# ---------------------------------------------------------------------------
# Shared test constants and helpers
# ---------------------------------------------------------------------------

_ENCODING = tiktoken.get_encoding("cl100k_base")

_REQUIRED_KEYS = {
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


class AuthorLike:
    """Minimal author-like object used to test metadata normalisation."""

    def __init__(self, name: str) -> None:
        self.name = name


def _make_text(repetitions: int = 120) -> str:
    """
    Build deterministic academic-like text with enough tokens for chunking.

    Numbered segments reduce accidental duplicate matches when checking
    character offsets and make failures easier to inspect.
    """
    return " ".join(
        f"Section {i} describes the proposed method, dataset, results, and limitations."
        for i in range(repetitions)
    )


def _make_parsed(
    full_text: str | None = None,
    *,
    paper_id: str = "2401.00001v1",
    is_scanned: bool = False,
) -> dict[str, Any]:
    """Create a parsed-document dictionary compatible with chunk_text."""
    text = _make_text() if full_text is None else full_text
    return {
        "paper_id": paper_id,
        "full_text": text,
        "page_count": 8,
        "is_scanned": is_scanned,
        "char_count": len(text),
    }


def _make_meta(
    *,
    title: str = "A Structured Retrieval Method for Academic Synthesis",
    authors: Any = None,
    year: Any = 2025,
) -> dict[str, Any]:
    """Create bibliographic metadata for chunk tests."""
    if authors is None:
        authors = ["Alice Nguyen", "Bob Tran"]
    return {
        "id": "2401.00001v1",
        "title": title,
        "authors": authors,
        "year": year,
    }


def _encoded(text: str) -> list[int]:
    """Encode text with the same tokenizer used by the chunking module."""
    return _ENCODING.encode(text)


def _expected_token_slices(text: str, chunk_size: int, overlap: int) -> list[list[int]]:
    """Build expected token windows using the same sliding-window rule."""
    tokens = _encoded(text.strip())
    step = chunk_size - overlap
    slices: list[list[int]] = []

    for start in range(0, len(tokens), step):
        end = min(start + chunk_size, len(tokens))
        slices.append(tokens[start:end])
        if end == len(tokens):
            break

    return slices


def _expected_char_offsets(text: str, chunk_size: int, overlap: int) -> list[int]:
    """Build expected character offsets from decoded token prefixes."""
    tokens = _encoded(text.strip())
    step = chunk_size - overlap
    offsets: list[int] = []

    for start in range(0, len(tokens), step):
        offsets.append(len(_ENCODING.decode(tokens[:start])))
        if min(start + chunk_size, len(tokens)) == len(tokens):
            break

    return offsets


def _assert_required_keys(chunk: dict[str, Any]) -> None:
    """Assert that a generated chunk contains the complete expected schema."""
    missing = _REQUIRED_KEYS - chunk.keys()
    assert not missing, f"Chunk is missing required keys: {sorted(missing)}"


# ---------------------------------------------------------------------------
# Basic chunk generation
# ---------------------------------------------------------------------------


class TestChunkTextBasicOutput:
    """Validate the normal successful chunking path."""

    def test_returns_non_empty_chunk_list_for_valid_input(self) -> None:
        chunks = chunk_text(_make_parsed(), _make_meta())

        assert isinstance(chunks, list)
        assert len(chunks) > 0

    def test_each_chunk_contains_required_keys(self) -> None:
        chunks = chunk_text(_make_parsed(), _make_meta())

        for chunk in chunks:
            _assert_required_keys(chunk)

    def test_chunk_indexes_are_sequential(self) -> None:
        chunks = chunk_text(_make_parsed(), _make_meta(), chunk_size=64, overlap=16)

        assert [chunk["chunk_index"] for chunk in chunks] == list(range(len(chunks)))

    def test_total_chunks_is_consistent_for_every_chunk(self) -> None:
        chunks = chunk_text(_make_parsed(), _make_meta(), chunk_size=64, overlap=16)

        assert len(chunks) > 1
        assert all(chunk["total_chunks"] == len(chunks) for chunk in chunks)

    def test_chunk_ids_are_stable_and_zero_padded(self) -> None:
        chunks = chunk_text(
            _make_parsed(paper_id="paper_xyz"), _make_meta(), chunk_size=64, overlap=16
        )

        assert chunks[0]["chunk_id"] == "paper_xyz_chunk_0000"
        if len(chunks) > 1:
            assert chunks[1]["chunk_id"] == "paper_xyz_chunk_0001"

    def test_chunk_text_is_non_empty(self) -> None:
        chunks = chunk_text(_make_parsed(), _make_meta(), chunk_size=64, overlap=16)

        assert all(isinstance(chunk["text"], str) for chunk in chunks)
        assert all(chunk["text"] for chunk in chunks)


# ---------------------------------------------------------------------------
# Token-window behavior
# ---------------------------------------------------------------------------


class TestTokenWindowBehavior:
    """Validate chunk size limits, overlap, and single-chunk behavior."""

    def test_token_count_never_exceeds_chunk_size(self) -> None:
        chunk_size = 64
        chunks = chunk_text(_make_parsed(), _make_meta(), chunk_size=chunk_size, overlap=16)

        assert all(chunk["token_count"] <= chunk_size for chunk in chunks)

    def test_total_chunks_matches_expected_window_count(self) -> None:
        chunk_size = 64
        overlap = 16
        parsed = _make_parsed()
        chunks = chunk_text(parsed, _make_meta(), chunk_size=chunk_size, overlap=overlap)
        expected_slices = _expected_token_slices(parsed["full_text"], chunk_size, overlap)

        assert len(chunks) == len(expected_slices)
        assert all(chunk["total_chunks"] == len(expected_slices) for chunk in chunks)

    def test_overlap_zero_is_supported(self) -> None:
        chunk_size = 64
        overlap = 0
        parsed = _make_parsed()
        chunks = chunk_text(parsed, _make_meta(), chunk_size=chunk_size, overlap=overlap)
        expected_slices = _expected_token_slices(parsed["full_text"], chunk_size, overlap)

        assert len(chunks) == len(expected_slices)
        for chunk, expected_tokens in zip(chunks, expected_slices):
            assert chunk["text"] == _ENCODING.decode(expected_tokens)
            assert chunk["token_count"] == len(expected_tokens)

    def test_chunks_match_expected_token_windows(self) -> None:
        chunk_size = 64
        overlap = 16
        parsed = _make_parsed()
        chunks = chunk_text(parsed, _make_meta(), chunk_size=chunk_size, overlap=overlap)
        expected_slices = _expected_token_slices(parsed["full_text"], chunk_size, overlap)

        assert len(chunks) == len(expected_slices)
        for chunk, expected_tokens in zip(chunks, expected_slices):
            assert chunk["text"] == _ENCODING.decode(expected_tokens)
            assert chunk["token_count"] == len(expected_tokens)

    def test_adjacent_chunks_share_expected_overlap_tokens(self) -> None:
        chunk_size = 48
        overlap = 12
        chunks = chunk_text(_make_parsed(), _make_meta(), chunk_size=chunk_size, overlap=overlap)

        assert len(chunks) > 1
        for previous, current in zip(chunks, chunks[1:]):
            previous_tokens = _encoded(previous["text"])
            current_tokens = _encoded(current["text"])
            assert previous_tokens[-overlap:] == current_tokens[:overlap]

    def test_short_text_produces_single_chunk(self) -> None:
        text = "This short academic passage should fit into a single chunk."
        chunks = chunk_text(_make_parsed(full_text=text), _make_meta(), chunk_size=128, overlap=16)

        assert len(chunks) == 1
        assert chunks[0]["chunk_index"] == 0
        assert chunks[0]["total_chunks"] == 1
        assert chunks[0]["token_count"] == len(_encoded(text))

    def test_default_configuration_respects_512_token_limit(self) -> None:
        chunks = chunk_text(_make_parsed(), _make_meta())

        assert all(chunk["token_count"] <= 512 for chunk in chunks)


# ---------------------------------------------------------------------------
# Metadata handling
# ---------------------------------------------------------------------------


class TestMetadataHandling:
    """Validate metadata preservation and normalisation."""

    def test_preserves_core_metadata_from_paper_meta(self) -> None:
        meta = _make_meta(
            title="Dimension Aware Retrieval for Literature Review",
            authors=["Jane Doe", "John Smith"],
            year=2024,
        )
        chunks = chunk_text(_make_parsed(paper_id="custom_id"), meta, chunk_size=64, overlap=16)
        first = chunks[0]

        assert first["paper_id"] == "custom_id"
        assert first["title"] == "Dimension Aware Retrieval for Literature Review"
        assert first["authors"] == ["Jane Doe", "John Smith"]
        assert first["year"] == 2024

    def test_author_string_is_normalised_to_list(self) -> None:
        chunks = chunk_text(
            _make_parsed(),
            _make_meta(authors="Alice Nguyen and Bob Tran"),
            chunk_size=64,
            overlap=16,
        )

        assert chunks[0]["authors"] == ["Alice Nguyen", "Bob Tran"]

    def test_author_objects_are_normalised_to_names(self) -> None:
        chunks = chunk_text(
            _make_parsed(),
            _make_meta(authors=[AuthorLike("Alice Nguyen"), AuthorLike("Bob Tran")]),
            chunk_size=64,
            overlap=16,
        )

        assert chunks[0]["authors"] == ["Alice Nguyen", "Bob Tran"]

    def test_year_can_be_extracted_from_date_like_metadata(self) -> None:
        meta = {
            "title": "Temporal Metadata Test",
            "authors": ["Alice Nguyen"],
            "published": date(2023, 7, 15),
        }
        chunks = chunk_text(_make_parsed(), meta, chunk_size=64, overlap=16)

        assert chunks[0]["year"] == 2023

    def test_missing_paper_meta_uses_safe_fallbacks(self) -> None:
        parsed = _make_parsed(paper_id="fallback_id")
        parsed["title"] = "Parsed Title"
        parsed["authors"] = ["Parsed Author"]
        parsed["year"] = 2022

        chunks = chunk_text(parsed, None, chunk_size=64, overlap=16)
        first = chunks[0]

        assert first["paper_id"] == "fallback_id"
        assert first["title"] == "Parsed Title"
        assert first["authors"] == ["Parsed Author"]
        assert first["year"] == 2022


# ---------------------------------------------------------------------------
# Character offsets and traceability
# ---------------------------------------------------------------------------


class TestCharacterOffsets:
    """Validate the char_offset metadata used for source tracing."""

    def test_char_offset_is_present_and_integer(self) -> None:
        chunks = chunk_text(_make_parsed(), _make_meta(), chunk_size=64, overlap=16)

        for chunk in chunks:
            assert "char_offset" in chunk
            assert isinstance(chunk["char_offset"], int)
            assert chunk["char_offset"] >= 0

    def test_first_chunk_starts_at_zero_for_clean_text(self) -> None:
        text = "Unique opening sentence. " + _make_text(20)
        chunks = chunk_text(_make_parsed(full_text=text), _make_meta(), chunk_size=64, overlap=16)

        assert chunks[0]["char_offset"] == 0

    def test_char_offsets_match_decoded_token_prefixes(self) -> None:
        chunk_size = 64
        overlap = 16
        parsed = _make_parsed()
        chunks = chunk_text(parsed, _make_meta(), chunk_size=chunk_size, overlap=overlap)
        offsets = [chunk["char_offset"] for chunk in chunks]
        expected_offsets = _expected_char_offsets(parsed["full_text"], chunk_size, overlap)

        assert offsets == expected_offsets


# ---------------------------------------------------------------------------
# Guard clauses and invalid inputs
# ---------------------------------------------------------------------------


class TestGuardClauses:
    """Validate safe behavior for documents that should not be chunked."""

    def test_none_parsed_returns_empty_list(self) -> None:
        assert chunk_text(None, _make_meta()) == []

    def test_scanned_document_returns_empty_list(self) -> None:
        parsed = _make_parsed(full_text="", is_scanned=True)

        assert chunk_text(parsed, _make_meta()) == []

    def test_empty_full_text_returns_empty_list(self) -> None:
        parsed = _make_parsed(full_text="")

        assert chunk_text(parsed, _make_meta()) == []

    def test_whitespace_only_full_text_returns_empty_list(self) -> None:
        parsed = _make_parsed(full_text="   \n\t   ")

        assert chunk_text(parsed, _make_meta()) == []


class TestInvalidConfiguration:
    """Validate clear failures for invalid chunking parameters."""

    @pytest.mark.parametrize("chunk_size", [0, -1])
    def test_invalid_chunk_size_raises_value_error(self, chunk_size: int) -> None:
        with pytest.raises(ValueError, match="chunk_size"):
            chunk_text(_make_parsed(), _make_meta(), chunk_size=chunk_size, overlap=0)

    @pytest.mark.parametrize("overlap", [-1, -8])
    def test_negative_overlap_raises_value_error(self, overlap: int) -> None:
        with pytest.raises(ValueError, match="overlap"):
            chunk_text(_make_parsed(), _make_meta(), chunk_size=64, overlap=overlap)

    @pytest.mark.parametrize("overlap", [64, 80])
    def test_overlap_must_be_smaller_than_chunk_size(self, overlap: int) -> None:
        with pytest.raises(ValueError, match="overlap"):
            chunk_text(_make_parsed(), _make_meta(), chunk_size=64, overlap=overlap)

    def test_non_integer_chunk_size_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="chunk_size"):
            chunk_text(_make_parsed(), _make_meta(), chunk_size=64.5, overlap=16)  # type: ignore[arg-type]

    def test_non_integer_overlap_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            chunk_text(_make_parsed(), _make_meta(), chunk_size=64, overlap=16.5)  # type: ignore[arg-type]
