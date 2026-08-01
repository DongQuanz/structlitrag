from __future__ import annotations

import json
from typing import Any

import pytest

from src.application.provenance import (
    PROVENANCE_AVAILABLE,
    PROVENANCE_UNAVAILABLE,
    build_retrieval_snapshot,
    group_chunks_for_extraction,
    normalize_evidence_records,
    validate_retrieval_snapshot,
)


def _chunks() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "paper-a:0001",
            "paper_id": "paper-a",
            "title": "Paper A",
            "authors": ["Jane Smith"],
            "year": 2020,
            "text": "first",
            "score": 0.91,
            "char_offset": 12,
        },
        {
            "chunk_id": "paper-a:0002",
            "paper_id": "paper-a",
            "title": "Paper A",
            "authors": ["Jane Smith"],
            "year": 2020,
            "text": "second",
            "score": 0.83,
            "char_offset": None,
        },
        {
            "chunk_id": "paper-a:0003",
            "paper_id": "paper-a",
            "title": "Paper A",
            "authors": ["Jane Smith"],
            "year": 2020,
            "text": "third",
            "score": 0.72,
            "char_offset": 200,
        },
    ]


def test_retrieval_snapshot_is_deterministic_and_json_serializable() -> None:
    snapshot = build_retrieval_snapshot(_chunks())

    assert snapshot[0] == {
        "retrieval_ref": "retrieval:0001:paper-a:0001",
        "chunk_id": "paper-a:0001",
        "paper_id": "paper-a",
        "score": 0.91,
        "text_ref": "chunk:paper-a:0001",
        "char_offset": 12,
    }
    assert snapshot[1]["char_offset"] is None
    assert json.loads(json.dumps(snapshot)) == snapshot
    assert validate_retrieval_snapshot(snapshot) == snapshot


def test_duplicate_retrieved_chunk_ids_are_rejected() -> None:
    chunks = _chunks()
    chunks[1]["chunk_id"] = chunks[0]["chunk_id"]

    with pytest.raises(ValueError, match="duplicate retrieved chunk_id"):
        build_retrieval_snapshot(chunks)


def test_extraction_sources_match_exactly_the_bounded_prompt_input() -> None:
    chunks = _chunks()
    snapshot = build_retrieval_snapshot(chunks)

    grouped = group_chunks_for_extraction(
        chunks,
        max_chars=9,
        retrieval_snapshot=snapshot,
    )

    assert grouped["paper-a"]["text"] == "first\n\nse"
    assert grouped["paper-a"]["provenance_status"] == PROVENANCE_AVAILABLE
    assert grouped["paper-a"]["source_chunk_ids"] == ["paper-a:0001", "paper-a:0002"]
    assert grouped["paper-a"]["retrieval_refs"] == [
        "retrieval:0001:paper-a:0001",
        "retrieval:0002:paper-a:0002",
    ]
    assert "paper-a:0003" not in grouped["paper-a"]["source_chunk_ids"]


def test_paper_mismatch_never_creates_extraction_links() -> None:
    chunks = _chunks()
    snapshot = build_retrieval_snapshot(chunks)
    snapshot[0]["paper_id"] = "paper-b"

    grouped = group_chunks_for_extraction(
        chunks[:1],
        max_chars=100,
        retrieval_snapshot=snapshot[:1],
    )

    assert grouped["paper-a"]["provenance_status"] == PROVENANCE_UNAVAILABLE
    assert grouped["paper-a"]["source_chunk_ids"] == []
    assert grouped["paper-a"]["retrieval_refs"] == []


def test_current_evidence_links_validate_against_the_snapshot() -> None:
    snapshot = build_retrieval_snapshot(_chunks()[:1])
    summaries = {
        "paper-a": {
            "summary": "Explicit method evidence.",
            "evidence_status": "usable",
            "generation_mode": "claude_haiku",
            "provenance_status": "available",
            "source_chunk_ids": ["paper-a:0001"],
            "retrieval_refs": ["retrieval:0001:paper-a:0001"],
        }
    }

    records = normalize_evidence_records(summaries, snapshot)

    assert records["paper-a"]["paper_id"] == "paper-a"
    assert records["paper-a"]["source_chunk_ids"] == ["paper-a:0001"]
    assert records["paper-a"]["evidence_status"] == "usable"
    assert records["paper-a"]["generation_mode"] == "claude_haiku"


def test_legacy_evidence_is_explicitly_unavailable_without_fabricated_links() -> None:
    legacy = {
        "paper-a": {
            "summary": "Legacy summary.",
            "evidence_status": "usable",
            "generation_mode": "claude_haiku",
        }
    }

    records = normalize_evidence_records(legacy)

    assert records["paper-a"]["provenance_status"] == PROVENANCE_UNAVAILABLE
    assert records["paper-a"]["source_chunk_ids"] == []
    assert records["paper-a"]["retrieval_refs"] == []
    assert records["paper-a"]["summary"] == "Legacy summary."


def test_available_evidence_rejects_cross_paper_snapshot_links() -> None:
    snapshot = build_retrieval_snapshot(_chunks()[:1])
    summaries = {
        "paper-b": {
            "summary": "Wrong paper.",
            "provenance_status": "available",
            "source_chunk_ids": ["paper-a:0001"],
            "retrieval_refs": ["retrieval:0001:paper-a:0001"],
        }
    }

    with pytest.raises(ValueError, match="does not match retrieved paper/chunk"):
        normalize_evidence_records(summaries, snapshot)


def test_legacy_snapshot_shape_remains_readable_but_has_no_new_reference() -> None:
    legacy = [{"chunk_id": "paper-a:0001", "paper_id": "paper-a", "score": 0.5}]

    assert validate_retrieval_snapshot(legacy, allow_legacy=True) == legacy
    with pytest.raises(ValueError, match="missing provenance fields"):
        validate_retrieval_snapshot(legacy)
