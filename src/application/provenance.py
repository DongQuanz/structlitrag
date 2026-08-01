"""Serializable retrieval and extraction provenance contracts."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

PROVENANCE_AVAILABLE = "available"
PROVENANCE_UNAVAILABLE = "unavailable"
_PROVENANCE_STATES = {PROVENANCE_AVAILABLE, PROVENANCE_UNAVAILABLE}


def _non_empty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _finite_score(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _char_offset(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer or null")
    return value


@dataclass(frozen=True)
class RetrievalSnapshotRecord:
    """One ranked retrieved chunk without duplicating its full text."""

    retrieval_ref: str
    chunk_id: str
    paper_id: str
    score: float
    text_ref: str
    char_offset: int | None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "retrieval_ref",
            _non_empty_string(self.retrieval_ref, "retrieval_ref"),
        )
        object.__setattr__(self, "chunk_id", _non_empty_string(self.chunk_id, "chunk_id"))
        object.__setattr__(self, "paper_id", _non_empty_string(self.paper_id, "paper_id"))
        object.__setattr__(self, "score", _finite_score(self.score, "score"))
        object.__setattr__(self, "text_ref", _non_empty_string(self.text_ref, "text_ref"))
        object.__setattr__(
            self,
            "char_offset",
            _char_offset(self.char_offset, "char_offset"),
        )

    @classmethod
    def from_chunk(cls, chunk: Mapping[str, Any], rank: int) -> RetrievalSnapshotRecord:
        """Capture the stable retrieval fields before extraction begins."""
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError("rank must be a positive integer")
        chunk_id = _non_empty_string(chunk.get("chunk_id"), "chunk_id")
        paper_id = _non_empty_string(chunk.get("paper_id"), "paper_id")
        return cls(
            retrieval_ref=f"retrieval:{rank:04d}:{chunk_id}",
            chunk_id=chunk_id,
            paper_id=paper_id,
            score=_finite_score(chunk.get("score"), "score"),
            text_ref=f"chunk:{chunk_id}",
            char_offset=_char_offset(chunk.get("char_offset"), "char_offset"),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> RetrievalSnapshotRecord:
        required = {
            "retrieval_ref",
            "chunk_id",
            "paper_id",
            "score",
            "text_ref",
            "char_offset",
        }
        missing = required - set(value)
        unknown = set(value) - required
        if missing:
            raise ValueError(f"retrieval snapshot record is missing fields: {sorted(missing)}")
        if unknown:
            raise ValueError(f"retrieval snapshot record has unknown fields: {sorted(unknown)}")
        return cls(**{key: value[key] for key in required})

    def to_dict(self) -> dict[str, Any]:
        return {
            "retrieval_ref": self.retrieval_ref,
            "chunk_id": self.chunk_id,
            "paper_id": self.paper_id,
            "score": self.score,
            "text_ref": self.text_ref,
            "char_offset": self.char_offset,
        }


def build_retrieval_snapshot(chunks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Capture retrieved chunk identities in retrieval order."""
    records: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()
    for rank, chunk in enumerate(chunks, start=1):
        if not isinstance(chunk, Mapping):
            raise TypeError(f"retrieved chunk {rank} must be an object")
        record = RetrievalSnapshotRecord.from_chunk(chunk, rank)
        if record.chunk_id in seen_chunk_ids:
            raise ValueError(f"duplicate retrieved chunk_id: {record.chunk_id}")
        seen_chunk_ids.add(record.chunk_id)
        records.append(record.to_dict())
    return records


def validate_retrieval_snapshot(
    records: Sequence[Mapping[str, Any]],
    *,
    allow_legacy: bool = False,
) -> list[dict[str, Any]]:
    """Validate new records while preserving explicitly legacy snapshot shapes."""
    validated: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()
    seen_refs: set[str] = set()
    new_fields = {"retrieval_ref", "text_ref", "char_offset"}

    for index, value in enumerate(records):
        if not isinstance(value, Mapping):
            raise ValueError(f"retrieval_snapshot[{index}] must be an object")
        has_new_shape = new_fields.issubset(value)
        if has_new_shape:
            record = RetrievalSnapshotRecord.from_dict(value)
            normalized = record.to_dict()
            retrieval_ref = record.retrieval_ref
        elif allow_legacy:
            chunk_id = _non_empty_string(
                value.get("chunk_id"),
                f"retrieval_snapshot[{index}].chunk_id",
            )
            _non_empty_string(
                value.get("paper_id"),
                f"retrieval_snapshot[{index}].paper_id",
            )
            _finite_score(value.get("score"), f"retrieval_snapshot[{index}].score")
            normalized = copy.deepcopy(dict(value))
            retrieval_ref = None
        else:
            missing = sorted(new_fields - set(value))
            raise ValueError(f"retrieval_snapshot[{index}] is missing provenance fields: {missing}")

        chunk_id = str(normalized["chunk_id"])
        if chunk_id in seen_chunk_ids:
            raise ValueError(f"duplicate retrieval_snapshot chunk_id: {chunk_id}")
        seen_chunk_ids.add(chunk_id)
        if retrieval_ref is not None:
            if retrieval_ref in seen_refs:
                raise ValueError(f"duplicate retrieval_ref: {retrieval_ref}")
            seen_refs.add(retrieval_ref)
        validated.append(normalized)

    return validated


def group_chunks_for_extraction(
    chunks: Sequence[Mapping[str, Any]],
    *,
    max_chars: int,
    retrieval_snapshot: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Group exactly the chunk text and IDs that enter each extraction prompt."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")

    if retrieval_snapshot is None:
        try:
            snapshot = build_retrieval_snapshot(chunks)
        except (TypeError, ValueError):
            snapshot = []
    else:
        snapshot = validate_retrieval_snapshot(retrieval_snapshot)
    snapshot_by_chunk = {record["chunk_id"]: record for record in snapshot}

    grouped_chunks: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        if not isinstance(chunk, Mapping):
            continue
        paper_id_value = chunk.get("paper_id")
        if not isinstance(paper_id_value, str) or not paper_id_value.strip():
            continue
        paper_id = paper_id_value.strip()
        group = grouped_chunks.setdefault(
            paper_id,
            {
                "paper_id": paper_id,
                "title": chunk.get("title"),
                "authors": chunk.get("authors"),
                "year": chunk.get("year"),
                "_chunks": [],
            },
        )
        text_value = chunk.get("text")
        text = str(text_value).strip() if text_value is not None else ""
        if text:
            group["_chunks"].append((chunk, text))

    extraction_inputs: dict[str, dict[str, Any]] = {}
    for paper_id, group in grouped_chunks.items():
        combined_text = ""
        source_chunk_ids: list[str] = []
        retrieval_refs: list[str] = []
        complete_provenance = True

        for chunk, text in group["_chunks"]:
            separator = "\n\n" if combined_text else ""
            remaining = max_chars - len(combined_text)
            if remaining <= len(separator):
                break
            included_text = text[: remaining - len(separator)]
            if not included_text:
                break
            combined_text += separator + included_text

            chunk_id_value = chunk.get("chunk_id")
            chunk_id = (
                chunk_id_value.strip()
                if isinstance(chunk_id_value, str) and chunk_id_value.strip()
                else None
            )
            snapshot_record = snapshot_by_chunk.get(chunk_id) if chunk_id else None
            if snapshot_record is None or snapshot_record["paper_id"] != paper_id:
                complete_provenance = False
            else:
                source_chunk_ids.append(chunk_id)
                retrieval_refs.append(str(snapshot_record["retrieval_ref"]))

        if not combined_text:
            continue
        if not complete_provenance:
            source_chunk_ids = []
            retrieval_refs = []

        extraction_inputs[paper_id] = {
            "paper_id": paper_id,
            "title": group["title"],
            "authors": group["authors"],
            "year": group["year"],
            "text": combined_text,
            "provenance_status": (
                PROVENANCE_AVAILABLE if complete_provenance else PROVENANCE_UNAVAILABLE
            ),
            "source_chunk_ids": source_chunk_ids,
            "retrieval_refs": retrieval_refs,
        }

    return extraction_inputs


def normalize_evidence_records(
    paper_summaries: Mapping[str, Mapping[str, Any]],
    retrieval_snapshot: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return consumer-facing evidence records with explicit legacy unavailability."""
    snapshot = validate_retrieval_snapshot(retrieval_snapshot or [], allow_legacy=True)
    new_snapshot_by_ref = {
        str(record["retrieval_ref"]): record
        for record in snapshot
        if {"retrieval_ref", "text_ref", "char_offset"}.issubset(record)
    }
    normalized: dict[str, dict[str, Any]] = {}

    for paper_id_value, summary in paper_summaries.items():
        paper_id = _non_empty_string(paper_id_value, "paper_summaries paper_id")
        if not isinstance(summary, Mapping):
            raise ValueError(f"paper_summaries[{paper_id!r}] must be an object")
        record = copy.deepcopy(dict(summary))
        status = record.get("provenance_status", PROVENANCE_UNAVAILABLE)
        if status not in _PROVENANCE_STATES:
            raise ValueError(f"invalid provenance_status for paper {paper_id!r}")

        source_ids = record.get("source_chunk_ids")
        retrieval_refs = record.get("retrieval_refs")
        if status == PROVENANCE_AVAILABLE:
            if not isinstance(source_ids, list) or not isinstance(retrieval_refs, list):
                raise ValueError(f"available provenance lists are required for paper {paper_id!r}")
            if not source_ids or len(source_ids) != len(retrieval_refs):
                raise ValueError(
                    f"available provenance must pair source IDs and retrieval refs for {paper_id!r}"
                )
            normalized_source_ids = [
                _non_empty_string(chunk_id, "source_chunk_id") for chunk_id in source_ids
            ]
            normalized_retrieval_refs = [
                _non_empty_string(retrieval_ref, "retrieval_ref")
                for retrieval_ref in retrieval_refs
            ]
            if len(normalized_source_ids) != len(set(normalized_source_ids)):
                raise ValueError(f"duplicate source_chunk_ids for paper {paper_id!r}")
            if len(normalized_retrieval_refs) != len(set(normalized_retrieval_refs)):
                raise ValueError(f"duplicate retrieval_refs for paper {paper_id!r}")
            for chunk_id, retrieval_ref in zip(
                normalized_source_ids,
                normalized_retrieval_refs,
            ):
                snapshot_record = new_snapshot_by_ref.get(retrieval_ref)
                if (
                    snapshot_record is None
                    or snapshot_record["chunk_id"] != chunk_id
                    or snapshot_record["paper_id"] != paper_id
                ):
                    raise ValueError(
                        f"evidence provenance does not match retrieved paper/chunk for {paper_id!r}"
                    )
            record["source_chunk_ids"] = normalized_source_ids
            record["retrieval_refs"] = normalized_retrieval_refs
        else:
            record["source_chunk_ids"] = []
            record["retrieval_refs"] = []

        record["paper_id"] = paper_id
        record["provenance_status"] = status
        normalized[paper_id] = record

    return normalized


def evidence_records_from_result(
    result: Mapping[str, Any],
    retrieval_snapshot: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Adapt a legacy or current aggregate without inventing provenance links."""
    paper_summaries = result.get("paper_summaries")
    if not isinstance(paper_summaries, Mapping):
        raise ValueError("result.paper_summaries must be an object")
    return normalize_evidence_records(paper_summaries, retrieval_snapshot)
