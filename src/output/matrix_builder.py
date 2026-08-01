"""Pure deterministic evidence-derived literature-matrix contracts.

The builder consumes only accepted detached corpus/run records. It performs no
retrieval, synthesis, model, filesystem, cache, or UI work.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.application.models import AnalysisRun, JSONValue
from src.dimensions import CANONICAL_DIMENSIONS

MATRIX_SCHEMA_VERSION = 1

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CELL_STATES = frozenset({"not_run", "unavailable", "evidence", "structural_error"})
_PAPER_FIELDS = frozenset({"paper_id", "title", "authors", "year"})


def _required_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _optional_text(value: Any, name: str) -> str | None:
    if value is None:
        return None
    return _required_text(value, name)


def _optional_year(value: Any, name: str) -> int | str | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise ValueError(f"{name} must be an integer, string, or null")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{name} must not be empty")
    return value


def _authors(value: Any, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (_required_text(value, name),)
    if not isinstance(value, list | tuple):
        raise ValueError(f"{name} must be a string, array, or null")
    return tuple(_required_text(author, f"{name}[{index}]") for index, author in enumerate(value))


def _string_tuple(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        raise ValueError(f"{name} must be an array")
    return tuple(_required_text(item, f"{name}[{index}]") for index, item in enumerate(value))


@dataclass(frozen=True, slots=True)
class MatrixPaper:
    """One canonical manifest paper row with allowlisted metadata."""

    paper_id: str
    title: str | None
    authors: tuple[str, ...]
    year: int | str | None

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "paper_id": self.paper_id,
            "title": self.title,
            "authors": list(self.authors),
            "year": self.year,
        }


@dataclass(frozen=True, slots=True)
class MatrixCell:
    """One exact paper × canonical-dimension coordinate."""

    paper_id: str
    dimension: str
    state: str
    run_id: str | None = None
    logical_run_key: str | None = None
    topic: str | None = None
    run_status: str | None = None
    evidence_status: str | None = None
    extraction_status: str | None = None
    generation_mode: str | None = None
    model: str | None = None
    fallback_reason: str | None = None
    provenance_status: str | None = None
    grounding_key: str | None = None
    render_number: int | None = None
    summary: str | None = None
    source_chunk_ids: tuple[str, ...] = ()
    retrieval_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.dimension not in CANONICAL_DIMENSIONS:
            raise ValueError("matrix cell dimension is not canonical")
        if self.state not in _CELL_STATES:
            raise ValueError("matrix cell state is invalid")
        if len(self.source_chunk_ids) != len(self.retrieval_refs):
            raise ValueError("matrix cell source IDs and retrieval refs must remain paired")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "paper_id": self.paper_id,
            "dimension": self.dimension,
            "state": self.state,
            "run_id": self.run_id,
            "logical_run_key": self.logical_run_key,
            "topic": self.topic,
            "run_status": self.run_status,
            "evidence_status": self.evidence_status,
            "extraction_status": self.extraction_status,
            "generation_mode": self.generation_mode,
            "model": self.model,
            "fallback_reason": self.fallback_reason,
            "provenance_status": self.provenance_status,
            "grounding_key": self.grounding_key,
            "render_number": self.render_number,
            "summary": self.summary,
            "source_chunk_ids": list(self.source_chunk_ids),
            "retrieval_refs": list(self.retrieval_refs),
        }


@dataclass(frozen=True, slots=True)
class LiteratureMatrix:
    """Immutable JSON-safe deterministic matrix suitable for later exporters."""

    schema_version: int
    corpus_id: str
    topic: str | None
    dimensions: tuple[str, ...]
    selected_run_ids: tuple[tuple[str, str], ...]
    papers: tuple[MatrixPaper, ...]
    cells: tuple[MatrixCell, ...]

    def __post_init__(self) -> None:
        if self.schema_version != MATRIX_SCHEMA_VERSION:
            raise ValueError(f"matrix schema_version must be {MATRIX_SCHEMA_VERSION}")
        if _SHA256_RE.fullmatch(self.corpus_id) is None:
            raise ValueError("matrix corpus_id must be a lowercase SHA-256 identity")
        if self.dimensions != CANONICAL_DIMENSIONS:
            raise ValueError("matrix dimensions must use exact canonical order")
        expected_coordinates = tuple(
            (paper.paper_id, dimension) for paper in self.papers for dimension in self.dimensions
        )
        if tuple((cell.paper_id, cell.dimension) for cell in self.cells) != expected_coordinates:
            raise ValueError("matrix cells must contain every row-major coordinate exactly once")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "corpus_id": self.corpus_id,
            "topic": self.topic,
            "dimensions": list(self.dimensions),
            "selected_run_ids": [
                {"dimension": dimension, "run_id": run_id}
                for dimension, run_id in self.selected_run_ids
            ],
            "papers": [paper.to_dict() for paper in self.papers],
            "cells": [cell.to_dict() for cell in self.cells],
        }


def _paper_registry(records: Sequence[Mapping[str, Any]]) -> tuple[MatrixPaper, ...]:
    papers: list[MatrixPaper] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"paper_registry[{index}] must be an object")
        unknown = set(record) - _PAPER_FIELDS
        if unknown:
            raise ValueError(f"paper_registry[{index}] has unknown fields: {sorted(unknown)}")
        paper_id = _required_text(
            record.get("paper_id"),
            f"paper_registry[{index}].paper_id",
        )
        if paper_id in seen:
            raise ValueError(f"duplicate paper_id: {paper_id}")
        seen.add(paper_id)
        papers.append(
            MatrixPaper(
                paper_id=paper_id,
                title=_optional_text(
                    record.get("title"),
                    f"paper_registry[{index}].title",
                ),
                authors=_authors(
                    record.get("authors"),
                    f"paper_registry[{index}].authors",
                ),
                year=_optional_year(
                    record.get("year"),
                    f"paper_registry[{index}].year",
                ),
            )
        )
    return tuple(sorted(papers, key=lambda paper: paper.paper_id))


def _run_registry(completed_runs: Sequence[AnalysisRun]) -> dict[str, AnalysisRun]:
    runs: dict[str, AnalysisRun] = {}
    for index, run in enumerate(completed_runs):
        if not isinstance(run, AnalysisRun):
            raise TypeError(f"completed_runs[{index}] must be an AnalysisRun")
        if run.run_id in runs:
            raise ValueError(f"duplicate completed run_id: {run.run_id}")
        runs[run.run_id] = run
    return runs


def _selected_runs(
    *,
    runs: Mapping[str, AnalysisRun],
    selected_run_ids: Mapping[str, str],
    corpus_id: str,
    topic: str | None,
) -> tuple[tuple[str, AnalysisRun], ...]:
    unknown_dimensions = set(selected_run_ids) - set(CANONICAL_DIMENSIONS)
    if unknown_dimensions:
        raise ValueError(f"selected_run_ids has unknown dimensions: {sorted(unknown_dimensions)}")
    selected: list[tuple[str, AnalysisRun]] = []
    for dimension in CANONICAL_DIMENSIONS:
        if dimension not in selected_run_ids:
            continue
        run_id = _required_text(
            selected_run_ids[dimension],
            f"selected_run_ids.{dimension}",
        )
        run = runs.get(run_id)
        if run is None:
            raise ValueError(f"unknown selected run_id for {dimension}: {run_id}")
        if run.request.dimension != dimension:
            raise ValueError("selected run dimension does not match its selection coordinate")
        if run.corpus_id != corpus_id:
            raise ValueError("selected run corpus does not match the matrix corpus")
        if topic is None or run.request.topic != topic:
            raise ValueError("selected run topic does not match the matrix context")
        selected.append((dimension, run))
    return tuple(selected)


def _citation_entries(run: AnalysisRun) -> dict[str, Any]:
    supplied = run.sprint2_result.get("citation_registry")
    if supplied is None:
        return {}
    if not isinstance(supplied, list):
        raise ValueError("selected run citation registry is malformed")
    from src.synthesis.citation_registry import CitationRegistry, CitationRegistryEntry

    try:
        registry = CitationRegistry(
            tuple(
                CitationRegistryEntry(
                    paper_id=item["paper_id"],
                    grounding_key=item["grounding_key"],
                    render_number=item["render_number"],
                )
                for item in supplied
                if isinstance(item, Mapping)
            )
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("selected run citation registry is malformed") from exc
    if len(registry.entries) != len(supplied):
        raise ValueError("selected run citation registry is malformed")
    return {entry.paper_id: entry for entry in registry.entries}


def _structural_cell(paper_id: str, dimension: str, run: AnalysisRun) -> MatrixCell:
    return MatrixCell(
        paper_id=paper_id,
        dimension=dimension,
        state="structural_error",
        run_id=run.run_id,
        logical_run_key=run.logical_run_key,
        topic=run.request.topic,
        run_status=str(run.sprint2_result["status"]),
    )


def _evidence_cell(
    *,
    paper_id: str,
    dimension: str,
    run: AnalysisRun,
    record: Mapping[str, Any],
    citation_entry: Any | None,
) -> MatrixCell:
    evidence_status = record.get("evidence_status")
    if evidence_status not in {"usable", "unavailable"}:
        return _structural_cell(paper_id, dimension, run)

    source_chunk_ids = _string_tuple(
        record.get("source_chunk_ids"),
        f"evidence[{paper_id}].source_chunk_ids",
    )
    retrieval_refs = _string_tuple(
        record.get("retrieval_refs"),
        f"evidence[{paper_id}].retrieval_refs",
    )
    if len(source_chunk_ids) != len(retrieval_refs):
        raise ValueError(f"evidence provenance pairs are malformed for {paper_id}")

    supplied_grounding_key = record.get("grounding_key")
    if supplied_grounding_key is not None:
        supplied_grounding_key = _required_text(
            supplied_grounding_key,
            f"evidence[{paper_id}].grounding_key",
        )
    if (
        citation_entry is not None
        and supplied_grounding_key is not None
        and supplied_grounding_key != citation_entry.grounding_key
    ):
        raise ValueError("evidence grounding key does not match citation registry")
    grounding_key = (
        citation_entry.grounding_key if citation_entry is not None else supplied_grounding_key
    )
    render_number = citation_entry.render_number if citation_entry is not None else None

    summary: str | None = None
    state = "unavailable" if evidence_status == "unavailable" else "evidence"
    if state == "evidence":
        supplied_summary = record.get("summary")
        if not isinstance(supplied_summary, str) or not supplied_summary:
            return _structural_cell(paper_id, dimension, run)
        summary = supplied_summary

    def optional_record_text(field_name: str) -> str | None:
        value = record.get(field_name)
        return value if isinstance(value, str) and value else None

    return MatrixCell(
        paper_id=paper_id,
        dimension=dimension,
        state=state,
        run_id=run.run_id,
        logical_run_key=run.logical_run_key,
        topic=run.request.topic,
        run_status=str(run.sprint2_result["status"]),
        evidence_status=evidence_status,
        extraction_status=optional_record_text("extraction_status"),
        generation_mode=optional_record_text("generation_mode"),
        model=optional_record_text("model"),
        fallback_reason=optional_record_text("fallback_reason"),
        provenance_status=optional_record_text("provenance_status"),
        grounding_key=grounding_key,
        render_number=render_number,
        summary=summary,
        source_chunk_ids=source_chunk_ids,
        retrieval_refs=retrieval_refs,
    )


def build_literature_matrix(
    *,
    corpus_id: str,
    paper_registry: Sequence[Mapping[str, Any]],
    completed_runs: Sequence[AnalysisRun],
    selected_run_ids: Mapping[str, str],
    topic: str | None,
) -> LiteratureMatrix:
    """Build every deterministic paper × dimension coordinate from exact evidence."""
    if not isinstance(corpus_id, str) or _SHA256_RE.fullmatch(corpus_id) is None:
        raise ValueError("corpus_id must be a lowercase SHA-256 identity")
    normalized_topic = _optional_text(topic, "topic")
    papers = _paper_registry(paper_registry)
    runs = _run_registry(completed_runs)
    selected = _selected_runs(
        runs=runs,
        selected_run_ids=selected_run_ids,
        corpus_id=corpus_id,
        topic=normalized_topic,
    )
    selected_by_dimension = dict(selected)
    selected_ids = tuple((dimension, run.run_id) for dimension, run in selected)

    evidence_by_dimension: dict[str, dict[str, dict[str, Any]]] = {}
    citation_by_dimension: dict[str, dict[str, Any]] = {}
    paper_ids = {paper.paper_id for paper in papers}
    for dimension, run in selected:
        evidence = run.evidence_records()
        unknown_papers = set(evidence) - paper_ids
        if unknown_papers:
            raise ValueError(
                f"analysis paper is absent from the matrix corpus: {sorted(unknown_papers)}"
            )
        evidence_by_dimension[dimension] = evidence
        citation_entries = _citation_entries(run)
        unknown_citation_papers = set(citation_entries) - paper_ids
        if unknown_citation_papers:
            raise ValueError(
                "citation paper is absent from the matrix corpus: "
                f"{sorted(unknown_citation_papers)}"
            )
        citation_by_dimension[dimension] = citation_entries

    cells: list[MatrixCell] = []
    for paper in papers:
        for dimension in CANONICAL_DIMENSIONS:
            run = selected_by_dimension.get(dimension)
            if run is None:
                cells.append(
                    MatrixCell(
                        paper_id=paper.paper_id,
                        dimension=dimension,
                        state="not_run",
                    )
                )
                continue
            record = evidence_by_dimension[dimension].get(paper.paper_id)
            if not isinstance(record, Mapping):
                cells.append(_structural_cell(paper.paper_id, dimension, run))
                continue
            cells.append(
                _evidence_cell(
                    paper_id=paper.paper_id,
                    dimension=dimension,
                    run=run,
                    record=record,
                    citation_entry=citation_by_dimension[dimension].get(paper.paper_id),
                )
            )

    return LiteratureMatrix(
        schema_version=MATRIX_SCHEMA_VERSION,
        corpus_id=corpus_id,
        topic=normalized_topic,
        dimensions=CANONICAL_DIMENSIONS,
        selected_run_ids=selected_ids,
        papers=papers,
        cells=tuple(cells),
    )


__all__ = [
    "MATRIX_SCHEMA_VERSION",
    "LiteratureMatrix",
    "MatrixCell",
    "MatrixPaper",
    "build_literature_matrix",
]
