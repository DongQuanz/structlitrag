"""Detached safe presentation adapters for the evidence-derived matrix."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from app.components.workspace import run_matches_active_identity
from app.result_presentation import (
    CompletedRunCatalog,
    SourceView,
    is_safe_presentation_text,
)
from src.application.models import AnalysisRun, JSONValue
from src.output.matrix_builder import LiteratureMatrix

_SAFE_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,127}$")


def _safe_optional_text(value: Any, *, limit: int | None = None) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    if limit is not None and len(value) > limit:
        return None
    return value if is_safe_presentation_text(value) else None


def _safe_required_text(value: Any, name: str, *, limit: int | None = None) -> str:
    safe = _safe_optional_text(value, limit=limit)
    if safe is None:
        raise ValueError(f"{name} is unsafe for matrix presentation")
    return safe


def _safe_code(value: Any) -> str | None:
    if (
        isinstance(value, str)
        and _SAFE_CODE_RE.fullmatch(value) is not None
        and is_safe_presentation_text(value)
    ):
        return value
    return None


def build_safe_paper_registry(manifest: Any) -> tuple[dict[str, JSONValue], ...]:
    """Detach only safe allowlisted paper metadata after explicit manifest validation."""
    papers = getattr(manifest, "papers", None)
    if not isinstance(papers, Sequence) or isinstance(papers, str | bytes):
        raise ValueError("validated manifest papers are unavailable")
    registry: list[dict[str, JSONValue]] = []
    seen: set[str] = set()
    for index, paper in enumerate(papers):
        if not isinstance(paper, Mapping):
            raise ValueError(f"manifest paper {index} is malformed")
        paper_id = _safe_optional_text(paper.get("paper_id"), limit=512)
        if paper_id is None:
            raise ValueError("manifest paper identity is unsafe")
        if paper_id in seen:
            raise ValueError(f"duplicate manifest paper identity: {paper_id}")
        seen.add(paper_id)
        authors_value = paper.get("authors")
        if isinstance(authors_value, str):
            authors_source: Sequence[Any] = (authors_value,)
        elif isinstance(authors_value, list | tuple):
            authors_source = authors_value
        else:
            authors_source = ()
        authors = [
            safe
            for author in authors_source
            if (safe := _safe_optional_text(author, limit=240)) is not None
        ]
        year_value = paper.get("year")
        year: int | str | None
        if isinstance(year_value, bool):
            year = None
        elif isinstance(year_value, int):
            year = year_value
        else:
            year = _safe_optional_text(year_value, limit=32)
        registry.append(
            {
                "paper_id": paper_id,
                "title": _safe_optional_text(paper.get("title"), limit=400),
                "authors": authors,
                "year": year,
            }
        )
    registry.sort(key=lambda record: str(record["paper_id"]))
    return tuple(registry)


@dataclass(frozen=True, slots=True)
class MatrixRunCatalog:
    """Restored accepted completed runs for pure matrix assembly."""

    runs: tuple[AnalysisRun, ...]
    invalid_record_count: int

    def topics(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    run.request.topic
                    for run in self.runs
                    if is_safe_presentation_text(run.request.topic)
                }
            )
        )

    def candidates(
        self,
        *,
        topic: str,
        dimension: str,
    ) -> tuple[AnalysisRun, ...]:
        return tuple(
            run
            for run in self.runs
            if run.request.topic == topic and run.request.dimension == dimension
        )


def restore_completed_matrix_runs(
    records: Any,
    *,
    current_corpus_id: str | None,
    current_index_id: str | None,
) -> MatrixRunCatalog:
    """Restore only exact active records through ``AnalysisRun.from_dict``."""
    if not isinstance(records, list):
        return MatrixRunCatalog((), 1)
    runs: list[AnalysisRun] = []
    invalid = 0
    for record in records:
        if not isinstance(record, Mapping):
            invalid += 1
            continue
        try:
            run = AnalysisRun.from_dict(record)
            if run_matches_active_identity(
                run,
                corpus_id=current_corpus_id,
                index_id=current_index_id,
            ):
                runs.append(run)
        except Exception:
            invalid += 1
    runs.sort(key=lambda run: (run.completed_at, run.run_id), reverse=True)
    return MatrixRunCatalog(tuple(runs), invalid)


@dataclass(frozen=True, slots=True)
class MatrixPaperView:
    paper_id: str
    title: str | None
    authors: tuple[str, ...]
    year: int | str | None


@dataclass(frozen=True, slots=True)
class MatrixCellView:
    paper_id: str
    dimension: str
    state: str
    run_id: str | None
    logical_run_key: str | None
    topic: str | None
    run_status: str | None
    evidence_status: str | None
    extraction_status: str | None
    generation_mode: str | None
    model: str | None
    fallback_reason: str | None
    provenance_status: str | None
    grounding_key: str | None
    render_number: int | None
    summary: str | None
    summary_omitted: bool
    source_chunk_ids: tuple[str, ...]
    retrieval_refs: tuple[str, ...]
    sources: tuple[SourceView, ...]


@dataclass(frozen=True, slots=True)
class MatrixView:
    schema_version: int
    corpus_id: str
    topic: str | None
    dimensions: tuple[str, ...]
    selected_run_ids: tuple[tuple[str, str], ...]
    papers: tuple[MatrixPaperView, ...]
    cells: tuple[MatrixCellView, ...]


def _safe_string_tuple(values: Sequence[str]) -> tuple[str, ...]:
    safe: list[str] = []
    for value in values:
        item = _safe_optional_text(value, limit=512)
        if item is None:
            return ()
        safe.append(item)
    return tuple(safe)


def _source_views_by_coordinate(
    catalog: CompletedRunCatalog,
) -> dict[tuple[str, str], tuple[SourceView, ...]]:
    sources: dict[tuple[str, str], tuple[SourceView, ...]] = {}
    for run in catalog.runs:
        for evidence in run.evidence:
            sources[(run.identity.run_id, evidence.paper_id)] = evidence.sources
    return sources


def build_matrix_view(
    matrix: LiteratureMatrix,
    completed_run_catalog: CompletedRunCatalog,
) -> MatrixView:
    """Apply the central fail-closed boundary to every matrix display string."""
    if not isinstance(matrix, LiteratureMatrix):
        raise TypeError("matrix must be a LiteratureMatrix")
    source_views = _source_views_by_coordinate(completed_run_catalog)
    papers = tuple(
        MatrixPaperView(
            paper_id=_safe_required_text(paper.paper_id, "matrix paper_id", limit=512),
            title=_safe_optional_text(paper.title, limit=400),
            authors=tuple(
                value
                for author in paper.authors
                if (value := _safe_optional_text(author, limit=240)) is not None
            ),
            year=(
                paper.year
                if isinstance(paper.year, int) and not isinstance(paper.year, bool)
                else _safe_optional_text(paper.year, limit=32)
            ),
        )
        for paper in matrix.papers
    )

    cells: list[MatrixCellView] = []
    for cell in matrix.cells:
        paper_id = _safe_required_text(cell.paper_id, "matrix cell paper_id", limit=512)
        dimension = _safe_required_text(cell.dimension, "matrix cell dimension", limit=32)
        state = _safe_code(cell.state)
        if state is None:
            raise ValueError("matrix cell state is unsafe")
        summary = _safe_optional_text(cell.summary)
        summary_omitted = isinstance(cell.summary, str) and bool(cell.summary) and summary is None
        source_chunk_ids = _safe_string_tuple(cell.source_chunk_ids)
        retrieval_refs = _safe_string_tuple(cell.retrieval_refs)
        if len(source_chunk_ids) != len(retrieval_refs):
            source_chunk_ids = ()
            retrieval_refs = ()
        run_id = _safe_optional_text(cell.run_id, limit=512)
        cells.append(
            MatrixCellView(
                paper_id=paper_id,
                dimension=dimension,
                state=state,
                run_id=run_id,
                logical_run_key=_safe_optional_text(cell.logical_run_key, limit=64),
                topic=_safe_optional_text(cell.topic, limit=500),
                run_status=_safe_code(cell.run_status),
                evidence_status=_safe_code(cell.evidence_status),
                extraction_status=_safe_code(cell.extraction_status),
                generation_mode=_safe_code(cell.generation_mode),
                model=_safe_optional_text(cell.model, limit=240),
                fallback_reason=_safe_optional_text(cell.fallback_reason, limit=240),
                provenance_status=_safe_code(cell.provenance_status),
                grounding_key=_safe_optional_text(cell.grounding_key, limit=240),
                render_number=cell.render_number
                if isinstance(cell.render_number, int)
                and not isinstance(cell.render_number, bool)
                and cell.render_number > 0
                else None,
                summary=summary,
                summary_omitted=summary_omitted,
                source_chunk_ids=source_chunk_ids,
                retrieval_refs=retrieval_refs,
                sources=(
                    source_views.get((run_id, paper_id), ())
                    if run_id is not None and state == "evidence"
                    else ()
                ),
            )
        )
    return MatrixView(
        schema_version=matrix.schema_version,
        corpus_id=_safe_required_text(matrix.corpus_id, "matrix corpus_id", limit=64),
        topic=_safe_optional_text(matrix.topic, limit=500),
        dimensions=tuple(matrix.dimensions),
        selected_run_ids=tuple(
            (
                _safe_required_text(dimension, "selected dimension", limit=32),
                _safe_required_text(run_id, "selected run_id", limit=512),
            )
            for dimension, run_id in matrix.selected_run_ids
        ),
        papers=papers,
        cells=tuple(cells),
    )


__all__ = [
    "MatrixCellView",
    "MatrixPaperView",
    "MatrixRunCatalog",
    "MatrixView",
    "build_matrix_view",
    "build_safe_paper_registry",
    "restore_completed_matrix_runs",
]
