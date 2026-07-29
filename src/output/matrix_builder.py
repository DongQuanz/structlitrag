"""Deterministic paper-by-dimension Literature Matrix core.

Scope
-----
This module aggregates already-completed Sprint 2 ``AnalysisRun`` objects into one
JSON-safe paper-by-dimension artifact. It performs no retrieval, no model calls, no file
I/O, and imports nothing from the synthesis or Anthropic layers.

Guarantees
----------
* Every row carries all five canonical dimensions in canonical order.
* ``usable``, ``unavailable`` and ``not_run`` evidence states stay distinguishable, and a
  missing summary is never replaced by invented text.
* Row order depends only on ``paper_id``, and metadata resolution walks dimensions in
  canonical order, so the output does not depend on input iteration order.
* Input runs and their nested Sprint 2 results are never mutated.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable, Mapping, TypedDict

from src.application.models import VALID_OUTCOME_STATES, AnalysisRun

CANONICAL_DIMENSIONS: tuple[str, ...] = (
    "Problem",
    "Method",
    "Dataset",
    "Results",
    "Limitations",
)
LITERATURE_MATRIX_SCHEMA_VERSION = 1

_EVIDENCE_USABLE = "usable"
_EVIDENCE_UNAVAILABLE = "unavailable"
_EVIDENCE_NOT_RUN = "not_run"

_DISPLAY_UNAVAILABLE = "Evidence unavailable"
_DISPLAY_NOT_RUN = "Not run"

# Behavioural equivalent of the private Sprint 2 ``_is_na`` helper. Duplicated on purpose:
# the matrix core must not import the synthesis package.
_NOT_APPLICABLE_RE = re.compile(
    r"^(?:n\s*/\s*a|not\s+applicable|insufficient\s+(?:evidence|context|information))"
    r"(?:\b|[.:\s-])",
    flags=re.IGNORECASE,
)
_INTEGER_RE = re.compile(r"^[+-]?\d+$")


class MatrixCell(TypedDict):
    """One paper-by-dimension evidence cell."""

    text: str | None
    evidence_status: str
    run_status: str | None
    extraction_status: str | None
    generation_mode: str | None
    fallback_reason: str | None
    error_type: str | None


class MatrixRow(TypedDict):
    """One paper with all five canonical dimension cells."""

    paper_id: str
    title: str | None
    authors: str | list[str] | None
    year: int | str | None
    dimensions: dict[str, MatrixCell]


class LiteratureMatrix(TypedDict):
    """Versioned, JSON-safe literature matrix artifact."""

    schema_version: int
    topic: str
    corpus_id: str
    index_id: str
    dimensions_present: list[str]
    rows: list[MatrixRow]


def _normalized_topic(topic: str) -> str:
    return unicodedata.normalize("NFC", topic.strip())


def _is_unavailable_text(summary: str) -> bool:
    normalized = summary.strip().strip('"').strip("'").strip()
    return _NOT_APPLICABLE_RE.match(normalized) is not None


def _not_run_cell() -> MatrixCell:
    return {
        "text": None,
        "evidence_status": _EVIDENCE_NOT_RUN,
        "run_status": None,
        "extraction_status": None,
        "generation_mode": None,
        "fallback_reason": None,
        "error_type": None,
    }


def _title_value(value: Any, paper_id: str) -> tuple[str, str] | None:
    """Return ``(stored, comparison_key)`` for a title, or ``None`` when absent."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"paper {paper_id!r} has an unsupported title type: {type(value).__name__}"
        )
    stripped = value.strip()
    if not stripped:
        return None
    return value, stripped


def _authors_value(value: Any, paper_id: str) -> tuple[str | list[str], tuple[str, ...]] | None:
    """Return ``(stored, comparison_key)`` for authors, or ``None`` when absent.

    A plain string and a one-item list compare equal; comma-delimited strings are never
    split, so the stored representation is preserved verbatim.
    """
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        return value, (stripped,)
    if isinstance(value, list):
        names: list[str] = []
        for index, item in enumerate(value):
            if not isinstance(item, str):
                raise ValueError(
                    f"paper {paper_id!r} has an unsupported authors[{index}] type: "
                    f"{type(item).__name__}"
                )
            stripped_item = item.strip()
            if stripped_item:
                names.append(stripped_item)
        if not names:
            return None
        return list(value), tuple(names)
    raise ValueError(f"paper {paper_id!r} has an unsupported authors type: {type(value).__name__}")


def _year_value(value: Any, paper_id: str) -> tuple[int | str, int | str] | None:
    """Return ``(stored, comparison_key)`` for a year, or ``None`` when absent."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"paper {paper_id!r} has an unsupported year type: bool")
    if isinstance(value, int):
        return value, value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        if _INTEGER_RE.fullmatch(stripped):
            return value, int(stripped)
        return value, stripped
    raise ValueError(f"paper {paper_id!r} has an unsupported year type: {type(value).__name__}")


_METADATA_READERS = {
    "title": _title_value,
    "authors": _authors_value,
    "year": _year_value,
}


def _merge_metadata(
    metadata: dict[str, dict[str, tuple[Any, Any]]],
    paper_id: str,
    info: Mapping[str, Any],
) -> None:
    """Fill missing paper metadata, rejecting conflicting non-empty values."""
    known = metadata.setdefault(paper_id, {})
    for field_name, reader in _METADATA_READERS.items():
        candidate = reader(info.get(field_name), paper_id)
        if candidate is None:
            continue
        stored, comparison_key = candidate
        if field_name not in known:
            known[field_name] = (stored, comparison_key)
            continue
        previous_stored, previous_key = known[field_name]
        if previous_key != comparison_key:
            raise ValueError(
                f"conflicting {field_name} for paper {paper_id!r}: "
                f"{previous_stored!r} != {stored!r}"
            )


def _provenance_value(info: Mapping[str, Any], field_name: str, paper_id: str) -> str | None:
    value = info.get(field_name)
    if value is None or isinstance(value, str):
        return value
    raise ValueError(
        f"paper {paper_id!r} has an unsupported {field_name} type: {type(value).__name__}"
    )


def _infer_evidence_status(summary: Any, dimension: str, paper_id: str) -> str:
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError(
            f"dimension {dimension!r} paper {paper_id!r} has no evidence_status and no "
            "non-empty summary to infer one from"
        )
    return _EVIDENCE_UNAVAILABLE if _is_unavailable_text(summary) else _EVIDENCE_USABLE


def _build_cell(
    info: Mapping[str, Any],
    *,
    dimension: str,
    paper_id: str,
    run_status: str,
) -> MatrixCell:
    summary = info.get("summary")
    evidence_status = info.get("evidence_status")
    if evidence_status is None:
        evidence_status = _infer_evidence_status(summary, dimension, paper_id)
    elif not isinstance(evidence_status, str) or evidence_status not in {
        _EVIDENCE_USABLE,
        _EVIDENCE_UNAVAILABLE,
    }:
        raise ValueError(
            f"dimension {dimension!r} paper {paper_id!r} has an invalid evidence_status: "
            f"{evidence_status!r}"
        )

    text: str | None = None
    if evidence_status == _EVIDENCE_USABLE:
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError(
                f"dimension {dimension!r} paper {paper_id!r} declares usable evidence but "
                "summary is missing or empty"
            )
        text = summary

    return {
        "text": text,
        "evidence_status": evidence_status,
        "run_status": run_status,
        "extraction_status": _provenance_value(info, "extraction_status", paper_id),
        "generation_mode": _provenance_value(info, "generation_mode", paper_id),
        "fallback_reason": _provenance_value(info, "fallback_reason", paper_id),
        "error_type": _provenance_value(info, "error_type", paper_id),
    }


def _dimension_summaries(run: AnalysisRun, dimension: str) -> tuple[str, dict[str, Any]]:
    """Return ``(run_status, paper_summaries)`` from a detached Sprint 2 result."""
    result = run.to_sprint2_result()
    result_dimension = result.get("dimension")
    if result_dimension != dimension:
        raise ValueError(
            f"dimension {dimension!r} sprint2_result.dimension does not match its request: "
            f"{result_dimension!r}"
        )
    result_topic = result.get("topic")
    if not isinstance(result_topic, str) or _normalized_topic(result_topic) != _normalized_topic(
        run.request.topic
    ):
        raise ValueError(
            f"dimension {dimension!r} sprint2_result.topic does not match its request: "
            f"{result_topic!r}"
        )
    run_status = result.get("status")
    if not isinstance(run_status, str) or run_status not in VALID_OUTCOME_STATES:
        raise ValueError(
            f"dimension {dimension!r} has an unsupported sprint2_result.status: {run_status!r}"
        )
    summaries = result.get("paper_summaries")
    if not isinstance(summaries, dict):
        raise ValueError(
            f"dimension {dimension!r} sprint2_result.paper_summaries must be an object"
        )
    for paper_id, info in summaries.items():
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise ValueError(
                f"dimension {dimension!r} has an empty sprint2_result.paper_summaries paper_id"
            )
        if not isinstance(info, Mapping):
            raise ValueError(
                f"dimension {dimension!r} sprint2_result.paper_summaries[{paper_id!r}] "
                "must be an object"
            )
    return str(run_status), summaries


def build_literature_matrix(runs: Iterable[AnalysisRun]) -> LiteratureMatrix:
    """Aggregate one run per canonical dimension into a deterministic literature matrix.

    Raises:
        TypeError: if an element is not an ``AnalysisRun``.
        ValueError: on mixed topic/corpus/index identity, duplicate dimensions, invalid
            paper identity, conflicting paper metadata, or evidence that cannot be
            classified without inventing a summary.
    """
    materialized = list(runs)
    for index, run in enumerate(materialized):
        if not isinstance(run, AnalysisRun):
            raise TypeError(f"runs[{index}] must be an AnalysisRun, received {type(run).__name__}")

    if not materialized:
        return {
            "schema_version": LITERATURE_MATRIX_SCHEMA_VERSION,
            "topic": "",
            "corpus_id": "",
            "index_id": "",
            "dimensions_present": [],
            "rows": [],
        }

    first = materialized[0]
    topic = _normalized_topic(first.request.topic)
    corpus_id = first.corpus_id
    index_id = first.index_id

    runs_by_dimension: dict[str, AnalysisRun] = {}
    for index, run in enumerate(materialized):
        dimension = run.request.dimension
        if dimension not in CANONICAL_DIMENSIONS:
            raise ValueError(f"runs[{index}].request.dimension is not canonical: {dimension!r}")
        if dimension in runs_by_dimension:
            raise ValueError(f"duplicate analysis run for dimension {dimension!r}")
        run_topic = _normalized_topic(run.request.topic)
        if run_topic != topic:
            raise ValueError(f"conflicting request.topic across runs: {topic!r} != {run_topic!r}")
        if run.corpus_id != corpus_id:
            raise ValueError(
                f"conflicting corpus_id across runs: {corpus_id!r} != {run.corpus_id!r}"
            )
        if run.index_id != index_id:
            raise ValueError(f"conflicting index_id across runs: {index_id!r} != {run.index_id!r}")
        runs_by_dimension[dimension] = run

    dimensions_present = [
        dimension for dimension in CANONICAL_DIMENSIONS if dimension in runs_by_dimension
    ]

    run_statuses: dict[str, str] = {}
    summaries_by_dimension: dict[str, dict[str, Any]] = {}
    metadata: dict[str, dict[str, tuple[Any, Any]]] = {}
    for dimension in dimensions_present:
        run_status, summaries = _dimension_summaries(runs_by_dimension[dimension], dimension)
        run_statuses[dimension] = run_status
        summaries_by_dimension[dimension] = summaries
        for paper_id, info in summaries.items():
            _merge_metadata(metadata, paper_id, info)

    rows: list[MatrixRow] = []
    for paper_id in sorted(metadata):
        known = metadata[paper_id]
        dimensions: dict[str, MatrixCell] = {}
        for dimension in CANONICAL_DIMENSIONS:
            summaries = summaries_by_dimension.get(dimension, {})
            info = summaries.get(paper_id)
            if info is None:
                dimensions[dimension] = _not_run_cell()
                continue
            dimensions[dimension] = _build_cell(
                info,
                dimension=dimension,
                paper_id=paper_id,
                run_status=run_statuses[dimension],
            )
        rows.append(
            {
                "paper_id": paper_id,
                "title": known["title"][0] if "title" in known else None,
                "authors": known["authors"][0] if "authors" in known else None,
                "year": known["year"][0] if "year" in known else None,
                "dimensions": dimensions,
            }
        )

    return {
        "schema_version": LITERATURE_MATRIX_SCHEMA_VERSION,
        "topic": topic,
        "corpus_id": corpus_id,
        "index_id": index_id,
        "dimensions_present": dimensions_present,
        "rows": rows,
    }


def _display_authors(value: Any, row_index: int) -> str | None:
    if value is None:
        return value
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"matrix.rows[{row_index}].authors must not be blank")
        return value
    if isinstance(value, list):
        if not value:
            raise ValueError(f"matrix.rows[{row_index}].authors must not be an empty list")
        for index, item in enumerate(value):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"matrix.rows[{row_index}].authors[{index}] must be a non-empty string"
                )
        return ", ".join(value)
    raise ValueError(
        f"matrix.rows[{row_index}].authors must be a string, list or null, "
        f"received {type(value).__name__}"
    )


def _display_title(value: Any, row_index: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"matrix.rows[{row_index}].title must be a non-empty string or null")
    return value


def _display_year(value: Any, row_index: int) -> int | str | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise ValueError(f"matrix.rows[{row_index}].year must be an integer, string or null")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"matrix.rows[{row_index}].year must not be blank")
    return value


def _display_text(cell: Mapping[str, Any], row_index: int, dimension: str) -> str:
    evidence_status = cell.get("evidence_status")
    if evidence_status == _EVIDENCE_USABLE:
        text = cell.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"matrix.rows[{row_index}].dimensions[{dimension!r}] declares usable evidence "
                "but text is missing or empty"
            )
        return text
    if evidence_status == _EVIDENCE_UNAVAILABLE:
        return _DISPLAY_UNAVAILABLE
    if evidence_status == _EVIDENCE_NOT_RUN:
        return _DISPLAY_NOT_RUN
    raise ValueError(
        f"matrix.rows[{row_index}].dimensions[{dimension!r}] has an invalid evidence_status: "
        f"{evidence_status!r}"
    )


def to_display_rows(matrix: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Flatten a literature matrix into display rows without mutating it.

    Raises:
        ValueError: if the matrix, a row, or a cell is malformed.
    """
    if not isinstance(matrix, Mapping):
        raise ValueError(f"matrix must be a mapping, received {type(matrix).__name__}")
    schema_version = matrix.get("schema_version")
    if schema_version != LITERATURE_MATRIX_SCHEMA_VERSION:
        raise ValueError(
            f"matrix.schema_version must be {LITERATURE_MATRIX_SCHEMA_VERSION}, "
            f"received {schema_version!r}"
        )
    rows = matrix.get("rows")
    if not isinstance(rows, list):
        raise ValueError("matrix.rows must be a list")

    display_rows: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"matrix.rows[{row_index}] must be a mapping")
        paper_id = row.get("paper_id")
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise ValueError(f"matrix.rows[{row_index}].paper_id must be a non-empty string")
        dimensions = row.get("dimensions")
        if not isinstance(dimensions, Mapping):
            raise ValueError(f"matrix.rows[{row_index}].dimensions must be a mapping")

        display_row: dict[str, Any] = {
            "paper_id": paper_id,
            "title": _display_title(row.get("title"), row_index),
            "authors": _display_authors(row.get("authors"), row_index),
            "year": _display_year(row.get("year"), row_index),
        }
        for dimension in CANONICAL_DIMENSIONS:
            cell = dimensions.get(dimension)
            if not isinstance(cell, Mapping):
                raise ValueError(
                    f"matrix.rows[{row_index}].dimensions[{dimension!r}] must be a mapping"
                )
            display_row[dimension] = _display_text(cell, row_index, dimension)
        display_rows.append(display_row)
    return display_rows
