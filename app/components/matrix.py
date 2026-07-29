"""Filtered presentation-only literature matrix component."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import streamlit as st

from app.components.evidence import _render_source
from app.matrix_presentation import MatrixRunCatalog, MatrixView
from src.dimensions import CANONICAL_DIMENSIONS

MATRIX_TOPIC_WIDGET_KEY = "matrix_topic_context"
MATRIX_PAPER_FILTER_WIDGET_KEY = "matrix_paper_filter"
MATRIX_DIMENSION_FILTER_WIDGET_KEY = "matrix_dimension_filter"
MATRIX_STATE_FILTER_WIDGET_KEY = "matrix_state_filter"
MATRIX_RUN_WIDGET_KEYS = tuple(
    f"matrix_run_selection_{dimension.casefold()}" for dimension in CANONICAL_DIMENSIONS
)
MATRIX_WIDGET_KEYS = (
    MATRIX_TOPIC_WIDGET_KEY,
    *MATRIX_RUN_WIDGET_KEYS,
    MATRIX_PAPER_FILTER_WIDGET_KEY,
    MATRIX_DIMENSION_FILTER_WIDGET_KEY,
    MATRIX_STATE_FILTER_WIDGET_KEY,
)

_ALL_PAPERS = "All papers"
_ALL_DIMENSIONS = "All dimensions"
_ALL_STATES = "All states"
_CELL_STATES = ("not_run", "unavailable", "evidence", "structural_error")


@dataclass(frozen=True, slots=True)
class MatrixIntent:
    """Exact run selection and presentation-only filters."""

    topic: str | None
    selected_run_ids: tuple[tuple[str, str], ...]
    paper_filter: str | None
    dimension_filter: str | None
    state_filter: str | None


def _selectbox(
    label: str,
    options: list[str],
    *,
    key: str,
    format_func: Any = str,
) -> str:
    if st.session_state.get(key) not in options:
        st.session_state.pop(key, None)
    return str(
        st.selectbox(
            label,
            options,
            index=0,
            key=key,
            format_func=format_func,
        )
    )


def render_matrix_controls(
    run_catalog: MatrixRunCatalog,
    *,
    current_corpus_id: str | None,
    paper_ids: tuple[str, ...],
) -> MatrixIntent:
    """Return exact selections and filters without running application services."""
    st.subheader("Evidence-derived literature matrix")
    st.caption(
        "Cells contain per-paper extraction only. Final synthesis remains outside the matrix."
    )
    if run_catalog.invalid_record_count:
        st.warning(
            f"{run_catalog.invalid_record_count} portable run record(s) are unavailable "
            "to the matrix."
        )
    if not paper_ids:
        for key in MATRIX_WIDGET_KEYS:
            st.session_state.pop(key, None)
        st.info("A safe inspected paper registry is required before matrix controls appear.")
        return MatrixIntent(None, (), None, None, None)

    topics = list(run_catalog.topics(current_corpus_id))
    if topics:
        topic = _selectbox(
            "Matrix topic",
            topics,
            key=MATRIX_TOPIC_WIDGET_KEY,
        )
    else:
        st.session_state.pop(MATRIX_TOPIC_WIDGET_KEY, None)
        topic = None
        st.info("No completed topic context is available; all matrix cells are not_run.")

    selected: list[tuple[str, str]] = []
    for dimension, key in zip(CANONICAL_DIMENSIONS, MATRIX_RUN_WIDGET_KEYS):
        candidates = (
            run_catalog.candidates(
                corpus_id=current_corpus_id,
                topic=topic,
                dimension=dimension,
            )
            if topic is not None
            else ()
        )
        if not candidates:
            st.session_state.pop(key, None)
            st.caption(f"{dimension}: no exact run selected")
            continue
        run_ids = [run.run_id for run in candidates]
        labels = {
            run.run_id: (f"{run.run_id} · logical {run.logical_run_key[:12]} · {run.completed_at}")
            for run in candidates
        }
        selected_run_id = _selectbox(
            f"Matrix {dimension} run",
            run_ids,
            key=key,
            format_func=labels.__getitem__,
        )
        selected.append((dimension, selected_run_id))

    paper_options = [_ALL_PAPERS, *paper_ids]
    paper_value = _selectbox(
        "Matrix paper filter",
        paper_options,
        key=MATRIX_PAPER_FILTER_WIDGET_KEY,
    )
    dimension_value = _selectbox(
        "Matrix dimension filter",
        [_ALL_DIMENSIONS, *CANONICAL_DIMENSIONS],
        key=MATRIX_DIMENSION_FILTER_WIDGET_KEY,
    )
    state_value = _selectbox(
        "Matrix state filter",
        [_ALL_STATES, *_CELL_STATES],
        key=MATRIX_STATE_FILTER_WIDGET_KEY,
    )
    return MatrixIntent(
        topic=topic,
        selected_run_ids=tuple(selected),
        paper_filter=None if paper_value == _ALL_PAPERS else paper_value,
        dimension_filter=(None if dimension_value == _ALL_DIMENSIONS else dimension_value),
        state_filter=None if state_value == _ALL_STATES else state_value,
    )


def _field(label: str, value: Any) -> None:
    if value is None or value == ():
        return
    rendered = " · ".join(str(item) for item in value) if isinstance(value, tuple) else value
    st.caption(f"{label}: {rendered}")


def _render_state(cell: Any) -> None:
    if cell.state == "not_run":
        st.info("Not run")
    elif cell.state == "unavailable":
        st.warning("Evidence unavailable")
    elif cell.state == "structural_error":
        st.error("Evidence record structurally unavailable")
    elif cell.generation_mode == "local_fallback" or cell.extraction_status == "degraded":
        st.warning("Local extraction fallback")
    elif cell.generation_mode == "none":
        st.info("Extraction not performed")
    elif cell.extraction_status == "success":
        st.success("Evidence extraction completed")
    else:
        st.info("Evidence-bearing cell")


def render_matrix(view: MatrixView, intent: MatrixIntent) -> None:
    """Render filtered coordinates and exact evidence identities."""
    visible = [
        cell
        for cell in view.cells
        if (intent.paper_filter is None or cell.paper_id == intent.paper_filter)
        and (intent.dimension_filter is None or cell.dimension == intent.dimension_filter)
        and (intent.state_filter is None or cell.state == intent.state_filter)
    ]
    st.caption(
        f"Visible coordinates: {len(visible)} of {len(view.cells)} · "
        f"Matrix schema: {view.schema_version}"
    )
    selected = dict(view.selected_run_ids)
    for dimension in CANONICAL_DIMENSIONS:
        run_id = selected.get(dimension)
        st.caption(f"{dimension} selected run ID: {run_id or 'not selected'}")

    if not visible:
        st.info("No matrix coordinates match the current presentation filters.")
        return

    papers_by_id = {paper.paper_id: paper for paper in view.papers}
    for cell in visible:
        with st.expander(f"{cell.paper_id} × {cell.dimension} — {cell.state}"):
            paper = papers_by_id[cell.paper_id]
            _render_state(cell)
            _field("Canonical paper ID", cell.paper_id)
            _field("Paper title", paper.title)
            _field("Authors", paper.authors)
            _field("Year", paper.year)
            _field("Canonical dimension", cell.dimension)
            _field("Cell state", cell.state)
            _field("Exact run ID", cell.run_id)
            _field("Logical run key", cell.logical_run_key)
            _field("Topic", cell.topic)
            _field("Run final state", cell.run_status)
            _field("Evidence status", cell.evidence_status)
            _field("Extraction status", cell.extraction_status)
            _field("Extraction generation mode", cell.generation_mode)
            _field("Extraction model", cell.model)
            _field("Fallback reason", cell.fallback_reason)
            _field("Provenance status", cell.provenance_status)
            _field("Grounding key", cell.grounding_key)
            _field("Render number", cell.render_number)
            _field("Source chunk IDs", cell.source_chunk_ids)
            _field("Retrieval references", cell.retrieval_refs)
            if cell.state == "unavailable":
                st.warning("Unavailable evidence contains no fabricated excerpt.")
            elif cell.summary is not None:
                st.caption("Per-paper extraction")
                st.text(cell.summary)
            elif cell.summary_omitted:
                st.warning("Extracted evidence text was omitted by the safe display boundary.")
            for source in cell.sources:
                _render_source(source)


__all__ = [
    "MATRIX_WIDGET_KEYS",
    "MatrixIntent",
    "render_matrix",
    "render_matrix_controls",
]
