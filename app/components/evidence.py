"""Presentation-only completed-run selection and per-paper evidence cards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import streamlit as st

from app.result_presentation import CompletedRunCatalog, EvidenceView, RunPresentation, SourceView

COMPLETED_RUN_WIDGET_KEY = "completed_run_selection"

_SOURCE_STATUS_MESSAGES = {
    "evidence_unavailable": "Evidence is unavailable for this paper.",
    "provenance_unavailable": "Provenance is unavailable for this legacy evidence record.",
    "missing_retrieval_reference": "The retrieval reference is missing.",
    "duplicate_retrieval_reference": "The retrieval reference is not unique.",
    "mismatched_retrieval_reference": "The retrieval reference does not match this paper and chunk.",
    "malformed_retrieval_reference": "The retrieval reference is malformed.",
    "source_lookup_not_loaded": "Source lookup is not loaded. Use the explicit source action.",
    "selected_run_corpus_mismatch": (
        "Exact source excerpts are unavailable for the current runtime corpus."
    ),
    "missing_source_chunk": "The exact source chunk is missing from the loaded corpus.",
    "duplicate_source_identity": "The source chunk identity is not unique.",
    "mismatched_source_paper": "The source chunk belongs to a different paper.",
    "source_text_omitted": "The exact source text was omitted by the safe display boundary.",
}


@dataclass(frozen=True)
class EvidenceIntent:
    """Presentation-only selection and explicit source-load intent."""

    selected_run_id: str | None
    load_sources_requested: bool


def render_completed_run_selector(
    catalog: CompletedRunCatalog,
    selected_run_id: str | None,
) -> str | None:
    """Select one exact run instance without collapsing shared logical keys."""
    st.subheader("Completed analysis runs")
    if catalog.invalid_record_count:
        st.warning(
            f"{catalog.invalid_record_count} portable run record(s) could not be restored safely."
        )
    if not catalog.runs:
        st.info("No valid completed portable analysis run is available.")
        return None

    options = [run.identity.run_id for run in catalog.runs]
    labels_by_run_id = {run.identity.run_id: run.identity.label for run in catalog.runs}
    default_run_id = (
        selected_run_id if selected_run_id in labels_by_run_id else catalog.runs[0].identity.run_id
    )
    if st.session_state.get(COMPLETED_RUN_WIDGET_KEY) not in options:
        st.session_state.pop(COMPLETED_RUN_WIDGET_KEY, None)
    selected_run = st.selectbox(
        "Completed run",
        options,
        index=options.index(default_run_id),
        format_func=labels_by_run_id.__getitem__,
        key=COMPLETED_RUN_WIDGET_KEY,
    )
    return str(selected_run)


def _render_field(container: Any, label: str, value: Any) -> None:
    if value is None or value == () or value == []:
        return
    if isinstance(value, tuple):
        rendered = " · ".join(str(item) for item in value)
    else:
        rendered = str(value)
    container.caption(f"{label}: {rendered}")


def _render_evidence_state(container: Any, evidence: EvidenceView) -> None:
    if evidence.evidence_status == "unavailable":
        container.warning("Evidence unavailable")
    elif evidence.generation_mode == "local_fallback":
        container.warning("Local extraction fallback")
    elif evidence.generation_mode == "none":
        container.info("Extraction not performed")
    elif evidence.extraction_status == "success" and evidence.generation_mode == "claude_haiku":
        container.success("Model extraction completed")
    elif evidence.extraction_status is not None:
        container.info(f"Extraction state: {evidence.extraction_status}")
    else:
        container.info("Extraction state unavailable")


def _render_source(source: SourceView) -> None:
    if source.status != "resolved":
        st.warning(_SOURCE_STATUS_MESSAGES.get(source.status, "Source provenance is unavailable."))
        return
    label = f"Source {source.chunk_id}"
    with st.expander(label):
        st.caption(f"Source chunk ID: {source.chunk_id}")
        st.caption(f"Retrieval reference: {source.retrieval_ref}")
        st.caption(f"Retrieval score: {source.retrieval_score}")
        if source.char_offset is None:
            st.caption("Character offset: unavailable")
        else:
            st.caption(f"Character offset: {source.char_offset}")
        if source.text is not None:
            st.text(source.text)


def _render_evidence_card(evidence: EvidenceView) -> None:
    with st.container(border=True):
        st.markdown(f"#### {evidence.title or evidence.paper_id}")
        _render_evidence_state(st, evidence)
        _render_field(st, "Canonical paper ID", evidence.paper_id)
        _render_field(st, "Authors", evidence.authors)
        _render_field(st, "Year", evidence.year)
        _render_field(st, "Evidence status", evidence.evidence_status)
        _render_field(st, "Extraction status", evidence.extraction_status)
        _render_field(st, "Extraction generation mode", evidence.generation_mode)
        _render_field(st, "Extraction model", evidence.model)
        _render_field(st, "Fallback reason", evidence.fallback_reason)
        _render_field(st, "Provenance status", evidence.provenance_status)
        _render_field(st, "Grounding key", evidence.grounding_key)
        _render_field(st, "Source chunk IDs", evidence.source_chunk_ids)
        _render_field(st, "Retrieval references", evidence.retrieval_refs)

        if evidence.evidence_status == "unavailable":
            st.warning("No usable evidence excerpt is available for this paper.")
        elif evidence.summary is not None:
            st.caption("Extracted evidence")
            st.text(evidence.summary)
        elif evidence.summary_omitted:
            st.warning("Extracted evidence text was omitted by the safe display boundary.")

        if evidence.provenance_status == "unavailable":
            st.warning("Missing provenance is explicit; no source link was inferred.")
        for source in evidence.sources:
            _render_source(source)


def render_evidence_panel(
    run: RunPresentation,
    *,
    current_corpus_id: str | None,
    source_lookup_available: bool,
) -> EvidenceIntent:
    """Render exact evidence records and return only an explicit source-load click."""
    st.subheader("Per-paper evidence")
    st.caption(
        "Provenance records evidence-set derivation. It does not establish claim-level entailment."
    )
    has_sources = any(evidence.source_chunk_ids for evidence in run.evidence)
    corpus_matches = current_corpus_id == run.corpus_id
    if not corpus_matches:
        st.warning("Exact source excerpts are unavailable for the current runtime corpus.")
    elif source_lookup_available:
        st.success("Exact source lookup is available for this runtime corpus.")
    load_requested = st.button(
        "Load source excerpts",
        type="secondary",
        disabled=not has_sources or not corpus_matches,
    )

    if not run.evidence:
        st.info("This completed run contains no per-paper evidence records.")
    for evidence in run.evidence:
        _render_evidence_card(evidence)
    return EvidenceIntent(run.identity.run_id, load_requested)
