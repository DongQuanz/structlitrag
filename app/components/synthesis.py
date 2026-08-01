"""Presentation-only rendering for exact Sprint 2 synthesis outcomes."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.result_presentation import (
    CitationIdentityView,
    ExtractionStageView,
    RunPresentation,
    SynthesisStageView,
    SynthesisView,
)


def _field(container: Any, label: str, value: Any) -> None:
    if value is None or value == () or value == []:
        return
    if isinstance(value, bool):
        rendered = "yes" if value else "no"
    elif isinstance(value, tuple):
        rendered = " · ".join(str(item) for item in value)
    else:
        rendered = str(value)
    container.caption(f"{label}: {rendered}")


def _render_outcome(view: SynthesisView) -> None:
    if view.insufficient_evidence:
        st.error("Insufficient evidence")
    elif view.status == "success":
        st.success("Success")
    elif view.status == "partial":
        st.warning("Partial")
    elif view.status == "degraded":
        st.warning("Degraded local fallback — non-compliant")
    else:
        st.error("Failed")
    if view.successful_repair:
        st.success("Success after one bounded repair")
        st.caption(
            "Repair provenance records how the valid result was produced; it does not "
            "establish stronger evidence or correctness."
        )


def _render_extraction_stage(stage: ExtractionStageView) -> None:
    st.markdown("##### Extraction stage")
    _field(st, "Status", stage.status)
    _field(st, "Model", stage.model)
    _field(st, "Papers total", stage.papers_total)
    _field(st, "Papers with usable evidence", stage.papers_with_usable_evidence)
    _field(st, "Papers with unavailable evidence", stage.papers_with_unavailable_evidence)
    _field(st, "Papers completed by model", stage.papers_completed_by_model)
    _field(st, "Papers using fallback", stage.papers_using_fallback)
    _field(st, "Fallback reasons", stage.fallback_reasons)


def _render_synthesis_stage(stage: SynthesisStageView) -> None:
    st.markdown("##### Synthesis stage")
    _field(st, "Status", stage.status)
    _field(st, "Model", stage.model)
    _field(st, "API completed", stage.api_completed)
    _field(st, "Attempts", stage.attempts)
    _field(st, "Bounded repair attempted", stage.repair_attempted)
    _field(st, "Repair API completed", stage.repair_api_completed)
    _field(st, "Initial validation failures", stage.initial_validation_failures)
    _field(st, "Repair validation failures", stage.repair_validation_failures)
    _field(
        st,
        "Initial missing terminal citation indexes",
        stage.initial_missing_terminal_citation_indexes,
    )
    _field(
        st,
        "Repair missing terminal citation indexes",
        stage.repair_missing_terminal_citation_indexes,
    )


def _render_registry(entries: tuple[CitationIdentityView, ...], status: str) -> None:
    if status == "unavailable":
        st.caption("Citation registry: unavailable")
        return
    if status == "invalid":
        st.warning("Citation registry is invalid and was not rendered.")
        return
    st.markdown("##### Citation identities")
    for entry in entries:
        st.caption(
            f"Canonical paper ID: {entry.paper_id} · Grounding key: "
            f"{entry.grounding_key} · Render number: {entry.render_number}"
        )


def render_synthesis_panel(run: RunPresentation) -> None:
    """Render structured final, validation, citation, model, and repair state."""
    view = run.synthesis
    st.subheader("Synthesis outcome")
    _render_outcome(view)
    _field(st, "Final status", view.status)
    _field(st, "Generation mode", view.generation_mode)
    _field(st, "Contract compliant", view.contract_compliant)
    _field(st, "Fallback reason", view.fallback_reason)
    _field(st, "Citations structurally validated", view.citations_validated)
    _field(st, "Observed word count", view.observed_word_count)
    _field(st, "Observed sentence count", view.observed_sentence_count)
    _field(st, "Observed citations", view.observed_citations)
    _field(st, "Unknown citations", view.unknown_citations)
    _field(st, "Validation failures", view.validation_failures)

    for warning in view.warnings:
        st.warning(warning)
    if view.synthesis is not None:
        st.caption("Synthesis text")
        st.text(view.synthesis)
    elif view.synthesis_omitted:
        st.warning("Synthesis text was omitted by the safe display boundary.")

    with st.expander("Validation, citation, and model-stage details"):
        _field(st, "Missing terminal citation indexes", view.missing_terminal_citation_indexes)
        if view.citation_sentences:
            st.markdown("##### Citation diagnostics")
            for sentence in view.citation_sentences:
                st.caption(
                    f"Sentence {sentence.index} · recognized citation: "
                    f"{sentence.has_recognized_citation} · terminal citation: "
                    f"{sentence.has_terminal_citation} · observed: "
                    f"{' · '.join(sentence.observed_citations) or 'none'}"
                )
        _render_registry(view.citation_registry, view.citation_registry_status)
        if view.extraction_stage is not None:
            _render_extraction_stage(view.extraction_stage)
        if view.synthesis_stage is not None:
            _render_synthesis_stage(view.synthesis_stage)
