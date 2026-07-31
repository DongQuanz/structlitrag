"""Explicit, deterministic review/export step for the active workspace."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import streamlit as st

from app.components.workspace import active_outcome, active_run_records

if TYPE_CHECKING:
    from app.readiness import FixedLocalInputs
    from src.output.matrix_builder import LiteratureMatrix


def _build_export(
    workspace: Mapping[str, Any],
    matrix: LiteratureMatrix,
    *,
    inputs: FixedLocalInputs,
    get_index_handle: Callable[[str, str, str], Any | None],
):
    from src.application.index_manifest import load_corpus_manifest
    from src.application.models import AnalysisRun
    from src.output.exporter import build_workspace_export

    corpus_id = workspace.get("corpus_id")
    index_id = workspace.get("index_id")
    generation = workspace.get("index_generation")
    if not all(isinstance(value, str) and value for value in (corpus_id, index_id, generation)):
        raise ValueError("complete active identities are required")
    handle = get_index_handle(corpus_id, index_id, generation)
    if handle is None:
        raise ValueError("the exact active index handle is unavailable")
    manifest = load_corpus_manifest(inputs.manifest_path)
    if manifest.corpus_id != corpus_id or handle.manifest.index_id != index_id:
        raise ValueError("active export identity changed")
    active_records = active_run_records(
        workspace["analysis"]["runs"],
        corpus_id=corpus_id,
        index_id=index_id,
    )
    runs = tuple(AnalysisRun.from_dict(record) for record in active_records)
    if not runs:
        raise ValueError("at least one exact active completed analysis is required")
    exported_at = max(run.completed_at for run in runs)
    return build_workspace_export(
        exported_at=exported_at,
        corpus_manifest=manifest,
        index_manifest=handle.manifest,
        completed_analyses=runs,
        outcome=active_outcome(active_records, corpus_id=corpus_id, index_id=index_id),
        literature_matrix=matrix,
        paper_registry=workspace["corpus"]["paper_registry"],
    )


def render_review_export(
    workspace: Mapping[str, Any],
    matrix: LiteratureMatrix | None,
    *,
    inputs: FixedLocalInputs,
    get_index_handle: Callable[[str, str, str], Any | None],
) -> None:
    """Render exports only after one explicit user request."""
    st.header("Review / Export")
    st.caption(
        "Canonical JSON is the source of truth; every other file is a deterministic derived view."
    )
    enabled = matrix is not None and bool(
        active_run_records(
            workspace["analysis"]["runs"],
            corpus_id=workspace.get("corpus_id"),
            index_id=workspace.get("index_id"),
        )
    )
    if not st.button("Prepare review and exports", disabled=not enabled):
        return
    try:
        from src.output import (
            canonical_workspace_json_bytes,
            literature_review_bytes,
            render_literature_review,
            render_workspace_bibtex,
            render_workspace_citations,
            workspace_markdown_bytes,
        )

        export = _build_export(
            workspace,
            matrix,
            inputs=inputs,
            get_index_handle=get_index_handle,
        )
        canonical = canonical_workspace_json_bytes(export)
        review = render_literature_review(export)
        st.warning(
            "Generated draft requiring human verification; it is not a systematic "
            "review or publication-ready manuscript."
        )
        st.markdown(review)
        st.download_button(
            "Download canonical JSON",
            canonical,
            file_name="structlitrag-workspace.json",
            mime="application/json",
        )
        st.download_button(
            "Download workspace Markdown",
            workspace_markdown_bytes(export),
            file_name="structlitrag-workspace.md",
            mime="text/markdown",
        )
        st.download_button(
            "Download literature-review draft",
            literature_review_bytes(export),
            file_name="structlitrag-literature-review.md",
            mime="text/markdown",
        )
        st.download_button(
            "Download citation text",
            render_workspace_citations(export).encode("utf-8"),
            file_name="structlitrag-citations.txt",
            mime="text/plain",
        )
        st.download_button(
            "Download BibTeX",
            render_workspace_bibtex(export).encode("utf-8"),
            file_name="structlitrag-references.bib",
            mime="application/x-bibtex",
        )
    except Exception:
        st.error(
            "Review/export preparation failed safely because the active canonical "
            "workspace could not be validated."
        )
