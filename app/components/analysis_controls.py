"""Presentation-only controls for preparing and confirming bounded analysis."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import streamlit as st

from app.analysis import (
    DEFAULT_TOP_K,
    MAX_TOP_K,
    MIN_TOP_K,
    SCOPE_ALL,
    SCOPE_ONE,
)
from src.dimensions import CANONICAL_DIMENSIONS


@dataclass(frozen=True)
class AnalysisControlIntent:
    """Current portable widget values and any explicit action clicked this rerun."""

    topic: str
    dimension: str
    top_k: int
    prepare_scope: str | None
    confirm_requested: bool


def _render_pending_plan(plan: Mapping[str, Any]) -> None:
    st.markdown("#### Prepared analysis plan")
    scope_label = "one canonical dimension" if plan["scope"] == SCOPE_ONE else "all five dimensions"
    st.caption(
        f"Scope: {scope_label} · Topic: {plan['topic']} · top_k: {plan['top_k']} · "
        f"search_k: {plan['search_k']}"
    )
    st.caption("Prepared dimensions: " + " · ".join(plan["dimensions"]))

    bound = plan["call_bound"]
    first, second = st.columns(2)
    first.metric("Logical model-call upper bound", bound["logical_model_calls"])
    second.metric("Provider-attempt upper bound", bound["provider_attempts"])
    st.caption(
        "Conservative upper bound: "
        f"Haiku extraction {bound['haiku_extraction_logical_calls']}; "
        f"initial Sonnet synthesis {bound['sonnet_synthesis_logical_calls']}; "
        f"optional Sonnet semantic repair {bound['sonnet_repair_logical_calls']}."
    )
    policy = plan["client_policy"]
    st.info(
        "Interactive transport policy: timeout "
        f"{policy['timeout_seconds']} seconds · maximum transport retries "
        f"{policy['max_transport_retries']} · maximum semantic repair attempts "
        f"{policy['repair_attempt_limit']}."
    )
    st.caption(
        "Actual calls may be lower when fewer unique papers are selected, evidence is "
        "unavailable, synthesis does not run, or semantic repair is not eligible."
    )
    st.caption(
        "Prepared logical run keys: " + " · ".join(key[:12] for key in plan["logical_run_keys"])
    )
    duplicate_keys = plan["duplicate_logical_run_keys"]
    if duplicate_keys:
        st.warning(
            "Completed identical run detected. Confirmation authorizes only: "
            + " · ".join(key[:12] for key in duplicate_keys)
        )


def _render_progress(records: list[dict[str, Any]]) -> None:
    if not records:
        return
    st.markdown("#### Structured progress")
    for record in records:
        position = ""
        if record["dimension_index"] is not None and record["total_dimensions"] is not None:
            position = f" {record['dimension_index']}/{record['total_dimensions']}"
        count = f" · items {record['item_count']}" if record["item_count"] is not None else ""
        st.caption(
            f"{record['sequence']}. {record['dimension']}{position} · "
            f"{record['stage']} {record['state']}{count}"
        )


def _render_run_summaries(records: list[dict[str, Any]]) -> None:
    if not records:
        return
    st.markdown("#### Preserved analysis runs")
    for record in records:
        result = record.get("sprint2_result", {})
        st.caption(
            f"{record['request']['dimension']} · {result.get('status', 'unavailable')} · "
            f"run {record['run_id'][:12]} · logical {record['logical_run_key'][:12]}"
        )


def render_analysis_controls(workspace: Mapping[str, Any]) -> AnalysisControlIntent:
    """Render bounded inputs and return only deliberate button intents."""
    st.subheader("Analysis controls")
    st.caption("Prepare exact identities first; execution always requires a separate click.")

    analysis = workspace.get("analysis")
    if not isinstance(analysis, Mapping):
        raise TypeError("workspace analysis state must be a mapping")
    pending = analysis.get("pending_plan")
    default_topic = pending.get("topic", "") if isinstance(pending, Mapping) else ""
    default_dimension = (
        pending.get("selected_dimension", CANONICAL_DIMENSIONS[0])
        if isinstance(pending, Mapping)
        else CANONICAL_DIMENSIONS[0]
    )
    default_top_k = (
        pending.get("top_k", DEFAULT_TOP_K) if isinstance(pending, Mapping) else DEFAULT_TOP_K
    )

    topic = st.text_input(
        "Topic",
        value=str(default_topic),
        placeholder="e.g. vision transformer",
    )
    dimension = st.selectbox(
        "Canonical dimension",
        CANONICAL_DIMENSIONS,
        index=CANONICAL_DIMENSIONS.index(str(default_dimension)),
    )
    top_k = int(
        st.number_input(
            "top_k",
            min_value=MIN_TOP_K,
            max_value=MAX_TOP_K,
            value=int(default_top_k),
            step=1,
        )
    )

    readiness = workspace.get("readiness", {})
    running = workspace.get("operation", {}).get("state") == "running"
    enabled = (
        isinstance(readiness, Mapping)
        and readiness.get("state") == "ready"
        and readiness.get("analysis_eligible") is True
        and not running
    )
    st.sidebar.divider()
    st.sidebar.caption("Analysis actions")
    prepare_one = st.sidebar.button(
        "Prepare one dimension",
        type="primary",
        disabled=not enabled,
        use_container_width=True,
    )
    prepare_all = st.sidebar.button(
        "Prepare all five dimensions",
        type="secondary",
        disabled=not enabled,
        use_container_width=True,
    )

    if isinstance(pending, Mapping):
        _render_pending_plan(pending)
    confirm_requested = st.sidebar.button(
        "Confirm and execute prepared analysis",
        type="primary",
        disabled=not isinstance(pending, Mapping) or not enabled,
        use_container_width=True,
    )

    progress = analysis.get("progress")
    runs = analysis.get("runs")
    _render_progress(progress if isinstance(progress, list) else [])
    _render_run_summaries(runs if isinstance(runs, list) else [])

    prepare_scope = SCOPE_ONE if prepare_one else SCOPE_ALL if prepare_all else None
    return AnalysisControlIntent(
        topic=topic,
        dimension=str(dimension),
        top_k=top_k,
        prepare_scope=prepare_scope,
        confirm_requested=confirm_requested,
    )
