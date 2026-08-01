"""Presentation-only rendering for orthogonal workspace status axes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import streamlit as st


def _status_record(workspace: Mapping[str, Any], field: str) -> Mapping[str, Any]:
    record = workspace.get(field)
    if not isinstance(record, Mapping):
        raise TypeError(f"workspace {field} status must be a mapping")
    return record


def _render_readiness(container: Any, record: Mapping[str, Any]) -> None:
    state = record.get("state")
    if state == "ready":
        container.success("Ready")
    elif state == "not_ready":
        container.warning("Not ready")
    else:
        container.error("Readiness unavailable")
    reason = record.get("reason")
    if isinstance(reason, str) and reason:
        container.caption(reason)


def _render_operation(container: Any, record: Mapping[str, Any]) -> None:
    state = record.get("state")
    if state == "idle":
        container.info("Idle")
    elif state == "running":
        container.warning("Running")
    elif state == "failed":
        container.error("Operation failed")
    else:
        container.error("Operation state unavailable")
    message = record.get("message")
    if isinstance(message, str) and message:
        container.caption(message)


def _render_outcome(container: Any, record: Mapping[str, Any]) -> None:
    state = record.get("state")
    labels = {
        "not_run": ("info", "Not run"),
        "success": ("success", "Success"),
        "partial": ("warning", "Partial"),
        "degraded": ("warning", "Degraded"),
        "failed": ("error", "Failed"),
    }
    method_name, label = labels.get(state, ("error", "Outcome unavailable"))
    getattr(container, method_name)(label)
    message = record.get("message")
    if isinstance(message, str) and message:
        container.caption(message)


def render_workspace_status(workspace: Mapping[str, Any]) -> None:
    """Render readiness, current operation, and last outcome without collapsing them."""
    st.subheader("Workspace status")
    readiness_column, operation_column, outcome_column = st.columns(3)

    readiness_column.caption("Readiness")
    _render_readiness(readiness_column, _status_record(workspace, "readiness"))

    operation_column.caption("Operation")
    _render_operation(operation_column, _status_record(workspace, "operation"))

    outcome_column.caption("Last outcome")
    _render_outcome(outcome_column, _status_record(workspace, "outcome"))
