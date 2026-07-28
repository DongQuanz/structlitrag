"""Presentation-only manifest-driven index readiness panel."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import streamlit as st


def _display(value: Any, fallback: str = "Unavailable") -> str:
    return str(value) if value is not None and value != "" else fallback


def render_index_panel(index: Mapping[str, Any]) -> None:
    """Render only accepted lifecycle and manifest-derived fields."""
    st.subheader("Active index")

    lifecycle_state = index.get("lifecycle_state")
    safe_action = index.get("safe_action")
    status_columns = st.columns(4)
    status_columns[0].metric("Lifecycle", _display(lifecycle_state, "Not inspected"))
    status_columns[1].metric("Safe action", _display(safe_action, "Inspect"))
    status_columns[2].metric("Index fingerprint", _display(index.get("fingerprint"), "—"))
    status_columns[3].metric("Generation", _display(index.get("generation"), "—"))

    disposition = index.get("disposition")
    if disposition:
        labels = {
            "reused": "Compatible generation reused",
            "built": "New compatible generation built",
            "rebuilt": "New compatible generation rebuilt",
        }
        st.caption(labels.get(disposition, "Index disposition unavailable"))

    manifest_fields = (
        ("Embedding provider", index.get("embedding_provider")),
        ("Embedding model", index.get("embedding_model")),
        ("Embedding revision", index.get("embedding_revision")),
        ("Vector dimension", index.get("vector_dimension")),
        (
            "Normalization declared",
            (
                "Yes"
                if index.get("normalized") is True
                else "No"
                if index.get("normalized") is False
                else None
            ),
        ),
        ("FAISS/index type", index.get("index_type")),
        ("Metadata schema", index.get("metadata_schema_version")),
        ("Indexed chunks", index.get("chunk_count")),
    )
    if any(value is not None for _, value in manifest_fields):
        detail_columns = st.columns(2)
        for position, (label, value) in enumerate(manifest_fields):
            detail_columns[position % 2].caption(f"{label}: {_display(value)}")

    warning = index.get("warning")
    if warning:
        if lifecycle_state == "compatible":
            st.success(warning)
        else:
            st.warning(warning)
