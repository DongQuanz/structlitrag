"""Presentation-only fixed/local corpus readiness panel."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import streamlit as st


def _display(value: Any, fallback: str = "Unavailable") -> str:
    return str(value) if value is not None and value != "" else fallback


def render_corpus_panel(corpus: Mapping[str, Any]) -> None:
    """Render only validated, portable corpus view-model fields."""
    st.subheader("Configured corpus")
    source_mode = {
        "fixed_local": "Fixed/local",
        "topic_selected": "Topic-selected",
    }.get(corpus.get("source_mode"), "Unavailable")

    identity_columns = st.columns(4)
    identity_columns[0].metric("Source mode", source_mode)
    identity_columns[1].metric("Corpus", _display(corpus.get("name"), "Not loaded"))
    identity_columns[2].metric("Papers", _display(corpus.get("paper_count"), "—"))
    identity_columns[3].metric("Chunks", _display(corpus.get("chunk_count"), "—"))

    fingerprint = corpus.get("fingerprint")
    if fingerprint:
        st.caption(f"Corpus fingerprint: `{fingerprint}`")
    else:
        st.caption("Corpus fingerprint is unavailable until explicit validation succeeds.")

    redistribution_policy = corpus.get("redistribution_policy")
    if redistribution_policy:
        st.caption(f"Redistribution policy: {redistribution_policy}")

    rights_statuses = corpus.get("rights_statuses", [])
    if rights_statuses:
        st.warning(f"Rights status on source records: {', '.join(rights_statuses)}")

    licenses = corpus.get("licenses", [])
    if licenses:
        st.caption(f"Licence information on source records: {', '.join(licenses)}")

    for warning in corpus.get("policy_warnings", []):
        st.warning(warning)
