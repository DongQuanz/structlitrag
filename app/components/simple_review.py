"""Guided three-step Streamlit controls and high-level progress."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import streamlit as st

from app.simple_review import (
    ARXIV_SOURCE,
    FIXED_SOURCE,
    SOURCE_LABELS,
    generation_unavailable_reason,
    progress_label,
)
from src.dimensions import CANONICAL_DIMENSIONS


@dataclass(frozen=True)
class SourceTopicIntent:
    source_mode: str
    topic: str
    search_requested: bool


class ReviewProgressDisplay:
    """One Streamlit status region containing only four public stages."""

    def __init__(self) -> None:
        self._status = st.status("Preparing papers", expanded=True)
        self._labels: list[str] = []

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(self._labels)

    def callback(self, event: Any) -> None:
        label = progress_label(event)
        if label is None or label in self._labels:
            return
        self._labels.append(label)
        self._status.write(label)
        self._status.update(label=label, state="running", expanded=True)

    def finish(self, *, successful: bool) -> None:
        self._status.update(
            state="complete" if successful else "error",
            expanded=not successful,
        )


def render_source_topic_controls(state: dict[str, Any]) -> SourceTopicIntent:
    """Render step 1 and return deliberate search intent only."""
    st.header("1. Choose source and topic")
    modes = (FIXED_SOURCE, ARXIV_SOURCE)
    source_mode = st.radio(
        "Source",
        modes,
        index=modes.index(state["source_mode"]),
        format_func=SOURCE_LABELS.__getitem__,
        horizontal=True,
        key="simple_review_source",
        help="Choose the configured local corpus or search arXiv metadata.",
    )
    topic = st.text_input(
        "Topic",
        value=state["topic"],
        placeholder="e.g. vision transformer methods",
        key="simple_review_topic",
        help="Describe the literature-review topic in a short phrase.",
    )
    search_requested = False
    if source_mode == ARXIV_SOURCE:
        search_requested = st.button(
            "Search papers",
            type="secondary",
            key="simple_review_search",
        )
    return SourceTopicIntent(
        source_mode=str(source_mode),
        topic=topic,
        search_requested=search_requested,
    )


def render_dimension_controls(state: dict[str, Any]) -> tuple[str, ...]:
    """Render step 3 with the canonical dimensions and one Generate action."""
    st.header("3. Choose dimensions and generate")
    selected = st.multiselect(
        "Canonical dimensions",
        CANONICAL_DIMENSIONS,
        default=state["dimensions"],
        key="simple_review_dimensions",
        help="All five are selected by default; choose at least one.",
    )
    return tuple(dimension for dimension in CANONICAL_DIMENSIONS if dimension in selected)


def render_generate_action(state: dict[str, Any]) -> bool:
    """Render the single primary action with concise disabled guidance."""
    reason = generation_unavailable_reason(state)
    requested = st.button(
        "Generate literature review",
        type="primary",
        disabled=reason is not None,
        key="simple_review_generate",
        use_container_width=True,
    )
    if reason is not None:
        st.caption(reason)
    return requested


def render_notice(notice: Any) -> None:
    """Render one allowlisted safe operation notice."""
    if not isinstance(notice, dict):
        return
    method = notice.get("level")
    if method in {"info", "warning", "error"}:
        getattr(st, method)(notice["message"])


__all__ = [
    "ReviewProgressDisplay",
    "SourceTopicIntent",
    "render_dimension_controls",
    "render_generate_action",
    "render_notice",
    "render_source_topic_controls",
]
