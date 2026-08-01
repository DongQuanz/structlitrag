"""Presentation-only paper cards for the guided review UI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import streamlit as st


def render_paper_selector(
    papers: Sequence[Mapping[str, Any]],
    *,
    selected_paper_ids: Sequence[str],
    authority_key: str,
) -> tuple[str, ...]:
    """Render safe vertical cards and return exact IDs without displaying them."""
    selected = set(selected_paper_ids)
    chosen: list[str] = []
    if not papers:
        st.info("Papers will appear here when the selected source is available.")
        return ()
    for position, paper in enumerate(papers):
        paper_id = str(paper["paper_id"])
        title = str(paper["title"])
        if st.checkbox(
            title,
            value=paper_id in selected,
            key=f"simple_review_paper_{authority_key}_{position}",
        ):
            chosen.append(paper_id)
        authors = ", ".join(str(author) for author in paper["authors"])
        st.caption(f"{authors} · {paper['year']}")
    st.caption(f"Selected papers: {len(chosen)}")
    return tuple(chosen)


__all__ = ["render_paper_selector"]
