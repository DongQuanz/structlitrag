"""Review-first public result rendering with deterministic in-memory downloads."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from app.review_result import (
    BIBTEX_FILENAME,
    BIBTEX_MIME,
    REVIEW_MARKDOWN_FILENAME,
    REVIEW_MARKDOWN_MIME,
    build_public_review_result,
)
from src.application.models import GenerateReviewResult


def render_review_result(
    result: GenerateReviewResult | None,
    *,
    on_start_another_review: Callable[[], None],
) -> None:
    """Render one source-neutral validated public result in review-first order."""
    st.header("Literature review")
    if result is None:
        st.caption("Your generated literature-review draft will appear here.")
        return
    try:
        public = build_public_review_result(result)
    except Exception:
        st.error("The review result could not be displayed safely. Click Generate again.")
        return

    if public.quality_notice is not None:
        st.warning(public.quality_notice)
    st.markdown(public.review_display_markdown)
    st.caption(public.disclaimer)

    st.subheader("Selected papers")
    for title in public.selected_titles:
        st.text(title)

    st.subheader("References")
    for reference in public.references:
        st.text(reference)

    st.download_button(
        "Download review Markdown",
        data=public.review_markdown_bytes,
        file_name=REVIEW_MARKDOWN_FILENAME,
        mime=REVIEW_MARKDOWN_MIME,
        key="simple_review_download_markdown",
    )
    st.download_button(
        "Download BibTeX",
        data=public.bibtex_bytes,
        file_name=BIBTEX_FILENAME,
        mime=BIBTEX_MIME,
        key="simple_review_download_bibtex",
    )
    st.button(
        "Start another review",
        key="simple_review_start_another",
        on_click=on_start_another_review,
    )


__all__ = ["render_review_result"]
