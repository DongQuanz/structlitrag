"""Minimal T04 review output without T05 downloads or reference polish."""

from __future__ import annotations

from typing import Any

import streamlit as st


def render_review_result(result: Any | None) -> None:
    """Render only the validated literature-review draft and one safe warning."""
    st.header("Literature review")
    if result is None:
        st.caption("Your generated literature-review draft will appear here.")
        return
    status = getattr(getattr(result, "status", None), "value", None)
    if status != "success":
        st.warning("Some selected dimensions were not completed fully. Review the draft carefully.")
    st.markdown(result.literature_review)


__all__ = ["render_review_result"]
