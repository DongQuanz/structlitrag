"""Pure configuration-pane presentation helpers."""

from __future__ import annotations

from collections.abc import Sequence

from app.paper_discovery import PaperSummary
from app.ui.copy import text
from src.dimensions import CANONICAL_DIMENSIONS


def dimension_choices(locale: str) -> tuple[tuple[str, str], ...]:
    return tuple(
        (text(locale, f"dimension.{dimension.casefold()}"), dimension)
        for dimension in CANONICAL_DIMENSIONS
    )


def render_selected_summary(papers: Sequence[PaperSummary]) -> str:
    return "\n".join(
        f"{index}. {paper.title}"
        for index, paper in enumerate(papers, start=1)
    )


__all__ = ["dimension_choices", "render_selected_summary"]
