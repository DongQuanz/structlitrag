"""Pure paper-pane presentation helpers."""

from __future__ import annotations

import html
from collections.abc import Sequence

from app.paper_discovery import PaperSummary
from app.ui.copy import text


def _authors(paper: PaperSummary) -> str:
    authors = list(paper.authors[:3])
    value = ", ".join(authors)
    if len(paper.authors) > 3:
        value += " et al."
    return value


def _abstract(paper: PaperSummary, locale: str) -> str:
    value = paper.abstract or text(locale, "papers.card.abstract_missing")
    compact = " ".join(value.split())
    return compact if len(compact) <= 260 else compact[:259].rstrip() + "…"


def empty_search_html(locale: str, status: str | None = None) -> str:
    key = {
        "no_results": "papers.search.no_results",
        "unavailable": "papers.search.unavailable",
        "failed": "papers.search.failed",
        "invalid": "papers.search.invalid",
    }.get(status, "papers.empty")
    css_class = "slr-error" if status in {"unavailable", "failed", "invalid"} else "slr-empty"
    return f'<div class="{css_class}">{html.escape(text(locale, key))}</div>'


def render_paper_cards(papers: Sequence[PaperSummary], *, locale: str) -> str:
    if not papers:
        return empty_search_html(locale)
    cards = []
    for paper in papers:
        title = html.escape(paper.title)
        if paper.source_url:
            title = (
                f'<a href="{html.escape(paper.source_url)}" target="_blank" '
                f'rel="noopener noreferrer">{title}</a>'
            )
        chips = "".join(
            f'<span class="slr-chip">{html.escape(category)}</span>'
            for category in paper.categories[:3]
        )
        cards.append(
            '<article class="slr-paper-card">'
            f"<h3>{title}</h3>"
            f"<p>{html.escape(_authors(paper))} · {paper.year}</p>"
            f"<div>{chips}</div>"
            f"<p>{html.escape(_abstract(paper, locale))}</p>"
            "</article>"
        )
    return f'<div class="slr-paper-grid">{"".join(cards)}</div>'


def paper_choices(papers: Sequence[PaperSummary]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (f"{paper.title} — {_authors(paper)} ({paper.year})", str(index))
        for index, paper in enumerate(papers)
    )


def render_basket(papers: Sequence[PaperSummary], *, locale: str) -> str:
    if not papers:
        return f'<div class="slr-empty">{html.escape(text(locale, "papers.minimum"))}</div>'
    items = "".join(
        '<div class="slr-basket-item">'
        f'<span class="slr-basket-index">{index}</span>'
        f"<span>{html.escape(paper.title)}</span>"
        "</div>"
        for index, paper in enumerate(papers, start=1)
    )
    return f'<div class="slr-basket">{items}</div>'


def basket_choices(papers: Sequence[PaperSummary]) -> tuple[tuple[str, str], ...]:
    return tuple((paper.title, str(index)) for index, paper in enumerate(papers))


__all__ = [
    "basket_choices",
    "empty_search_html",
    "paper_choices",
    "render_basket",
    "render_paper_cards",
]
