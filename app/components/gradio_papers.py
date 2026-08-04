"""Pure Pane 1 presentation and deliberate paper-discovery transitions."""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse
import logging

logger = logging.getLogger(__name__)

from app.gradio_state import (
    MAX_SELECTED_PAPERS,
    MIN_SELECTED_PAPERS,
    SourceSwitchConfirmationRequired,
    add_basket_identity,
    append_search_summary,
    basket_ready,
    migrate_gradio_state,
    move_basket_identity,
    remove_basket_identity,
    set_source_mode,
)
from app.i18n import message
from app.search_runtime import (
    Pane1RuntimeRegistry,
    RuntimeAuthorityMissing,
    default_pane1_runtime,
    search_event_identity,
)

DEFAULT_ARXIV_RESULT_LIMIT = 10
ABSTRACT_CHARACTER_LIMIT = 600


@dataclass(frozen=True, slots=True)
class Pane1Services:
    """Injected accepted discovery boundaries and process-local runtime authority."""

    runtime: Pane1RuntimeRegistry
    search_service: Callable[[Any], Any]
    fixed_catalog_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.runtime, Pane1RuntimeRegistry):
            raise TypeError("runtime must be a Pane1RuntimeRegistry")
        if not callable(self.search_service):
            raise TypeError("search_service must be callable")
        if self.fixed_catalog_id is not None:
            self.runtime.fixed_catalog(self.fixed_catalog_id)


@dataclass(frozen=True, slots=True)
class PaperCard:
    """Public allowlisted paper metadata; technical identities stay machine-only."""

    paper_id: str
    source_version: str
    title: str
    authors: tuple[str, ...]
    year: int
    categories: tuple[str, ...]
    abstract: str | None
    source_url: str | None
    metadata_id: str


def _default_search_service(request: Any) -> Any:
    from src.application.discovery import search_literature_resilient

    return search_literature_resilient(request)


def default_pane1_services() -> Pane1Services:
    runtime = default_pane1_runtime()
    catalog_id = None
    try:
        from app.readiness import DEFAULT_FIXED_LOCAL_INPUTS

        if (
            DEFAULT_FIXED_LOCAL_INPUTS.manifest_path.is_file()
            and DEFAULT_FIXED_LOCAL_INPUTS.chunks_path.is_file()
        ):
            from src.application.fixed_corpus_selection import load_fixed_corpus_catalog

            catalog_id = runtime.register_fixed_catalog(
                load_fixed_corpus_catalog(
                    DEFAULT_FIXED_LOCAL_INPUTS.manifest_path,
                    DEFAULT_FIXED_LOCAL_INPUTS.chunks_path,
                )
            )
    except Exception:
        catalog_id = None
    return Pane1Services(
        runtime=runtime,
        search_service=_default_search_service,
        fixed_catalog_id=catalog_id,
    )


def _compact_text(value: str, limit: int) -> str:
    compact = re.sub(r"\s+", " ", value).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def _safe_https(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    parsed = urlparse(value)
    return value if parsed.scheme == "https" and bool(parsed.netloc) else None


def _arxiv_card(paper: Any) -> PaperCard:
    return PaperCard(
        paper_id=paper.paper_id,
        source_version=paper.source_version,
        title=_compact_text(paper.title, 2_000),
        authors=tuple(_compact_text(author, 300) for author in paper.authors),
        year=paper.year,
        categories=tuple(paper.categories[:3]),
        abstract=_compact_text(paper.abstract, ABSTRACT_CHARACTER_LIMIT),
        source_url=_safe_https(paper.source_url),
        metadata_id=paper.metadata_id,
    )


def _fixed_card(paper: Any) -> PaperCard:
    return PaperCard(
        paper_id=paper.paper_id,
        source_version=paper.source_version,
        title=_compact_text(paper.title, 2_000),
        authors=tuple(_compact_text(author, 300) for author in paper.authors),
        year=paper.year,
        categories=(),
        abstract=None,
        source_url=_safe_https(paper.acquisition_url),
        metadata_id=f"{paper.paper_id}\x1f{paper.source_version}",
    )


def _fixed_cards(services: Pane1Services) -> tuple[PaperCard, ...]:
    if services.fixed_catalog_id is None:
        raise RuntimeAuthorityMissing("no fixed-corpus catalog is configured")
    catalog = services.runtime.fixed_catalog(services.fixed_catalog_id)
    return tuple(_fixed_card(paper) for paper in catalog.papers)


def _arxiv_cards(
    state: Mapping[str, Any],
    services: Pane1Services,
    *,
    latest_only: bool,
) -> tuple[PaperCard, ...]:
    summaries = state["search_summaries"][-1:] if latest_only else state["search_summaries"]
    registry: dict[tuple[str, str], PaperCard] = {}
    conflicts: set[tuple[str, str]] = set()
    for summary in summaries:
        if summary["status"] not in {"success", "partial"}:
            continue
        result = services.runtime.search_result(summary["search_id"])
        for paper in result.papers:
            card = _arxiv_card(paper)
            key = (card.paper_id, card.source_version)
            previous = registry.get(key)
            if previous is not None and previous.metadata_id != card.metadata_id:
                conflicts.add(key)
                registry.pop(key, None)
            elif key not in conflicts:
                registry.setdefault(key, card)
    return tuple(card for key, card in registry.items() if key not in conflicts)


def _active_cards(state: Mapping[str, Any], services: Pane1Services) -> tuple[PaperCard, ...]:
    return (
        _fixed_cards(services)
        if state["source_mode"] == "fixed_local"
        else _arxiv_cards(state, services, latest_only=True)
    )


def _basket_cards(
    state: Mapping[str, Any], services: Pane1Services
) -> tuple[PaperCard | None, ...]:
    available = (
        _fixed_cards(services)
        if state["source_mode"] == "fixed_local"
        else _arxiv_cards(state, services, latest_only=False)
    )
    registry = {(card.paper_id, card.source_version): card for card in available}
    return tuple(
        registry.get((identity["paper_id"], identity["source_version"]))
        for identity in state["basket_identities"]
    )


def _card_label(card: PaperCard, locale: str) -> str:
    author = card.authors[0] + (
        message(locale, "papers.card.multiple_authors_suffix") if len(card.authors) > 1 else ""
    )
    return f"{card.title} — {author} ({card.year})"


def _card_markdown(card: PaperCard, locale: str) -> str:
    title = html.escape(card.title)
    if card.source_url is not None:
        title = f'<a href="{html.escape(card.source_url)}" target="_blank" rel="noopener noreferrer">{title}</a>'
    authors = html.escape(", ".join(card.authors))
    categories = (
        html.escape(", ".join(card.categories))
        if card.categories
        else html.escape(message(locale, "papers.card.categories_unavailable"))
    )
    abstract = html.escape(card.abstract or message(locale, "papers.card.abstract_unavailable"))
    return (
        f'<article class="slr-paper-card" aria-label="{html.escape(card.title)}">'
        f"<h3>{title}</h3>"
        f"<p><strong>{html.escape(message(locale, 'papers.card.authors'))}:</strong> {authors}</p>"
        f"<p><strong>{html.escape(message(locale, 'papers.card.year'))}:</strong> {card.year}</p>"
        f"<p><strong>{html.escape(message(locale, 'papers.card.categories'))}:</strong> {categories}</p>"
        f"<p>{abstract}</p></article>"
    )


def _cards_markdown(cards: Sequence[PaperCard], locale: str) -> str:
    if not cards:
        return message(locale, "papers.discovery.empty")
    return "\n\n".join(_card_markdown(card, locale) for card in cards)


def _status_message(state: Mapping[str, Any], locale: str) -> str:
    if state["source_mode"] == "fixed_local":
        return message(locale, "papers.fixed.info")
    if not state["search_summaries"]:
        return message(locale, "papers.search.empty")
    status = state["search_summaries"][-1]["status"]
    return message(locale, f"papers.search.status.{status}")


def pane1_view(
    state: Mapping[str, Any],
    services: Pane1Services | None = None,
    *,
    notice: str | None = None,
    clear_discovery_selection: bool = False,
    clear_basket_selection: bool = False,
) -> dict[str, Any]:
    """Project portable state and retained runtime objects into a safe Pane 1 view."""
    current = migrate_gradio_state(state)
    active_services = services or default_pane1_services()
    locale = current["locale"]
    runtime_missing = False
    basket_runtime_missing = False
    try:
        discovery_cards = _active_cards(current, active_services)
    except RuntimeAuthorityMissing:
        discovery_cards = ()
        runtime_missing = True
    try:
        selected_cards = _basket_cards(current, active_services)
    except RuntimeAuthorityMissing:
        selected_cards = tuple(None for _ in current["basket_identities"])
        basket_runtime_missing = bool(current["basket_identities"])
        runtime_missing = basket_runtime_missing or runtime_missing

    basket_lines: list[str] = []
    basket_choices: list[tuple[str, str]] = []
    for index, card in enumerate(selected_cards):
        label = (
            _card_label(card, locale)
            if card is not None
            else message(locale, "papers.runtime.selected_missing")
        )
        basket_lines.append(f"{index + 1}. {html.escape(label)}")
        basket_choices.append((label, str(index)))

    status = notice or _status_message(current, locale)
    if runtime_missing:
        status = message(locale, "papers.runtime.missing")
    selected_count = len(current["basket_identities"])
    last_status = current["search_summaries"][-1]["status"] if current["search_summaries"] else None
    retry_visible = (
        current["source_mode"] == "arxiv"
        and bool(current["search_summaries"])
        and (runtime_missing or last_status in {"unavailable", "failed"})
    )
    return {
        "state": current,
        "source_label": message(locale, "papers.source.label"),
        "source_choices": (
            (message(locale, "papers.source.fixed"), "fixed_local"),
            (message(locale, "papers.source.arxiv"), "arxiv"),
        ),
        "confirm_label": message(locale, "papers.source.confirm_clear"),
        "switch_label": message(locale, "papers.source.apply"),
        "query_label": message(locale, "papers.search.query.label"),
        "query_placeholder": message(locale, "papers.search.query.placeholder"),
        "search_label": message(locale, "papers.search.action"),
        "search_loading": message(locale, "papers.search.loading"),
        "retry_label": message(locale, "papers.search.retry"),
        "retry_visible": retry_visible,
        "search_visible": current["source_mode"] == "arxiv",
        "status": status,
        "discovery_heading": message(locale, "papers.discovery.heading"),
        "discovery_markdown": _cards_markdown(discovery_cards, locale),
        "discovery_choices": tuple(
            (_card_label(card, locale), str(index)) for index, card in enumerate(discovery_cards)
        ),
        "add_label": message(locale, "papers.basket.add"),
        "basket_heading": message(locale, "papers.basket.heading"),
        "basket_markdown": "\n".join(basket_lines)
        if basket_lines
        else message(locale, "papers.basket.empty"),
        "basket_choices": tuple(basket_choices),
        "remove_label": message(locale, "papers.basket.remove"),
        "move_up_label": message(locale, "papers.basket.move_up"),
        "move_down_label": message(locale, "papers.basket.move_down"),
        "basket_status": message(
            locale,
            "papers.basket.ready" if basket_ready(current) else "papers.basket.not_ready",
            count=selected_count,
            minimum=MIN_SELECTED_PAPERS,
            maximum=MAX_SELECTED_PAPERS,
        ),
        "basket_runtime_ready": not basket_runtime_missing
        and all(card is not None for card in selected_cards),
        "clear_discovery_selection": clear_discovery_selection,
        "clear_basket_selection": clear_basket_selection,
    }


def switch_paper_source(
    requested_source: str,
    confirm_clear: bool,
    state: Mapping[str, Any],
    services: Pane1Services | None = None,
) -> dict[str, Any]:
    active_services = services or default_pane1_services()
    current = migrate_gradio_state(state)
    try:
        updated = set_source_mode(current, requested_source, confirm_clear=confirm_clear)
    except SourceSwitchConfirmationRequired:
        return pane1_view(
            current,
            active_services,
            notice=message(current["locale"], "papers.source.confirm_required"),
        )
    changed = updated["source_mode"] != current["source_mode"]
    return pane1_view(
        updated,
        active_services,
        clear_discovery_selection=changed,
        clear_basket_selection=changed,
    )


def submit_arxiv_search(
    query: str,
    state: Mapping[str, Any],
    services: Pane1Services | None = None,
) -> dict[str, Any]:
    """Execute one explicit accepted discovery request through a one-use event guard."""
    active_services = services or default_pane1_services()
    current = migrate_gradio_state(state)
    locale = current["locale"]
    if current["source_mode"] != "arxiv":
        return pane1_view(
            current,
            active_services,
            notice=message(locale, "papers.search.source_required"),
        )
    try:
        from src.application.discovery import LiteratureSearchRequest

        request = LiteratureSearchRequest.create(
            topic=query,
            result_limit=DEFAULT_ARXIV_RESULT_LIMIT,
        )
    except (TypeError, ValueError):
        return pane1_view(
            current,
            active_services,
            notice=message(locale, "papers.search.invalid"),
        )

    event_id = search_event_identity(
        request_id=request.request_id,
        prior_search_ids=tuple(summary["search_id"] for summary in current["search_summaries"]),
    )
    try:
        result, _replayed = active_services.runtime.execute_search_once(
            event_id=event_id,
            request=request,
            search_service=active_services.search_service,
        )
        summary = {
            "search_id": result.result_id,
            "query": request.topic,
            "status": result.status.value,
            "result_count": len(result.papers),
        }
    except Exception:
        logger.exception("Explicit Gradio paper search failed")
        summary = {
            "search_id": event_id,
            "query": request.topic,
            "status": "failed",
            "result_count": 0,
        }
    updated = append_search_summary(current, summary)
    return pane1_view(updated, active_services, clear_discovery_selection=True)


def retry_arxiv_search(
    state: Mapping[str, Any],
    services: Pane1Services | None = None,
) -> dict[str, Any]:
    """Repeat the most recent query only after a distinct explicit recovery action."""
    active_services = services or default_pane1_services()
    current = migrate_gradio_state(state)
    if current["source_mode"] != "arxiv" or not current["search_summaries"]:
        return pane1_view(
            current,
            active_services,
            notice=message(current["locale"], "papers.search.invalid"),
        )
    return submit_arxiv_search(
        current["search_summaries"][-1]["query"],
        current,
        active_services,
    )


def add_discovery_papers(
    selection_indexes: Sequence[str],
    state: Mapping[str, Any],
    services: Pane1Services | None = None,
) -> dict[str, Any]:
    """Add exact current-card identities to the retained source-specific basket."""
    active_services = services or default_pane1_services()
    current = migrate_gradio_state(state)
    locale = current["locale"]
    try:
        cards = _active_cards(current, active_services)
        requested = tuple(selection_indexes)
        indexes = tuple(int(value) for value in requested)
        if len(requested) != len(set(requested)) or any(
            index < 0 or index >= len(cards) for index in indexes
        ):
            raise ValueError("paper selection differs from current discovery authority")
        updated = current
        if current["basket_identities"] and any(
            card is None for card in _basket_cards(current, active_services)
        ):
            raise ValueError("retained basket authority is incomplete or conflicting")
        for index in indexes:
            card = cards[index]
            updated = add_basket_identity(
                updated,
                source_mode=current["source_mode"],
                paper_id=card.paper_id,
                source_version=card.source_version,
            )
    except (RuntimeAuthorityMissing, TypeError, ValueError):
        return pane1_view(
            current,
            active_services,
            notice=message(locale, "papers.basket.add_failed"),
        )
    return pane1_view(
        updated,
        active_services,
        clear_discovery_selection=True,
        clear_basket_selection=True,
    )


def remove_selected_paper(
    selection_index: str | None,
    state: Mapping[str, Any],
    services: Pane1Services | None = None,
) -> dict[str, Any]:
    active_services = services or default_pane1_services()
    current = migrate_gradio_state(state)
    try:
        index = int(selection_index) if selection_index is not None else -1
        updated = remove_basket_identity(current, index)
    except (TypeError, ValueError):
        return pane1_view(
            current,
            active_services,
            notice=message(current["locale"], "papers.basket.choose"),
        )
    return pane1_view(updated, active_services, clear_basket_selection=True)


def move_selected_paper(
    selection_index: str | None,
    offset: int,
    state: Mapping[str, Any],
    services: Pane1Services | None = None,
) -> dict[str, Any]:
    active_services = services or default_pane1_services()
    current = migrate_gradio_state(state)
    try:
        index = int(selection_index) if selection_index is not None else -1
        updated = move_basket_identity(current, index, offset)
    except (TypeError, ValueError):
        return pane1_view(
            current,
            active_services,
            notice=message(current["locale"], "papers.basket.choose"),
        )
    return pane1_view(updated, active_services, clear_basket_selection=True)


__all__ = [
    "ABSTRACT_CHARACTER_LIMIT",
    "DEFAULT_ARXIV_RESULT_LIMIT",
    "Pane1Services",
    "PaperCard",
    "add_discovery_papers",
    "default_pane1_services",
    "move_selected_paper",
    "pane1_view",
    "remove_selected_paper",
    "retry_arxiv_search",
    "submit_arxiv_search",
    "switch_paper_source",
]
