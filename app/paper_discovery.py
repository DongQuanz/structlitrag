"""Paper discovery contracts independent of the public UI implementation."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from app.search_runtime import (
    PaperDiscoveryRuntimeRegistry,
    RuntimeAuthorityMissing,
    default_paper_discovery_runtime,
    search_event_identity,
)

DEFAULT_ARXIV_RESULT_LIMIT = 10
ABSTRACT_CHARACTER_LIMIT = 600

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PaperDiscoveryServices:
    """Accepted search boundary plus process-local metadata authority."""

    runtime: PaperDiscoveryRuntimeRegistry
    search_service: Callable[[Any], Any]
    fixed_catalog_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.runtime, PaperDiscoveryRuntimeRegistry):
            raise TypeError("runtime must be a PaperDiscoveryRuntimeRegistry")
        if not callable(self.search_service):
            raise TypeError("search_service must be callable")
        if self.fixed_catalog_id is not None:
            self.runtime.fixed_catalog(self.fixed_catalog_id)


@dataclass(frozen=True, slots=True)
class PaperSummary:
    """Allowlisted paper metadata suitable for public presentation."""

    paper_id: str
    source_version: str
    title: str
    authors: tuple[str, ...]
    year: int
    categories: tuple[str, ...]
    abstract: str | None
    source_url: str | None
    metadata_id: str

    @property
    def identity(self) -> tuple[str, str]:
        return (self.paper_id, self.source_version)


@dataclass(frozen=True, slots=True)
class SearchExecution:
    """One explicit search outcome plus safe retained paper summaries."""

    summary: dict[str, Any]
    papers: tuple[PaperSummary, ...]


class PaperSearchInputError(ValueError):
    """Raised when a submitted search topic cannot form a valid request."""


def _default_search_service(request: Any) -> Any:
    from src.application.discovery import search_literature

    return search_literature(request)


def default_paper_discovery_services() -> PaperDiscoveryServices:
    """Build the accepted search service without performing operational work."""

    runtime = default_paper_discovery_runtime()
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
        logger.exception("Fixed-corpus metadata authority was unavailable")
        catalog_id = None

    return PaperDiscoveryServices(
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


def _paper_summary(paper: Any) -> PaperSummary:
    return PaperSummary(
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


def execute_arxiv_search(
    query: str,
    *,
    prior_search_ids: Sequence[str],
    services: PaperDiscoveryServices,
) -> SearchExecution:
    """Execute one explicit, identity-bound arXiv metadata search."""

    from src.application.discovery import LiteratureSearchRequest

    try:
        request = LiteratureSearchRequest.create(
            topic=query,
            result_limit=DEFAULT_ARXIV_RESULT_LIMIT,
        )
    except (TypeError, ValueError) as exc:
        raise PaperSearchInputError("search_topic_invalid") from exc

    event_id = search_event_identity(
        request_id=request.request_id,
        prior_search_ids=tuple(prior_search_ids),
    )

    try:
        result, _replayed = services.runtime.execute_search_once(
            event_id=event_id,
            request=request,
            search_service=services.search_service,
        )
    except Exception:
        logger.exception("Explicit arXiv search failed")
        return SearchExecution(
            summary={
                "search_id": event_id,
                "query": request.topic,
                "status": "failed",
                "result_count": 0,
            },
            papers=(),
        )

    return SearchExecution(
        summary={
            "search_id": result.result_id,
            "query": request.topic,
            "status": result.status.value,
            "result_count": len(result.papers),
        },
        papers=tuple(_paper_summary(paper) for paper in result.papers),
    )


def resolve_latest_search_papers(
    search_summaries: Sequence[Mapping[str, Any]],
    services: PaperDiscoveryServices,
) -> tuple[PaperSummary, ...]:
    """Resolve the latest usable search result from process-local authority."""

    if not search_summaries:
        return ()
    summary = search_summaries[-1]
    if summary["status"] not in {"success", "partial"}:
        return ()
    result = services.runtime.search_result(summary["search_id"])
    return tuple(_paper_summary(paper) for paper in result.papers)


def resolve_basket_papers(
    *,
    search_summaries: Sequence[Mapping[str, Any]],
    basket_identities: Sequence[Mapping[str, str]],
    services: PaperDiscoveryServices,
) -> tuple[PaperSummary, ...]:
    """Resolve an ordered multi-query basket without serializing full metadata."""

    registry: dict[tuple[str, str], PaperSummary] = {}
    conflicts: set[tuple[str, str]] = set()

    for summary in search_summaries:
        if summary["status"] not in {"success", "partial"}:
            continue
        result = services.runtime.search_result(summary["search_id"])
        for paper in result.papers:
            item = _paper_summary(paper)
            key = item.identity
            previous = registry.get(key)
            if previous is not None and previous.metadata_id != item.metadata_id:
                conflicts.add(key)
                registry.pop(key, None)
            elif key not in conflicts:
                registry.setdefault(key, item)

    resolved: list[PaperSummary] = []
    for identity in basket_identities:
        key = (identity["paper_id"], identity["source_version"])
        if key in conflicts or key not in registry:
            raise RuntimeAuthorityMissing(
                "selected-paper metadata authority is unavailable"
            )
        resolved.append(registry[key])
    return tuple(resolved)


__all__ = [
    "ABSTRACT_CHARACTER_LIMIT",
    "DEFAULT_ARXIV_RESULT_LIMIT",
    "PaperDiscoveryServices",
    "PaperSearchInputError",
    "PaperSummary",
    "SearchExecution",
    "default_paper_discovery_services",
    "execute_arxiv_search",
    "resolve_basket_papers",
    "resolve_latest_search_papers",
]
