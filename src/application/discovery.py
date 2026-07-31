"""Portable, UI-neutral literature discovery contracts.

Search is deliberately metadata-only.  This module owns normalization, identity,
duplicate handling, and safe error translation; acquisition remains a separate authority.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeAlias
from urllib.parse import urlparse

from .models import IDENTITY_VERSION, JSONValue, identity_digest

SEARCH_REQUEST_SCHEMA_VERSION = 1
SEARCH_RESULT_SCHEMA_VERSION = 1
SEARCH_LIMIT_MIN = 1
SEARCH_LIMIT_MAX = 100

_MODERN_ID_RE = re.compile(r"^(?P<base>\d{4}\.\d{4,5})v(?P<version>\d+)$")
_LEGACY_ID_RE = re.compile(
    r"^(?P<base>[a-z][a-z0-9.-]+(?:/[a-z][a-z0-9.-]+)?/\d{7})v(?P<version>\d+)$",
    re.IGNORECASE,
)
_ARXIV_URL_RE = re.compile(r"^/(?:abs|pdf)/(?P<identifier>[^?#]+?)(?:\.pdf)?$")

SearchBackend: TypeAlias = Callable[[str, int], Iterable[Mapping[str, Any]]]


class SearchStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


def _text(value: Any, name: str, *, limit: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be text")
    normalized = unicodedata.normalize("NFC", value).strip()
    if not normalized:
        raise ValueError(f"{name} must not be empty")
    if len(normalized) > limit:
        raise ValueError(f"{name} exceeds its portable limit")
    return normalized


def canonical_arxiv_id(value: Any) -> str:
    """Return a canonical, explicitly versioned arXiv identifier."""
    identifier = _text(value, "paper_id", limit=160)
    identifier = identifier.removeprefix("arXiv:").removeprefix("arxiv:").strip()
    parsed = urlparse(identifier)
    if parsed.scheme or parsed.netloc:
        if parsed.scheme != "https" or parsed.netloc.casefold() not in {
            "arxiv.org",
            "www.arxiv.org",
        }:
            raise ValueError("paper_id URL must use the arXiv HTTPS origin")
        match = _ARXIV_URL_RE.fullmatch(parsed.path)
        if match is None:
            raise ValueError("paper_id URL is not a canonical arXiv paper URL")
        identifier = match.group("identifier")
    identifier = identifier.removesuffix(".pdf")
    match = _MODERN_ID_RE.fullmatch(identifier) or _LEGACY_ID_RE.fullmatch(identifier)
    if match is None or int(match.group("version")) < 1:
        raise ValueError("paper_id must be an explicitly versioned arXiv identifier")
    return f"{match.group('base').lower()}v{int(match.group('version'))}"


def _portable_url(value: Any, paper_id: str, *, kind: str) -> str | None:
    if value is None:
        return None
    text = _text(value, f"{kind}_url", limit=500)
    parsed = urlparse(text)
    if parsed.scheme != "https" or parsed.netloc.casefold() not in {
        "arxiv.org",
        "www.arxiv.org",
    }:
        raise ValueError(f"{kind}_url must use the arXiv HTTPS origin")
    match = _ARXIV_URL_RE.fullmatch(parsed.path)
    if match is None or canonical_arxiv_id(match.group("identifier")) != paper_id:
        raise ValueError(f"{kind}_url must identify the same versioned paper")
    expected_segment = "pdf" if kind == "pdf" else "abs"
    if not parsed.path.startswith(f"/{expected_segment}/"):
        raise ValueError(f"{kind}_url has the wrong arXiv endpoint")
    suffix = ".pdf" if kind == "pdf" else ""
    return f"https://arxiv.org/{expected_segment}/{paper_id}{suffix}"


def _string_tuple(value: Any, name: str, *, limit: int, sort_values: bool) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a list")
    normalized = tuple(_text(item, name, limit=limit) for item in value)
    if not normalized:
        raise ValueError(f"{name} must not be empty")
    unique = tuple(dict.fromkeys(normalized))
    return tuple(sorted(unique, key=str.casefold)) if sort_values else unique


@dataclass(frozen=True)
class LiteratureSearchRequest:
    schema_version: int
    request_id: str
    topic: str
    result_limit: int

    @classmethod
    def create(cls, *, topic: str, result_limit: int) -> LiteratureSearchRequest:
        normalized_topic = _text(topic, "topic", limit=500)
        if isinstance(result_limit, bool) or not isinstance(result_limit, int):
            raise ValueError("result_limit must be an integer")
        if not SEARCH_LIMIT_MIN <= result_limit <= SEARCH_LIMIT_MAX:
            raise ValueError(
                f"result_limit must be between {SEARCH_LIMIT_MIN} and {SEARCH_LIMIT_MAX}"
            )
        return cls(
            schema_version=SEARCH_REQUEST_SCHEMA_VERSION,
            request_id=_request_identity(normalized_topic, result_limit),
            topic=normalized_topic,
            result_limit=result_limit,
        )

    def __post_init__(self) -> None:
        if self.schema_version != SEARCH_REQUEST_SCHEMA_VERSION:
            raise ValueError("unsupported literature search request schema")
        normalized_topic = _text(self.topic, "topic", limit=500)
        if self.request_id != _request_identity(normalized_topic, self.result_limit):
            raise ValueError("literature search request identity mismatch")
        if self.topic != normalized_topic:
            raise ValueError("literature search request identity mismatch")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "request_id": self.request_id,
            "topic": self.topic,
            "result_limit": self.result_limit,
        }


def _request_identity(topic: str, result_limit: int) -> str:
    return identity_digest(
        {
            "identity_type": "literature_search_request",
            "identity_version": IDENTITY_VERSION,
            "schema_version": SEARCH_REQUEST_SCHEMA_VERSION,
            "topic": topic,
            "result_limit": result_limit,
        }
    )


@dataclass(frozen=True)
class LiteraturePaper:
    paper_id: str
    source_version: str
    title: str
    authors: tuple[str, ...]
    year: int
    abstract: str
    categories: tuple[str, ...]
    source_url: str
    pdf_url: str | None
    metadata_id: str

    @classmethod
    def from_backend(cls, value: Mapping[str, Any]) -> LiteraturePaper:
        if not isinstance(value, Mapping):
            raise ValueError("paper metadata must be an object")
        paper_id = canonical_arxiv_id(value.get("paper_id", value.get("id")))
        version = paper_id.rsplit("v", 1)[1]
        year = value.get("year")
        if isinstance(year, bool) or not isinstance(year, int) or not 1900 <= year <= 2100:
            raise ValueError("paper year must be an integer from 1900 through 2100")
        title = _text(value.get("title"), "title", limit=2000)
        authors = _string_tuple(value.get("authors"), "authors", limit=300, sort_values=False)
        abstract = _text(value.get("abstract"), "abstract", limit=50_000)
        categories = _string_tuple(
            value.get("categories"),
            "categories",
            limit=100,
            sort_values=True,
        )
        supplied_source = value.get("source_url")
        source_url = (
            _portable_url(supplied_source, paper_id, kind="source")
            if supplied_source is not None
            else f"https://arxiv.org/abs/{paper_id}"
        )
        pdf_url = _portable_url(value.get("pdf_url"), paper_id, kind="pdf")
        identity_fields: dict[str, JSONValue] = {
            "identity_type": "literature_paper_metadata",
            "identity_version": IDENTITY_VERSION,
            "paper_id": paper_id,
            "source_version": f"v{version}",
            "title": title,
            "authors": list(authors),
            "year": year,
            "abstract": abstract,
            "categories": list(categories),
            "source_url": source_url,
            "pdf_url": pdf_url,
        }
        return cls(
            paper_id=paper_id,
            source_version=f"v{version}",
            title=title,
            authors=authors,
            year=year,
            abstract=abstract,
            categories=categories,
            source_url=source_url,
            pdf_url=pdf_url,
            metadata_id=identity_digest(identity_fields),
        )

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "paper_id": self.paper_id,
            "source_version": self.source_version,
            "title": self.title,
            "authors": list(self.authors),
            "year": self.year,
            "abstract": self.abstract,
            "categories": list(self.categories),
            "source_url": self.source_url,
            "pdf_url": self.pdf_url,
            "metadata_id": self.metadata_id,
        }


@dataclass(frozen=True)
class LiteratureSearchResult:
    schema_version: int
    result_id: str
    request: LiteratureSearchRequest
    status: SearchStatus
    papers: tuple[LiteraturePaper, ...]
    duplicate_paper_ids: tuple[str, ...] = ()
    conflicting_paper_ids: tuple[str, ...] = ()
    excluded_result_count: int = 0
    error_code: str | None = None
    message: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != SEARCH_RESULT_SCHEMA_VERSION:
            raise ValueError("unsupported literature search result schema")
        if isinstance(self.excluded_result_count, bool) or self.excluded_result_count < 0:
            raise ValueError("excluded_result_count must be a non-negative integer")
        if self.status in {SearchStatus.SUCCESS, SearchStatus.PARTIAL} and not self.papers:
            raise ValueError("successful search results must contain papers")
        if self.status in {SearchStatus.UNAVAILABLE, SearchStatus.FAILED} and self.papers:
            raise ValueError("unavailable or failed search results cannot contain papers")
        if (
            self.error_code is not None
            and re.fullmatch(r"[a-z][a-z0-9_]{1,63}", self.error_code) is None
        ):
            raise ValueError("error_code is not safe")
        expected = _result_identity(
            request=self.request,
            status=self.status,
            papers=self.papers,
            duplicate_paper_ids=self.duplicate_paper_ids,
            conflicting_paper_ids=self.conflicting_paper_ids,
            excluded_result_count=self.excluded_result_count,
            error_code=self.error_code,
        )
        if self.result_id != expected:
            raise ValueError("literature search result identity mismatch")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "result_id": self.result_id,
            "request": self.request.to_dict(),
            "status": self.status.value,
            "papers": [paper.to_dict() for paper in self.papers],
            "duplicate_paper_ids": list(self.duplicate_paper_ids),
            "conflicting_paper_ids": list(self.conflicting_paper_ids),
            "excluded_result_count": self.excluded_result_count,
            "error_code": self.error_code,
            "message": self.message,
        }


def _result_identity(
    *,
    request: LiteratureSearchRequest,
    status: SearchStatus,
    papers: tuple[LiteraturePaper, ...],
    duplicate_paper_ids: tuple[str, ...],
    conflicting_paper_ids: tuple[str, ...],
    excluded_result_count: int,
    error_code: str | None,
) -> str:
    return identity_digest(
        {
            "identity_type": "literature_search_result",
            "identity_version": IDENTITY_VERSION,
            "schema_version": SEARCH_RESULT_SCHEMA_VERSION,
            "request_id": request.request_id,
            "status": status.value,
            "papers": [paper.to_dict() for paper in papers],
            "duplicate_paper_ids": list(duplicate_paper_ids),
            "conflicting_paper_ids": list(conflicting_paper_ids),
            "excluded_result_count": excluded_result_count,
            "error_code": error_code,
        }
    )


def _result(
    request: LiteratureSearchRequest,
    *,
    status: SearchStatus,
    papers: tuple[LiteraturePaper, ...] = (),
    duplicate_paper_ids: tuple[str, ...] = (),
    conflicting_paper_ids: tuple[str, ...] = (),
    excluded_result_count: int = 0,
    error_code: str | None = None,
    message: str | None = None,
) -> LiteratureSearchResult:
    return LiteratureSearchResult(
        schema_version=SEARCH_RESULT_SCHEMA_VERSION,
        result_id=_result_identity(
            request=request,
            status=status,
            papers=papers,
            duplicate_paper_ids=duplicate_paper_ids,
            conflicting_paper_ids=conflicting_paper_ids,
            excluded_result_count=excluded_result_count,
            error_code=error_code,
        ),
        request=request,
        status=status,
        papers=papers,
        duplicate_paper_ids=duplicate_paper_ids,
        conflicting_paper_ids=conflicting_paper_ids,
        excluded_result_count=excluded_result_count,
        error_code=error_code,
        message=message,
    )


def legacy_arxiv_backend(topic: str, result_limit: int) -> Iterable[Mapping[str, Any]]:
    """Lazy adapter for the accepted Sprint 1 arXiv metadata utility."""
    from src.ingestion.arxiv_search import search_papers

    return search_papers(query=topic, max_results=result_limit)


def search_literature(
    request: LiteratureSearchRequest,
    *,
    search_backend: SearchBackend = legacy_arxiv_backend,
) -> LiteratureSearchResult:
    """Execute one explicit, bounded metadata search through an injected backend."""
    try:
        raw_records = list(search_backend(request.topic, request.result_limit))
    except (ConnectionError, TimeoutError, OSError):
        return _result(
            request,
            status=SearchStatus.UNAVAILABLE,
            error_code="search_unavailable",
            message="Literature search is temporarily unavailable. Try the explicit search again.",
        )
    except Exception:
        return _result(
            request,
            status=SearchStatus.FAILED,
            error_code="search_failed",
            message="Literature search failed before portable metadata was available.",
        )

    by_id: dict[str, LiteraturePaper] = {}
    duplicate_ids: set[str] = set()
    conflict_ids: set[str] = set()
    excluded = 0
    for raw in raw_records:
        try:
            paper = LiteraturePaper.from_backend(raw)
        except (TypeError, ValueError):
            excluded += 1
            continue
        existing = by_id.get(paper.paper_id)
        if existing is None:
            by_id[paper.paper_id] = paper
        elif existing.metadata_id == paper.metadata_id:
            duplicate_ids.add(paper.paper_id)
        else:
            conflict_ids.add(paper.paper_id)
            by_id.pop(paper.paper_id, None)

    for paper_id in conflict_ids:
        by_id.pop(paper_id, None)
    papers = tuple(
        sorted(
            by_id.values(),
            key=lambda paper: (-paper.year, paper.paper_id, paper.title.casefold()),
        )[: request.result_limit]
    )
    duplicate_paper_ids = tuple(sorted(duplicate_ids))
    conflicting_paper_ids = tuple(sorted(conflict_ids))
    if not papers:
        return _result(
            request,
            status=SearchStatus.FAILED,
            duplicate_paper_ids=duplicate_paper_ids,
            conflicting_paper_ids=conflicting_paper_ids,
            excluded_result_count=excluded,
            error_code="no_valid_results",
            message="No valid, versioned arXiv metadata results were available.",
        )
    status = (
        SearchStatus.PARTIAL
        if excluded or duplicate_paper_ids or conflicting_paper_ids
        else SearchStatus.SUCCESS
    )
    return _result(
        request,
        status=status,
        papers=papers,
        duplicate_paper_ids=duplicate_paper_ids,
        conflicting_paper_ids=conflicting_paper_ids,
        excluded_result_count=excluded,
        message=(
            "Some metadata records were excluded or deduplicated."
            if status is SearchStatus.PARTIAL
            else None
        ),
    )


def resolve_literature_search(
    request: LiteratureSearchRequest,
    *,
    explicit_search: bool,
    prior_result: LiteratureSearchResult | None,
    search_backend: SearchBackend = legacy_arxiv_backend,
) -> LiteratureSearchResult | None:
    """Preserve passive reruns without granting a second search authority."""
    if not explicit_search:
        if prior_result is not None and prior_result.request.request_id == request.request_id:
            return prior_result
        return None
    return search_literature(request, search_backend=search_backend)
