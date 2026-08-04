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
from fractions import Fraction
from typing import Any, TypeAlias
from urllib.parse import urlparse

import arxiv
import requests
import logging

from .models import IDENTITY_VERSION, JSONValue, identity_digest
from .search_policy import (
    MIN_RESULTS_BEFORE_FALLBACK,
    RRF_K,
    SearchPool,
    SearchQuery,
    build_query_plan,
)

logger = logging.getLogger(__name__)
SEARCH_REQUEST_SCHEMA_VERSION = 2
SEARCH_RESULT_SCHEMA_VERSION = 2
SEARCH_LIMIT_MIN = 1
SEARCH_LIMIT_MAX = 100

_MODERN_ID_RE = re.compile(r"^(?P<base>\d{4}\.\d{4,5})v(?P<version>\d+)$")
_LEGACY_ID_RE = re.compile(
    r"^(?P<base>[a-z][a-z0-9.-]+(?:/[a-z][a-z0-9.-]+)?/\d{7})v(?P<version>\d+)$",
    re.IGNORECASE,
)
_ARXIV_URL_RE = re.compile(r"^/(?:abs|pdf)/(?P<identifier>[^?#]+?)(?:\.pdf)?$")

SearchBackend: TypeAlias = Callable[[str, int], Iterable[Mapping[str, Any]]]
SearchPoolBackend: TypeAlias = Callable[[str, int, SearchPool], Iterable[Mapping[str, Any]]]


class SearchStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    NO_RESULTS = "no_results"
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
    policy_version: str
    query_plan_id: str

    @classmethod
    def create(cls, *, topic: str, result_limit: int) -> LiteratureSearchRequest:
        normalized_topic = _text(topic, "topic", limit=500)
        if isinstance(result_limit, bool) or not isinstance(result_limit, int):
            raise ValueError("result_limit must be an integer")
        if not SEARCH_LIMIT_MIN <= result_limit <= SEARCH_LIMIT_MAX:
            raise ValueError(
                f"result_limit must be between {SEARCH_LIMIT_MIN} and {SEARCH_LIMIT_MAX}"
            )
        plan = build_query_plan(normalized_topic)
        return cls(
            schema_version=SEARCH_REQUEST_SCHEMA_VERSION,
            request_id=_request_identity(
                normalized_topic,
                result_limit,
                policy_version=plan.policy_version,
                query_plan_id=plan.plan_id,
            ),
            topic=normalized_topic,
            result_limit=result_limit,
            policy_version=plan.policy_version,
            query_plan_id=plan.plan_id,
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> LiteratureSearchRequest:
        """Load current authority or deterministically migrate schema version 1."""
        if not isinstance(value, Mapping):
            raise ValueError("literature search request must be an object")
        schema_version = value.get("schema_version")
        if schema_version == 1:
            return cls.create(topic=value.get("topic"), result_limit=value.get("result_limit"))
        if schema_version != SEARCH_REQUEST_SCHEMA_VERSION:
            raise ValueError("unsupported literature search request schema")
        return cls(
            schema_version=schema_version,
            request_id=value.get("request_id"),
            topic=value.get("topic"),
            result_limit=value.get("result_limit"),
            policy_version=value.get("policy_version"),
            query_plan_id=value.get("query_plan_id"),
        )

    def __post_init__(self) -> None:
        if self.schema_version != SEARCH_REQUEST_SCHEMA_VERSION:
            raise ValueError("unsupported literature search request schema")
        normalized_topic = _text(self.topic, "topic", limit=500)
        if isinstance(self.result_limit, bool) or not isinstance(self.result_limit, int):
            raise ValueError("result_limit must be an integer")
        if not SEARCH_LIMIT_MIN <= self.result_limit <= SEARCH_LIMIT_MAX:
            raise ValueError(
                f"result_limit must be between {SEARCH_LIMIT_MIN} and {SEARCH_LIMIT_MAX}"
            )
        plan = build_query_plan(normalized_topic)
        if self.policy_version != plan.policy_version or self.query_plan_id != plan.plan_id:
            raise ValueError("literature search request policy identity mismatch")
        if self.request_id != _request_identity(
            normalized_topic,
            self.result_limit,
            policy_version=self.policy_version,
            query_plan_id=self.query_plan_id,
        ):
            raise ValueError("literature search request identity mismatch")
        if self.topic != normalized_topic:
            raise ValueError("literature search request identity mismatch")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "request_id": self.request_id,
            "topic": self.topic,
            "result_limit": self.result_limit,
            "policy_version": self.policy_version,
            "query_plan_id": self.query_plan_id,
        }


def _request_identity(
    topic: str,
    result_limit: int,
    *,
    policy_version: str,
    query_plan_id: str,
) -> str:
    return identity_digest(
        {
            "identity_type": "literature_search_request",
            "identity_version": IDENTITY_VERSION,
            "schema_version": SEARCH_REQUEST_SCHEMA_VERSION,
            "topic": topic,
            "result_limit": result_limit,
            "policy_version": policy_version,
            "query_plan_id": query_plan_id,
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

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> LiteraturePaper:
        paper = cls.from_backend(value)
        if value.get("source_version") != paper.source_version:
            raise ValueError("paper source version mismatch")
        if value.get("metadata_id") != paper.metadata_id:
            raise ValueError("paper metadata identity mismatch")
        return paper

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


def _rank(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer or null")
    return value


def _rrf_score(relevance_rank: int | None, recent_rank: int | None) -> Fraction:
    score = Fraction(0, 1)
    for rank in (relevance_rank, recent_rank):
        if rank is not None:
            score += Fraction(1, RRF_K + rank)
    return score


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


@dataclass(frozen=True)
class LiteratureRankContribution:
    paper_id: str
    relevance_rank: int | None
    recent_rank: int | None
    fused_score: str

    @classmethod
    def create(
        cls,
        *,
        paper_id: str,
        relevance_rank: int | None,
        recent_rank: int | None,
    ) -> LiteratureRankContribution:
        canonical_id = canonical_arxiv_id(paper_id)
        relevance = _rank(relevance_rank, "relevance_rank")
        recent = _rank(recent_rank, "recent_rank")
        if relevance is None and recent is None:
            raise ValueError("a rank contribution requires at least one source rank")
        return cls(
            paper_id=canonical_id,
            relevance_rank=relevance,
            recent_rank=recent,
            fused_score=_fraction_text(_rrf_score(relevance, recent)),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> LiteratureRankContribution:
        contribution = cls.create(
            paper_id=value.get("paper_id"),
            relevance_rank=value.get("relevance_rank"),
            recent_rank=value.get("recent_rank"),
        )
        if value.get("fused_score") != contribution.fused_score:
            raise ValueError("rank contribution score mismatch")
        return contribution

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "paper_id": self.paper_id,
            "relevance_rank": self.relevance_rank,
            "recent_rank": self.recent_rank,
            "fused_score": self.fused_score,
        }


@dataclass(frozen=True)
class LiteratureSearchResult:
    schema_version: int
    result_id: str
    request: LiteratureSearchRequest
    status: SearchStatus
    papers: tuple[LiteraturePaper, ...]
    query_plan_id: str
    attempted_query_ids: tuple[str, ...]
    fallback_used: bool
    rank_contributions: tuple[LiteratureRankContribution, ...]
    pool_attempt_count: int
    pool_failure_count: int
    duplicate_paper_ids: tuple[str, ...] = ()
    conflicting_paper_ids: tuple[str, ...] = ()
    excluded_result_count: int = 0
    error_code: str | None = None
    message: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != SEARCH_RESULT_SCHEMA_VERSION:
            raise ValueError("unsupported literature search result schema")
        if not isinstance(self.request, LiteratureSearchRequest):
            raise ValueError("search result request authority is invalid")
        if self.query_plan_id != self.request.query_plan_id:
            raise ValueError("search result query plan identity mismatch")
        plan = build_query_plan(self.request.topic)
        expected_queries = (plan.primary.query_id,)
        if self.fallback_used:
            if plan.relaxed is None:
                raise ValueError("search result cannot use an absent fallback")
            expected_queries += (plan.relaxed.query_id,)
        if self.attempted_query_ids != expected_queries:
            raise ValueError("search result attempted query identity mismatch")
        for name, value in (
            ("pool_attempt_count", self.pool_attempt_count),
            ("pool_failure_count", self.pool_failure_count),
            ("excluded_result_count", self.excluded_result_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.pool_failure_count > self.pool_attempt_count:
            raise ValueError("pool failures cannot exceed pool attempts")
        if self.status in {SearchStatus.SUCCESS, SearchStatus.PARTIAL} and not self.papers:
            raise ValueError("successful search results must contain papers")
        if (
            self.status
            in {
                SearchStatus.NO_RESULTS,
                SearchStatus.UNAVAILABLE,
                SearchStatus.FAILED,
            }
            and self.papers
        ):
            raise ValueError("non-usable search results cannot contain papers")
        if tuple(item.paper_id for item in self.rank_contributions) != tuple(
            paper.paper_id for paper in self.papers
        ):
            raise ValueError("rank contributions must match ordered papers")
        if (
            self.error_code is not None
            and re.fullmatch(r"[a-z][a-z0-9_]{1,63}", self.error_code) is None
        ):
            raise ValueError("error_code is not safe")
        expected = _result_identity(
            request=self.request,
            status=self.status,
            papers=self.papers,
            query_plan_id=self.query_plan_id,
            attempted_query_ids=self.attempted_query_ids,
            fallback_used=self.fallback_used,
            rank_contributions=self.rank_contributions,
            pool_attempt_count=self.pool_attempt_count,
            pool_failure_count=self.pool_failure_count,
            duplicate_paper_ids=self.duplicate_paper_ids,
            conflicting_paper_ids=self.conflicting_paper_ids,
            excluded_result_count=self.excluded_result_count,
            error_code=self.error_code,
        )
        if self.result_id != expected:
            raise ValueError("literature search result identity mismatch")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> LiteratureSearchResult:
        if not isinstance(value, Mapping):
            raise ValueError("literature search result must be an object")
        request_value = value.get("request")
        if not isinstance(request_value, Mapping):
            raise ValueError("literature search result request must be an object")
        request = LiteratureSearchRequest.from_dict(request_value)
        papers_value = value.get("papers")
        if not isinstance(papers_value, list):
            raise ValueError("literature search result papers must be a list")
        papers = tuple(LiteraturePaper.from_dict(item) for item in papers_value)
        status_value = value.get("status")
        error_code = value.get("error_code")
        if value.get("schema_version") == 1:
            status = (
                SearchStatus.NO_RESULTS
                if status_value == "failed" and error_code == "no_valid_results"
                else SearchStatus(status_value)
            )
            plan = build_query_plan(request.topic)
            contributions = tuple(
                LiteratureRankContribution.create(
                    paper_id=paper.paper_id,
                    relevance_rank=rank,
                    recent_rank=None,
                )
                for rank, paper in enumerate(papers, start=1)
            )
            return _result(
                request,
                status=status,
                papers=papers,
                attempted_query_ids=(plan.primary.query_id,),
                rank_contributions=contributions,
                pool_attempt_count=1,
                duplicate_paper_ids=tuple(value.get("duplicate_paper_ids", ())),
                conflicting_paper_ids=tuple(value.get("conflicting_paper_ids", ())),
                excluded_result_count=value.get("excluded_result_count", 0),
                error_code="no_results" if status is SearchStatus.NO_RESULTS else error_code,
                message=value.get("message"),
            )
        if value.get("schema_version") != SEARCH_RESULT_SCHEMA_VERSION:
            raise ValueError("unsupported literature search result schema")
        contributions_value = value.get("rank_contributions")
        if not isinstance(contributions_value, list):
            raise ValueError("rank_contributions must be a list")
        return cls(
            schema_version=SEARCH_RESULT_SCHEMA_VERSION,
            result_id=value.get("result_id"),
            request=request,
            status=SearchStatus(status_value),
            papers=papers,
            query_plan_id=value.get("query_plan_id"),
            attempted_query_ids=tuple(value.get("attempted_query_ids", ())),
            fallback_used=value.get("fallback_used"),
            rank_contributions=tuple(
                LiteratureRankContribution.from_dict(item) for item in contributions_value
            ),
            pool_attempt_count=value.get("pool_attempt_count"),
            pool_failure_count=value.get("pool_failure_count"),
            duplicate_paper_ids=tuple(value.get("duplicate_paper_ids", ())),
            conflicting_paper_ids=tuple(value.get("conflicting_paper_ids", ())),
            excluded_result_count=value.get("excluded_result_count"),
            error_code=error_code,
            message=value.get("message"),
        )

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "result_id": self.result_id,
            "request": self.request.to_dict(),
            "status": self.status.value,
            "papers": [paper.to_dict() for paper in self.papers],
            "query_plan_id": self.query_plan_id,
            "attempted_query_ids": list(self.attempted_query_ids),
            "fallback_used": self.fallback_used,
            "rank_contributions": [item.to_dict() for item in self.rank_contributions],
            "pool_attempt_count": self.pool_attempt_count,
            "pool_failure_count": self.pool_failure_count,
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
    query_plan_id: str,
    attempted_query_ids: tuple[str, ...],
    fallback_used: bool,
    rank_contributions: tuple[LiteratureRankContribution, ...],
    pool_attempt_count: int,
    pool_failure_count: int,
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
            "query_plan_id": query_plan_id,
            "attempted_query_ids": list(attempted_query_ids),
            "fallback_used": fallback_used,
            "rank_contributions": [item.to_dict() for item in rank_contributions],
            "pool_attempt_count": pool_attempt_count,
            "pool_failure_count": pool_failure_count,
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
    attempted_query_ids: tuple[str, ...] | None = None,
    fallback_used: bool = False,
    rank_contributions: tuple[LiteratureRankContribution, ...] = (),
    pool_attempt_count: int = 1,
    pool_failure_count: int = 0,
    duplicate_paper_ids: tuple[str, ...] = (),
    conflicting_paper_ids: tuple[str, ...] = (),
    excluded_result_count: int = 0,
    error_code: str | None = None,
    message: str | None = None,
) -> LiteratureSearchResult:
    plan = build_query_plan(request.topic)
    query_ids = attempted_query_ids or (plan.primary.query_id,)
    identity = _result_identity(
        request=request,
        status=status,
        papers=papers,
        query_plan_id=request.query_plan_id,
        attempted_query_ids=query_ids,
        fallback_used=fallback_used,
        rank_contributions=rank_contributions,
        pool_attempt_count=pool_attempt_count,
        pool_failure_count=pool_failure_count,
        duplicate_paper_ids=duplicate_paper_ids,
        conflicting_paper_ids=conflicting_paper_ids,
        excluded_result_count=excluded_result_count,
        error_code=error_code,
    )
    return LiteratureSearchResult(
        schema_version=SEARCH_RESULT_SCHEMA_VERSION,
        result_id=identity,
        request=request,
        status=status,
        papers=papers,
        query_plan_id=request.query_plan_id,
        attempted_query_ids=query_ids,
        fallback_used=fallback_used,
        rank_contributions=rank_contributions,
        pool_attempt_count=pool_attempt_count,
        pool_failure_count=pool_failure_count,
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


def arxiv_pool_backend(
    query: str,
    result_limit: int,
    pool: SearchPool,
) -> Iterable[Mapping[str, Any]]:
    """Execute one bounded pool through the shared installed-package client."""
    from src.ingestion.arxiv_search import get_shared_arxiv_client, search_papers

    sort_by = (
        arxiv.SortCriterion.Relevance
        if pool is SearchPool.RELEVANCE
        else arxiv.SortCriterion.SubmittedDate
    )
    return search_papers(
        query=query,
        max_results=result_limit,
        sort_by=sort_by,
        client=get_shared_arxiv_client(),
        raw_result_limit=result_limit,
    )


def semantic_scholar_arxiv_backend(
    topic: str,
    result_limit: int,
) -> Iterable[Mapping[str, Any]]:
    """Discover only verified arXiv papers through Semantic Scholar."""

    from src.ingestion.semantic_scholar_search import (
        search_arxiv_papers_via_semantic_scholar,
    )

    return search_arxiv_papers_via_semantic_scholar(
        topic,
        result_limit,
    )


@dataclass(frozen=True)
class _RankedRawRecord:
    query_index: int
    pool: SearchPool
    rank: int
    value: Mapping[str, Any]


@dataclass(frozen=True)
class _NormalizedRanking:
    papers: tuple[LiteraturePaper, ...]
    contributions: tuple[LiteratureRankContribution, ...]
    duplicate_paper_ids: tuple[str, ...]
    conflicting_paper_ids: tuple[str, ...]
    excluded_result_count: int


def _normalize_ranked_records(
    records: Iterable[_RankedRawRecord],
    *,
    pool_limit: int,
) -> _NormalizedRanking:
    by_id: dict[str, LiteraturePaper] = {}
    ranks: dict[str, dict[SearchPool, int]] = {}
    sources: dict[str, set[tuple[int, SearchPool]]] = {}
    duplicate_ids: set[str] = set()
    conflict_ids: set[str] = set()
    excluded = 0
    for record in records:
        try:
            paper = LiteraturePaper.from_backend(record.value)
        except (TypeError, ValueError):
            excluded += 1
            continue
        existing = by_id.get(paper.paper_id)
        source = (record.query_index, record.pool)
        if existing is not None and existing.metadata_id != paper.metadata_id:
            conflict_ids.add(paper.paper_id)
            by_id.pop(paper.paper_id, None)
            ranks.pop(paper.paper_id, None)
            continue
        if paper.paper_id in conflict_ids:
            continue
        if existing is None:
            by_id[paper.paper_id] = paper
            ranks[paper.paper_id] = {}
            sources[paper.paper_id] = set()
        elif source in sources[paper.paper_id]:
            duplicate_ids.add(paper.paper_id)
        sources[paper.paper_id].add(source)
        effective_rank = record.query_index * pool_limit + record.rank
        previous_rank = ranks[paper.paper_id].get(record.pool)
        if previous_rank is None or effective_rank < previous_rank:
            ranks[paper.paper_id][record.pool] = effective_rank

    for paper_id in conflict_ids:
        by_id.pop(paper_id, None)
        ranks.pop(paper_id, None)

    def order_key(paper: LiteraturePaper) -> tuple[Fraction, int, int, str]:
        paper_ranks = ranks[paper.paper_id]
        relevance = paper_ranks.get(SearchPool.RELEVANCE)
        recent = paper_ranks.get(SearchPool.RECENT)
        return (
            -_rrf_score(relevance, recent),
            relevance if relevance is not None else 10**9,
            recent if recent is not None else 10**9,
            paper.paper_id,
        )

    papers = tuple(sorted(by_id.values(), key=order_key))
    contributions = tuple(
        LiteratureRankContribution.create(
            paper_id=paper.paper_id,
            relevance_rank=ranks[paper.paper_id].get(SearchPool.RELEVANCE),
            recent_rank=ranks[paper.paper_id].get(SearchPool.RECENT),
        )
        for paper in papers
    )
    return _NormalizedRanking(
        papers=papers,
        contributions=contributions,
        duplicate_paper_ids=tuple(sorted(duplicate_ids)),
        conflicting_paper_ids=tuple(sorted(conflict_ids)),
        excluded_result_count=excluded,
    )


def _failure_kind(error: Exception) -> str:
    if isinstance(error, requests.exceptions.HTTPError):
        response = error.response
        status = response.status_code if response is not None else None
        return "temporary" if status == 429 or (status is not None and status >= 500) else "general"
    if isinstance(error, arxiv.HTTPError):
        return "temporary" if error.status == 429 or error.status >= 500 else "general"
    if isinstance(error, arxiv.UnexpectedEmptyPageError):
        return "temporary"
    if isinstance(error, arxiv.ArxivError):
        return "general"
    if isinstance(
        error,
        (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            ConnectionError,
            TimeoutError,
            OSError,
        ),
    ):
        return "temporary"
    return "general"


def _empty_result(
    request: LiteratureSearchRequest,
    *,
    attempted_query_ids: tuple[str, ...],
    fallback_used: bool,
    pool_attempt_count: int,
    pool_failures: tuple[str, ...],
    normalized: _NormalizedRanking,
) -> LiteratureSearchResult:
    common = {
        "attempted_query_ids": attempted_query_ids,
        "fallback_used": fallback_used,
        "pool_attempt_count": pool_attempt_count,
        "pool_failure_count": len(pool_failures),
        "duplicate_paper_ids": normalized.duplicate_paper_ids,
        "conflicting_paper_ids": normalized.conflicting_paper_ids,
        "excluded_result_count": normalized.excluded_result_count,
    }
    if pool_failures:
        temporary = all(kind == "temporary" for kind in pool_failures)
        return _result(
            request,
            status=SearchStatus.UNAVAILABLE if temporary else SearchStatus.FAILED,
            error_code=("search_temporarily_unavailable" if temporary else "search_failed"),
            message=(
                "Literature search is temporarily unavailable. Try the explicit search again."
                if temporary
                else "Literature search failed before portable metadata was available."
            ),
            **common,
        )
    if normalized.conflicting_paper_ids or normalized.excluded_result_count:
        return _result(
            request,
            status=SearchStatus.FAILED,
            error_code="search_metadata_invalid",
            message="Search returned metadata that could not be validated safely.",
            **common,
        )
    return _result(
        request,
        status=SearchStatus.NO_RESULTS,
        error_code="no_results",
        message="No matching valid, versioned arXiv papers were found.",
        **common,
    )


def search_literature(
    request: LiteratureSearchRequest,
    *,
    search_backend: SearchBackend | None = None,
    pool_backend: SearchPoolBackend = arxiv_pool_backend,
) -> LiteratureSearchResult:
    """Execute explicit metadata discovery under the versioned deterministic policy."""
    if not isinstance(request, LiteratureSearchRequest):
        raise TypeError("request must be a LiteratureSearchRequest")
    plan = build_query_plan(request.topic)
    pool_limit = min(SEARCH_LIMIT_MAX, max(MIN_RESULTS_BEFORE_FALLBACK, request.result_limit))
    ranked_records: list[_RankedRawRecord] = []
    pool_failures: list[str] = []
    pool_attempt_count = 0

    if search_backend is not None:
        pool_attempt_count = 1
        try:
            raw_records = list(search_backend(request.topic, pool_limit))
        except Exception as error:
            pool_failures.append(_failure_kind(error))
            raw_records = []
        ranked_records.extend(
            _RankedRawRecord(0, SearchPool.RELEVANCE, rank, raw)
            for rank, raw in enumerate(raw_records, start=1)
        )
        attempted_queries = (plan.primary.query_id,)
        fallback_used = False
    else:
        attempted: list[SearchQuery] = [plan.primary]

        def execute_query(query: SearchQuery, query_index: int) -> bool:
            nonlocal pool_attempt_count

            for pool in (SearchPool.RELEVANCE, SearchPool.RECENT):
                pool_attempt_count += 1

                try:
                    raw_pool = list(
                        pool_backend(
                            query.query,
                            pool_limit,
                            pool,
                        )
                    )
                except Exception as error:
                    failure_kind = _failure_kind(error)
                    pool_failures.append(failure_kind)

                    logger.warning(
                        "Literature search pool failed: pool=%s "
                        "query_kind=%s failure_kind=%s "
                        "exception_type=%s",
                        pool.value,
                        query.kind.value,
                        failure_kind,
                        type(error).__name__,
                        exc_info=True,
                    )

                    # A 429, timeout or server failure on the first pool already
                    # establishes temporary unavailability. Do not immediately
                    # send another request to the same service.
                    if failure_kind == "temporary":
                        return False

                    continue

                ranked_records.extend(
                    _RankedRawRecord(
                        query_index,
                        pool,
                        rank,
                        raw,
                    )
                    for rank, raw in enumerate(raw_pool, start=1)
                )

            return True

        primary_completed = execute_query(plan.primary, 0)
        primary = _normalize_ranked_records(ranked_records, pool_limit=pool_limit)
        fallback_used = (
            primary_completed
            and len(primary.papers) < MIN_RESULTS_BEFORE_FALLBACK
            and plan.relaxed is not None
            and not pool_failures
        )
        if fallback_used:
            relaxed_query = plan.relaxed
            if relaxed_query is None:  # pragma: no cover - guarded above
                raise AssertionError("relaxed query authority disappeared")
            attempted.append(relaxed_query)
            execute_query(relaxed_query, 1)
        attempted_queries = tuple(query.query_id for query in attempted)

    normalized = _normalize_ranked_records(ranked_records, pool_limit=pool_limit)
    if not normalized.papers:
        return _empty_result(
            request,
            attempted_query_ids=attempted_queries,
            fallback_used=fallback_used,
            pool_attempt_count=pool_attempt_count,
            pool_failures=tuple(pool_failures),
            normalized=normalized,
        )

    papers = normalized.papers[: request.result_limit]
    contributions = normalized.contributions[: request.result_limit]
    is_partial = bool(
        pool_failures
        or normalized.excluded_result_count
        or normalized.duplicate_paper_ids
        or normalized.conflicting_paper_ids
        or (search_backend is None and len(normalized.papers) < MIN_RESULTS_BEFORE_FALLBACK)
    )
    status = SearchStatus.PARTIAL if is_partial else SearchStatus.SUCCESS
    return _result(
        request,
        status=status,
        papers=papers,
        attempted_query_ids=attempted_queries,
        fallback_used=fallback_used,
        rank_contributions=contributions,
        pool_attempt_count=pool_attempt_count,
        pool_failure_count=len(pool_failures),
        duplicate_paper_ids=normalized.duplicate_paper_ids,
        conflicting_paper_ids=normalized.conflicting_paper_ids,
        excluded_result_count=normalized.excluded_result_count,
        error_code="search_partial" if is_partial else None,
        message=(
            "Some search pools or metadata records were unavailable; the shown papers remain usable."
            if is_partial
            else None
        ),
    )


def search_literature_resilient(
    request: LiteratureSearchRequest,
) -> LiteratureSearchResult:
    """Use arXiv first and one verified metadata fallback when necessary."""

    primary = search_literature(request)

    if primary.status in {
        SearchStatus.SUCCESS,
        SearchStatus.PARTIAL,
    }:
        return primary

    # Do not hide metadata-integrity failures or internal programming errors.
    if primary.status not in {
        SearchStatus.UNAVAILABLE,
        SearchStatus.NO_RESULTS,
    }:
        return primary

    fallback = search_literature(
        request,
        search_backend=semantic_scholar_arxiv_backend,
    )

    if fallback.status not in {
        SearchStatus.SUCCESS,
        SearchStatus.PARTIAL,
    }:
        if primary.status is SearchStatus.UNAVAILABLE:
            return primary
        return fallback

    return _result(
        request,
        status=SearchStatus.PARTIAL,
        papers=fallback.papers,
        attempted_query_ids=fallback.attempted_query_ids,
        fallback_used=fallback.fallback_used,
        rank_contributions=fallback.rank_contributions,
        pool_attempt_count=(primary.pool_attempt_count + fallback.pool_attempt_count),
        pool_failure_count=(primary.pool_failure_count + fallback.pool_failure_count),
        duplicate_paper_ids=fallback.duplicate_paper_ids,
        conflicting_paper_ids=fallback.conflicting_paper_ids,
        excluded_result_count=fallback.excluded_result_count,
        error_code="search_provider_fallback",
        message=(
            "The primary arXiv API was unavailable or returned no usable "
            "papers. Showing verified arXiv papers discovered through the "
            "fallback metadata provider."
        ),
    )


def resolve_literature_search(
    request: LiteratureSearchRequest,
    *,
    explicit_search: bool,
    prior_result: LiteratureSearchResult | None,
    search_backend: SearchBackend | None = None,
    pool_backend: SearchPoolBackend = arxiv_pool_backend,
) -> LiteratureSearchResult | None:
    """Preserve passive reruns without granting a second search authority."""
    if not explicit_search:
        if prior_result is not None and prior_result.request.request_id == request.request_id:
            return prior_result
        return None
    return search_literature(
        request,
        search_backend=search_backend,
        pool_backend=pool_backend,
    )
