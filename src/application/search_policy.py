"""Pure deterministic query planning and rank-fusion policy for arXiv discovery."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum

from .models import IDENTITY_VERSION, JSONValue, identity_digest

SEARCH_POLICY_VERSION = "arxiv-discovery-v2"
QUERY_PLAN_SCHEMA_VERSION = 1
QUERY_TERM_LIMIT = 8
QUERY_TOKEN_LIMIT = 80
MIN_RESULTS_BEFORE_FALLBACK = 2
RRF_K = 60

_WORD_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
_STOP_WORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "of",
        "on",
        "or",
        "the",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "approach",
        "approaches",
        "based",
        "compare",
        "compares",
        "improve",
        "improves",
        "method",
        "methods",
        "model",
        "models",
        "paper",
        "papers",
        "study",
        "studies",
        "system",
        "systems",
        "use",
        "uses",
        "using",
    }
)


class SearchPool(str, Enum):
    """The two backend order authorities retained by the policy."""

    RELEVANCE = "relevance"
    RECENT = "recent"


class QueryKind(str, Enum):
    PRIMARY = "primary"
    RELAXED = "relaxed"


@dataclass(frozen=True)
class SearchQuery:
    kind: QueryKind
    query_id: str
    query: str

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "kind": self.kind.value,
            "query_id": self.query_id,
            "query": self.query,
        }


@dataclass(frozen=True)
class SearchQueryPlan:
    schema_version: int
    policy_version: str
    plan_id: str
    normalized_topic: str
    terms: tuple[str, ...]
    primary: SearchQuery
    relaxed: SearchQuery | None

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "policy_version": self.policy_version,
            "plan_id": self.plan_id,
            "normalized_topic": self.normalized_topic,
            "terms": list(self.terms),
            "primary": self.primary.to_dict(),
            "relaxed": self.relaxed.to_dict() if self.relaxed is not None else None,
        }


def normalize_search_topic(topic: str) -> str:
    """Normalize a user topic without interpreting it as arXiv query syntax."""
    if not isinstance(topic, str):
        raise ValueError("topic must be text")
    normalized = unicodedata.normalize("NFC", topic).strip()
    if not normalized:
        raise ValueError("topic must not be empty")
    if len(normalized) > 500:
        raise ValueError("topic exceeds its portable limit")
    return normalized


def _topic_terms(topic: str) -> tuple[str, ...]:
    tokenizable_topic = re.sub(r"[-_/]+", " ", topic)
    raw_tokens = _WORD_RE.findall(tokenizable_topic)

    candidates = [
        token[:QUERY_TOKEN_LIMIT]
        for token in raw_tokens
        if token and token.casefold() not in _STOP_WORDS
    ]
    if not candidates:
        candidates = [token[:QUERY_TOKEN_LIMIT] for token in raw_tokens if token]

    unique: list[str] = []
    seen: set[str] = set()

    for token in candidates:
        folded = token.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        unique.append(token)

        if len(unique) >= QUERY_TERM_LIMIT:
            break

    if not unique:
        raise ValueError("topic contains no searchable terms")

    return tuple(unique)


def _quoted(term: str) -> str:
    escaped = term.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _field_clause(term: str) -> str:
    quoted = _quoted(term)
    return f"(ti:{quoted} OR abs:{quoted})"


def _query_identity(kind: QueryKind, query: str) -> str:
    return identity_digest(
        {
            "identity_type": "arxiv_search_query",
            "identity_version": IDENTITY_VERSION,
            "policy_version": SEARCH_POLICY_VERSION,
            "kind": kind.value,
            "query": query,
        }
    )


def _search_query(kind: QueryKind, query: str) -> SearchQuery:
    return SearchQuery(kind=kind, query_id=_query_identity(kind, query), query=query)


def build_query_plan(topic: str) -> SearchQueryPlan:
    """Return one deterministic primary query and at most one broader fallback."""
    normalized = normalize_search_topic(topic)
    terms = _topic_terms(normalized)
    primary_text = " AND ".join(_field_clause(term) for term in terms)
    primary = _search_query(QueryKind.PRIMARY, primary_text)

    relaxed: SearchQuery | None = None
    if len(terms) > 1:
        relaxed_text = " OR ".join(_field_clause(term) for term in terms)

        if relaxed_text != primary_text:
            relaxed = _search_query(QueryKind.RELAXED, relaxed_text)

    plan_fields: dict[str, JSONValue] = {
        "identity_type": "arxiv_search_query_plan",
        "identity_version": IDENTITY_VERSION,
        "schema_version": QUERY_PLAN_SCHEMA_VERSION,
        "policy_version": SEARCH_POLICY_VERSION,
        "normalized_topic": normalized,
        "terms": list(terms),
        "primary": primary.to_dict(),
        "relaxed": relaxed.to_dict() if relaxed is not None else None,
    }
    return SearchQueryPlan(
        schema_version=QUERY_PLAN_SCHEMA_VERSION,
        policy_version=SEARCH_POLICY_VERSION,
        plan_id=identity_digest(plan_fields),
        normalized_topic=normalized,
        terms=terms,
        primary=primary,
        relaxed=relaxed,
    )
