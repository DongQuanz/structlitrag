"""Validated review-request authority independent of UI presentation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.dimensions import CANONICAL_DIMENSIONS

REVIEW_CONFIGURATION_AUTHORITY_SCHEMA_VERSION = 1
MIN_SELECTED_PAPERS = 2
MAX_SELECTED_PAPERS = 10


@dataclass(frozen=True, slots=True)
class ReviewRequestAuthority:
    """Exact pre-generation authority retaining the visible basket order."""

    schema_version: int
    request_authority_id: str
    source_mode: str
    selected_papers: tuple[tuple[str, str], ...]
    topic: str
    dimensions: tuple[str, ...]
    search_summaries: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.schema_version != REVIEW_CONFIGURATION_AUTHORITY_SCHEMA_VERSION:
            raise ValueError("unsupported review request authority schema")
        if self.source_mode not in {"fixed_local", "arxiv"}:
            raise ValueError("review request source authority is invalid")
        if not MIN_SELECTED_PAPERS <= len(self.selected_papers) <= MAX_SELECTED_PAPERS:
            raise ValueError("review request paper count is invalid")
        if any(
            len(paper) != 2
            or any(not isinstance(value, str) or not value for value in paper)
            for paper in self.selected_papers
        ):
            raise ValueError("review request paper identities are invalid")
        if len(self.selected_papers) != len(set(self.selected_papers)):
            raise ValueError("review request paper identities must be unique")
        if not isinstance(self.topic, str) or not self.topic.strip():
            raise ValueError("review request topic is required")
        canonical = tuple(
            dimension
            for dimension in CANONICAL_DIMENSIONS
            if dimension in self.dimensions
        )
        if not self.dimensions or canonical != self.dimensions:
            raise ValueError(
                "review request dimensions must be a canonical non-empty subset"
            )
        if self.request_authority_id != _identity_digest(self.identity_fields()):
            raise ValueError(
                "review request authority identity does not match its fields"
            )

    def identity_fields(self) -> dict[str, Any]:
        return {
            "identity_type": "public_review_request_authority",
            "identity_version": 1,
            "schema_version": self.schema_version,
            "source_mode": self.source_mode,
            "selected_papers": [
                {"paper_id": paper_id, "source_version": source_version}
                for paper_id, source_version in self.selected_papers
            ],
            "topic": self.topic,
            "dimensions": list(self.dimensions),
        }


@dataclass(frozen=True, slots=True)
class ConfigurationValidation:
    """Stable validation result with an optional exact authority."""

    valid: bool
    code: str
    authority: ReviewRequestAuthority | None = None


def _identity_digest(fields: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        fields,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_review_configuration(
    *,
    basket_identities: Sequence[Mapping[str, str]],
    topic: str,
    dimensions: Sequence[str],
    search_summaries: Sequence[Mapping[str, Any]],
    basket_runtime_ready: bool,
    source_mode: str = "arxiv",
) -> ConfigurationValidation:
    """Validate one cross-pane request without operational work."""

    try:
        papers = tuple(
            (identity["paper_id"], identity["source_version"])
            for identity in basket_identities
        )
    except (KeyError, TypeError):
        return ConfigurationValidation(False, "papers_invalid")

    if not MIN_SELECTED_PAPERS <= len(papers) <= MAX_SELECTED_PAPERS:
        return ConfigurationValidation(False, "papers_required")
    if len(papers) != len(set(papers)):
        return ConfigurationValidation(False, "papers_invalid")
    if not basket_runtime_ready:
        return ConfigurationValidation(False, "runtime_missing")

    normalized_topic = " ".join(str(topic).split())
    if not normalized_topic:
        return ConfigurationValidation(False, "topic_required")

    supplied = tuple(dimensions)
    canonical = tuple(
        dimension for dimension in CANONICAL_DIMENSIONS if dimension in supplied
    )
    if not canonical or canonical != supplied or len(canonical) != len(set(canonical)):
        return ConfigurationValidation(False, "dimensions_required")

    if source_mode not in {"fixed_local", "arxiv"}:
        return ConfigurationValidation(False, "source_invalid")

    fields = {
        "identity_type": "public_review_request_authority",
        "identity_version": 1,
        "schema_version": REVIEW_CONFIGURATION_AUTHORITY_SCHEMA_VERSION,
        "source_mode": source_mode,
        "selected_papers": [
            {"paper_id": paper_id, "source_version": source_version}
            for paper_id, source_version in papers
        ],
        "topic": normalized_topic,
        "dimensions": list(canonical),
    }
    authority = ReviewRequestAuthority(
        schema_version=REVIEW_CONFIGURATION_AUTHORITY_SCHEMA_VERSION,
        request_authority_id=_identity_digest(fields),
        source_mode=source_mode,
        selected_papers=papers,
        topic=normalized_topic,
        dimensions=canonical,
        search_summaries=tuple(dict(summary) for summary in search_summaries),
    )
    return ConfigurationValidation(True, "ready", authority)


def rebind_review_authority(
    authority: ReviewRequestAuthority,
    selected_papers: Sequence[tuple[str, str]],
) -> ReviewRequestAuthority:
    """Create an exact authority for an explicit usable-paper subset."""

    if not isinstance(authority, ReviewRequestAuthority):
        raise TypeError("authority must be a ReviewRequestAuthority")
    papers = tuple(selected_papers)
    if not MIN_SELECTED_PAPERS <= len(papers) <= MAX_SELECTED_PAPERS:
        raise ValueError("review request paper count is invalid")
    if len(papers) != len(set(papers)):
        raise ValueError("review request paper identities must be unique")
    if any(paper not in authority.selected_papers for paper in papers):
        raise ValueError("review request subset is not authorized")

    fields = {
        "identity_type": "public_review_request_authority",
        "identity_version": 1,
        "schema_version": REVIEW_CONFIGURATION_AUTHORITY_SCHEMA_VERSION,
        "source_mode": authority.source_mode,
        "selected_papers": [
            {"paper_id": paper_id, "source_version": source_version}
            for paper_id, source_version in papers
        ],
        "topic": authority.topic,
        "dimensions": list(authority.dimensions),
    }
    return ReviewRequestAuthority(
        schema_version=REVIEW_CONFIGURATION_AUTHORITY_SCHEMA_VERSION,
        request_authority_id=_identity_digest(fields),
        source_mode=authority.source_mode,
        selected_papers=papers,
        topic=authority.topic,
        dimensions=authority.dimensions,
        search_summaries=authority.search_summaries,
    )


__all__ = [
    "ConfigurationValidation",
    "MAX_SELECTED_PAPERS",
    "MIN_SELECTED_PAPERS",
    "REVIEW_CONFIGURATION_AUTHORITY_SCHEMA_VERSION",
    "ReviewRequestAuthority",
    "rebind_review_authority",
    "validate_review_configuration",
]
