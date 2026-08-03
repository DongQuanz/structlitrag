"""Pure Pane 2 review configuration and cross-pane request authority."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from app.gradio_state import (
    MAX_SELECTED_PAPERS,
    MIN_SELECTED_PAPERS,
    migrate_gradio_state,
    set_review_configuration,
)
from app.i18n import message
from src.dimensions import CANONICAL_DIMENSIONS

REVIEW_CONFIGURATION_AUTHORITY_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class ReviewRequestAuthority:
    """Validated pre-generation authority retaining exact user-visible basket order."""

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
            len(paper) != 2 or any(not isinstance(value, str) or not value for value in paper)
            for paper in self.selected_papers
        ):
            raise ValueError("review request paper identities are invalid")
        if len(self.selected_papers) != len(set(self.selected_papers)):
            raise ValueError("review request paper identities must be unique")
        if not self.topic:
            raise ValueError("review request topic is required")
        canonical = tuple(
            dimension for dimension in CANONICAL_DIMENSIONS if dimension in self.dimensions
        )
        if not self.dimensions or canonical != self.dimensions:
            raise ValueError("review request dimensions must be a canonical non-empty subset")
        if self.request_authority_id != _identity_digest(self.identity_fields()):
            raise ValueError("review request authority identity does not match its fields")

    def identity_fields(self) -> dict[str, Any]:
        return {
            "identity_type": "gradio_review_request_authority",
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
    """Localized-message-key validation result with optional exact authority."""

    valid: bool
    message_key: str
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
    state: Mapping[str, Any],
    *,
    basket_runtime_ready: bool = True,
) -> ConfigurationValidation:
    """Validate cross-pane authority without running search, preparation, or generation."""
    current = migrate_gradio_state(state)
    papers = tuple(
        (paper["paper_id"], paper["source_version"]) for paper in current["basket_identities"]
    )
    if not MIN_SELECTED_PAPERS <= len(papers) <= MAX_SELECTED_PAPERS:
        return ConfigurationValidation(False, "configuration.validation.papers")
    if not basket_runtime_ready:
        return ConfigurationValidation(False, "configuration.validation.runtime")
    configuration = current["review_configuration"]
    topic = configuration["topic"]
    if not topic:
        return ConfigurationValidation(False, "configuration.validation.topic")
    dimensions = tuple(configuration["dimensions"])
    if not dimensions:
        return ConfigurationValidation(False, "configuration.validation.dimensions")

    fields = {
        "identity_type": "gradio_review_request_authority",
        "identity_version": 1,
        "schema_version": REVIEW_CONFIGURATION_AUTHORITY_SCHEMA_VERSION,
        "source_mode": current["source_mode"],
        "selected_papers": [
            {"paper_id": paper_id, "source_version": source_version}
            for paper_id, source_version in papers
        ],
        "topic": topic,
        "dimensions": list(dimensions),
    }
    authority = ReviewRequestAuthority(
        schema_version=REVIEW_CONFIGURATION_AUTHORITY_SCHEMA_VERSION,
        request_authority_id=_identity_digest(fields),
        source_mode=current["source_mode"],
        selected_papers=papers,
        topic=topic,
        dimensions=dimensions,
        search_summaries=tuple(dict(summary) for summary in current["search_summaries"]),
    )
    return ConfigurationValidation(True, "configuration.validation.ready", authority)


def configuration_view(
    state: Mapping[str, Any],
    *,
    basket_markdown: str,
    basket_runtime_ready: bool,
    message_key: str | None = None,
) -> dict[str, Any]:
    """Project one localized read-only Pane 2 view from portable authority."""
    current = migrate_gradio_state(state)
    locale = current["locale"]
    validation = validate_review_configuration(
        current,
        basket_runtime_ready=basket_runtime_ready,
    )
    return {
        "state": current,
        "topic_label": message(locale, "configuration.topic.label"),
        "topic_placeholder": message(locale, "configuration.topic.placeholder"),
        "topic_info": message(locale, "configuration.topic.info"),
        "dimension_label": message(locale, "configuration.dimensions.label"),
        "dimension_info": message(locale, "configuration.dimensions.info"),
        "dimension_choices": tuple(
            (message(locale, f"configuration.dimension.{dimension.casefold()}"), dimension)
            for dimension in CANONICAL_DIMENSIONS
        ),
        "basket_heading": message(locale, "configuration.basket.heading"),
        "basket_markdown": basket_markdown,
        "return_label": message(locale, "configuration.return_to_papers"),
        "status": message(locale, message_key or validation.message_key),
        "ready": validation.valid,
        "request_authority": validation.authority,
    }


def configure_review(
    topic: str,
    dimensions: Sequence[str] | None,
    state: Mapping[str, Any],
    *,
    basket_markdown: str,
    basket_runtime_ready: bool,
) -> dict[str, Any]:
    """Normalize a configuration edit, invalidate stale results, and return its view."""
    try:
        updated = set_review_configuration(
            state,
            topic=topic,
            dimensions=tuple(dimensions or ()),
        )
        return configuration_view(
            updated,
            basket_markdown=basket_markdown,
            basket_runtime_ready=basket_runtime_ready,
        )
    except (TypeError, ValueError):
        current = migrate_gradio_state(state)
        return configuration_view(
            current,
            basket_markdown=basket_markdown,
            basket_runtime_ready=basket_runtime_ready,
            message_key="configuration.validation.invalid",
        )


__all__ = [
    "ConfigurationValidation",
    "REVIEW_CONFIGURATION_AUTHORITY_SCHEMA_VERSION",
    "ReviewRequestAuthority",
    "configuration_view",
    "configure_review",
    "validate_review_configuration",
]
