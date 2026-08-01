"""Pure public presentation derived from one validated generate-review result."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from app.result_presentation import is_safe_presentation_text
from src.application.models import GenerateReviewResult, ReviewStatus
from src.output import (
    CitationExportRecord,
    build_workspace_citation_records,
    literature_review_bytes,
    workspace_bibtex_bytes,
)

QUALITY_NOTICE = (
    "Some selected dimensions were incomplete or used fallback output. "
    "Verify the draft against the cited papers."
)
HUMAN_VERIFICATION_DISCLAIMER = (
    "Generated draft requiring human verification. This is not a systematic review or "
    "publication-ready manuscript."
)
REVIEW_MARKDOWN_FILENAME = "structlitrag-literature-review.md"
REVIEW_MARKDOWN_MIME = "text/markdown"
BIBTEX_FILENAME = "structlitrag-references.bib"
BIBTEX_MIME = "application/x-bibtex"

_INCOMPLETE_STATUSES = {
    ReviewStatus.DEGRADED,
    ReviewStatus.PARTIAL,
    ReviewStatus.FAILED,
}


class PublicReviewResultError(ValueError):
    """Content-free failure at the public result boundary."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"public review result is unavailable: {code}")


@dataclass(frozen=True, slots=True)
class PublicReviewResult:
    """Source-neutral visible result and deterministic in-memory downloads."""

    review_markdown: str
    review_display_markdown: str
    review_markdown_bytes: bytes
    review_markdown_sha256: str
    bibtex_bytes: bytes
    bibtex_sha256: str
    selected_titles: tuple[str, ...]
    references: tuple[str, ...]
    quality_notice: str | None
    disclaimer: str


def _fail(code: str) -> None:
    raise PublicReviewResultError(code)


def _safe_required(value: Any, code: str) -> str:
    if not is_safe_presentation_text(value):
        _fail(code)
    return str(value)


def _safe_optional(value: Any, code: str) -> str | None:
    if value is None:
        return None
    return _safe_required(value, code)


def _display_review(review_markdown: str) -> str:
    marker = f"> {HUMAN_VERIFICATION_DISCLAIMER}\n\n"
    if review_markdown.count(marker) != 1:
        _fail("disclaimer_invalid")
    display = review_markdown.replace(marker, "", 1)
    if not is_safe_presentation_text(display):
        _fail("review_text_unsafe")
    return display


def _manifest_metadata(result: GenerateReviewResult) -> dict[tuple[str, str], Mapping[str, Any]]:
    metadata: dict[tuple[str, str], Mapping[str, Any]] = {}
    for paper in result.workspace_export.corpus_manifest.papers:
        if not isinstance(paper, Mapping):
            _fail("paper_metadata_invalid")
        paper_id = paper.get("paper_id")
        source_version = paper.get("source_version")
        if not isinstance(paper_id, str) or not isinstance(source_version, str):
            _fail("paper_metadata_invalid")
        key = (paper_id, source_version)
        if key in metadata:
            _fail("paper_selection_mismatch")
        metadata[key] = paper
    return metadata


def _selected_titles(result: GenerateReviewResult) -> tuple[str, ...]:
    metadata = _manifest_metadata(result)
    requested = tuple(
        (paper.paper_id, paper.source_version) for paper in result.request.selected_papers
    )
    if set(metadata) != set(requested) or len(metadata) != len(requested):
        _fail("paper_selection_mismatch")
    return tuple(
        _safe_required(metadata[key].get("title"), "paper_title_unsafe") for key in requested
    )


def format_public_reference(record: CitationExportRecord) -> str:
    """Format one accepted canonical citation record without inferred metadata."""
    if type(record) is not CitationExportRecord:
        raise TypeError("record must be an exact CitationExportRecord")
    authors = tuple(_safe_required(author, "reference_unsafe") for author in record.authors)
    title = _safe_optional(record.title, "reference_unsafe")
    year = _safe_optional(str(record.year), "reference_unsafe") if record.year is not None else None
    acquisition_url = _safe_optional(record.acquisition_url, "reference_unsafe")

    parts: list[str] = []
    if authors:
        parts.append("; ".join(authors) + ".")
    if title is not None:
        parts.append(f"“{title}.”")
    if year is not None:
        parts.append(f"{year}.")
    if acquisition_url is not None:
        parts.append(acquisition_url)
    if not parts:
        parts.append(_safe_required(record.paper_id, "reference_unsafe"))
    return f"[{record.render_number}] " + " ".join(parts)


def build_public_review_result(result: GenerateReviewResult) -> PublicReviewResult:
    """Validate and derive the complete public result without I/O or operational work."""
    if type(result) is not GenerateReviewResult:
        raise TypeError("result must be an exact GenerateReviewResult")
    try:
        validated = GenerateReviewResult.from_dict(result.to_dict())
        review_bytes = literature_review_bytes(validated.workspace_export)
        bibtex_bytes = workspace_bibtex_bytes(validated.workspace_export)
        citation_records = build_workspace_citation_records(validated.workspace_export)
    except PublicReviewResultError:
        raise
    except Exception as exc:
        raise PublicReviewResultError("canonical_result_invalid") from exc

    expected_review_bytes = validated.literature_review.encode("utf-8")
    review_sha256 = hashlib.sha256(review_bytes).hexdigest()
    if review_bytes != expected_review_bytes or review_sha256 != validated.literature_review_sha256:
        _fail("review_download_mismatch")

    requested_ids = tuple(paper.paper_id for paper in validated.request.selected_papers)
    record_ids = tuple(record.paper_id for record in citation_records)
    if set(record_ids) != set(requested_ids) or len(record_ids) != len(requested_ids):
        _fail("citation_selection_mismatch")
    if tuple(record.render_number for record in citation_records) != tuple(
        range(1, len(citation_records) + 1)
    ):
        _fail("citation_order_invalid")

    quality_notice = (
        QUALITY_NOTICE
        if any(outcome.status in _INCOMPLETE_STATUSES for outcome in validated.dimension_outcomes)
        else None
    )
    return PublicReviewResult(
        review_markdown=validated.literature_review,
        review_display_markdown=_display_review(validated.literature_review),
        review_markdown_bytes=review_bytes,
        review_markdown_sha256=review_sha256,
        bibtex_bytes=bibtex_bytes,
        bibtex_sha256=hashlib.sha256(bibtex_bytes).hexdigest(),
        selected_titles=_selected_titles(validated),
        references=tuple(format_public_reference(record) for record in citation_records),
        quality_notice=quality_notice,
        disclaimer=HUMAN_VERIFICATION_DISCLAIMER,
    )


__all__ = [
    "BIBTEX_FILENAME",
    "BIBTEX_MIME",
    "HUMAN_VERIFICATION_DISCLAIMER",
    "PublicReviewResult",
    "PublicReviewResultError",
    "QUALITY_NOTICE",
    "REVIEW_MARKDOWN_FILENAME",
    "REVIEW_MARKDOWN_MIME",
    "build_public_review_result",
    "format_public_reference",
]
