"""Pure public presentation derived from one validated generate-review result."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from app.result_presentation import is_safe_presentation_text

if TYPE_CHECKING:
    from src.application.models import GenerateReviewResult
    from src.output import CitationExportRecord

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
LATEX_FILENAME = "structlitrag-literature-review.tex"
LATEX_MIME = "application/x-tex"

_INCOMPLETE_STATUSES = {
    "degraded",
    "partial",
    "failed",
}
_GROUNDING_TOKEN_PATTERN = r"[A-Za-z][A-Za-z0-9]*(?:\d{4}[a-z]*|nd[a-z]*)"
_GROUNDING_TOKEN_RE = re.compile(rf"^{_GROUNDING_TOKEN_PATTERN}$")
_BRACKET_TOKEN_RE = re.compile(r"\[([^\[\]\r\n]+)\]")
_UNAVAILABLE_SYNTHESIS = (
    "A validated synthesis was not available for this dimension. "
    "Verify the selected papers directly."
)
_FORBIDDEN_NARRATIVE_MARKERS = (
    "canonical source of truth",
    "workspaceexport",
    "review format version",
    "evidence matrix",
    "validation state:",
    "> warning:",
    "## references",
    "grounding key",
    "grounding_key",
    "retrieval snapshot",
    "run_id",
    "corpus_id",
    "index_id",
    "index generation",
)


class PublicReviewResultError(ValueError):
    """Content-free failure at the public result boundary."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"public review result is unavailable: {code}")


@dataclass(frozen=True, slots=True)
class PublicReviewResult:
    """Source-neutral visible result and deterministic in-memory downloads."""

    sections: tuple[tuple[str, str], ...]
    review_markdown: str
    review_display_markdown: str
    review_markdown_bytes: bytes
    review_markdown_sha256: str
    bibtex_bytes: bytes
    bibtex_sha256: str
    latex_bytes: bytes
    latex_sha256: str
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


def _validated_citation_records(
    citation_records: Sequence[CitationExportRecord],
) -> tuple[CitationExportRecord, ...]:
    from src.output import CitationExportRecord

    if isinstance(citation_records, str | bytes) or not isinstance(citation_records, Sequence):
        _fail("citation_authority_invalid")
    records = tuple(citation_records)
    if not records or any(type(record) is not CitationExportRecord for record in records):
        _fail("citation_authority_invalid")
    grounding_keys = tuple(record.grounding_key for record in records)
    render_numbers = tuple(record.render_number for record in records)
    if (
        any(_GROUNDING_TOKEN_RE.fullmatch(key) is None for key in grounding_keys)
        or len(grounding_keys) != len(set(grounding_keys))
        or any(
            isinstance(number, bool) or not isinstance(number, int) or number < 1
            for number in render_numbers
        )
        or len(render_numbers) != len(set(render_numbers))
        or render_numbers != tuple(range(1, len(records) + 1))
    ):
        _fail("citation_authority_invalid")
    return records


def _citation_segments(token: str) -> tuple[str, ...]:
    """Return normalized citation-key segments from one bracket token.

    The synthesizer normally emits one grounding key per bracket. The public
    boundary also accepts common, meaning-preserving variants produced by
    provider responses: comma/semicolon groups, ``and``/``&`` groups, and a
    terminal full stop placed inside the brackets.
    """

    stripped = token.strip()
    if not stripped:
        return ()
    raw_segments = re.split(
        r"\s*(?:[,;]|\band\b|&)\s*",
        stripped,
        flags=re.IGNORECASE,
    )
    return tuple(
        segment.strip().rstrip(".").strip()
        for segment in raw_segments
        if segment.strip()
    )


def convert_public_citations(
    text: str,
    citation_records: Sequence[CitationExportRecord],
    *,
    aliases: Mapping[str, int] | None = None,
) -> str:
    """Convert grounded author-year tokens to canonical numeric citations.

    Only bracketed citation tokens are interpreted. Bare author-year prose is
    preserved, which avoids false ``citation_conversion_incomplete`` failures
    when a grounding key also appears as ordinary text. Unknown citation-like
    bracket tokens still fail closed.
    """

    if not isinstance(text, str):
        _fail("synthesis_invalid")
    records = _validated_citation_records(citation_records)
    valid_numbers = {record.render_number for record in records}
    grounding_to_number = {record.grounding_key: record.render_number for record in records}
    if aliases is not None:
        if not isinstance(aliases, Mapping):
            _fail("citation_authority_invalid")
        for grounding_key, render_number in aliases.items():
            if (
                not isinstance(grounding_key, str)
                or _GROUNDING_TOKEN_RE.fullmatch(grounding_key) is None
                or isinstance(render_number, bool)
                or not isinstance(render_number, int)
                or render_number not in valid_numbers
            ):
                _fail("citation_authority_invalid")
            existing = grounding_to_number.get(grounding_key)
            if existing is not None and existing != render_number:
                _fail("citation_authority_invalid")
            grounding_to_number[grounding_key] = render_number

    def replace_token(match: re.Match[str]) -> str:
        token = match.group(1)
        segments = _citation_segments(token)
        if not segments:
            return match.group(0)

        recognized = [segment in grounding_to_number for segment in segments]
        citation_like = [
            _GROUNDING_TOKEN_RE.fullmatch(segment) is not None
            for segment in segments
        ]

        if all(recognized):
            return " ".join(
                f"[{grounding_to_number[segment]}]"
                for segment in segments
            )

        # Ordinary bracketed prose remains untouched. A mixed group or an
        # unknown author-year-shaped token is unsafe because it resembles a
        # citation but has no canonical authority.
        if any(recognized) or any(citation_like):
            _fail("citation_unknown")
        return match.group(0)

    return _BRACKET_TOKEN_RE.sub(replace_token, text)


def _run_citation_aliases(
    run: Any,
    citation_records: Sequence[CitationExportRecord],
) -> dict[str, int]:
    """Map one run's subset-local grounding keys onto workspace render numbers."""

    records = _validated_citation_records(citation_records)
    canonical_by_paper = {record.paper_id: record for record in records}
    aliases = {
        record.grounding_key: record.render_number
        for record in records
    }
    supplied = run.sprint2_result.get("citation_registry")
    if supplied is None:
        return aliases
    if not isinstance(supplied, list):
        _fail("citation_authority_invalid")

    seen_papers: set[str] = set()
    for item in supplied:
        if not isinstance(item, Mapping):
            _fail("citation_authority_invalid")
        paper_id = item.get("paper_id")
        grounding_key = item.get("grounding_key")
        if (
            not isinstance(paper_id, str)
            or paper_id in seen_papers
            or paper_id not in canonical_by_paper
            or not isinstance(grounding_key, str)
            or _GROUNDING_TOKEN_RE.fullmatch(grounding_key) is None
        ):
            _fail("citation_authority_invalid")
        seen_papers.add(paper_id)
        render_number = canonical_by_paper[paper_id].render_number
        existing = aliases.get(grounding_key)
        if existing is not None and existing != render_number:
            _fail("citation_authority_invalid")
        aliases[grounding_key] = render_number
    return aliases


def _normalized_narrative(value: Any, *, allow_fallback: bool) -> str:
    if not isinstance(value, str):
        _fail("synthesis_invalid")
    normalized = unicodedata.normalize("NFC", value).replace("\r\n", "\n").replace("\r", "\n")
    narrative = " ".join(normalized.splitlines()).strip()
    if not narrative or narrative.casefold() in {"unavailable", "unavailable."}:
        if allow_fallback:
            return _UNAVAILABLE_SYNTHESIS
        _fail("synthesis_unavailable")
    if not is_safe_presentation_text(narrative):
        _fail("review_text_unsafe")
    folded = narrative.casefold()
    if any(marker in folded for marker in _FORBIDDEN_NARRATIVE_MARKERS):
        _fail("review_content_forbidden")
    return narrative


def _internal_identities(
    result: GenerateReviewResult,
    records: Sequence[CitationExportRecord],
) -> tuple[str, ...]:
    """Return only high-entropy implementation identities.

    Paper IDs, grounding keys, and BibTeX keys are intentionally excluded.
    They may legitimately resemble ordinary academic prose or citation text.
    Short generation labels are also excluded because substring matching them
    caused valid reviews to fail nondeterministically.
    """

    del records
    values = [
        result.result_id,
        result.request.request_id,
        result.corpus_id,
        result.index_id,
        result.index_generation,
    ]
    values.extend(request.request_id for request in result.analysis_requests)
    for run in result.analysis_runs:
        values.extend((run.run_id, run.logical_run_key))
    return tuple(
        value
        for value in values
        if isinstance(value, str) and len(value.strip()) >= 16
    )


def _status_value(value: Any) -> str:
    return str(getattr(value, "value", value))


def _public_review_sections(
    result: GenerateReviewResult,
    citation_records: Sequence[CitationExportRecord],
) -> tuple[tuple[str, str], ...]:
    records = _validated_citation_records(citation_records)
    requested_ids = tuple(paper.paper_id for paper in result.request.selected_papers)
    if tuple(record.paper_id for record in records) != requested_ids:
        _fail("citation_selection_mismatch")

    dimensions = result.request.dimensions
    outcomes = result.dimension_outcomes
    if tuple(outcome.dimension for outcome in outcomes) != dimensions:
        _fail("dimension_authority_mismatch")
    runs = {run.run_id: run for run in result.analysis_runs}
    if len(runs) != len(result.analysis_runs):
        _fail("dimension_authority_mismatch")

    sections: list[tuple[str, str]] = []
    for dimension, outcome in zip(dimensions, outcomes, strict=True):
        if outcome.run_id is None:
            narrative = _normalized_narrative("", allow_fallback=True)
        else:
            run = runs.get(outcome.run_id)
            if run is None or run.request.dimension != dimension:
                _fail("dimension_authority_mismatch")
            narrative = _normalized_narrative(
                run.sprint2_result.get("synthesis"),
                allow_fallback=_status_value(outcome.status) in _INCOMPLETE_STATUSES,
            )
        try:
            converted = convert_public_citations(
                narrative,
                records,
                aliases=(
                    _run_citation_aliases(run, records)
                    if outcome.run_id is not None
                    else None
                ),
            )
        except PublicReviewResultError as exc:
            # One malformed provider citation must not invalidate a valid
            # Literature Matrix or the remaining review sections. Fail the
            # affected narrative closed and surface the normal quality notice.
            if exc.code not in {"citation_unknown", "citation_conversion_incomplete"}:
                raise
            converted = _UNAVAILABLE_SYNTHESIS
        sections.append((dimension, converted))

    return tuple(sections)


def _build_public_review_markdown(
    result: GenerateReviewResult,
    citation_records: Sequence[CitationExportRecord],
) -> str:
    sections = _public_review_sections(result, citation_records)

    display = unicodedata.normalize(
        "NFC",
        "\n\n".join(f"## {dimension}\n\n{narrative}" for dimension, narrative in sections).rstrip()
        + "\n",
    )
    if not is_safe_presentation_text(display):
        _fail("review_text_unsafe")
    if any(
        identity in display
        for identity in _internal_identities(result, citation_records)
    ):
        _fail("review_identity_forbidden")
    return display


def build_public_review_markdown(
    result: GenerateReviewResult,
    citation_records: Sequence[CitationExportRecord],
) -> str:
    """Build selected-only public narrative from one exact validated result."""
    from src.application.models import GenerateReviewResult
    from src.output import build_workspace_citation_records

    if type(result) is not GenerateReviewResult:
        raise TypeError("result must be an exact GenerateReviewResult")
    try:
        validated = GenerateReviewResult.from_dict(result.to_dict())
        supplied_records = _validated_citation_records(citation_records)
        canonical_records = build_workspace_citation_records(validated.workspace_export)
        if supplied_records != canonical_records:
            _fail("citation_authority_mismatch")
        return _build_public_review_markdown(validated, canonical_records)
    except PublicReviewResultError:
        raise
    except Exception as exc:
        raise PublicReviewResultError("canonical_result_invalid") from exc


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
    from src.output import CitationExportRecord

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
    from src.application.models import GenerateReviewResult
    from src.output import (
        LatexReviewDocument,
        LatexReviewSection,
        build_workspace_citation_records,
        literature_review_bytes,
        review_latex_bytes,
        workspace_bibtex_bytes,
    )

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

    selected_titles = _selected_titles(validated)
    references = tuple(format_public_reference(record) for record in citation_records)
    sections = _public_review_sections(validated, citation_records)
    quality_notice = (
        QUALITY_NOTICE
        if any(
            _status_value(outcome.status) in _INCOMPLETE_STATUSES
            for outcome in validated.dimension_outcomes
        )
        or any(narrative == _UNAVAILABLE_SYNTHESIS for _, narrative in sections)
        else None
    )
    latex_bytes = review_latex_bytes(
        LatexReviewDocument(
            topic=validated.request.topic,
            sections=tuple(
                LatexReviewSection(heading=dimension, narrative=narrative)
                for dimension, narrative in sections
            ),
            selected_titles=selected_titles,
            references=references,
            quality_notice=quality_notice,
            disclaimer=HUMAN_VERIFICATION_DISCLAIMER,
        )
    )
    return PublicReviewResult(
        sections=sections,
        review_markdown=validated.literature_review,
        review_display_markdown=_build_public_review_markdown(validated, citation_records),
        review_markdown_bytes=review_bytes,
        review_markdown_sha256=review_sha256,
        bibtex_bytes=bibtex_bytes,
        bibtex_sha256=hashlib.sha256(bibtex_bytes).hexdigest(),
        latex_bytes=latex_bytes,
        latex_sha256=hashlib.sha256(latex_bytes).hexdigest(),
        selected_titles=selected_titles,
        references=references,
        quality_notice=quality_notice,
        disclaimer=HUMAN_VERIFICATION_DISCLAIMER,
    )


def build_degraded_public_review_result(
    result: GenerateReviewResult,
) -> PublicReviewResult:
    """Build a safe result when narrative projection cannot be completed.

    The canonical generation result and Literature Matrix remain authoritative.
    This fallback exposes references and explicit unavailable sections instead
    of making the entire result workspace fail because of presentation text.
    """

    from src.application.models import GenerateReviewResult
    from src.output import (
        LatexReviewDocument,
        LatexReviewSection,
        build_workspace_citation_records,
        review_latex_bytes,
        workspace_bibtex_bytes,
    )

    if type(result) is not GenerateReviewResult:
        raise TypeError("result must be an exact GenerateReviewResult")

    try:
        validated = GenerateReviewResult.from_dict(result.to_dict())
        citation_records = build_workspace_citation_records(
            validated.workspace_export
        )
        selected_titles = _selected_titles(validated)
        references = tuple(
            format_public_reference(record) for record in citation_records
        )
        bibtex_bytes = workspace_bibtex_bytes(validated.workspace_export)
    except PublicReviewResultError:
        raise
    except Exception as exc:
        raise PublicReviewResultError("canonical_result_invalid") from exc

    sections = tuple(
        (dimension, _UNAVAILABLE_SYNTHESIS)
        for dimension in validated.request.dimensions
    )
    display = unicodedata.normalize(
        "NFC",
        "\n\n".join(
            f"## {dimension}\n\n{narrative}"
            for dimension, narrative in sections
        ).rstrip()
        + "\n",
    )
    markdown_bytes = display.encode("utf-8")
    latex_bytes = review_latex_bytes(
        LatexReviewDocument(
            topic=validated.request.topic,
            sections=tuple(
                LatexReviewSection(heading=dimension, narrative=narrative)
                for dimension, narrative in sections
            ),
            selected_titles=selected_titles,
            references=references,
            quality_notice=QUALITY_NOTICE,
            disclaimer=HUMAN_VERIFICATION_DISCLAIMER,
        )
    )
    return PublicReviewResult(
        sections=sections,
        review_markdown=display,
        review_display_markdown=display,
        review_markdown_bytes=markdown_bytes,
        review_markdown_sha256=hashlib.sha256(markdown_bytes).hexdigest(),
        bibtex_bytes=bibtex_bytes,
        bibtex_sha256=hashlib.sha256(bibtex_bytes).hexdigest(),
        latex_bytes=latex_bytes,
        latex_sha256=hashlib.sha256(latex_bytes).hexdigest(),
        selected_titles=selected_titles,
        references=references,
        quality_notice=QUALITY_NOTICE,
        disclaimer=HUMAN_VERIFICATION_DISCLAIMER,
    )


__all__ = [
    "BIBTEX_FILENAME",
    "BIBTEX_MIME",
    "HUMAN_VERIFICATION_DISCLAIMER",
    "LATEX_FILENAME",
    "LATEX_MIME",
    "PublicReviewResult",
    "PublicReviewResultError",
    "QUALITY_NOTICE",
    "REVIEW_MARKDOWN_FILENAME",
    "REVIEW_MARKDOWN_MIME",
    "build_degraded_public_review_result",
    "build_public_review_markdown",
    "build_public_review_result",
    "convert_public_citations",
    "format_public_reference",
]
