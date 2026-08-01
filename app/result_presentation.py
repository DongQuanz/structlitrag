"""Detached, safe presentation records for completed portable analysis runs.

The module is intentionally backend-light at import time. Accepted application models
and fixed/local corpus services are imported only when completed records are restored or
an explicit source-loading action is handled.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from app.components.workspace import run_matches_active_identity
from app.readiness import DEFAULT_FIXED_LOCAL_INPUTS, FixedLocalInputs, is_path_safe_text

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,127}$")
_GROUNDING_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
_SECRET_PATTERNS = (
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
    re.compile(
        r"(?i)\b(?:api[_-]?key|secret|password|credential|access[_-]?token|"
        r"auth[_-]?token)\b\s*[:=]\s*\S+"
    ),
)
_RAW_ERROR_RE = re.compile(r"\b(?:[A-Za-z]*Error|Exception):\s")
_PROVIDER_PAYLOAD_LABEL_RE = re.compile(
    r"""(?ix)
    \b(?:
        provider[_\s-]+(?:payload|request|response|prompt)
        | sdk[_\s-]+(?:payload|request|response)
        | (?:request|response)[_\s-]+body
        | (?:raw|system|user)[_\s-]+prompt
    )\b
    \s*\\?["'`]?\s*[:=]
    """
)
_PROVIDER_ENVELOPE_KEY_RE = re.compile(
    r"""(?ix)
    \\?["'](?:messages|system|prompt|tool_calls|request_body|response_body)\\?["']
    \s*:
    """
)
_PROVIDER_ROLE_RE = re.compile(
    r"""(?ix)
    \\?["']role\\?["']\s*:\s*
    \\?["'](?:user|system|assistant|tool)\\?["']
    """
)
_PROVIDER_CONTENT_RE = re.compile(r"""(?ix)\\?["']content\\?["']\s*:""")
_SDK_PAYLOAD_RE = re.compile(
    r"""(?ixs)
    \b(?:
        (?:Message|MessageParam)\s*\(
        (?=[^)]{0,4096}\b(?:content|role|model|type|tool_calls|usage)\s*=)
        |
        TextBlock\s*\(
        (?=[^)]{0,4096}\b(?:text|citations|type)\s*=)
        |
        ContentBlock\s*\(
        (?=[^)]{0,4096}\b(?:text|content|citations|source|thinking|signature|type)\s*=)
        |
        ToolUseBlock\s*\(
        (?=[^)]{0,4096}\b(?:id|name|input|type)\s*=)
        |
        ToolResultBlock\s*\(
        (?=[^)]{0,4096}\b(?:tool_use_id|content|is_error|type)\s*=)
    )
    [^)]{0,4096}\)
    """
)
_OUTCOME_STATES = {"success", "partial", "degraded", "failed"}
_INSUFFICIENT_REASONS = {"insufficient_context", "insufficient_cross_paper_evidence"}


@dataclass(frozen=True)
class SourceChunk:
    """One exact validated chunk retained only in the runtime resource cache."""

    chunk_id: str
    paper_id: str
    text: str


@dataclass(frozen=True)
class SourceLookup:
    """Immutable exact chunk lookup for one validated corpus identity."""

    corpus_id: str
    records: Mapping[str, tuple[SourceChunk, ...]]


@dataclass(frozen=True)
class SourceLoadResult:
    """Stable outcome of an explicit source-loading action."""

    status: str
    code: str
    lookup: SourceLookup | None = None


@dataclass(frozen=True)
class SourceView:
    """Safe presentation of one exact evidence-to-source pairing."""

    status: str
    chunk_id: str | None
    retrieval_ref: str | None
    retrieval_score: float | None
    char_offset: int | None
    text: str | None
    text_omitted: bool = False


@dataclass(frozen=True)
class EvidenceView:
    """Allowlisted per-paper evidence fields plus exact source resolution."""

    paper_id: str
    title: str | None
    authors: tuple[str, ...]
    year: int | str | None
    evidence_status: str | None
    extraction_status: str | None
    generation_mode: str | None
    model: str | None
    fallback_reason: str | None
    provenance_status: str
    grounding_key: str | None
    summary: str | None
    summary_omitted: bool
    source_chunk_ids: tuple[str, ...]
    retrieval_refs: tuple[str, ...]
    sources: tuple[SourceView, ...]


@dataclass(frozen=True)
class CitationIdentityView:
    """Separate canonical paper, grounding, and numeric render identities."""

    paper_id: str
    grounding_key: str
    render_number: int


@dataclass(frozen=True)
class CitationSentenceView:
    """Safe structural citation diagnostics for one numbered sentence."""

    index: int
    has_recognized_citation: bool
    has_terminal_citation: bool
    observed_citations: tuple[str, ...]


@dataclass(frozen=True)
class ExtractionStageView:
    status: str | None
    model: str | None
    papers_total: int | None
    papers_with_usable_evidence: int | None
    papers_with_unavailable_evidence: int | None
    papers_completed_by_model: int | None
    papers_using_fallback: int | None
    fallback_reasons: tuple[str, ...]


@dataclass(frozen=True)
class SynthesisStageView:
    status: str | None
    model: str | None
    api_completed: bool | None
    attempts: int | None
    repair_attempted: bool | None
    repair_api_completed: bool | None
    initial_validation_failures: tuple[str, ...]
    repair_validation_failures: tuple[str, ...]
    initial_missing_terminal_citation_indexes: tuple[int, ...]
    repair_missing_terminal_citation_indexes: tuple[int, ...]


@dataclass(frozen=True)
class SynthesisView:
    """Allowlisted Sprint 2 synthesis fields without provider payloads."""

    status: str
    generation_mode: str | None
    contract_compliant: bool | None
    synthesis: str | None
    synthesis_omitted: bool
    fallback_reason: str | None
    warnings: tuple[str, ...]
    citations_validated: bool | None
    validation_failures: tuple[str, ...]
    observed_word_count: int | None
    observed_sentence_count: int | None
    observed_citations: tuple[str, ...]
    unknown_citations: tuple[str, ...]
    citation_sentences: tuple[CitationSentenceView, ...]
    missing_terminal_citation_indexes: tuple[int, ...]
    citation_registry: tuple[CitationIdentityView, ...]
    citation_registry_status: str
    extraction_stage: ExtractionStageView | None
    synthesis_stage: SynthesisStageView | None
    insufficient_evidence: bool
    successful_repair: bool


@dataclass(frozen=True)
class RunIdentityView:
    """Compact exact run-instance identity used by the selector."""

    run_id: str
    logical_run_key: str
    dimension: str
    topic: str
    final_state: str
    completed_at: str
    label: str


@dataclass(frozen=True)
class RunPresentation:
    """Complete detached view of one valid completed run."""

    identity: RunIdentityView
    corpus_id: str
    evidence: tuple[EvidenceView, ...]
    synthesis: SynthesisView


@dataclass(frozen=True)
class CompletedRunCatalog:
    """Deterministically ordered valid views plus a safe invalid-record count."""

    runs: tuple[RunPresentation, ...]
    invalid_record_count: int

    def selected(self, run_id: str | None) -> RunPresentation | None:
        for run in self.runs:
            if run.identity.run_id == run_id:
                return run
        return self.runs[0] if self.runs else None


def _has_serialized_container(value: str, start: int, end: int) -> bool:
    object_open = value.rfind("{", 0, start)
    object_close = value.rfind("}", 0, start)
    if object_open > object_close and value.find("}", end) >= 0:
        return True
    list_open = value.rfind("[", 0, start)
    list_close = value.rfind("]", 0, start)
    return list_open > list_close and value.find("]", end) >= 0


def _contains_serialized_provider_envelope(value: str) -> bool:
    if _PROVIDER_PAYLOAD_LABEL_RE.search(value) is not None:
        return True
    if _SDK_PAYLOAD_RE.search(value) is not None:
        return True

    for match in _PROVIDER_ENVELOPE_KEY_RE.finditer(value):
        if _has_serialized_container(value, match.start(), match.end()):
            return True

    role_match = _PROVIDER_ROLE_RE.search(value)
    content_match = _PROVIDER_CONTENT_RE.search(value)
    if role_match is None or content_match is None:
        return False
    first_match = min(role_match.start(), content_match.start())
    last_match = max(role_match.end(), content_match.end())
    return _has_serialized_container(value, first_match, last_match)


def _safe_text(value: Any, *, limit: int | None = None) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    if limit is not None and len(value) > limit:
        return None
    lowered = value.casefold()
    if not is_path_safe_text(value):
        return None
    if "traceback (most recent call last)" in lowered:
        return None
    if _RAW_ERROR_RE.search(value) is not None:
        return None
    if any(pattern.search(value) is not None for pattern in _SECRET_PATTERNS):
        return None
    if _contains_serialized_provider_envelope(value):
        return None
    return value


def is_safe_presentation_text(value: Any) -> bool:
    """Return whether one complete string passes the central fail-closed boundary."""
    return _safe_text(value) is not None


def _safe_code(value: Any) -> str | None:
    return value if isinstance(value, str) and _SAFE_CODE_RE.fullmatch(value) else None


def _safe_string_list(value: Any, *, codes_only: bool = False) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        return ()
    safe: list[str] = []
    for item in value:
        text = _safe_code(item) if codes_only else _safe_text(item, limit=240)
        if text is not None:
            safe.append(text)
    return tuple(safe)


def _plain_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _plain_int_list(value: Any) -> tuple[int, ...]:
    if not isinstance(value, list | tuple):
        return ()
    return tuple(item for item in (_plain_int(entry) for entry in value) if item is not None)


def _finite_score(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def _authors(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        text = _safe_text(value, limit=240)
        return (text,) if text is not None else ()
    return _safe_string_list(value)


def _year(value: Any) -> int | str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return _safe_text(value, limit=32)


def _safe_identity(value: Any) -> str | None:
    return _safe_text(value, limit=512)


def _default_restore_run(value: Mapping[str, Any]) -> Any:
    from src.application.models import AnalysisRun

    return AnalysisRun.from_dict(value)


def _default_source_loader(inputs: FixedLocalInputs) -> tuple[Any, list[dict[str, Any]]]:
    from app.readiness import _default_services, _load_validated_inputs

    return _load_validated_inputs(inputs, _default_services())


def build_source_lookup(corpus_id: str, chunks: Sequence[Mapping[str, Any]]) -> SourceLookup:
    """Build an immutable duplicate-detecting lookup from already validated chunks."""
    if not isinstance(corpus_id, str) or _SHA256_RE.fullmatch(corpus_id) is None:
        raise ValueError("source lookup requires a portable corpus identity")
    from src.chunk_schema import validate_chunks

    plain_chunks = [dict(value) if isinstance(value, Mapping) else value for value in chunks]
    validate_chunks(plain_chunks)
    grouped: dict[str, list[SourceChunk]] = {}
    for value in plain_chunks:
        if not isinstance(value, Mapping):
            raise ValueError("source chunk must be an object")
        chunk_id = _safe_identity(value.get("chunk_id"))
        paper_id = _safe_identity(value.get("paper_id"))
        text = value.get("text")
        if chunk_id is None or paper_id is None or not isinstance(text, str) or not text.strip():
            raise ValueError("source chunk identity or text is invalid")
        grouped.setdefault(chunk_id, []).append(
            SourceChunk(chunk_id=chunk_id, paper_id=paper_id, text=text)
        )
    if any(len(records) != 1 for records in grouped.values()):
        raise ValueError("duplicate source chunk identity")
    frozen = MappingProxyType({key: tuple(records) for key, records in grouped.items()})
    return SourceLookup(corpus_id=corpus_id, records=frozen)


def load_source_lookup_for_run(
    *,
    run_corpus_id: str,
    current_corpus_id: str | None,
    get_cached_lookup: Callable[[str], Any | None],
    cache_lookup: Callable[[SourceLookup], Any],
    inputs: FixedLocalInputs = DEFAULT_FIXED_LOCAL_INPUTS,
    source_loader: Callable[[FixedLocalInputs], tuple[Any, list[dict[str, Any]]]] | None = None,
) -> SourceLoadResult:
    """Handle only an explicit source-loading action and fail closed on identity drift."""
    if (
        not isinstance(run_corpus_id, str)
        or _SHA256_RE.fullmatch(run_corpus_id) is None
        or not isinstance(current_corpus_id, str)
        or _SHA256_RE.fullmatch(current_corpus_id) is None
    ):
        return SourceLoadResult("unavailable", "current_corpus_unavailable")
    if run_corpus_id != current_corpus_id:
        return SourceLoadResult("unavailable", "selected_run_corpus_mismatch")

    try:
        existing = get_cached_lookup(current_corpus_id)
    except Exception:
        existing = None
    if isinstance(existing, SourceLookup) and existing.corpus_id == current_corpus_id:
        return SourceLoadResult("available", "source_lookup_available", existing)

    try:
        manifest, chunks = (source_loader or _default_source_loader)(inputs)
        manifest_corpus_id = getattr(manifest, "corpus_id", None)
        if manifest_corpus_id != current_corpus_id or manifest_corpus_id != run_corpus_id:
            return SourceLoadResult("unavailable", "selected_run_corpus_mismatch")
        lookup = build_source_lookup(manifest_corpus_id, chunks)
        cache_lookup(lookup)
        cached = get_cached_lookup(current_corpus_id)
        if cached is not lookup:
            raise ValueError("runtime source lookup cache did not retain the exact resource")
        return SourceLoadResult("available", "source_lookup_available", lookup)
    except Exception:
        return SourceLoadResult("unavailable", "source_lookup_load_failed")


def _source_views(
    *,
    paper_id: str,
    evidence_status: str | None,
    provenance_status: str,
    source_chunk_ids: tuple[str, ...],
    retrieval_refs: tuple[str, ...],
    retrieval_snapshot: Sequence[Mapping[str, Any]],
    run_corpus_id: str,
    current_corpus_id: str | None,
    source_lookup: SourceLookup | None,
) -> tuple[SourceView, ...]:
    if not source_chunk_ids and not retrieval_refs:
        return ()
    if evidence_status == "unavailable":
        return tuple(
            SourceView("evidence_unavailable", chunk_id, retrieval_ref, None, None, None)
            for chunk_id, retrieval_ref in zip(source_chunk_ids, retrieval_refs)
        )
    if provenance_status != "available":
        return tuple(
            SourceView("provenance_unavailable", chunk_id, retrieval_ref, None, None, None)
            for chunk_id, retrieval_ref in zip(source_chunk_ids, retrieval_refs)
        )

    views: list[SourceView] = []
    for chunk_id, retrieval_ref in zip(source_chunk_ids, retrieval_refs):
        matches = [
            record
            for record in retrieval_snapshot
            if isinstance(record, Mapping) and record.get("retrieval_ref") == retrieval_ref
        ]
        if not matches:
            views.append(
                SourceView(
                    "missing_retrieval_reference",
                    chunk_id,
                    retrieval_ref,
                    None,
                    None,
                    None,
                )
            )
            continue
        if len(matches) != 1:
            views.append(
                SourceView(
                    "duplicate_retrieval_reference",
                    chunk_id,
                    retrieval_ref,
                    None,
                    None,
                    None,
                )
            )
            continue
        snapshot = matches[0]
        if snapshot.get("chunk_id") != chunk_id or snapshot.get("paper_id") != paper_id:
            views.append(
                SourceView(
                    "mismatched_retrieval_reference",
                    chunk_id,
                    retrieval_ref,
                    None,
                    None,
                    None,
                )
            )
            continue
        score = _finite_score(snapshot.get("score"))
        char_offset = snapshot.get("char_offset")
        if char_offset is not None:
            char_offset = _plain_int(char_offset)
        if score is None:
            views.append(
                SourceView(
                    "malformed_retrieval_reference",
                    chunk_id,
                    retrieval_ref,
                    None,
                    None,
                    None,
                )
            )
            continue
        if run_corpus_id != current_corpus_id:
            views.append(
                SourceView(
                    "selected_run_corpus_mismatch",
                    chunk_id,
                    retrieval_ref,
                    score,
                    char_offset,
                    None,
                )
            )
            continue
        if source_lookup is None:
            views.append(
                SourceView(
                    "source_lookup_not_loaded",
                    chunk_id,
                    retrieval_ref,
                    score,
                    char_offset,
                    None,
                )
            )
            continue
        if source_lookup.corpus_id != run_corpus_id:
            views.append(
                SourceView(
                    "selected_run_corpus_mismatch",
                    chunk_id,
                    retrieval_ref,
                    score,
                    char_offset,
                    None,
                )
            )
            continue
        chunks = source_lookup.records.get(chunk_id, ())
        if not chunks:
            views.append(
                SourceView(
                    "missing_source_chunk",
                    chunk_id,
                    retrieval_ref,
                    score,
                    char_offset,
                    None,
                )
            )
            continue
        if len(chunks) != 1:
            views.append(
                SourceView(
                    "duplicate_source_identity",
                    chunk_id,
                    retrieval_ref,
                    score,
                    char_offset,
                    None,
                )
            )
            continue
        chunk = chunks[0]
        if chunk.paper_id != paper_id:
            views.append(
                SourceView(
                    "mismatched_source_paper",
                    chunk_id,
                    retrieval_ref,
                    score,
                    char_offset,
                    None,
                )
            )
            continue
        safe_text = _safe_text(chunk.text)
        views.append(
            SourceView(
                "resolved" if safe_text is not None else "source_text_omitted",
                chunk_id,
                retrieval_ref,
                score,
                char_offset,
                safe_text,
                text_omitted=safe_text is None,
            )
        )
    return tuple(views)


def _evidence_view(
    record: Mapping[str, Any],
    *,
    retrieval_snapshot: Sequence[Mapping[str, Any]],
    run_corpus_id: str,
    current_corpus_id: str | None,
    source_lookup: SourceLookup | None,
) -> EvidenceView:
    paper_id = _safe_identity(record.get("paper_id")) or "Paper identity unavailable"
    evidence_status = _safe_code(record.get("evidence_status"))
    extraction_status = _safe_code(record.get("extraction_status"))
    generation_mode = _safe_code(record.get("generation_mode"))
    provenance_status = _safe_code(record.get("provenance_status")) or "unavailable"
    source_chunk_ids = tuple(
        item
        for item in (_safe_identity(value) for value in record.get("source_chunk_ids", []))
        if item is not None
    )
    retrieval_refs = tuple(
        item
        for item in (_safe_identity(value) for value in record.get("retrieval_refs", []))
        if item is not None
    )
    if len(source_chunk_ids) != len(retrieval_refs):
        source_chunk_ids = ()
        retrieval_refs = ()
        provenance_status = "unavailable"

    summary = None
    summary_omitted = False
    if evidence_status != "unavailable":
        supplied_summary = record.get("summary")
        if isinstance(supplied_summary, str) and supplied_summary:
            summary = _safe_text(supplied_summary)
            summary_omitted = summary is None

    grounding_key = record.get("grounding_key")
    if not isinstance(grounding_key, str) or _GROUNDING_KEY_RE.fullmatch(grounding_key) is None:
        grounding_key = None

    return EvidenceView(
        paper_id=paper_id,
        title=_safe_text(record.get("title"), limit=400),
        authors=_authors(record.get("authors")),
        year=_year(record.get("year")),
        evidence_status=evidence_status,
        extraction_status=extraction_status,
        generation_mode=generation_mode,
        model=_safe_text(record.get("model"), limit=240),
        fallback_reason=_safe_text(record.get("fallback_reason"), limit=240),
        provenance_status=provenance_status,
        grounding_key=grounding_key,
        summary=summary,
        summary_omitted=summary_omitted,
        source_chunk_ids=source_chunk_ids,
        retrieval_refs=retrieval_refs,
        sources=_source_views(
            paper_id=paper_id,
            evidence_status=evidence_status,
            provenance_status=provenance_status,
            source_chunk_ids=source_chunk_ids,
            retrieval_refs=retrieval_refs,
            retrieval_snapshot=retrieval_snapshot,
            run_corpus_id=run_corpus_id,
            current_corpus_id=current_corpus_id,
            source_lookup=source_lookup,
        ),
    )


def _citation_registry(value: Any) -> tuple[tuple[CitationIdentityView, ...], str]:
    if value is None:
        return (), "unavailable"
    if not isinstance(value, list):
        return (), "invalid"
    entries: list[CitationIdentityView] = []
    paper_ids: set[str] = set()
    grounding_keys: set[str] = set()
    for item in value:
        if not isinstance(item, Mapping):
            return (), "invalid"
        paper_id = _safe_identity(item.get("paper_id"))
        grounding_key = item.get("grounding_key")
        render_number = item.get("render_number")
        if (
            paper_id is None
            or not isinstance(grounding_key, str)
            or _GROUNDING_KEY_RE.fullmatch(grounding_key) is None
            or isinstance(render_number, bool)
            or not isinstance(render_number, int)
            or render_number < 1
            or paper_id in paper_ids
            or grounding_key in grounding_keys
        ):
            return (), "invalid"
        paper_ids.add(paper_id)
        grounding_keys.add(grounding_key)
        entries.append(CitationIdentityView(paper_id, grounding_key, render_number))
    if [entry.paper_id for entry in entries] != sorted(entry.paper_id for entry in entries):
        return (), "invalid"
    if [entry.render_number for entry in entries] != list(range(1, len(entries) + 1)):
        return (), "invalid"
    return tuple(entries), "available"


def _citation_sentences(value: Any) -> tuple[CitationSentenceView, ...]:
    if not isinstance(value, list):
        return ()
    sentences: list[CitationSentenceView] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        index = _plain_int(item.get("index"))
        recognized = item.get("has_recognized_citation")
        terminal = item.get("has_terminal_citation")
        if (
            index is None
            or index < 1
            or not isinstance(recognized, bool)
            or not isinstance(terminal, bool)
        ):
            continue
        sentences.append(
            CitationSentenceView(
                index=index,
                has_recognized_citation=recognized,
                has_terminal_citation=terminal,
                observed_citations=_safe_string_list(item.get("observed_citations")),
            )
        )
    return tuple(sentences)


def _extraction_stage(value: Any) -> ExtractionStageView | None:
    if not isinstance(value, Mapping):
        return None
    return ExtractionStageView(
        status=_safe_code(value.get("status")),
        model=_safe_text(value.get("model"), limit=240),
        papers_total=_plain_int(value.get("papers_total")),
        papers_with_usable_evidence=_plain_int(value.get("papers_with_usable_evidence")),
        papers_with_unavailable_evidence=_plain_int(value.get("papers_with_unavailable_evidence")),
        papers_completed_by_model=_plain_int(value.get("papers_completed_by_model")),
        papers_using_fallback=_plain_int(value.get("papers_using_fallback")),
        fallback_reasons=_safe_string_list(value.get("fallback_reasons")),
    )


def _synthesis_stage(value: Any) -> SynthesisStageView | None:
    if not isinstance(value, Mapping):
        return None
    return SynthesisStageView(
        status=_safe_code(value.get("status")),
        model=_safe_text(value.get("model"), limit=240),
        api_completed=value.get("api_completed")
        if isinstance(value.get("api_completed"), bool)
        else None,
        attempts=_plain_int(value.get("attempts")),
        repair_attempted=value.get("repair_attempted")
        if isinstance(value.get("repair_attempted"), bool)
        else None,
        repair_api_completed=value.get("repair_api_completed")
        if isinstance(value.get("repair_api_completed"), bool)
        else None,
        initial_validation_failures=_safe_string_list(
            value.get("initial_validation_failures"),
            codes_only=True,
        ),
        repair_validation_failures=_safe_string_list(
            value.get("repair_validation_failures"),
            codes_only=True,
        ),
        initial_missing_terminal_citation_indexes=_plain_int_list(
            value.get("initial_missing_terminal_citation_indexes")
        ),
        repair_missing_terminal_citation_indexes=_plain_int_list(
            value.get("repair_missing_terminal_citation_indexes")
        ),
    )


def _synthesis_view(result: Mapping[str, Any]) -> SynthesisView:
    status_value = result.get("status")
    status = status_value if status_value in _OUTCOME_STATES else "failed"
    generation_mode = _safe_code(result.get("generation_mode"))
    compliant = (
        result.get("contract_compliant")
        if isinstance(result.get("contract_compliant"), bool)
        else None
    )
    synthesis_text = result.get("synthesis")
    safe_synthesis = _safe_text(synthesis_text)
    synthesis_omitted = (
        isinstance(synthesis_text, str) and bool(synthesis_text) and safe_synthesis is None
    )
    fallback_reason = _safe_text(result.get("fallback_reason"), limit=240)
    validation_failures = _safe_string_list(
        result.get("validation_failures"),
        codes_only=True,
    )
    details = result.get("citation_validation_details")
    details = details if isinstance(details, Mapping) else {}
    model_stages = result.get("model_stages")
    model_stages = model_stages if isinstance(model_stages, Mapping) else {}
    extraction_stage = _extraction_stage(model_stages.get("extraction"))
    synthesis_stage = _synthesis_stage(model_stages.get("synthesis"))
    citation_registry, citation_registry_status = _citation_registry(
        result.get("citation_registry")
    )
    insufficient = (
        fallback_reason in _INSUFFICIENT_REASONS
        or "insufficient_cross_paper_evidence" in validation_failures
    )
    successful_repair = bool(
        status == "success"
        and compliant is True
        and synthesis_stage is not None
        and synthesis_stage.status == "success_after_repair"
        and synthesis_stage.repair_attempted is True
        and synthesis_stage.repair_api_completed is True
        and not synthesis_stage.repair_validation_failures
    )
    return SynthesisView(
        status=status,
        generation_mode=generation_mode,
        contract_compliant=compliant,
        synthesis=safe_synthesis,
        synthesis_omitted=synthesis_omitted,
        fallback_reason=fallback_reason,
        warnings=_safe_string_list(result.get("warnings")),
        citations_validated=result.get("citations_validated")
        if isinstance(result.get("citations_validated"), bool)
        else None,
        validation_failures=validation_failures,
        observed_word_count=_plain_int(result.get("observed_word_count")),
        observed_sentence_count=_plain_int(result.get("observed_sentence_count")),
        observed_citations=_safe_string_list(result.get("observed_citations")),
        unknown_citations=_safe_string_list(result.get("unknown_citations")),
        citation_sentences=_citation_sentences(details.get("sentences")),
        missing_terminal_citation_indexes=_plain_int_list(
            details.get("missing_terminal_citation_indexes")
        ),
        citation_registry=citation_registry,
        citation_registry_status=citation_registry_status,
        extraction_stage=extraction_stage,
        synthesis_stage=synthesis_stage,
        insufficient_evidence=insufficient,
        successful_repair=successful_repair,
    )


def _run_presentation(
    run: Any,
    *,
    current_corpus_id: str | None,
    current_index_id: str | None,
    source_lookup: SourceLookup | None,
) -> RunPresentation:
    if not run_matches_active_identity(
        run,
        corpus_id=current_corpus_id,
        index_id=current_index_id,
    ):
        raise ValueError("run does not match the exact active corpus and index")
    result = run.to_sprint2_result()
    evidence_records = run.evidence_records()
    evidence = tuple(
        _evidence_view(
            evidence_records[paper_id],
            retrieval_snapshot=run.retrieval_snapshot,
            run_corpus_id=run.corpus_id,
            current_corpus_id=current_corpus_id,
            source_lookup=source_lookup,
        )
        for paper_id in sorted(evidence_records)
    )
    status = result["status"]
    topic = _safe_text(run.request.topic, limit=500)
    run_id = _safe_identity(run.run_id)
    logical_run_key = (
        run.logical_run_key
        if isinstance(run.logical_run_key, str)
        and _SHA256_RE.fullmatch(run.logical_run_key) is not None
        else None
    )
    dimension = _safe_text(run.request.dimension, limit=32)
    completed_at = _safe_text(run.completed_at, limit=64)
    if None in {topic, run_id, logical_run_key, dimension, completed_at}:
        raise ValueError("run identity is unsafe for presentation")
    assert topic is not None
    assert run_id is not None
    assert logical_run_key is not None
    assert dimension is not None
    assert completed_at is not None
    label = (
        f"{dimension} · {topic} · {status} · run {run_id[:12]}…{run_id[-8:]} · "
        f"logical {logical_run_key[:12]} · {completed_at}"
    )
    return RunPresentation(
        identity=RunIdentityView(
            run_id=run_id,
            logical_run_key=logical_run_key,
            dimension=dimension,
            topic=topic,
            final_state=status,
            completed_at=completed_at,
            label=label,
        ),
        corpus_id=run.corpus_id,
        evidence=evidence,
        synthesis=_synthesis_view(result),
    )


def build_completed_run_catalog(
    records: Any,
    *,
    current_corpus_id: str | None,
    current_index_id: str | None,
    source_lookup: SourceLookup | None = None,
    restore_run: Callable[[Mapping[str, Any]], Any] | None = None,
) -> CompletedRunCatalog:
    """Restore accepted run records and return deterministic safe presentation views."""
    if not isinstance(records, list):
        return CompletedRunCatalog((), 1)
    presentations: list[RunPresentation] = []
    invalid = 0
    restorer = restore_run or _default_restore_run
    for record in records:
        if not isinstance(record, Mapping):
            invalid += 1
            continue
        try:
            run = restorer(record)
            if not run_matches_active_identity(
                run,
                corpus_id=current_corpus_id,
                index_id=current_index_id,
            ):
                continue
            presentations.append(
                _run_presentation(
                    run,
                    current_corpus_id=current_corpus_id,
                    current_index_id=current_index_id,
                    source_lookup=source_lookup,
                )
            )
        except Exception:
            invalid += 1
    presentations.sort(
        key=lambda view: (view.identity.completed_at, view.identity.run_id),
        reverse=True,
    )
    return CompletedRunCatalog(tuple(presentations), invalid)
