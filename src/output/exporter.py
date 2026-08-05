"""Validated construction for the canonical workspace-export contract.

The exporter consumes only detached persistent models and explicit safe records. It does
not import UI code, inspect runtime caches, load source text, or call application services.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from src.application.index_manifest import IndexManifest
from src.application.models import (
    WORKSPACE_SCHEMA_VERSION,
    AnalysisRun,
    CorpusManifest,
    JSONValue,
    WorkspaceExport,
)
from src.output.matrix_builder import (
    MATRIX_SCHEMA_VERSION,
    LiteratureMatrix,
    MatrixCell,
    MatrixPaper,
    build_literature_matrix,
)
from src.synthesis.citation_registry import CitationRegistry, CitationRegistryEntry

WORKSPACE_EXPORT_SCHEMA_VERSION = WORKSPACE_SCHEMA_VERSION
WORKSPACE_EXPORT_KIND = "structlitrag.workspace_export"

WORKSPACE_EXPORT_FIELDS = frozenset(
    {
        "export_kind",
        "workspace_schema_version",
        "exported_at",
        "corpus_id",
        "index_id",
        "matrix_schema_version",
        "corpus_manifest",
        "index_manifest",
        "paper_registry",
        "analysis_runs",
        "outcome",
        "literature_matrix",
    }
)

_WORKSPACE_EXTENSION_FIELDS = frozenset(
    {
        "export_kind",
        "index_manifest",
        "paper_registry",
        "outcome",
        "literature_matrix",
        "matrix_schema_version",
    }
)
_PAPER_FIELDS = frozenset({"paper_id", "title", "authors", "year"})
_OUTCOME_FIELDS = frozenset({"state", "run_ids", "message"})
_OUTCOME_STATES = frozenset({"not_run", "success", "partial", "degraded", "failed"})
_MATRIX_FIELDS = frozenset(
    {
        "schema_version",
        "corpus_id",
        "topic",
        "dimensions",
        "selected_run_ids",
        "papers",
        "cells",
    }
)
_MATRIX_SELECTION_FIELDS = frozenset({"dimension", "run_id"})
_MATRIX_CELL_FIELDS = frozenset(
    {
        "paper_id",
        "dimension",
        "state",
        "run_id",
        "logical_run_key",
        "topic",
        "run_status",
        "evidence_status",
        "extraction_status",
        "generation_mode",
        "model",
        "fallback_reason",
        "provenance_status",
        "grounding_key",
        "render_number",
        "summary",
        "source_chunk_ids",
        "retrieval_refs",
    }
)
_CITATION_FIELDS = frozenset({"paper_id", "grounding_key", "render_number"})

_PROHIBITED_KEYS = frozenset(
    {
        "anthropic_api_key",
        "api_key",
        "authorization",
        "password",
        "secret",
        "credential",
        "credentials",
        "access_token",
        "auth_token",
        "refresh_token",
        "client",
        "clients",
        "callback",
        "callbacks",
        "callable",
        "runtime_handle",
        "handle",
        "faiss_index",
        "index_object",
        "source_lookup",
        "cache",
        "cache_object",
        "exception",
        "errors",
        "raw_errors",
        "traceback",
        "raw_error",
        "error",
        "error_message",
        "stack",
        "stack_trace",
        "files",
        "paths",
        "directory",
        "directories",
        "path",
        "file_path",
        "local_path",
        "output_path",
        "pdf_path",
        "index_path",
        "cache_path",
        "temporary_path",
        "temp_path",
        "destination_path",
        "raw_prompts",
        "raw_prompt",
        "prompt",
        "system_prompt",
        "user_prompt",
        "prompt_template",
        "provider_envelope",
        "provider_payload",
        "provider_request",
        "provider_response",
        "provider_request_payload",
        "provider_response_payload",
        "request_body",
        "response_body",
        "request_payload",
        "response_payload",
        "sdk_payload",
        "messages",
        "tool_calls",
        "response",
        "body",
        "text",
        "content",
        "chunk",
        "source",
        "full_text",
        "chunk_text",
        "source_text",
        "pdf_text",
        "pdf_bytes",
        "pdf_binary",
        "pdf",
        "index_binary",
        "index_data",
        "process_id",
        "process",
        "pid",
        "host",
        "hostname",
    }
)
_PROHIBITED_COMPACT_KEYS = frozenset(key.replace("_", "") for key in _PROHIBITED_KEYS)

_SECRET_PATTERNS = (
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{8,}\b"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
    re.compile(
        r"(?i)\b(?:api[_-]?key|secret|password|credential|access[_-]?token|"
        r"auth[_-]?token)\b\s*[:=]\s*\S+"
    ),
)
_RAW_ERROR_RE = re.compile(r"\b(?:[A-Za-z]*Error|Exception):\s")
_FILE_URI_RE = re.compile(r"file://", re.IGNORECASE)
_TILDE_PATH_RE = re.compile(r"(?<![\w~])~[\\/][^\s\"'()[\]{}<>,;]+")
_WINDOWS_ABSOLUTE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]")
_UNC_BACKSLASH_RE = re.compile(r"(?<!\\)\\\\[^\\/\s]+[\\/][^\\/\s]+")
_UNC_FORWARD_SLASH_RE = re.compile(r"(?<![:/])//[^/\s]+/[^\s]+")
_POSIX_ABSOLUTE_RE = re.compile(r"(?<![\w/\\])/(?![/\s\"'()[\]{}<>,;:!?])")
_RELATIVE_RUNTIME_PATH_RE = re.compile(
    r"""(?ix)
    (?<![\w:/\\])
    (?:
        \.{1,2}[\\/]
        |
        (?:
            \.git|\.venv|app|artifacts?|cache|caches|data|downloads?|exports?|
            index|indexes|models?|outputs?|src|tests|tmp|var|venv|workspace
        )
        [\\/]
    )
    [^\s"'()[\]{}<>,;]+
    """
)
_LOCAL_HOST_RE = re.compile(
    r"(?i)(?:https?://)?(?:localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])(?::\d+)?"
)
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


class WorkspaceExportValidationError(ValueError):
    """Stable, content-free canonical-export rejection."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"workspace export validation failed: {code}")


def _fail(code: str) -> None:
    raise WorkspaceExportValidationError(code)


def _normalize_payload(value: Any, location: str = "$") -> JSONValue:
    """Return detached recursive NFC JSON data while retaining finite payload numbers."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail("non_finite_number")
        return value
    if isinstance(value, list | tuple):
        return [
            _normalize_payload(item, f"{location}[{index}]") for index, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        normalized: dict[str, JSONValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                _fail("object_key_type_invalid")
            normalized_key = unicodedata.normalize("NFC", key)
            if normalized_key in normalized:
                _fail("duplicate_normalized_key")
            normalized[normalized_key] = _normalize_payload(
                item,
                f"{location}.{normalized_key}",
            )
        return normalized
    _fail("runtime_object_forbidden")


def _exact_fields(value: Mapping[str, Any], expected: frozenset[str], code: str) -> None:
    if set(value) != expected:
        _fail(code)


def _required_text(value: Any, code: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(code)
    return value


def _optional_text(value: Any, code: str) -> str | None:
    if value is None:
        return None
    return _required_text(value, code)


def _plain_int(value: Any, code: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        _fail(code)
    return value


def _string_list(value: Any, code: str) -> list[str]:
    if not isinstance(value, list | tuple):
        _fail(code)
    return [_required_text(item, code) for item in value]


def _normalized_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", key.casefold()).strip("_")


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


def _safe_export_text(value: str) -> bool:
    lowered = value.casefold()
    if "\x00" in value or value.lstrip().startswith("%PDF"):
        return False
    if "traceback (most recent call last)" in lowered:
        return False
    if _RAW_ERROR_RE.search(value) is not None:
        return False
    if any(pattern.search(value) is not None for pattern in _SECRET_PATTERNS):
        return False
    if any(
        pattern.search(value) is not None
        for pattern in (
            _FILE_URI_RE,
            _TILDE_PATH_RE,
            _WINDOWS_ABSOLUTE_RE,
            _UNC_BACKSLASH_RE,
            _UNC_FORWARD_SLASH_RE,
            _POSIX_ABSOLUTE_RE,
            _RELATIVE_RUNTIME_PATH_RE,
            _LOCAL_HOST_RE,
        )
    ):
        return False
    return not _contains_serialized_provider_envelope(value)


def _validate_security(value: JSONValue, path: tuple[str | int, ...] = ()) -> None:
    if isinstance(value, str):
        if not _safe_export_text(value):
            _fail("prohibited_content")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_security(item, (*path, index))
        return
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = _normalized_key(key)
            compact = normalized.replace("_", "")
            approved_manifest_source = (
                key == "source"
                and len(path) == 3
                and path[0] == "corpus_manifest"
                and path[1] == "papers"
                and isinstance(path[2], int)
                and isinstance(item, str)
            )
            if (
                (normalized in _PROHIBITED_KEYS and not approved_manifest_source)
                or (compact in _PROHIBITED_COMPACT_KEYS and not approved_manifest_source)
                or normalized.endswith("_path")
                or normalized.endswith("_bytes")
                or normalized.endswith("_binary")
                or normalized.endswith("_object")
            ):
                _fail("prohibited_content")
            _validate_security(item, (*path, key))


def _restore_corpus_manifest(value: CorpusManifest | Mapping[str, Any]) -> CorpusManifest:
    raw = value.to_dict() if isinstance(value, CorpusManifest) else value
    normalized = _normalize_payload(raw)
    if not isinstance(normalized, dict):
        _fail("corpus_manifest_invalid")
    papers = normalized.get("papers")
    if not isinstance(papers, list):
        _fail("corpus_manifest_invalid")
    try:
        papers.sort(key=lambda paper: str(paper["paper_id"]))
        return CorpusManifest.from_dict(normalized)
    except Exception:
        _fail("corpus_manifest_invalid")


def _restore_index_manifest(value: IndexManifest | Mapping[str, Any]) -> IndexManifest:
    raw = value.to_dict() if isinstance(value, IndexManifest) else value
    normalized = _normalize_payload(raw)
    if not isinstance(normalized, dict):
        _fail("index_manifest_invalid")
    try:
        return IndexManifest.from_dict(normalized)
    except Exception:
        _fail("index_manifest_invalid")


def _restore_analysis_run(value: AnalysisRun | Mapping[str, Any]) -> AnalysisRun:
    raw = value.to_dict() if isinstance(value, AnalysisRun) else value
    normalized = _normalize_payload(raw)
    if not isinstance(normalized, dict):
        _fail("analysis_run_invalid")
    try:
        return AnalysisRun.from_dict(normalized)
    except Exception:
        _fail("analysis_run_invalid")


def _restore_analysis_runs(
    values: Sequence[AnalysisRun | Mapping[str, Any]],
) -> tuple[AnalysisRun, ...]:
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        _fail("analysis_runs_type_invalid")
    runs = [_restore_analysis_run(value) for value in values]
    run_ids = [run.run_id for run in runs]
    if len(run_ids) != len(set(run_ids)):
        _fail("duplicate_run_id")
    return tuple(sorted(runs, key=lambda run: (run.completed_at, run.run_id)))


def _manifest_paper_registry(manifest: CorpusManifest) -> list[dict[str, JSONValue]]:
    registry: list[dict[str, JSONValue]] = []
    for paper in manifest.papers:
        paper_id = _required_text(paper.get("paper_id"), "paper_registry_invalid")
        title = _optional_text(paper.get("title"), "paper_registry_invalid")
        authors_value = paper.get("authors")
        if authors_value is None:
            authors: list[str] = []
        elif isinstance(authors_value, str):
            authors = [_required_text(authors_value, "paper_registry_invalid")]
        else:
            authors = _string_list(authors_value, "paper_registry_invalid")
        year = paper.get("year")
        if year is not None and (isinstance(year, bool) or not isinstance(year, int | str)):
            _fail("paper_registry_invalid")
        if isinstance(year, str) and not year.strip():
            _fail("paper_registry_invalid")
        registry.append(
            {
                "paper_id": paper_id,
                "title": title,
                "authors": authors,
                "year": year,
            }
        )
    registry.sort(key=lambda record: str(record["paper_id"]))
    ids = [str(record["paper_id"]) for record in registry]
    if len(ids) != len(set(ids)):
        _fail("duplicate_paper_id")
    return registry


def _normalize_paper_registry(value: Any) -> list[dict[str, JSONValue]]:
    normalized = _normalize_payload(value)
    if not isinstance(normalized, list):
        _fail("paper_registry_invalid")
    registry: list[dict[str, JSONValue]] = []
    for record in normalized:
        if not isinstance(record, dict):
            _fail("paper_registry_invalid")
        _exact_fields(record, _PAPER_FIELDS, "paper_registry_invalid")
        paper_id = _required_text(record["paper_id"], "paper_registry_invalid")
        title = _optional_text(record["title"], "paper_registry_invalid")
        authors = _string_list(record["authors"], "paper_registry_invalid")
        year = record["year"]
        if year is not None and (isinstance(year, bool) or not isinstance(year, int | str)):
            _fail("paper_registry_invalid")
        if isinstance(year, str) and not year.strip():
            _fail("paper_registry_invalid")
        registry.append(
            {
                "paper_id": paper_id,
                "title": title,
                "authors": authors,
                "year": year,
            }
        )
    registry.sort(key=lambda record: str(record["paper_id"]))
    ids = [str(record["paper_id"]) for record in registry]
    if len(ids) != len(set(ids)):
        _fail("duplicate_paper_id")
    return registry


def _matrix_paper(value: Any) -> MatrixPaper:
    if not isinstance(value, Mapping):
        _fail("matrix_invalid")
    _exact_fields(value, _PAPER_FIELDS, "matrix_invalid")
    year = value["year"]
    if year is not None and (isinstance(year, bool) or not isinstance(year, int | str)):
        _fail("matrix_invalid")
    return MatrixPaper(
        paper_id=_required_text(value["paper_id"], "matrix_invalid"),
        title=_optional_text(value["title"], "matrix_invalid"),
        authors=tuple(_string_list(value["authors"], "matrix_invalid")),
        year=year,
    )


def _matrix_cell(value: Any) -> MatrixCell:
    if not isinstance(value, Mapping):
        _fail("matrix_invalid")
    _exact_fields(value, _MATRIX_CELL_FIELDS, "matrix_invalid")
    optional_fields = (
        "run_id",
        "logical_run_key",
        "topic",
        "run_status",
        "evidence_status",
        "extraction_status",
        "generation_mode",
        "model",
        "fallback_reason",
        "provenance_status",
        "grounding_key",
        "summary",
    )
    optional = {
        field_name: _optional_text(value[field_name], "matrix_invalid")
        for field_name in optional_fields
    }
    render_number = value["render_number"]
    if render_number is not None:
        render_number = _plain_int(render_number, "matrix_invalid", minimum=1)
    try:
        return MatrixCell(
            paper_id=_required_text(value["paper_id"], "matrix_invalid"),
            dimension=_required_text(value["dimension"], "matrix_invalid"),
            state=_required_text(value["state"], "matrix_invalid"),
            render_number=render_number,
            source_chunk_ids=tuple(_string_list(value["source_chunk_ids"], "matrix_invalid")),
            retrieval_refs=tuple(_string_list(value["retrieval_refs"], "matrix_invalid")),
            **optional,
        )
    except Exception:
        _fail("matrix_invalid")


def _restore_matrix(value: LiteratureMatrix | Mapping[str, Any]) -> LiteratureMatrix:
    raw = value.to_dict() if isinstance(value, LiteratureMatrix) else value
    normalized = _normalize_payload(raw)
    if not isinstance(normalized, dict):
        _fail("matrix_invalid")
    _exact_fields(normalized, _MATRIX_FIELDS, "matrix_invalid")
    dimensions = normalized["dimensions"]
    selections = normalized["selected_run_ids"]
    papers = normalized["papers"]
    cells = normalized["cells"]
    if not all(isinstance(item, list) for item in (dimensions, selections, papers, cells)):
        _fail("matrix_invalid")
    selected: list[tuple[str, str]] = []
    seen_dimensions: set[str] = set()
    for selection in selections:
        if not isinstance(selection, dict):
            _fail("matrix_invalid")
        _exact_fields(selection, _MATRIX_SELECTION_FIELDS, "matrix_invalid")
        dimension = _required_text(selection["dimension"], "matrix_invalid")
        if dimension in seen_dimensions:
            _fail("matrix_invalid")
        seen_dimensions.add(dimension)
        selected.append((dimension, _required_text(selection["run_id"], "matrix_invalid")))
    try:
        return LiteratureMatrix(
            schema_version=normalized["schema_version"],
            corpus_id=normalized["corpus_id"],
            topic=_optional_text(normalized["topic"], "matrix_invalid"),
            dimensions=tuple(_required_text(item, "matrix_invalid") for item in dimensions),
            selected_run_ids=tuple(selected),
            papers=tuple(_matrix_paper(paper) for paper in papers),
            cells=tuple(_matrix_cell(cell) for cell in cells),
        )
    except WorkspaceExportValidationError:
        raise
    except Exception:
        _fail("matrix_invalid")


def _normalize_outcome(
    value: Any,
    *,
    runs_by_id: Mapping[str, AnalysisRun],
) -> dict[str, JSONValue]:
    normalized = _normalize_payload(value)
    if not isinstance(normalized, dict):
        _fail("outcome_invalid")
    _exact_fields(normalized, _OUTCOME_FIELDS, "outcome_invalid")
    state = normalized["state"]
    if not isinstance(state, str) or state not in _OUTCOME_STATES:
        _fail("outcome_invalid")
    run_ids = _string_list(normalized["run_ids"], "outcome_invalid")
    if len(run_ids) != len(set(run_ids)):
        _fail("outcome_invalid")
    if any(run_id not in runs_by_id for run_id in run_ids):
        _fail("outcome_invalid")
    message = _optional_text(normalized["message"], "outcome_invalid")
    statuses = [runs_by_id[run_id].sprint2_result["status"] for run_id in run_ids]
    if state == "not_run" and run_ids:
        _fail("outcome_invalid")
    if state in {"success", "partial", "degraded"} and not run_ids:
        _fail("outcome_invalid")
    if state == "success" and any(status != "success" for status in statuses):
        _fail("outcome_invalid")
    if state == "degraded" and (
        "degraded" not in statuses or any(status in {"failed", "partial"} for status in statuses)
    ):
        _fail("outcome_invalid")
    if state == "failed" and statuses and any(status != "failed" for status in statuses):
        _fail("outcome_invalid")
    return {"state": state, "run_ids": run_ids, "message": message}


def _validate_run_registries(
    runs: Sequence[AnalysisRun],
    *,
    paper_ids: set[str],
) -> None:
    for run in runs:
        try:
            evidence = run.evidence_records()
        except Exception:
            _fail("analysis_provenance_invalid")
        if set(evidence) - paper_ids:
            _fail("analysis_paper_mismatch")
        supplied = run.sprint2_result.get("citation_registry")
        if supplied is None:
            continue
        if not isinstance(supplied, list):
            _fail("citation_registry_invalid")
        entries: list[CitationRegistryEntry] = []
        for item in supplied:
            if not isinstance(item, Mapping) or set(item) != _CITATION_FIELDS:
                _fail("citation_registry_invalid")
            try:
                entries.append(
                    CitationRegistryEntry(
                        paper_id=item["paper_id"],
                        grounding_key=item["grounding_key"],
                        render_number=item["render_number"],
                    )
                )
            except Exception:
                _fail("citation_registry_invalid")
        try:
            registry = CitationRegistry(tuple(entries))
        except Exception:
            _fail("citation_registry_invalid")
        if {entry.paper_id for entry in registry.entries} - paper_ids:
            _fail("citation_registry_invalid")


def _validate_cross_references(
    *,
    corpus_manifest: CorpusManifest,
    index_manifest: IndexManifest,
    runs: tuple[AnalysisRun, ...],
    paper_registry: list[dict[str, JSONValue]],
    outcome: dict[str, JSONValue],
    matrix: LiteratureMatrix,
) -> None:
    if index_manifest.corpus_id != corpus_manifest.corpus_id:
        _fail("index_corpus_mismatch")
    if index_manifest.chunks_digest != corpus_manifest.chunks_digest:
        _fail("index_chunks_mismatch")
    if any(
        run.corpus_id != corpus_manifest.corpus_id or run.index_id != index_manifest.index_id
        for run in runs
    ):
        _fail("analysis_workspace_mismatch")
    paper_ids = {str(record["paper_id"]) for record in paper_registry}
    _validate_run_registries(runs, paper_ids=paper_ids)
    if matrix.corpus_id != corpus_manifest.corpus_id:
        _fail("matrix_corpus_mismatch")
    if [paper.to_dict() for paper in matrix.papers] != paper_registry:
        _fail("matrix_paper_registry_mismatch")
    try:
        rebuilt = build_literature_matrix(
            corpus_id=corpus_manifest.corpus_id,
            paper_registry=paper_registry,
            completed_runs=runs,
            selected_run_ids=dict(matrix.selected_run_ids),
            topic=matrix.topic,
        )
    except Exception:
        _fail("matrix_cross_reference_invalid")
    if rebuilt.to_dict() != matrix.to_dict():
        _fail("matrix_content_mismatch")
    run_ids = {run.run_id for run in runs}
    if any(run_id not in run_ids for run_id in outcome["run_ids"]):
        _fail("outcome_invalid")


def _payload(
    export: WorkspaceExport,
    *,
    index_manifest: IndexManifest,
    paper_registry: list[dict[str, JSONValue]],
    outcome: dict[str, JSONValue],
    matrix: LiteratureMatrix,
) -> dict[str, JSONValue]:
    return {
        "export_kind": WORKSPACE_EXPORT_KIND,
        "workspace_schema_version": export.schema_version,
        "exported_at": export.exported_at,
        "corpus_id": export.corpus_manifest.corpus_id,
        "index_id": export.index_id,
        "matrix_schema_version": MATRIX_SCHEMA_VERSION,
        "corpus_manifest": export.corpus_manifest.to_dict(),
        "index_manifest": index_manifest.to_dict(),
        "paper_registry": paper_registry,
        "analysis_runs": [run.to_dict() for run in export.analysis_runs],
        "outcome": outcome,
        "literature_matrix": matrix.to_dict(),
    }


def _validated_export_payload(export: WorkspaceExport) -> dict[str, JSONValue]:
    if not isinstance(export, WorkspaceExport):
        _fail("workspace_export_type_invalid")
    if export.schema_version != WORKSPACE_EXPORT_SCHEMA_VERSION:
        _fail("workspace_schema_version_unsupported")
    if set(export.extensions) != _WORKSPACE_EXTENSION_FIELDS:
        _fail("workspace_extensions_invalid")
    if export.extensions.get("export_kind") != WORKSPACE_EXPORT_KIND:
        _fail("export_kind_invalid")
    if export.extensions.get("matrix_schema_version") != MATRIX_SCHEMA_VERSION:
        _fail("matrix_schema_version_unsupported")

    corpus_manifest = _restore_corpus_manifest(export.corpus_manifest)
    index_manifest = _restore_index_manifest(export.extensions["index_manifest"])
    runs = _restore_analysis_runs(export.analysis_runs)
    paper_registry = _normalize_paper_registry(export.extensions["paper_registry"])
    expected_registry = _manifest_paper_registry(corpus_manifest)
    if paper_registry != expected_registry:
        _fail("paper_registry_manifest_mismatch")
    runs_by_id = {run.run_id: run for run in runs}
    outcome = _normalize_outcome(
        export.extensions["outcome"],
        runs_by_id=runs_by_id,
    )
    matrix = _restore_matrix(export.extensions["literature_matrix"])

    if corpus_manifest != export.corpus_manifest or runs != export.analysis_runs:
        _fail("workspace_order_invalid")
    if index_manifest.index_id != export.index_id:
        _fail("active_index_mismatch")
    _validate_cross_references(
        corpus_manifest=corpus_manifest,
        index_manifest=index_manifest,
        runs=runs,
        paper_registry=paper_registry,
        outcome=outcome,
        matrix=matrix,
    )
    payload = _normalize_payload(
        _payload(
            export,
            index_manifest=index_manifest,
            paper_registry=paper_registry,
            outcome=outcome,
            matrix=matrix,
        )
    )
    assert isinstance(payload, dict)
    _exact_fields(payload, WORKSPACE_EXPORT_FIELDS, "top_level_fields_invalid")
    _validate_security(payload)
    return payload


def build_workspace_export(
    *,
    exported_at: str,
    corpus_manifest: CorpusManifest | Mapping[str, Any],
    index_manifest: IndexManifest | Mapping[str, Any],
    completed_analyses: Sequence[AnalysisRun | Mapping[str, Any]],
    outcome: Mapping[str, Any],
    literature_matrix: LiteratureMatrix | Mapping[str, Any],
    paper_registry: Sequence[Mapping[str, Any]] | None = None,
) -> WorkspaceExport:
    """Build a complete deterministic export from approved detached records."""
    try:
        restored_corpus = _restore_corpus_manifest(corpus_manifest)
        restored_index = _restore_index_manifest(index_manifest)
        restored_runs = _restore_analysis_runs(completed_analyses)
        derived_registry = _manifest_paper_registry(restored_corpus)
        if paper_registry is not None:
            supplied_registry = _normalize_paper_registry(paper_registry)
            if supplied_registry != derived_registry:
                _fail("paper_registry_manifest_mismatch")
        runs_by_id = {run.run_id: run for run in restored_runs}
        restored_outcome = _normalize_outcome(outcome, runs_by_id=runs_by_id)
        restored_matrix = _restore_matrix(literature_matrix)
        _validate_cross_references(
            corpus_manifest=restored_corpus,
            index_manifest=restored_index,
            runs=restored_runs,
            paper_registry=derived_registry,
            outcome=restored_outcome,
            matrix=restored_matrix,
        )
        export = WorkspaceExport(
            schema_version=WORKSPACE_EXPORT_SCHEMA_VERSION,
            exported_at=exported_at,
            corpus_manifest=restored_corpus,
            index_id=restored_index.index_id,
            analysis_runs=restored_runs,
            extensions={
                "export_kind": WORKSPACE_EXPORT_KIND,
                "index_manifest": restored_index.to_dict(),
                "paper_registry": derived_registry,
                "outcome": restored_outcome,
                "literature_matrix": restored_matrix.to_dict(),
                "matrix_schema_version": MATRIX_SCHEMA_VERSION,
            },
        )
        _validated_export_payload(export)
        return export
    except WorkspaceExportValidationError:
        raise
    except Exception:
        _fail("workspace_model_invalid")


def validate_workspace_export(export: WorkspaceExport) -> None:
    """Fail closed unless the complete model satisfies the canonical contract."""
    _validated_export_payload(export)


def workspace_export_to_dict(export: WorkspaceExport) -> dict[str, JSONValue]:
    """Return the exact top-level allowlisted canonical payload."""
    return _validated_export_payload(export)


def _workspace_export_from_payload(value: Mapping[str, Any]) -> WorkspaceExport:
    normalized = _normalize_payload(value)
    if not isinstance(normalized, dict):
        _fail("top_level_type_invalid")
    _exact_fields(normalized, WORKSPACE_EXPORT_FIELDS, "top_level_fields_invalid")
    if normalized["export_kind"] != WORKSPACE_EXPORT_KIND:
        _fail("export_kind_invalid")
    if normalized["workspace_schema_version"] != WORKSPACE_EXPORT_SCHEMA_VERSION:
        _fail("workspace_schema_version_unsupported")
    if normalized["matrix_schema_version"] != MATRIX_SCHEMA_VERSION:
        _fail("matrix_schema_version_unsupported")
    for field_name in (
        "corpus_manifest",
        "index_manifest",
        "outcome",
        "literature_matrix",
    ):
        if not isinstance(normalized[field_name], dict):
            _fail("top_level_type_invalid")
    for field_name in ("paper_registry", "analysis_runs"):
        if not isinstance(normalized[field_name], list):
            _fail("top_level_type_invalid")
    export = build_workspace_export(
        exported_at=normalized["exported_at"],
        corpus_manifest=normalized["corpus_manifest"],
        index_manifest=normalized["index_manifest"],
        completed_analyses=normalized["analysis_runs"],
        outcome=normalized["outcome"],
        literature_matrix=normalized["literature_matrix"],
        paper_registry=normalized["paper_registry"],
    )
    rebuilt = workspace_export_to_dict(export)
    if rebuilt != normalized:
        _fail("canonical_content_mismatch")
    if normalized["corpus_id"] != export.corpus_manifest.corpus_id:
        _fail("active_corpus_mismatch")
    if normalized["index_id"] != export.index_id:
        _fail("active_index_mismatch")
    return export


__all__ = [
    "WORKSPACE_EXPORT_FIELDS",
    "WORKSPACE_EXPORT_KIND",
    "WORKSPACE_EXPORT_SCHEMA_VERSION",
    "WorkspaceExport",
    "WorkspaceExportValidationError",
    "build_workspace_export",
    "validate_workspace_export",
    "workspace_export_to_dict",
]
