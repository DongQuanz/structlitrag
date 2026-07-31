"""Explicit fixed/local corpus and index readiness adapter.

This module intentionally imports only the standard library at module load time.
Manifest and FAISS-backed lifecycle services are imported lazily after a user
requests a load/inspect or build/rebuild operation.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SOURCE_MODE = "fixed_local"
SHORT_ID_LENGTH = 12

_LIFECYCLE_ACTIONS = {
    "compatible": "reuse",
    "missing": "build",
    "stale": "rebuild",
    "corrupt": "rebuild",
}
_LIFECYCLE_WARNINGS = {
    "compatible": "The active generation passed manifest and artifact validation.",
    "missing": "No manifest-validated active index generation is available.",
    "stale": "The active index is incompatible with this corpus or build configuration.",
    "corrupt": "The active index did not pass integrity validation.",
}
_SAFE_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,127}$")
_FILE_URI_RE = re.compile(r"file://", re.IGNORECASE)
_WINDOWS_ABSOLUTE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]")
_UNC_BACKSLASH_RE = re.compile(r"(?<!\\)\\\\[^\\/\s]+[\\/][^\\/\s]+")
_UNC_FORWARD_SLASH_RE = re.compile(r"(?<![:/])//[^/\s]+/[^\s]+")
_POSIX_ABSOLUTE_RE = re.compile(r"(?<![\w/\\])/(?![/\s\"'()[\]{}<>,;:!?])")


@dataclass(frozen=True)
class FixedLocalInputs:
    """Runtime-only paths for the configured fixed/local corpus."""

    manifest_path: Path
    chunks_path: Path
    index_root: Path


DEFAULT_FIXED_LOCAL_INPUTS = FixedLocalInputs(
    manifest_path=Path("data/corpus_manifest.json"),
    chunks_path=Path("data/chunks/chunks.json"),
    index_root=Path("data/index"),
)


@dataclass(frozen=True)
class ReadinessServices:
    """Injected accepted service surfaces used only by explicit operations."""

    load_corpus_manifest: Callable[[str | Path], Any]
    validate_chunks: Callable[[list[dict[str, Any]]], None]
    validate_corpus_manifest: Callable[[Any, list[dict[str, Any]]], None]
    inspect_index: Callable[..., Any]
    build_or_load_index: Callable[..., Any]
    index_config: Any


@dataclass(frozen=True)
class ReadinessResult:
    """Portable readiness view model plus an optional runtime-only handle."""

    corpus: dict[str, Any]
    index: dict[str, Any]
    readiness: dict[str, Any]
    operation: dict[str, Any]
    handle: Any | None = None

    def state_patch(self) -> dict[str, Any]:
        """Return only JSON-safe state; the runtime handle is deliberately excluded."""
        patch = {
            "corpus": deepcopy(self.corpus),
            "index": deepcopy(self.index),
            "readiness": deepcopy(self.readiness),
            "operation": deepcopy(self.operation),
        }
        json.dumps(patch, ensure_ascii=False, allow_nan=False, sort_keys=True)
        return patch


class _InputFailure(Exception):
    def __init__(self, code: str, message: str, stage: str) -> None:
        super().__init__(code)
        self.code = code
        self.message = message
        self.stage = stage


def _default_services() -> ReadinessServices:
    """Import accepted backends lazily, after an explicit UI action."""
    from src.application.index_manifest import (
        load_corpus_manifest,
        validate_corpus_manifest,
    )
    from src.application.index_service import (
        DEFAULT_INDEX_CONFIG,
        build_or_load_index,
        inspect_index,
    )
    from src.chunk_schema import validate_chunks

    return ReadinessServices(
        load_corpus_manifest=load_corpus_manifest,
        validate_chunks=validate_chunks,
        validate_corpus_manifest=validate_corpus_manifest,
        inspect_index=inspect_index,
        build_or_load_index=build_or_load_index,
        index_config=DEFAULT_INDEX_CONFIG,
    )


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate chunk JSON key")
        value[key] = item
    return value


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number is forbidden: {value}")


def _load_validated_inputs(
    inputs: FixedLocalInputs,
    services: ReadinessServices,
) -> tuple[Any, list[dict[str, Any]]]:
    try:
        manifest = services.load_corpus_manifest(inputs.manifest_path)
    except FileNotFoundError as exc:
        raise _InputFailure(
            "manifest_missing",
            "The configured fixed/local corpus manifest is unavailable.",
            "corpus_load",
        ) from exc
    except Exception as exc:
        raise _InputFailure(
            "manifest_invalid",
            "The configured fixed/local corpus manifest is invalid.",
            "corpus_load",
        ) from exc

    try:
        text = inputs.chunks_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise _InputFailure(
            "chunks_missing",
            "The exact chunk records for this corpus are unavailable.",
            "corpus_load",
        ) from exc
    except Exception as exc:
        raise _InputFailure(
            "chunks_invalid",
            "The exact chunk records could not be read safely.",
            "corpus_load",
        ) from exc

    try:
        chunks = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
        if not isinstance(chunks, list):
            raise ValueError("chunks must be a JSON array")
        services.validate_chunks(chunks)
    except Exception as exc:
        raise _InputFailure(
            "chunks_invalid",
            "The configured chunk records are invalid.",
            "corpus_validation",
        ) from exc

    try:
        services.validate_corpus_manifest(manifest, chunks)
    except Exception as exc:
        raise _InputFailure(
            "corpus_validation_failed",
            "The manifest and exact chunk set did not pass corpus validation.",
            "corpus_validation",
        ) from exc
    return manifest, chunks


def _contains_local_path(value: str) -> bool:
    return any(
        pattern.search(value) is not None
        for pattern in (
            _FILE_URI_RE,
            _WINDOWS_ABSOLUTE_RE,
            _UNC_BACKSLASH_RE,
            _UNC_FORWARD_SLASH_RE,
            _POSIX_ABSOLUTE_RE,
        )
    )


def is_path_safe_text(value: str) -> bool:
    """Return whether text contains no embedded absolute local path or file URI."""
    return isinstance(value, str) and not _contains_local_path(value)


def _safe_display_text(value: Any, *, limit: int = 240) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > limit or _contains_local_path(text):
        return None
    lowered = text.casefold()
    if "traceback (most recent call last)" in lowered:
        return None
    return text


def _safe_display_values(values: Any) -> list[str]:
    if not isinstance(values, list | tuple):
        return []
    safe = {_safe_display_text(value) for value in values}
    return sorted(value for value in safe if value is not None)


def _short_id(value: Any) -> str | None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        return None
    return value[:SHORT_ID_LENGTH]


def _corpus_view(
    manifest: Any,
    chunks: list[dict[str, Any]],
    *,
    source_mode: str = SOURCE_MODE,
) -> dict[str, Any]:
    from app.matrix_presentation import build_safe_paper_registry

    try:
        paper_registry = list(build_safe_paper_registry(manifest))
    except (TypeError, ValueError):
        paper_registry = []
    extensions = manifest.extensions
    warnings = _safe_display_values(extensions.get("warnings"))
    rights_statuses = sorted(
        {
            status
            for paper in manifest.papers
            if (status := _safe_display_text(paper.get("rights_status"))) is not None
        }
    )
    licenses = sorted(
        {
            license_value
            for paper in manifest.papers
            if (license_value := _safe_display_text(paper.get("license_when_known"))) is not None
        }
    )
    redistribution_policy = _safe_display_text(extensions.get("redistribution_policy"))
    return {
        "source_mode": source_mode,
        "corpus_id": manifest.corpus_id,
        "fingerprint": _short_id(manifest.corpus_id),
        "name": _safe_display_text(manifest.name),
        "paper_count": len(manifest.papers),
        "chunk_count": len(chunks),
        "redistribution_policy": redistribution_policy,
        "rights_statuses": rights_statuses,
        "licenses": licenses,
        "policy_warnings": warnings,
        "paper_registry": paper_registry,
    }


def _enum_value(value: Any) -> str | None:
    enum_value = getattr(value, "value", value)
    return enum_value if isinstance(enum_value, str) else None


def _safe_reason_code(value: Any) -> str:
    if isinstance(value, str) and _SAFE_CODE_RE.fullmatch(value):
        return value
    return "unavailable"


def _empty_index_view() -> dict[str, Any]:
    return {
        "index_id": None,
        "fingerprint": None,
        "generation": None,
        "lifecycle_state": None,
        "safe_action": "inspect",
        "disposition": None,
        "embedding_provider": None,
        "embedding_model": None,
        "embedding_revision": None,
        "vector_dimension": None,
        "normalized": None,
        "index_type": None,
        "metadata_schema_version": None,
        "chunk_count": None,
        "reason_code": None,
        "warning": "Load and inspect the fixed/local corpus to determine index readiness.",
    }


def _lifecycle_index_view(
    state: str,
    safe_action: str,
    reason_code: str,
) -> dict[str, Any]:
    view = _empty_index_view()
    view.update(
        {
            "lifecycle_state": state,
            "safe_action": safe_action,
            "reason_code": reason_code,
            "warning": _LIFECYCLE_WARNINGS[state],
        }
    )
    return view


def _compatible_index_view(
    handle: Any,
    *,
    disposition: str,
    reason_code: str,
) -> dict[str, Any]:
    manifest = handle.manifest
    embedding = manifest.embedding
    index = manifest.index
    generation = _safe_display_text(handle.generation, limit=128)
    if generation is None:
        raise ValueError("compatible handle generation is unsafe for portable state")
    return {
        "index_id": manifest.index_id,
        "fingerprint": _short_id(manifest.index_id),
        "generation": generation,
        "lifecycle_state": "compatible",
        "safe_action": "reuse",
        "disposition": disposition,
        "embedding_provider": _safe_display_text(embedding.get("provider")),
        "embedding_model": _safe_display_text(embedding.get("model")),
        "embedding_revision": _safe_display_text(embedding.get("revision")),
        "vector_dimension": embedding.get("dimension"),
        "normalized": embedding.get("normalized"),
        "index_type": _safe_display_text(index.get("type")),
        "metadata_schema_version": index.get("metadata_schema_version"),
        "chunk_count": manifest.chunk_count,
        "reason_code": reason_code,
        "warning": _LIFECYCLE_WARNINGS["compatible"],
    }


def _readiness_record(*, ready: bool, reason: str) -> dict[str, Any]:
    return {
        "state": "ready" if ready else "not_ready",
        "reason": reason,
        "analysis_eligible": ready,
    }


def _operation_record(
    *,
    state: str,
    stage: str,
    code: str,
    message: str,
) -> dict[str, Any]:
    return {
        "state": state,
        "stage": stage,
        "code": code,
        "message": message,
    }


def _failure_result(failure: _InputFailure) -> ReadinessResult:
    return ReadinessResult(
        corpus={
            "source_mode": SOURCE_MODE,
            "corpus_id": None,
            "fingerprint": None,
            "name": None,
            "paper_count": None,
            "chunk_count": None,
            "redistribution_policy": None,
            "rights_statuses": [],
            "licenses": [],
            "policy_warnings": [],
        },
        index=_empty_index_view(),
        readiness=_readiness_record(
            ready=False,
            reason="A validated corpus and compatible index are required.",
        ),
        operation=_operation_record(
            state="failed",
            stage=failure.stage,
            code=failure.code,
            message=failure.message,
        ),
    )


def _inspection_result(
    *,
    corpus: dict[str, Any],
    inspection: Any,
    disposition: str = "reused",
    operation_code: str = "inspection_completed",
    operation_message: str = "Fixed/local corpus and index inspection completed.",
) -> ReadinessResult:
    status = inspection.status
    state = _enum_value(status.state)
    safe_action = status.safe_action
    if state not in _LIFECYCLE_ACTIONS or safe_action != _LIFECYCLE_ACTIONS[state]:
        raise ValueError("unsupported lifecycle state or safe action")
    reason_code = _safe_reason_code(status.reason)

    handle = inspection.handle
    if state == "compatible":
        if handle is None:
            raise ValueError("compatible inspection requires a validated handle")
        index = _compatible_index_view(
            handle,
            disposition=disposition,
            reason_code=reason_code,
        )
        readiness = _readiness_record(
            ready=True,
            reason="The exact fixed/local corpus has a compatible validated index.",
        )
    else:
        if handle is not None:
            raise ValueError("an incompatible inspection cannot supply a handle")
        index = _lifecycle_index_view(state, safe_action, reason_code)
        readiness = _readiness_record(
            ready=False,
            reason=f"Index action required: {safe_action}.",
        )

    return ReadinessResult(
        corpus=corpus,
        index=index,
        readiness=readiness,
        operation=_operation_record(
            state="idle",
            stage="index_inspection",
            code=operation_code,
            message=operation_message,
        ),
        handle=handle,
    )


def prepared_topic_readiness(
    prepared: Any,
    prepared_index: Any,
    *,
    inputs: FixedLocalInputs,
) -> ReadinessResult:
    """Adapt one finalized topic corpus and compatible index to shared readiness."""
    handle = prepared_index.handle
    if handle.manifest.corpus_id != prepared.manifest.corpus_id:
        raise ValueError("prepared topic corpus/index identity mismatch")
    corpus = _corpus_view(
        prepared.manifest,
        list(prepared.chunks),
        source_mode="topic_selected",
    )
    index = _compatible_index_view(
        handle,
        disposition=prepared_index.action,
        reason_code="prepared_topic_index_compatible",
    )
    if inputs.manifest_path != prepared.workspace_dir / "manifest.json":
        raise ValueError("topic manifest runtime input mismatch")
    if inputs.chunks_path != prepared.workspace_dir / "chunks.json":
        raise ValueError("topic chunk runtime input mismatch")
    return ReadinessResult(
        corpus=corpus,
        index=index,
        readiness=_readiness_record(
            ready=True,
            reason="The finalized topic-selected corpus has a compatible validated index.",
        ),
        operation=_operation_record(
            state="idle",
            stage="topic_index_activation",
            code="topic_corpus_activated",
            message="The topic-selected corpus and compatible index are active.",
        ),
        handle=handle,
    )


def inspect_fixed_local_readiness(
    *,
    inputs: FixedLocalInputs = DEFAULT_FIXED_LOCAL_INPUTS,
    services: ReadinessServices | None = None,
) -> ReadinessResult:
    """Explicitly load/validate the fixed corpus and inspect its active index."""
    resolved_services = services or _default_services()
    try:
        manifest, chunks = _load_validated_inputs(inputs, resolved_services)
    except _InputFailure as failure:
        return _failure_result(failure)

    corpus = _corpus_view(manifest, chunks)
    try:
        inspection = resolved_services.inspect_index(
            corpus_manifest=manifest,
            chunks=chunks,
            index_root=inputs.index_root,
            config=resolved_services.index_config,
        )
        return _inspection_result(corpus=corpus, inspection=inspection)
    except Exception:
        return ReadinessResult(
            corpus=corpus,
            index=_empty_index_view(),
            readiness=_readiness_record(
                ready=False,
                reason="Index readiness could not be established.",
            ),
            operation=_operation_record(
                state="failed",
                stage="index_inspection",
                code="inspection_failed",
                message="The index inspection failed safely. Retry load and inspect.",
            ),
        )


def readiness_operation_failed(operation: str) -> ReadinessResult:
    """Return a stable fallback if an adapter/resource boundary fails unexpectedly."""
    if operation == "build":
        failure = _InputFailure(
            "build_failed",
            "The index build failed safely. Retry after loading and inspecting again.",
            "index_build",
        )
    else:
        failure = _InputFailure(
            "inspection_failed",
            "The fixed/local readiness inspection failed safely. Retry the explicit operation.",
            "index_inspection",
        )
    return _failure_result(failure)


def _prior_lifecycle_result(
    *,
    corpus: dict[str, Any],
    state: str,
    operation_code: str,
    operation_message: str,
) -> ReadinessResult:
    safe_action = _LIFECYCLE_ACTIONS[state]
    return ReadinessResult(
        corpus=corpus,
        index=_lifecycle_index_view(state, safe_action, "operation_failed"),
        readiness=_readiness_record(
            ready=False,
            reason=f"Index action required: {safe_action}.",
        ),
        operation=_operation_record(
            state="failed",
            stage="index_build",
            code=operation_code,
            message=operation_message,
        ),
    )


def build_fixed_local_index(
    *,
    expected_corpus_id: str,
    prior_lifecycle_state: str,
    inputs: FixedLocalInputs = DEFAULT_FIXED_LOCAL_INPUTS,
    services: ReadinessServices | None = None,
) -> ReadinessResult:
    """Build/rebuild only after a prior service-authorized lifecycle action."""
    if prior_lifecycle_state not in {"missing", "stale", "corrupt"}:
        return _failure_result(
            _InputFailure(
                "build_not_authorized",
                "Load and inspect the fixed/local corpus before building.",
                "index_build",
            )
        )

    resolved_services = services or _default_services()
    try:
        manifest, chunks = _load_validated_inputs(inputs, resolved_services)
    except _InputFailure as failure:
        return _failure_result(failure)

    corpus = _corpus_view(manifest, chunks)
    if manifest.corpus_id != expected_corpus_id:
        return ReadinessResult(
            corpus=corpus,
            index=_empty_index_view(),
            readiness=_readiness_record(
                ready=False,
                reason="The fixed/local corpus changed after its last inspection.",
            ),
            operation=_operation_record(
                state="failed",
                stage="corpus_validation",
                code="corpus_changed",
                message="Load and inspect the fixed/local corpus again before building.",
            ),
        )

    disposition = "built" if prior_lifecycle_state == "missing" else "rebuilt"
    failure_code = "build_failed" if prior_lifecycle_state == "missing" else "rebuild_failed"
    failure_message = (
        "The index build failed safely. Retry the explicit build action."
        if prior_lifecycle_state == "missing"
        else "The index rebuild failed safely. The prior active generation was not replaced."
    )

    try:
        handle = resolved_services.build_or_load_index(
            corpus_manifest=manifest,
            chunks=chunks,
            index_root=inputs.index_root,
            config=resolved_services.index_config,
            show_progress_bar=False,
        )
        inspection = type("_Inspection", (), {"status": handle.status, "handle": handle})()
        return _inspection_result(
            corpus=corpus,
            inspection=inspection,
            disposition=disposition,
            operation_code=f"{disposition}_compatible_index",
            operation_message=f"The compatible index was {disposition} by explicit request.",
        )
    except Exception:
        try:
            inspection = resolved_services.inspect_index(
                corpus_manifest=manifest,
                chunks=chunks,
                index_root=inputs.index_root,
                config=resolved_services.index_config,
            )
            recovered = _inspection_result(
                corpus=corpus,
                inspection=inspection,
                disposition="reused",
            )
        except Exception:
            return _prior_lifecycle_result(
                corpus=corpus,
                state=prior_lifecycle_state,
                operation_code=failure_code,
                operation_message=failure_message,
            )

        return ReadinessResult(
            corpus=recovered.corpus,
            index=recovered.index,
            readiness=recovered.readiness,
            operation=_operation_record(
                state="failed",
                stage="index_build",
                code=failure_code,
                message=failure_message,
            ),
            handle=recovered.handle,
        )
