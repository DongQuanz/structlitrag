"""Shared, UI-neutral orchestration for one or all analysis dimensions."""

from __future__ import annotations

import hashlib
import re
import secrets
import time
import unicodedata
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Mapping, Sequence

from src.application.client_policy import (
    CLIENT_UNSET,
    EVALUATION_CLIENT_POLICY,
    INTERACTIVE_CLIENT_POLICY,
    ClientContext,
    ClientPolicy,
    client_error_context,
    resolve_client,
    validate_client_configuration,
)
from src.application.errors import ClientConfigurationError, ProviderCallError
from src.application.models import AnalysisRequest, AnalysisRun
from src.application.progress import (
    ProgressCallback,
    ProgressEvent,
    ProgressStage,
    ProgressState,
)
from src.application.provenance import PROVENANCE_AVAILABLE, build_retrieval_snapshot
from src.dimensions import CANONICAL_DIMENSIONS
from src.retrieval.retriever import DEFAULT_SEARCH_K, retrieve
from src.synthesis.synthesizer import (
    HAIKU_EXTRACTION_PROMPT_TEMPLATE,
    HAIKU_MODEL,
    REPAIR_PROMPT_TEMPLATE,
    SONNET_MODEL,
    SYNTHESIS_PROMPT_TEMPLATE,
    SYSTEM_PROMPT,
    extract_per_paper,
    synthesize_dimension,
)

_CLIENT_UNSET = CLIENT_UNSET
_PORTABLE_USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


def _prompt_digest(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


DEFAULT_HAIKU_MODEL = {"id": HAIKU_MODEL, "revision": "UNPINNED"}
DEFAULT_SONNET_MODEL = {"id": SONNET_MODEL, "revision": "UNPINNED"}
DEFAULT_PROMPT_HASHES = {
    "extraction": _prompt_digest(HAIKU_EXTRACTION_PROMPT_TEMPLATE),
    "synthesis": _prompt_digest(f"{SYSTEM_PROMPT}\n{SYNTHESIS_PROMPT_TEMPLATE}"),
    "repair": _prompt_digest(f"{SYSTEM_PROMPT}\n{REPAIR_PROMPT_TEMPLATE}"),
}


class DuplicateAnalysisError(ValueError):
    """Raised before pipeline calls when the same logical run already exists."""

    def __init__(self, logical_run_key: str) -> None:
        self.logical_run_key = logical_run_key
        super().__init__(f"analysis run already exists: {logical_run_key}")


_LOGICAL_RUN_KEY_RE = re.compile(r"^[0-9a-f]{64}$")


class CompletedRerunAuthorization:
    """One-shot runtime authorization for exact completed logical run keys."""

    __slots__ = ("_lock", "_remaining_logical_run_keys")

    def __init__(self, logical_run_keys: Sequence[str]) -> None:
        keys = frozenset(logical_run_keys)
        if not keys:
            raise ValueError("completed rerun authorization requires at least one key")
        if any(
            not isinstance(key, str) or _LOGICAL_RUN_KEY_RE.fullmatch(key) is None for key in keys
        ):
            raise ValueError("completed rerun authorization keys must be SHA-256 identities")
        self._remaining_logical_run_keys = set(keys)
        self._lock = Lock()

    def consume(self, logical_run_key: str) -> bool:
        """Consume authorization for exactly one completed-key reservation."""
        with self._lock:
            if logical_run_key not in self._remaining_logical_run_keys:
                return False
            self._remaining_logical_run_keys.remove(logical_run_key)
            return True


@dataclass
class AnalysisWorkspace:
    """Runtime-only workspace handles and stable run metadata.

    Local paths, the injected client, and persistence callbacks never enter
    :class:`AnalysisRun` serialization.
    """

    corpus_id: str
    index_id: str
    index_dir: str | Path
    chunks_path: str | Path
    software_commit: str
    client_policy_id: str
    haiku_model: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_HAIKU_MODEL))
    sonnet_model: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_SONNET_MODEL))
    prompt_hashes: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_PROMPT_HASHES))
    analysis_runs: list[AnalysisRun] = field(default_factory=list, repr=False)
    persist_callback: Callable[[AnalysisRun], None] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    _active_logical_run_keys: set[str] = field(
        default_factory=set,
        init=False,
        repr=False,
        compare=False,
    )
    _active_completed_rerun_keys: set[str] = field(
        default_factory=set,
        init=False,
        repr=False,
        compare=False,
    )
    _state_lock: Any = field(
        default_factory=Lock,
        init=False,
        repr=False,
        compare=False,
    )

    def _existing_run_unlocked(self, logical_run_key: str) -> AnalysisRun | None:
        return next(
            (run for run in self.analysis_runs if run.logical_run_key == logical_run_key),
            None,
        )

    def existing_run(self, logical_run_key: str) -> AnalysisRun | None:
        with self._state_lock:
            return self._existing_run_unlocked(logical_run_key)

    def reserve(
        self,
        logical_run_key: str,
        *,
        completed_rerun_authorization: CompletedRerunAuthorization | None = None,
    ) -> None:
        with self._state_lock:
            if logical_run_key in self._active_logical_run_keys:
                raise DuplicateAnalysisError(logical_run_key)
            completed = self._existing_run_unlocked(logical_run_key) is not None
            if completed and (
                completed_rerun_authorization is None
                or not completed_rerun_authorization.consume(logical_run_key)
            ):
                raise DuplicateAnalysisError(logical_run_key)
            self._active_logical_run_keys.add(logical_run_key)
            if completed:
                self._active_completed_rerun_keys.add(logical_run_key)

    def release(self, logical_run_key: str) -> None:
        with self._state_lock:
            self._active_logical_run_keys.discard(logical_run_key)
            self._active_completed_rerun_keys.discard(logical_run_key)

    def persist(self, run: AnalysisRun) -> None:
        with self._state_lock:
            completed_rerun = run.logical_run_key in self._active_completed_rerun_keys
            if self._existing_run_unlocked(run.logical_run_key) is not None and not completed_rerun:
                raise DuplicateAnalysisError(run.logical_run_key)

        persist_callback = self.persist_callback
        if persist_callback is not None:
            persist_callback(run)

        with self._state_lock:
            if self._existing_run_unlocked(run.logical_run_key) is not None and not completed_rerun:
                raise DuplicateAnalysisError(run.logical_run_key)
            self.analysis_runs.append(run)


@dataclass(frozen=True, slots=True)
class _PipelineRequest:
    topic: str
    dimension: str
    top_k: int
    search_k: int


class _ProgressEmitter:
    def __init__(
        self,
        callback: ProgressCallback | None,
        *,
        dimension: str,
        logical_run_key: str | None,
    ) -> None:
        self._callback = callback
        self._dimension = dimension
        self._logical_run_key = logical_run_key
        self._sequence = 0

    def emit(
        self,
        stage: ProgressStage,
        state: ProgressState,
        *,
        item_count: int | None = None,
        diagnostics: tuple[dict[str, Any], ...] = (),
    ) -> None:
        if self._callback is None:
            return
        self._sequence += 1
        self._callback(
            ProgressEvent(
                sequence=self._sequence,
                stage=stage,
                state=state,
                dimension=self._dimension,
                item_count=item_count,
                logical_run_key=self._logical_run_key,
                diagnostics=diagnostics,
            )
        )


def _call_extract(
    chunks: list[dict[str, Any]],
    request: AnalysisRequest | _PipelineRequest,
    retrieval_snapshot: list[dict[str, Any]],
    client_context: ClientContext,
) -> dict[str, dict[str, Any]]:
    return extract_per_paper(
        chunks,
        dimension=request.dimension,
        retrieval_snapshot=retrieval_snapshot,
        client_policy=client_context.policy,
        client_context=client_context,
        status_callback=None,
    )


def _call_synthesis(
    paper_summaries: dict[str, dict[str, Any]],
    request: AnalysisRequest | _PipelineRequest,
    client_context: ClientContext,
) -> dict[str, Any]:
    return synthesize_dimension(
        paper_summaries,
        dimension=request.dimension,
        topic=request.topic,
        client_policy=client_context.policy,
        client_context=client_context,
    )


def _build_sprint2_result(
    request: AnalysisRequest | _PipelineRequest,
    retrieval_snapshot: list[dict[str, Any]],
    paper_summaries: dict[str, dict[str, Any]],
    synthesis_outcome: Mapping[str, Any],
) -> dict[str, Any]:
    result = dict(synthesis_outcome)
    result.update(
        {
            "topic": request.topic,
            "dimension": request.dimension,
            "top_k": request.top_k,
            "n_papers": len(paper_summaries),
            "provenance_status": PROVENANCE_AVAILABLE,
            "retrieval_snapshot": retrieval_snapshot,
            "paper_summaries": paper_summaries,
        }
    )
    return result


def _extraction_provider_diagnostics(
    paper_summaries: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    diagnostics: list[dict[str, Any]] = []
    for paper_id, summary in paper_summaries.items():
        diagnostic = summary.get("provider_diagnostic")
        if isinstance(diagnostic, Mapping):
            copied = dict(diagnostic)
            copied["paper_id"] = paper_id
            diagnostics.append(copied)
    return tuple(diagnostics)


def _synthesis_provider_diagnostics(
    synthesis_outcome: Mapping[str, Any],
) -> tuple[dict[str, Any], ...]:
    values = synthesis_outcome.get("provider_diagnostics")
    if not isinstance(values, list):
        return ()
    return tuple(dict(value) for value in values if isinstance(value, Mapping))


def _usage_from_provider_diagnostics(
    extraction_diagnostics: Sequence[Mapping[str, Any]],
    synthesis_diagnostics: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    model_calls: list[dict[str, Any]] = []
    for diagnostic in (*extraction_diagnostics, *synthesis_diagnostics):
        stage = diagnostic.get("stage")
        if not isinstance(stage, str) or not stage:
            continue
        usage = diagnostic.get("usage")
        if not isinstance(usage, Mapping):
            continue
        captured = {
            field_name: value
            for field_name in _PORTABLE_USAGE_FIELDS
            if (
                isinstance((value := usage.get(field_name)), int)
                and not isinstance(value, bool)
                and value >= 0
            )
        }
        if not captured:
            continue
        call_usage: dict[str, Any] = {
            "stage": stage,
            **captured,
        }
        paper_id = diagnostic.get("paper_id")
        if isinstance(paper_id, str) and paper_id:
            call_usage["paper_id"] = paper_id
        model_calls.append(call_usage)
    return {"model_calls": model_calls} if model_calls else {}


def _execute_pipeline(
    request: AnalysisRequest | _PipelineRequest,
    *,
    index_dir: str | Path,
    chunks_path: str | Path,
    client_context: ClientContext,
    client_policy_id: str,
    emitter: _ProgressEmitter,
) -> dict[str, Any]:
    emitter.emit("retrieval", "started")
    try:
        chunks = retrieve(
            topic=request.topic,
            dimension=request.dimension,
            index_dir=str(index_dir),
            chunks_path=str(chunks_path),
            top_k=request.top_k,
            search_k=request.search_k,
        )
        retrieval_snapshot = build_retrieval_snapshot(chunks)
    except Exception:
        emitter.emit("retrieval", "failed")
        raise
    emitter.emit("retrieval", "completed", item_count=len(chunks))

    emitter.emit("extraction", "started")
    try:
        paper_summaries = _call_extract(
            chunks,
            request,
            retrieval_snapshot,
            client_context,
        )
    except Exception:
        emitter.emit("extraction", "failed")
        raise
    extraction_diagnostics = _extraction_provider_diagnostics(paper_summaries)
    emitter.emit(
        "extraction",
        "completed",
        item_count=len(paper_summaries),
        diagnostics=extraction_diagnostics,
    )

    emitter.emit("synthesis", "started")
    try:
        synthesis_outcome = _call_synthesis(paper_summaries, request, client_context)
    except Exception:
        emitter.emit("synthesis", "failed")
        raise
    synthesis_diagnostics = _synthesis_provider_diagnostics(synthesis_outcome)
    emitter.emit(
        "synthesis",
        "completed",
        item_count=1,
        diagnostics=synthesis_diagnostics,
    )

    result = _build_sprint2_result(
        request,
        retrieval_snapshot,
        paper_summaries,
        synthesis_outcome,
    )
    result["client_policy_id"] = client_policy_id
    result["usage"] = _usage_from_provider_diagnostics(
        extraction_diagnostics,
        synthesis_diagnostics,
    )
    return result


def run_dimension(
    *,
    topic: str,
    dimension: str,
    index_dir: str | Path,
    chunks_path: str | Path,
    top_k: int = 5,
    search_k: int = DEFAULT_SEARCH_K,
    client: Any = _CLIENT_UNSET,
    progress_callback: ProgressCallback | None = None,
    client_policy: ClientPolicy = INTERACTIVE_CLIENT_POLICY,
    api_key: str | None = None,
    client_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run the shared Sprint 2 pipeline without constructing persistent identity.

    This compatibility adapter keeps the legacy CLI on the shared orchestration
    path until the manifest lifecycle can provide normative corpus/index IDs.
    """

    request = _PipelineRequest(
        topic=topic,
        dimension=dimension,
        top_k=top_k,
        search_k=search_k,
    )
    emitter = _ProgressEmitter(
        progress_callback,
        dimension=dimension,
        logical_run_key=None,
    )
    client_context = resolve_client(
        client_policy,
        client=client,
        api_key=api_key,
        client_factory=client_factory,
    )
    client_context = _preflight_client_context(client_context)
    return _execute_pipeline(
        request,
        index_dir=index_dir,
        chunks_path=chunks_path,
        client_context=client_context,
        client_policy_id=client_policy.policy_id,
        emitter=emitter,
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _run_id(logical_run_key: str, started_at: str) -> str:
    timestamp = datetime.fromisoformat(started_at.replace("Z", "+00:00")).strftime("%Y%m%dT%H%M%SZ")
    return f"{logical_run_key[:12]}-{timestamp}-{secrets.token_hex(4)}"


def _policy_for_id(policy_id: str) -> ClientPolicy | None:
    for policy in (EVALUATION_CLIENT_POLICY, INTERACTIVE_CLIENT_POLICY):
        if policy.policy_id == policy_id:
            return policy
    return None


def _preflight_client_context(context: ClientContext) -> ClientContext:
    """Reject safe configuration failures before retrieval or reservation."""
    if context.error is not None:
        if context.error.category != "configuration":
            return context
        raise ProviderCallError(
            context.error,
            dict(context.error_diagnostic or {}),
            source_type=context.source_type or "ClientConfigurationError",
        )

    try:
        validate_client_configuration(context.client, context.policy)
    except ClientConfigurationError as exc:
        failed_context = client_error_context(context.policy, exc, latency_ms=0)
        raise ProviderCallError(
            failed_context.error,
            dict(failed_context.error_diagnostic or {}),
            source_type=failed_context.source_type or type(exc).__name__,
        ) from None
    return context


def _analysis_client_context(
    workspace: AnalysisWorkspace,
    *,
    client: Any,
    client_policy: ClientPolicy | None,
    api_key: str | None,
    client_factory: Callable[..., Any] | None,
) -> ClientContext:
    if isinstance(client, ClientContext):
        if client.policy.policy_id != workspace.client_policy_id:
            raise ValueError("client context policy does not match workspace client_policy_id")
        if client_policy is not None and client_policy.policy_id != client.policy.policy_id:
            raise ValueError("client context does not match client_policy")
        return _preflight_client_context(client)

    policy = client_policy
    if policy is None:
        policy = _policy_for_id(workspace.client_policy_id)
    if policy is None:
        raise ValueError("workspace client_policy_id is not a supported client policy")
    if workspace.client_policy_id != policy.policy_id:
        raise ValueError("workspace client_policy_id does not match client_policy")
    context = resolve_client(
        policy,
        client=client,
        api_key=api_key,
        client_factory=client_factory,
    )
    if context.policy.policy_id != workspace.client_policy_id:
        raise ValueError("resolved client policy does not match workspace client_policy_id")
    return _preflight_client_context(context)


def analyze(
    request: AnalysisRequest,
    workspace: AnalysisWorkspace,
    client: Any = _CLIENT_UNSET,
    progress_callback: ProgressCallback | None = None,
    *,
    client_policy: ClientPolicy | None = None,
    api_key: str | None = None,
    client_factory: Callable[..., Any] | None = None,
    completed_rerun_authorization: CompletedRerunAuthorization | None = None,
) -> AnalysisRun:
    """Run and independently persist one dimension as an :class:`AnalysisRun`."""

    if not isinstance(request, AnalysisRequest):
        raise TypeError("request must be an AnalysisRequest")
    if not isinstance(workspace, AnalysisWorkspace):
        raise TypeError("workspace must be an AnalysisWorkspace")
    if request.corpus_id != workspace.corpus_id:
        raise ValueError("request corpus_id does not match workspace")
    if request.index_id != workspace.index_id:
        raise ValueError("request index_id does not match workspace")

    client_context = _analysis_client_context(
        workspace,
        client=client,
        client_policy=client_policy,
        api_key=api_key,
        client_factory=client_factory,
    )
    resolved_client_policy_id = client_context.policy.policy_id
    logical_run_key = AnalysisRun.compute_logical_run_key(
        request_id=request.request_id,
        software_commit=workspace.software_commit,
        haiku_model=workspace.haiku_model,
        sonnet_model=workspace.sonnet_model,
        prompt_hashes=workspace.prompt_hashes,
        client_policy_id=resolved_client_policy_id,
    )
    started_at = _utc_now()
    run_id = _run_id(logical_run_key, started_at)
    workspace.reserve(
        logical_run_key,
        completed_rerun_authorization=completed_rerun_authorization,
    )
    emitter = _ProgressEmitter(
        progress_callback,
        dimension=request.dimension,
        logical_run_key=logical_run_key,
    )
    started_clock = time.monotonic()

    try:
        sprint2_result = _execute_pipeline(
            request,
            index_dir=workspace.index_dir,
            chunks_path=workspace.chunks_path,
            client_context=client_context,
            client_policy_id=resolved_client_policy_id,
            emitter=emitter,
        )
        completed_at = _utc_now()
        latency_ms = max(0, round((time.monotonic() - started_clock) * 1000))

        emitter.emit("persistence", "started")
        try:
            run = AnalysisRun.from_sprint2_result(
                sprint2_result,
                corpus_id=request.corpus_id,
                index_id=request.index_id,
                software_commit=workspace.software_commit,
                started_at=started_at,
                completed_at=completed_at,
                haiku_model=workspace.haiku_model,
                sonnet_model=workspace.sonnet_model,
                prompt_hashes=workspace.prompt_hashes,
                client_policy_id=resolved_client_policy_id,
                retrieval_policy_version=request.retrieval_policy_version,
                extraction_policy_version=request.extraction_policy_version,
                synthesis_policy_version=request.synthesis_policy_version,
                search_k=request.search_k,
                usage=(
                    dict(sprint2_result["usage"])
                    if isinstance(sprint2_result.get("usage"), Mapping)
                    else {}
                ),
                latency_ms=latency_ms,
                run_id=run_id,
            )
            workspace.persist(run)
        except Exception:
            emitter.emit("persistence", "failed")
            raise
        emitter.emit("persistence", "completed", item_count=1)
        return run
    finally:
        workspace.release(logical_run_key)


def _request_for_dimension(
    request: AnalysisRequest,
    dimension: str,
) -> AnalysisRequest:
    return AnalysisRequest.create(
        corpus_id=request.corpus_id,
        index_id=request.index_id,
        topic=request.topic,
        dimension=dimension,
        top_k=request.top_k,
        search_k=request.search_k,
        retrieval_policy_version=request.retrieval_policy_version,
        extraction_policy_version=request.extraction_policy_version,
        synthesis_policy_version=request.synthesis_policy_version,
    )


def analyze_all(
    request: AnalysisRequest,
    workspace: AnalysisWorkspace,
    client: Any = _CLIENT_UNSET,
    progress_callback: ProgressCallback | None = None,
    *,
    client_policy: ClientPolicy | None = None,
    api_key: str | None = None,
    client_factory: Callable[..., Any] | None = None,
    dimensions: Sequence[str] = CANONICAL_DIMENSIONS,
    completed_rerun_authorization: CompletedRerunAuthorization | None = None,
) -> tuple[AnalysisRun, ...]:
    """Run dimensions in order; each completed run is persisted before the next."""

    normalized_dimensions = tuple(dimensions)
    if normalized_dimensions != CANONICAL_DIMENSIONS:
        raise ValueError("dimensions must be the five canonical dimensions in order")

    client_context = _analysis_client_context(
        workspace,
        client=client,
        client_policy=client_policy,
        api_key=api_key,
        client_factory=client_factory,
    )
    completed: list[AnalysisRun] = []
    total = len(normalized_dimensions)
    for index, dimension in enumerate(normalized_dimensions, start=1):
        dimension_callback: ProgressCallback | None = None
        if progress_callback is not None:

            def dimension_callback(
                event: ProgressEvent,
                *,
                _index: int = index,
            ) -> None:
                progress_callback(
                    replace(
                        event,
                        dimension_index=_index,
                        total_dimensions=total,
                    )
                )

        completed.append(
            analyze(
                _request_for_dimension(request, dimension),
                workspace,
                client_context,
                progress_callback=dimension_callback,
                client_policy=client_context.policy,
                completed_rerun_authorization=completed_rerun_authorization,
            )
        )
    return tuple(completed)


__all__ = [
    "AnalysisWorkspace",
    "CANONICAL_DIMENSIONS",
    "CompletedRerunAuthorization",
    "DEFAULT_HAIKU_MODEL",
    "DEFAULT_PROMPT_HASHES",
    "DEFAULT_SONNET_MODEL",
    "DuplicateAnalysisError",
    "analyze",
    "analyze_all",
    "run_dimension",
]
