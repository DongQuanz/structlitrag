"""Shared, UI-neutral orchestration for one or all analysis dimensions."""

from __future__ import annotations

import hashlib
import secrets
import time
import unicodedata
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Mapping, Sequence

from src.application.models import AnalysisRequest, AnalysisRun
from src.application.progress import (
    ProgressCallback,
    ProgressEvent,
    ProgressStage,
    ProgressState,
)
from src.application.provenance import PROVENANCE_AVAILABLE, build_retrieval_snapshot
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

CANONICAL_DIMENSIONS = ("Problem", "Method", "Dataset", "Results", "Limitations")
_CLIENT_UNSET = object()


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

    def reserve(self, logical_run_key: str) -> None:
        with self._state_lock:
            if (
                self._existing_run_unlocked(logical_run_key) is not None
                or logical_run_key in self._active_logical_run_keys
            ):
                raise DuplicateAnalysisError(logical_run_key)
            self._active_logical_run_keys.add(logical_run_key)

    def release(self, logical_run_key: str) -> None:
        with self._state_lock:
            self._active_logical_run_keys.discard(logical_run_key)

    def persist(self, run: AnalysisRun) -> None:
        with self._state_lock:
            if self._existing_run_unlocked(run.logical_run_key) is not None:
                raise DuplicateAnalysisError(run.logical_run_key)

        persist_callback = self.persist_callback
        if persist_callback is not None:
            persist_callback(run)

        with self._state_lock:
            if self._existing_run_unlocked(run.logical_run_key) is not None:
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
            )
        )


def _call_extract(
    chunks: list[dict[str, Any]],
    request: AnalysisRequest | _PipelineRequest,
    retrieval_snapshot: list[dict[str, Any]],
    client: Any,
) -> dict[str, dict[str, Any]]:
    kwargs: dict[str, Any] = {"status_callback": None}
    if client is not _CLIENT_UNSET:
        kwargs["client"] = client
    return extract_per_paper(
        chunks,
        dimension=request.dimension,
        retrieval_snapshot=retrieval_snapshot,
        **kwargs,
    )


def _call_synthesis(
    paper_summaries: dict[str, dict[str, Any]],
    request: AnalysisRequest | _PipelineRequest,
    client: Any,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if client is not _CLIENT_UNSET:
        kwargs["client"] = client
    return synthesize_dimension(
        paper_summaries,
        dimension=request.dimension,
        topic=request.topic,
        **kwargs,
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


def _execute_pipeline(
    request: AnalysisRequest | _PipelineRequest,
    *,
    index_dir: str | Path,
    chunks_path: str | Path,
    client: Any,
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
            client,
        )
    except Exception:
        emitter.emit("extraction", "failed")
        raise
    emitter.emit("extraction", "completed", item_count=len(paper_summaries))

    emitter.emit("synthesis", "started")
    try:
        synthesis_outcome = _call_synthesis(paper_summaries, request, client)
    except Exception:
        emitter.emit("synthesis", "failed")
        raise
    emitter.emit("synthesis", "completed", item_count=1)

    return _build_sprint2_result(
        request,
        retrieval_snapshot,
        paper_summaries,
        synthesis_outcome,
    )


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
    return _execute_pipeline(
        request,
        index_dir=index_dir,
        chunks_path=chunks_path,
        client=client,
        emitter=emitter,
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _run_id(logical_run_key: str, started_at: str) -> str:
    timestamp = datetime.fromisoformat(started_at.replace("Z", "+00:00")).strftime("%Y%m%dT%H%M%SZ")
    return f"{logical_run_key[:12]}-{timestamp}-{secrets.token_hex(4)}"


def analyze(
    request: AnalysisRequest,
    workspace: AnalysisWorkspace,
    client: Any,
    progress_callback: ProgressCallback | None = None,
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

    logical_run_key = AnalysisRun.compute_logical_run_key(
        request_id=request.request_id,
        software_commit=workspace.software_commit,
        haiku_model=workspace.haiku_model,
        sonnet_model=workspace.sonnet_model,
        prompt_hashes=workspace.prompt_hashes,
        client_policy_id=workspace.client_policy_id,
    )
    started_at = _utc_now()
    run_id = _run_id(logical_run_key, started_at)
    workspace.reserve(logical_run_key)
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
            client=client,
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
                client_policy_id=workspace.client_policy_id,
                retrieval_policy_version=request.retrieval_policy_version,
                extraction_policy_version=request.extraction_policy_version,
                synthesis_policy_version=request.synthesis_policy_version,
                search_k=request.search_k,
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
    client: Any,
    progress_callback: ProgressCallback | None = None,
    *,
    dimensions: Sequence[str] = CANONICAL_DIMENSIONS,
) -> tuple[AnalysisRun, ...]:
    """Run dimensions in order; each completed run is persisted before the next."""

    normalized_dimensions = tuple(dimensions)
    if normalized_dimensions != CANONICAL_DIMENSIONS:
        raise ValueError("dimensions must be the five canonical dimensions in order")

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
                client,
                progress_callback=dimension_callback,
            )
        )
    return tuple(completed)


__all__ = [
    "AnalysisWorkspace",
    "CANONICAL_DIMENSIONS",
    "DEFAULT_HAIKU_MODEL",
    "DEFAULT_PROMPT_HASHES",
    "DEFAULT_SONNET_MODEL",
    "DuplicateAnalysisError",
    "analyze",
    "analyze_all",
    "run_dimension",
]
