"""Unified, UI-neutral literature-review generation application service.

Importing or constructing this service is passive. Source preparation, index lifecycle,
analysis, matrix construction, canonical export, and review rendering begin only through
an explicit :meth:`ReviewGenerationService.generate` call.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

from .models import (
    AnalysisRequest,
    AnalysisRun,
    CorpusManifest,
    GenerateReviewRequest,
    GenerateReviewResult,
    JSONValue,
    ReviewDimensionOutcome,
    ReviewSourceMode,
    ReviewStatus,
    SelectedPaperIdentity,
    review_status_for_outcomes,
)

_CLIENT_NOT_SUPPLIED = object()
_GENERATION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class GenerateReviewStage(str, Enum):
    PREPARATION = "preparation"
    INDEXING = "indexing"
    ANALYSIS = "analysis"
    MATRIX = "matrix"
    REVIEW_RENDERING = "review_rendering"


class GenerateReviewProgressState(str, Enum):
    STARTED = "started"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class GenerateReviewProgressEvent:
    """One high-level, presentation-safe application progress transition."""

    sequence: int
    stage: GenerateReviewStage
    state: GenerateReviewProgressState
    dimension: str | None = None
    completed_dimensions: int = 0
    total_dimensions: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int):
            raise ValueError("sequence must be an integer")
        if self.sequence < 1:
            raise ValueError("sequence must be positive")
        try:
            object.__setattr__(self, "stage", GenerateReviewStage(self.stage))
            object.__setattr__(self, "state", GenerateReviewProgressState(self.state))
        except ValueError as exc:
            raise ValueError("progress stage or state is invalid") from exc
        for name in ("completed_dimensions", "total_dimensions"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.completed_dimensions > self.total_dimensions:
            raise ValueError("completed_dimensions cannot exceed total_dimensions")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "sequence": self.sequence,
            "stage": self.stage.value,
            "state": self.state.value,
            "dimension": self.dimension,
            "completed_dimensions": self.completed_dimensions,
            "total_dimensions": self.total_dimensions,
        }


GenerateReviewProgressCallback = Callable[[GenerateReviewProgressEvent], None]


@dataclass(frozen=True)
class PreparedReviewSource:
    """Runtime-only, source-neutral output of an explicit source adapter."""

    source_mode: ReviewSourceMode
    selected_papers: tuple[SelectedPaperIdentity, ...]
    corpus_manifest: CorpusManifest
    chunks: tuple[dict[str, Any], ...] = field(repr=False)
    chunks_path: Path = field(repr=False, compare=False)
    index_root: Path = field(repr=False, compare=False)
    existing_analysis_runs: tuple[AnalysisRun, ...] = field(default=(), repr=False)
    persist_analysis_run: Callable[[AnalysisRun], None] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    embedder: Callable[[list[dict[str, Any]]], Any] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    index_created_at: str | None = None

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "source_mode", ReviewSourceMode(self.source_mode))
        except ValueError as exc:
            raise ValueError("prepared source mode is unsupported") from exc
        papers = tuple(self.selected_papers)
        if not papers or any(not isinstance(paper, SelectedPaperIdentity) for paper in papers):
            raise ValueError("prepared source requires typed selected papers")
        object.__setattr__(self, "selected_papers", papers)
        if not isinstance(self.corpus_manifest, CorpusManifest):
            raise TypeError("corpus_manifest must be a CorpusManifest")
        chunks = tuple(self.chunks)
        if not chunks or any(not isinstance(chunk, dict) for chunk in chunks):
            raise ValueError("prepared source chunks must be non-empty dictionaries")
        object.__setattr__(self, "chunks", chunks)
        object.__setattr__(self, "chunks_path", Path(self.chunks_path))
        object.__setattr__(self, "index_root", Path(self.index_root))
        runs = tuple(self.existing_analysis_runs)
        if any(not isinstance(run, AnalysisRun) for run in runs):
            raise TypeError("existing_analysis_runs must contain only AnalysisRun values")
        object.__setattr__(self, "existing_analysis_runs", runs)
        if self.persist_analysis_run is not None and not callable(self.persist_analysis_run):
            raise TypeError("persist_analysis_run must be callable")
        if self.embedder is not None and not callable(self.embedder):
            raise TypeError("embedder must be callable")


class ReviewSourceAdapter(Protocol):
    """Typed source-specific preparation boundary used by the unified service."""

    def prepare(self, request: GenerateReviewRequest) -> PreparedReviewSource: ...


IndexBuilder = Callable[..., Any]
AnalysisExecutor = Callable[..., AnalysisRun]
MatrixBuilder = Callable[..., Any]
WorkspaceExportBuilder = Callable[..., Any]
WorkspaceExportValidator = Callable[[Any], None]
ReviewRenderer = Callable[[Any], str]


class _ProgressEmitter:
    def __init__(self, callback: GenerateReviewProgressCallback | None, total: int) -> None:
        self._callback = callback
        self._total = total
        self._sequence = 0

    def emit(
        self,
        stage: GenerateReviewStage,
        state: GenerateReviewProgressState,
        *,
        dimension: str | None = None,
        completed_dimensions: int = 0,
    ) -> None:
        if self._callback is None:
            return
        self._sequence += 1
        self._callback(
            GenerateReviewProgressEvent(
                sequence=self._sequence,
                stage=stage,
                state=state,
                dimension=dimension,
                completed_dimensions=completed_dimensions,
                total_dimensions=self._total,
            )
        )


class ReviewGenerationService:
    """Compose accepted services into one explicit source-neutral operation."""

    def __init__(
        self,
        adapters: Mapping[ReviewSourceMode | str, ReviewSourceAdapter],
        *,
        index_builder: IndexBuilder | None = None,
        analysis_executor: AnalysisExecutor | None = None,
        matrix_builder: MatrixBuilder | None = None,
        workspace_export_builder: WorkspaceExportBuilder | None = None,
        workspace_export_validator: WorkspaceExportValidator | None = None,
        review_renderer: ReviewRenderer | None = None,
    ) -> None:
        normalized: dict[ReviewSourceMode, ReviewSourceAdapter] = {}
        for source_mode, adapter in adapters.items():
            try:
                mode = ReviewSourceMode(source_mode)
            except ValueError as exc:
                raise ValueError("adapter source mode is unsupported") from exc
            if mode in normalized:
                raise ValueError(f"duplicate adapter for {mode.value}")
            if not callable(getattr(adapter, "prepare", None)):
                raise TypeError("source adapters must implement prepare(request)")
            normalized[mode] = adapter
        if set(normalized) != set(ReviewSourceMode):
            raise ValueError("fixed_local and arxiv adapters are both required")
        self._adapters = normalized
        self._index_builder = index_builder
        self._analysis_executor = analysis_executor
        self._matrix_builder = matrix_builder
        self._workspace_export_builder = workspace_export_builder
        self._workspace_export_validator = workspace_export_validator
        self._review_renderer = review_renderer

    @staticmethod
    def validate_request(request: GenerateReviewRequest) -> GenerateReviewRequest:
        """Strictly validate and detach a request without operational work."""
        if not isinstance(request, GenerateReviewRequest):
            raise TypeError("request must be a GenerateReviewRequest")
        return GenerateReviewRequest.from_dict(request.to_dict())

    def source_adapter(self, source_mode: ReviewSourceMode | str) -> ReviewSourceAdapter:
        """Return one configured runtime adapter without preparing its source."""
        try:
            mode = ReviewSourceMode(source_mode)
        except ValueError as exc:
            raise ValueError("source mode is unsupported") from exc
        return self._adapters[mode]

    def _validate_prepared(
        self,
        request: GenerateReviewRequest,
        prepared: PreparedReviewSource,
    ) -> None:
        from .index_manifest import validate_corpus_manifest

        if not isinstance(prepared, PreparedReviewSource):
            raise TypeError("source adapter must return PreparedReviewSource")
        if prepared.source_mode is not request.source_mode:
            raise ValueError("source adapter returned a different source mode")
        if prepared.selected_papers != request.selected_papers:
            raise ValueError("source adapter changed the exact paper selection")
        manifest_papers = tuple(
            sorted(
                (
                    SelectedPaperIdentity.create(
                        paper_id=str(paper["paper_id"]),
                        source_version=str(paper["source_version"]),
                    )
                    for paper in prepared.corpus_manifest.papers
                ),
                key=lambda paper: (paper.paper_id, paper.source_version),
            )
        )
        if manifest_papers != request.selected_papers:
            raise ValueError("prepared corpus does not match the exact paper selection")
        chunks = list(prepared.chunks)
        validate_corpus_manifest(prepared.corpus_manifest, chunks)
        if not prepared.chunks_path.is_file():
            raise ValueError("prepared chunks path is not a file")
        try:
            path_chunks = json.loads(prepared.chunks_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("prepared chunks path is invalid") from exc
        if path_chunks != chunks:
            raise ValueError("prepared chunks path does not contain the validated chunk set")

    @staticmethod
    def _analysis_request(
        request: GenerateReviewRequest,
        *,
        corpus_id: str,
        index_id: str,
        dimension: str,
    ) -> AnalysisRequest:
        policy = request.analysis_policy
        return AnalysisRequest.create(
            corpus_id=corpus_id,
            index_id=index_id,
            topic=request.topic,
            dimension=dimension,
            top_k=policy.top_k,
            search_k=policy.search_k,
            retrieval_policy_version=policy.retrieval_policy_version,
            extraction_policy_version=policy.extraction_policy_version,
            synthesis_policy_version=policy.synthesis_policy_version,
        )

    @staticmethod
    def _logical_run_key(request: AnalysisRequest, generation: GenerateReviewRequest) -> str:
        policy = generation.analysis_policy
        return AnalysisRun.compute_logical_run_key(
            request_id=request.request_id,
            software_commit=policy.software_commit,
            haiku_model=policy.haiku_model.to_dict(),
            sonnet_model=policy.sonnet_model.to_dict(),
            prompt_hashes=policy.prompt_hashes.to_dict(),
            client_policy_id=policy.client_policy_id,
        )

    @staticmethod
    def _run_outcome(
        analysis_request: AnalysisRequest,
        run: AnalysisRun,
        *,
        reused: bool,
    ) -> ReviewDimensionOutcome:
        if run.request.request_id != analysis_request.request_id:
            raise ValueError("analysis executor returned a different request identity")
        status = ReviewStatus(str(run.sprint2_result["status"]))
        supplied_warnings = run.sprint2_result.get("warnings", [])
        if not isinstance(supplied_warnings, list) or any(
            not isinstance(warning, str) or not warning.strip() for warning in supplied_warnings
        ):
            raise ValueError("analysis warnings must be non-empty strings")
        return ReviewDimensionOutcome(
            dimension=analysis_request.dimension,
            status=status,
            analysis_request_id=analysis_request.request_id,
            run_id=run.run_id,
            logical_run_key=run.logical_run_key,
            reused=reused,
            warnings=tuple(supplied_warnings),
            error_code="dimension_failed" if status is ReviewStatus.FAILED else None,
            message=(
                "The authoritative analysis run ended in a failed state."
                if status is ReviewStatus.FAILED
                else None
            ),
            resumable=status is ReviewStatus.FAILED,
        )

    @staticmethod
    def _failure_outcome(
        analysis_request: AnalysisRequest,
        exc: Exception,
    ) -> ReviewDimensionOutcome:
        from .errors import ProviderCallError

        if isinstance(exc, ProviderCallError):
            error_code = exc.record.code
            message = exc.record.user_action
            failure = exc.record
        else:
            error_code = "analysis_execution_failed"
            message = "The dimension failed before an authoritative run was completed."
            failure = None
        return ReviewDimensionOutcome(
            dimension=analysis_request.dimension,
            status=ReviewStatus.FAILED,
            analysis_request_id=analysis_request.request_id,
            run_id=None,
            logical_run_key=None,
            reused=False,
            error_code=error_code,
            message=message,
            resumable=True,
            failure=failure,
        )

    def generate(
        self,
        request: GenerateReviewRequest,
        *,
        client: Any = _CLIENT_NOT_SUPPLIED,
        client_policy: Any = None,
        api_key: str | None = None,
        client_factory: Callable[..., Any] | None = None,
        completed_rerun_authorization: Any = None,
        progress_callback: GenerateReviewProgressCallback | None = None,
    ) -> GenerateReviewResult:
        """Explicitly generate one validated review using the selected source adapter."""
        from src.output import (
            build_literature_matrix,
            build_workspace_export,
            render_literature_review,
            validate_workspace_export,
        )

        from .client_policy import CLIENT_UNSET
        from .index_manifest import IndexBuildConfig
        from .index_service import (
            GENERATIONS_DIRECTORY,
            IndexHandle,
            IndexLifecycleState,
            build_or_load_index,
        )
        from .orchestrator import AnalysisWorkspace, DuplicateAnalysisError, analyze

        validated_request = self.validate_request(request)
        emitter = _ProgressEmitter(progress_callback, len(validated_request.dimensions))
        adapter = self._adapters[validated_request.source_mode]

        emitter.emit(GenerateReviewStage.PREPARATION, GenerateReviewProgressState.STARTED)
        try:
            prepared = adapter.prepare(validated_request)
            self._validate_prepared(validated_request, prepared)
        except Exception:
            emitter.emit(GenerateReviewStage.PREPARATION, GenerateReviewProgressState.FAILED)
            raise
        emitter.emit(GenerateReviewStage.PREPARATION, GenerateReviewProgressState.COMPLETED)

        index_policy = validated_request.index_policy
        index_config = IndexBuildConfig(
            provider=index_policy.provider,
            model=index_policy.model,
            revision=index_policy.revision,
            dimension=index_policy.dimension,
            normalized=index_policy.normalized,
            index_type=index_policy.index_type,
            metadata_schema_version=index_policy.metadata_schema_version,
        )
        index_builder = self._index_builder or build_or_load_index
        emitter.emit(GenerateReviewStage.INDEXING, GenerateReviewProgressState.STARTED)
        try:
            handle = index_builder(
                corpus_manifest=prepared.corpus_manifest,
                chunks=list(prepared.chunks),
                index_root=prepared.index_root,
                config=index_config,
                embedder=prepared.embedder,
                show_progress_bar=False,
                created_at=prepared.index_created_at,
            )
            if not isinstance(handle, IndexHandle):
                raise TypeError("index lifecycle must return an IndexHandle")
            if handle.status.state is not IndexLifecycleState.COMPATIBLE:
                raise ValueError("index lifecycle did not establish compatible readiness")
            if handle.manifest.corpus_id != prepared.corpus_manifest.corpus_id:
                raise ValueError("index lifecycle returned a different corpus identity")
            if IndexBuildConfig.from_manifest(handle.manifest) != index_config:
                raise ValueError("index lifecycle returned an incompatible index policy")
            if _GENERATION_RE.fullmatch(handle.generation) is None:
                raise ValueError("index lifecycle returned an invalid generation identity")
        except Exception:
            emitter.emit(GenerateReviewStage.INDEXING, GenerateReviewProgressState.FAILED)
            raise
        emitter.emit(GenerateReviewStage.INDEXING, GenerateReviewProgressState.COMPLETED)

        policy = validated_request.analysis_policy
        existing_runs = list(prepared.existing_analysis_runs)
        if len({run.run_id for run in existing_runs}) != len(existing_runs):
            raise ValueError("prepared source contains duplicate run IDs")
        for run in existing_runs:
            if run.corpus_id != prepared.corpus_manifest.corpus_id:
                raise ValueError("prepared analysis run has a different corpus identity")
            if run.index_id != handle.manifest.index_id:
                raise ValueError("prepared analysis run has a different index identity")
        workspace = AnalysisWorkspace(
            corpus_id=prepared.corpus_manifest.corpus_id,
            index_id=handle.manifest.index_id,
            index_dir=prepared.index_root / GENERATIONS_DIRECTORY / handle.generation,
            chunks_path=prepared.chunks_path,
            software_commit=policy.software_commit,
            client_policy_id=policy.client_policy_id,
            haiku_model=policy.haiku_model.to_dict(),
            sonnet_model=policy.sonnet_model.to_dict(),
            prompt_hashes=policy.prompt_hashes.to_dict(),
            analysis_runs=existing_runs,
            persist_callback=prepared.persist_analysis_run,
        )
        analysis_executor = self._analysis_executor or analyze
        resolved_client = CLIENT_UNSET if client is _CLIENT_NOT_SUPPLIED else client
        analysis_requests: list[AnalysisRequest] = []
        selected_runs: list[AnalysisRun] = []
        outcomes: list[ReviewDimensionOutcome] = []
        for index, dimension in enumerate(validated_request.dimensions, start=1):
            analysis_request = self._analysis_request(
                validated_request,
                corpus_id=prepared.corpus_manifest.corpus_id,
                index_id=handle.manifest.index_id,
                dimension=dimension,
            )
            analysis_requests.append(analysis_request)
            logical_key = self._logical_run_key(analysis_request, validated_request)
            matches = [run for run in workspace.analysis_runs if run.logical_run_key == logical_key]
            emitter.emit(
                GenerateReviewStage.ANALYSIS,
                GenerateReviewProgressState.STARTED,
                dimension=dimension,
                completed_dimensions=index - 1,
            )
            try:
                if matches and completed_rerun_authorization is None:
                    run = max(matches, key=lambda item: (item.completed_at, item.run_id))
                    reused = True
                else:
                    run = analysis_executor(
                        analysis_request,
                        workspace,
                        resolved_client,
                        progress_callback=None,
                        client_policy=client_policy,
                        api_key=api_key,
                        client_factory=client_factory,
                        completed_rerun_authorization=completed_rerun_authorization,
                    )
                    if not isinstance(run, AnalysisRun):
                        raise TypeError("analysis executor must return an AnalysisRun")
                    run = AnalysisRun.from_dict(run.to_dict())
                    reused = False
                outcome = self._run_outcome(analysis_request, run, reused=reused)
                selected_runs.append(run)
                outcomes.append(outcome)
                progress_state = GenerateReviewProgressState.COMPLETED
            except DuplicateAnalysisError:
                emitter.emit(
                    GenerateReviewStage.ANALYSIS,
                    GenerateReviewProgressState.FAILED,
                    dimension=dimension,
                    completed_dimensions=index - 1,
                )
                raise
            except Exception as exc:
                outcomes.append(self._failure_outcome(analysis_request, exc))
                progress_state = GenerateReviewProgressState.FAILED
            emitter.emit(
                GenerateReviewStage.ANALYSIS,
                progress_state,
                dimension=dimension,
                completed_dimensions=index,
            )

        selected_runs.sort(key=lambda item: (item.completed_at, item.run_id))
        selected_run_ids = {
            outcome.dimension: outcome.run_id for outcome in outcomes if outcome.run_id is not None
        }
        paper_registry = [
            {
                "paper_id": paper["paper_id"],
                "title": paper.get("title"),
                "authors": paper.get("authors", []),
                "year": paper.get("year"),
            }
            for paper in prepared.corpus_manifest.papers
        ]
        matrix_builder = self._matrix_builder or build_literature_matrix
        emitter.emit(GenerateReviewStage.MATRIX, GenerateReviewProgressState.STARTED)
        try:
            matrix = matrix_builder(
                corpus_id=prepared.corpus_manifest.corpus_id,
                paper_registry=paper_registry,
                completed_runs=selected_runs,
                selected_run_ids=selected_run_ids,
                topic=validated_request.topic,
            )
        except Exception:
            emitter.emit(GenerateReviewStage.MATRIX, GenerateReviewProgressState.FAILED)
            raise
        emitter.emit(
            GenerateReviewStage.MATRIX,
            GenerateReviewProgressState.COMPLETED,
            completed_dimensions=len(outcomes),
        )

        terminal_status = review_status_for_outcomes(outcomes)
        export_state = "not_run" if not selected_runs else terminal_status.value
        exported_at = (
            max(run.completed_at for run in selected_runs)
            if selected_runs
            else prepared.corpus_manifest.created_at
        )
        failed_dimensions = [
            outcome.dimension for outcome in outcomes if outcome.status is ReviewStatus.FAILED
        ]
        outcome_message = (
            "Selected dimensions completed without a failed outcome."
            if not failed_dimensions
            else "Failed selected dimensions: " + ", ".join(failed_dimensions)
        )
        export_builder = self._workspace_export_builder or build_workspace_export
        export_validator = self._workspace_export_validator or validate_workspace_export
        review_renderer = self._review_renderer or render_literature_review
        emitter.emit(
            GenerateReviewStage.REVIEW_RENDERING,
            GenerateReviewProgressState.STARTED,
            completed_dimensions=len(outcomes),
        )
        try:
            workspace_export = export_builder(
                exported_at=exported_at,
                corpus_manifest=prepared.corpus_manifest,
                index_manifest=handle.manifest,
                completed_analyses=selected_runs,
                outcome={
                    "state": export_state,
                    "run_ids": [run.run_id for run in selected_runs],
                    "message": outcome_message,
                },
                literature_matrix=matrix,
                paper_registry=paper_registry,
            )
            export_validator(workspace_export)
            literature_review = review_renderer(workspace_export)
        except Exception:
            emitter.emit(
                GenerateReviewStage.REVIEW_RENDERING,
                GenerateReviewProgressState.FAILED,
                completed_dimensions=len(outcomes),
            )
            raise
        emitter.emit(
            GenerateReviewStage.REVIEW_RENDERING,
            GenerateReviewProgressState.COMPLETED,
            completed_dimensions=len(outcomes),
        )

        warnings: list[str] = []
        for outcome in outcomes:
            warnings.extend(outcome.warnings)
            if outcome.status is not ReviewStatus.SUCCESS:
                warnings.append(
                    f"{outcome.dimension} completed with {outcome.status.value} status."
                )
        return GenerateReviewResult.create(
            request=validated_request,
            corpus_id=prepared.corpus_manifest.corpus_id,
            index_id=handle.manifest.index_id,
            index_generation=handle.generation,
            analysis_requests=analysis_requests,
            analysis_runs=workspace_export.analysis_runs,
            dimension_outcomes=outcomes,
            workspace_export=workspace_export,
            literature_review=literature_review,
            warnings=warnings,
        )


def generate_review(
    request: GenerateReviewRequest,
    *,
    service: ReviewGenerationService,
    client: Any = _CLIENT_NOT_SUPPLIED,
    client_policy: Any = None,
    api_key: str | None = None,
    client_factory: Callable[..., Any] | None = None,
    completed_rerun_authorization: Any = None,
    progress_callback: GenerateReviewProgressCallback | None = None,
) -> GenerateReviewResult:
    """Execute the one public operation through an explicitly supplied service."""
    if not isinstance(service, ReviewGenerationService):
        raise TypeError("service must be a ReviewGenerationService")
    return service.generate(
        request,
        client=client,
        client_policy=client_policy,
        api_key=api_key,
        client_factory=client_factory,
        completed_rerun_authorization=completed_rerun_authorization,
        progress_callback=progress_callback,
    )


__all__ = [
    "GenerateReviewProgressCallback",
    "GenerateReviewProgressEvent",
    "GenerateReviewProgressState",
    "GenerateReviewStage",
    "PreparedReviewSource",
    "ReviewGenerationService",
    "ReviewSourceAdapter",
    "generate_review",
]
