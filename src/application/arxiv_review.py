"""Exact retained-search preparation for unified arXiv review generation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypeAlias

from .corpus_preparation import (
    ChunkerBoundary,
    CorpusPreparationConfig,
    CorpusPreparationPlan,
    CorpusPreparationResult,
    CorpusPreparationStatus,
    DownloadBoundary,
    PaperPreparationRecord,
    ParserBoundary,
    PreparationProgress,
    PreparedCorpus,
    execute_corpus_plan,
    prepare_corpus_plan,
)
from .discovery import (
    LiteraturePaper,
    LiteratureSearchResult,
    SearchStatus,
    canonical_arxiv_id,
)
from .index_manifest import IndexBuildConfig, compute_index_id
from .models import (
    AnalysisRun,
    GenerateReviewRequest,
    ReviewSourceMode,
    SelectedPaperIdentity,
)
from .review_generation import PreparedReviewSource

CacheInspector: TypeAlias = Callable[[LiteraturePaper, Path], bool]
PlanExecutor: TypeAlias = Callable[..., CorpusPreparationResult]

_SAFE_MESSAGES = {
    "candidate_validation_failed": (
        "The selected corpus could not be validated. Check the selected PDFs and try Generate again."
    ),
    "chunk_failed": (
        "A selected PDF could not be converted into usable text chunks. Try Generate again or "
        "change the selection."
    ),
    "corpus_identity_collision": (
        "The selected corpus conflicts with an existing local artifact. Choose a different local "
        "workspace before retrying."
    ),
    "download_failed": (
        "A selected PDF is unavailable. Check connectivity and try Generate again."
    ),
    "empty_parsed_text": (
        "A selected PDF contains no usable text. Choose a text-based paper and try again."
    ),
    "finalized_corpus_invalid": (
        "A saved corpus failed validation. Remove the invalid local artifact before retrying."
    ),
    "fewer_than_two_usable_papers": (
        "All selected papers must be usable, and at least two papers are required."
    ),
    "invalid_pdf": "A selected file is not a valid PDF. Try Generate again or change the selection.",
    "parse_failed": (
        "A selected PDF could not be parsed. Try Generate again or change the selection."
    ),
    "scanned_unsupported": (
        "A selected PDF appears scanned; OCR is not supported. Choose a text-based paper."
    ),
    "selected_papers_incomplete": (
        "Every selected paper must be prepared successfully before review generation can continue."
    ),
}


class ArxivReviewError(ValueError):
    """Concise public failure with runtime-only structured preparation evidence."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        paper_records: Sequence[PaperPreparationRecord] = (),
    ) -> None:
        self.code = code
        self.user_message = message
        self.paper_records = tuple(paper_records)
        super().__init__(message)

    def to_public_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.user_message}


def validate_arxiv_search_result(search_result: LiteratureSearchResult) -> None:
    """Require one exact usable arXiv search result without performing any work."""
    if not isinstance(search_result, LiteratureSearchResult):
        raise TypeError("search_result must be a LiteratureSearchResult")
    if search_result.status is SearchStatus.UNAVAILABLE:
        raise ArxivReviewError(
            "search_unavailable",
            "Search is unavailable. Run Search again before generating the review.",
        )
    if search_result.status is SearchStatus.NO_RESULTS:
        raise ArxivReviewError(
            "no_search_results",
            "Search found no usable papers. Refine the topic and run Search again.",
        )
    if search_result.status is SearchStatus.FAILED:
        raise ArxivReviewError(
            "search_failed",
            "Search failed safely. Run Search again before generating the review.",
        )
    if search_result.status not in {SearchStatus.SUCCESS, SearchStatus.PARTIAL}:
        raise ArxivReviewError(
            "search_result_invalid",
            "A successful or partial Search result is required before generating the review.",
        )


def validate_arxiv_review_authority(
    request: GenerateReviewRequest,
    search_result: LiteratureSearchResult,
) -> tuple[LiteraturePaper, ...]:
    """Bind an arXiv generation request to one exact retained search result."""
    if not isinstance(request, GenerateReviewRequest):
        raise TypeError("request must be a GenerateReviewRequest")
    if request.source_mode is not ReviewSourceMode.ARXIV:
        raise ArxivReviewError(
            "source_mode_mismatch",
            "The retained Search result can only prepare an arXiv review.",
        )
    validate_arxiv_search_result(search_result)
    if request.topic != search_result.request.topic:
        raise ArxivReviewError(
            "stale_search_result",
            "The topic changed after Search. Run Search again before generating the review.",
        )
    if len(request.selected_papers) < 2:
        raise ArxivReviewError(
            "fewer_than_two_selected_papers",
            "Select at least two papers before generating the review.",
        )
    paper_ids = tuple(paper.paper_id for paper in request.selected_papers)
    if len(set(paper_ids)) != len(paper_ids):
        raise ArxivReviewError(
            "duplicate_selected_papers",
            "Each selected paper must be unique.",
        )
    registry = {paper.paper_id: paper for paper in search_result.papers}
    selected: list[LiteraturePaper] = []
    for identity in request.selected_papers:
        try:
            canonical_id = canonical_arxiv_id(identity.paper_id)
        except ValueError as exc:
            raise ArxivReviewError(
                "selected_paper_invalid",
                "A selected paper does not have an explicitly versioned arXiv identity.",
            ) from exc
        if canonical_id != identity.paper_id or identity.paper_id not in registry:
            raise ArxivReviewError(
                "selected_paper_absent",
                "A selected paper is absent from the retained Search result. Run Search again.",
            )
        paper = registry[identity.paper_id]
        if identity.source_version != paper.source_version:
            raise ArxivReviewError(
                "selected_source_version_mismatch",
                "A selected paper version differs from the retained Search result. Run Search again.",
            )
        selected.append(paper)
    return tuple(selected)


def _default_cache_inspector(paper: LiteraturePaper, cache_root: Path) -> bool:
    from src.ingestion.pdf_downloader import get_cached_path

    return get_cached_path(paper.paper_id, str(cache_root)) is not None


def _safe_preparation_failure(result: CorpusPreparationResult) -> ArxivReviewError:
    paper_failure = next(
        (record.error_code for record in result.paper_records if record.error_code), None
    )
    code = paper_failure or result.error_code or "selected_papers_incomplete"
    return ArxivReviewError(
        code,
        _SAFE_MESSAGES.get(code, _SAFE_MESSAGES["selected_papers_incomplete"]),
        paper_records=result.paper_records,
    )


def _manifest_identities(prepared: PreparedCorpus) -> tuple[SelectedPaperIdentity, ...]:
    try:
        identities = tuple(
            SelectedPaperIdentity.create(
                paper_id=str(paper["paper_id"]),
                source_version=str(paper["source_version"]),
            )
            for paper in prepared.manifest.papers
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ArxivReviewError(
            "finalized_corpus_invalid",
            _SAFE_MESSAGES["finalized_corpus_invalid"],
        ) from exc
    return tuple(sorted(identities, key=lambda paper: (paper.paper_id, paper.source_version)))


def _compatible_analysis_runs(
    runs: Sequence[AnalysisRun],
    *,
    corpus_id: str,
    index_id: str,
) -> tuple[AnalysisRun, ...]:
    """Select compatible retained runs without mutating or deduplicating history."""
    return tuple(run for run in runs if run.corpus_id == corpus_id and run.index_id == index_id)


class ArxivReviewSourceAdapter:
    """Prepare exactly one retained arXiv selection for the unified review service."""

    def __init__(
        self,
        search_result: LiteratureSearchResult,
        *,
        workspace_root: str | Path,
        config: CorpusPreparationConfig | None = None,
        cache_inspector: CacheInspector | None = None,
        downloader: DownloadBoundary | None = None,
        parser: ParserBoundary | None = None,
        chunker: ChunkerBoundary | None = None,
        plan_executor: PlanExecutor = execute_corpus_plan,
        preparation_progress: PreparationProgress | None = None,
        existing_analysis_runs: Sequence[AnalysisRun] = (),
        persist_analysis_run: Callable[[AnalysisRun], None] | None = None,
        embedder: Callable[[list[dict[str, Any]]], Any] | None = None,
        created_at: str | None = None,
        index_created_at: str | None = None,
    ) -> None:
        if not isinstance(search_result, LiteratureSearchResult):
            raise TypeError("search_result must be a LiteratureSearchResult")
        optional_boundaries = (downloader, parser, chunker)
        if any(value is not None and not callable(value) for value in optional_boundaries) or not (
            callable(cache_inspector or _default_cache_inspector) and callable(plan_executor)
        ):
            raise TypeError("arXiv preparation boundaries must be callable")
        for name, value in (
            ("preparation_progress", preparation_progress),
            ("persist_analysis_run", persist_analysis_run),
            ("embedder", embedder),
        ):
            if value is not None and not callable(value):
                raise TypeError(f"{name} must be callable")
        if config is not None and not isinstance(config, CorpusPreparationConfig):
            raise TypeError("config must be a CorpusPreparationConfig")
        runs = tuple(existing_analysis_runs)
        if any(not isinstance(run, AnalysisRun) for run in runs):
            raise TypeError("existing_analysis_runs must contain only AnalysisRun values")
        self.search_result = search_result
        self.workspace_root = Path(workspace_root)
        self.config = config or CorpusPreparationConfig()
        self.cache_inspector = cache_inspector or _default_cache_inspector
        self.downloader = downloader
        self.parser = parser
        self.chunker = chunker
        self.plan_executor = plan_executor
        self.preparation_progress = preparation_progress
        self._analysis_runs = list(runs)
        self._external_persist_analysis_run = persist_analysis_run
        self.embedder = embedder
        self.created_at = created_at
        self.index_created_at = index_created_at
        self.last_plan: CorpusPreparationPlan | None = None
        self.last_preparation_result: CorpusPreparationResult | None = None
        self._preparation_history: list[CorpusPreparationResult] = []

    @property
    def existing_analysis_runs(self) -> tuple[AnalysisRun, ...]:
        return tuple(self._analysis_runs)

    @property
    def preparation_history(self) -> tuple[CorpusPreparationResult, ...]:
        return tuple(self._preparation_history)

    def _persist_analysis_run(self, run: AnalysisRun) -> None:
        if not isinstance(run, AnalysisRun):
            raise TypeError("persisted analysis run must be an AnalysisRun")
        if self._external_persist_analysis_run is not None:
            self._external_persist_analysis_run(run)
        self._analysis_runs.append(run)

    def prepare(self, request: GenerateReviewRequest) -> PreparedReviewSource:
        """Execute exact preparation only when Generate explicitly invokes this adapter."""
        selected = validate_arxiv_review_authority(request, self.search_result)
        cache_root = self.workspace_root / "pdf-cache"
        try:
            cache_available = {
                paper.paper_id: bool(self.cache_inspector(paper, cache_root)) for paper in selected
            }
        except Exception as exc:
            raise ArxivReviewError(
                "cache_inspection_failed",
                "The selected PDF cache could not be inspected. Try Generate again.",
            ) from exc
        plan = prepare_corpus_plan(
            self.search_result,
            tuple(identity.paper_id for identity in request.selected_papers),
            self.config,
            cache_available=cache_available,
        )
        self.last_plan = plan
        try:
            execution_options: dict[str, Any] = {
                "confirmed_plan_id": plan.plan_id,
                "workspace_root": self.workspace_root,
                "progress_callback": self.preparation_progress,
                "created_at": self.created_at,
            }
            if self.downloader is not None:
                execution_options["downloader"] = self.downloader
            if self.parser is not None:
                execution_options["parser"] = self.parser
            if self.chunker is not None:
                execution_options["chunker"] = self.chunker
            result = self.plan_executor(plan, **execution_options)
        except Exception as exc:
            raise ArxivReviewError(
                "preparation_failed",
                "The selected papers could not be prepared. Check them and try Generate again.",
            ) from exc
        if not isinstance(result, CorpusPreparationResult):
            raise ArxivReviewError(
                "preparation_failed",
                "The selected papers could not be prepared. Check them and try Generate again.",
            )
        self.last_preparation_result = result
        self._preparation_history.append(result)
        if result.status not in {CorpusPreparationStatus.READY, CorpusPreparationStatus.REUSED}:
            raise _safe_preparation_failure(result)
        prepared = result.prepared_corpus
        if prepared is None:
            raise _safe_preparation_failure(result)
        if _manifest_identities(prepared) != request.selected_papers:
            raise _safe_preparation_failure(result)
        requested_ids = {paper.paper_id for paper in request.selected_papers}
        chunk_ids = {str(chunk.get("paper_id")) for chunk in prepared.chunks}
        if chunk_ids != requested_ids:
            raise _safe_preparation_failure(result)
        index_policy = request.index_policy
        index_config = IndexBuildConfig(
            provider=index_policy.provider,
            model=index_policy.model,
            revision=index_policy.revision,
            dimension=index_policy.dimension,
            normalized=index_policy.normalized,
            index_type=index_policy.index_type,
            metadata_schema_version=index_policy.metadata_schema_version,
        )
        expected_index_id = compute_index_id(
            corpus_id=prepared.manifest.corpus_id,
            config=index_config,
        )
        compatible_runs = _compatible_analysis_runs(
            self._analysis_runs,
            corpus_id=prepared.manifest.corpus_id,
            index_id=expected_index_id,
        )
        return PreparedReviewSource(
            source_mode=ReviewSourceMode.ARXIV,
            selected_papers=request.selected_papers,
            corpus_manifest=prepared.manifest,
            chunks=prepared.chunks,
            chunks_path=prepared.workspace_dir / "chunks.json",
            index_root=self.workspace_root / "indexes" / prepared.manifest.corpus_id,
            existing_analysis_runs=compatible_runs,
            persist_analysis_run=self._persist_analysis_run,
            embedder=self.embedder,
            index_created_at=self.index_created_at,
        )
