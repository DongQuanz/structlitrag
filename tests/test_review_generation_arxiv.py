"""Offline exact-authority tests for unified arXiv review generation."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

import app.runtime_cache as runtime_cache
from app.components.workspace import new_workspace_state, validate_workspace_state
from app.topic_workflow import (
    build_arxiv_review_request,
    generate_arxiv_review,
    retained_topic_search,
    search_topic,
    select_papers,
)
from src.application.arxiv_review import (
    ArxivReviewError,
    ArxivReviewSourceAdapter,
    validate_arxiv_review_authority,
)
from src.application.corpus_preparation import (
    CorpusPreparationConfig,
    DownloadArtifact,
    ExpectedAcquisitionAction,
    PaperPreparationState,
)
from src.application.discovery import (
    LiteratureSearchRequest,
    LiteratureSearchResult,
    SearchStatus,
    search_literature,
)
from src.application.index_manifest import IndexBuildConfig, IndexManifest, compute_index_id
from src.application.index_service import IndexHandle, IndexLifecycleState, IndexLifecycleStatus
from src.application.models import (
    AnalysisRun,
    GenerateReviewRequest,
    GenerateReviewResult,
    ReviewAnalysisPolicy,
    ReviewIndexPolicy,
    ReviewModelIdentity,
    ReviewPromptHashes,
    ReviewSourceMode,
    SelectedPaperIdentity,
)
from src.application.review_generation import PreparedReviewSource, ReviewGenerationService
from src.dimensions import CANONICAL_DIMENSIONS
from src.ingestion.pdf_downloader import get_cached_path
from src.output import render_literature_review, validate_workspace_export, workspace_export_to_dict

ROOT = Path(__file__).parents[1]
SUCCESS_FIXTURE = ROOT / "tests" / "fixtures" / "application" / "success.json"
TOPIC = "deterministic attention"
PAPER_ONE = "1809.04281v3"
PAPER_TWO = "2002.00741v1"
PAPER_THREE = "2301.00001v2"
LEGACY_PAPER = "hep-th/9901001v3"
SOFTWARE_COMMIT = "610891a2d3b08e37d9c7ed69691b1abf6f9538cd"
MODEL = ReviewModelIdentity("offline-fixture-model", "fixture-v1")
PROMPTS = ReviewPromptHashes("d" * 64, "e" * 64, "f" * 64)
PAPER_DETAILS = {
    PAPER_ONE: ("Synthetic Attention Study", ["A. Smith"], 2018, "Smith2018"),
    PAPER_TWO: ("Synthetic Temporal Study", ["B. Lee"], 2020, "Lee2020"),
    PAPER_THREE: ("Synthetic Retrieval Study", ["C. Jones"], 2023, "Jones2023"),
}


@pytest.fixture(autouse=True)
def _clear_runtime_authority() -> None:
    runtime_cache.clear_topic_resource_cache()
    yield
    runtime_cache.clear_topic_resource_cache()


def _metadata(paper_id: str, year: int, *, title: str | None = None) -> dict[str, Any]:
    details = PAPER_DETAILS.get(paper_id)
    return {
        "id": paper_id,
        "title": title or (details[0] if details else f"Study {paper_id}"),
        "authors": details[1] if details else [f"Author {paper_id}"],
        "year": year,
        "abstract": "Deterministic metadata for offline arXiv review preparation.",
        "categories": ["cs.IR"],
        "source_url": f"https://arxiv.org/abs/{paper_id}",
        "pdf_url": f"https://arxiv.org/pdf/{paper_id}.pdf",
    }


def _search_result(
    ids: tuple[str, ...] = (PAPER_ONE, PAPER_TWO, PAPER_THREE),
    *,
    topic: str = TOPIC,
    result_limit: int = 10,
) -> LiteratureSearchResult:
    request = LiteratureSearchRequest.create(topic=topic, result_limit=result_limit)
    years = {PAPER_ONE: 2018, PAPER_TWO: 2020, PAPER_THREE: 2023, LEGACY_PAPER: 1999}
    return search_literature(
        request,
        search_backend=lambda *_: [_metadata(paper_id, years[paper_id]) for paper_id in ids],
    )


def _partial_search_result() -> LiteratureSearchResult:
    request = LiteratureSearchRequest.create(topic=TOPIC, result_limit=10)
    duplicate = _metadata(PAPER_ONE, 2018)
    conflicting = _metadata(PAPER_THREE, 2023)
    conflicting["title"] = "Conflicting title"
    return search_literature(
        request,
        search_backend=lambda *_: [
            _metadata(PAPER_ONE, 2018),
            duplicate,
            _metadata(PAPER_TWO, 2020),
            _metadata(PAPER_THREE, 2023),
            conflicting,
            {"id": "not-versioned"},
        ],
    )


def _workspace(
    result: LiteratureSearchResult,
    selected: tuple[str, ...] = (PAPER_ONE, PAPER_TWO),
) -> dict[str, Any]:
    workspace = new_workspace_state()
    runtime_cache.cache_topic_resource("search", result.result_id, result)
    workspace["topic_workflow"].update(
        {
            "query": result.request.topic,
            "result_limit": result.request.result_limit,
            "search": result.to_dict(),
            "selected_paper_ids": list(selected),
        }
    )
    return workspace


def _index_policy(*, model: str = "offline-arxiv-index") -> ReviewIndexPolicy:
    return ReviewIndexPolicy.create(
        provider="deterministic-offline-fixture",
        model=model,
        revision="fixture-v1",
        dimension=4,
        normalized=True,
        index_type="IndexFlatIP",
        metadata_schema_version=1,
    )


def _index_config(policy: ReviewIndexPolicy) -> IndexBuildConfig:
    return IndexBuildConfig(
        provider=policy.provider,
        model=policy.model,
        revision=policy.revision,
        dimension=policy.dimension,
        normalized=policy.normalized,
        index_type=policy.index_type,
        metadata_schema_version=policy.metadata_schema_version,
    )


def _analysis_policy(*, top_k: int = 2) -> ReviewAnalysisPolicy:
    return ReviewAnalysisPolicy.create(
        software_commit=SOFTWARE_COMMIT,
        top_k=top_k,
        search_k=2,
        retrieval_policy_version="dimension-retrieval-v1",
        extraction_policy_version="haiku-extraction-v1",
        synthesis_policy_version="sonnet-synthesis-v1",
        client_policy_id="c" * 64,
        haiku_model=MODEL,
        sonnet_model=MODEL,
        prompt_hashes=PROMPTS,
    )


def _request(
    result: LiteratureSearchResult,
    selected: tuple[str, ...] = (PAPER_ONE, PAPER_TWO),
    *,
    source_mode: ReviewSourceMode | str = ReviewSourceMode.ARXIV,
    dimensions: tuple[str, ...] | None = ("Method",),
    index_policy: ReviewIndexPolicy | None = None,
) -> GenerateReviewRequest:
    registry = {paper.paper_id: paper for paper in result.papers}
    return GenerateReviewRequest.create(
        source_mode=source_mode,
        topic=result.request.topic,
        selected_papers=tuple(
            SelectedPaperIdentity.create(
                paper_id=paper_id,
                source_version=registry[paper_id].source_version,
            )
            for paper_id in selected
        ),
        dimensions=dimensions,
        index_policy=index_policy or _index_policy(),
        analysis_policy=_analysis_policy(),
    )


def _write_pdf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"%PDF-1.7\n" + b"offline-fixture" * 900)
    return path


class _OfflineDownloader:
    def __init__(self, fail_ids: set[str] | None = None) -> None:
        self.fail_ids = fail_ids or set()
        self.calls: list[tuple[str, ExpectedAcquisitionAction]] = []

    def __call__(
        self,
        paper: Any,
        cache_dir: Path,
        action: ExpectedAcquisitionAction,
    ) -> DownloadArtifact | None:
        self.calls.append((paper.paper_id, action))
        cached = get_cached_path(paper.paper_id, str(cache_dir))
        if cached is not None:
            return DownloadArtifact(Path(cached), PaperPreparationState.CACHED)
        if paper.paper_id in self.fail_ids:
            return None
        safe_id = paper.paper_id.replace("/", "_")
        return DownloadArtifact(
            _write_pdf(cache_dir / f"{safe_id}.pdf"),
            PaperPreparationState.DOWNLOADED,
        )


class _Parser:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, path: str) -> dict[str, Any]:
        self.calls.append(path)
        return {
            "full_text": "A deterministic offline body with enough text for one chunk.",
            "page_count": 1,
            "is_scanned": False,
            "char_count": 62,
        }


def _chunker(
    parsed: dict[str, Any],
    metadata: dict[str, Any],
    chunk_size: int,
    overlap: int,
) -> list[dict[str, Any]]:
    del chunk_size, overlap
    return [
        {
            "chunk_id": f"{metadata['paper_id']}:0001",
            "paper_id": metadata["paper_id"],
            "title": metadata["title"],
            "authors": metadata["authors"],
            "year": metadata["year"],
            "chunk_index": 0,
            "total_chunks": 1,
            "text": parsed["full_text"],
            "token_count": 10,
            "char_offset": 0,
        }
    ]


def _adapter(
    result: LiteratureSearchResult,
    root: Path,
    *,
    downloader: Any = None,
    parser: Any = None,
    chunker: Any = None,
    existing_analysis_runs: Sequence[AnalysisRun] = (),
    persist_analysis_run: Callable[[AnalysisRun], None] | None = None,
) -> ArxivReviewSourceAdapter:
    return ArxivReviewSourceAdapter(
        result,
        workspace_root=root,
        config=CorpusPreparationConfig(
            parser_implementation_version="offline-parser-v1",
            parser_config={"fixture": True},
            chunker_implementation_version="offline-chunker-v1",
            tokenizer_id="offline-tokenizer-v1",
            chunk_size=128,
            overlap=16,
            redistribution_policy="offline-fixture-only",
        ),
        downloader=downloader or _OfflineDownloader(),
        parser=parser or _Parser(),
        chunker=chunker or _chunker,
        existing_analysis_runs=existing_analysis_runs,
        persist_analysis_run=persist_analysis_run,
        created_at="2026-08-01T12:00:00Z",
        index_created_at="2026-08-01T12:01:00Z",
    )


def _analysis_result(
    dimension: str,
    paper_ids: tuple[str, ...] = (PAPER_ONE, PAPER_TWO),
) -> dict[str, Any]:
    result = json.loads(SUCCESS_FIXTURE.read_text(encoding="utf-8"))
    result.update({"topic": TOPIC, "dimension": dimension, "top_k": 2, "n_papers": 2})
    templates = result["paper_summaries"]
    summaries: dict[str, Any] = {}
    retrieval_snapshot: list[dict[str, Any]] = []
    citation_registry: list[dict[str, Any]] = []
    grounding_keys: list[str] = []
    for position, paper_id in enumerate(paper_ids, start=1):
        title, authors, year, grounding_key = PAPER_DETAILS[paper_id]
        summary = deepcopy(templates.get(paper_id, templates[PAPER_TWO]))
        retrieval_ref = f"retrieval:{position:04d}:{paper_id}:0001"
        summary.update(
            {
                "paper_id": paper_id,
                "title": title,
                "authors": ", ".join(authors),
                "year": year,
                "provenance_status": "available",
                "grounding_key": grounding_key,
                "source_chunk_ids": [f"{paper_id}:0001"],
                "retrieval_refs": [retrieval_ref],
            }
        )
        summaries[paper_id] = summary
        retrieval_snapshot.append(
            {
                "retrieval_ref": retrieval_ref,
                "chunk_id": f"{paper_id}:0001",
                "paper_id": paper_id,
                "score": 1.0 - position / 10,
                "text_ref": f"chunk:{paper_id}:0001",
                "char_offset": 0,
            }
        )
        citation_registry.append(
            {
                "paper_id": paper_id,
                "grounding_key": grounding_key,
                "render_number": position,
            }
        )
        grounding_keys.append(grounding_key)
    result["paper_summaries"] = summaries
    result["synthesis"] = (
        "Both synthetic records report explicit attention mechanisms "
        + " ".join(f"[{key}]" for key in grounding_keys)
        + "."
    )
    result["observed_citations"] = [f"[{key}]" for key in grounding_keys]
    result["retrieval_snapshot"] = retrieval_snapshot
    result["citation_registry"] = citation_registry
    return result


class _Operations:
    def __init__(self) -> None:
        self.index_calls: list[dict[str, Any]] = []
        self.analysis_calls: list[str] = []
        self.analysis_requests: list[tuple[str, str, str]] = []
        self.corpus_paper_ids: dict[str, tuple[str, ...]] = {}
        self.run_count = 0

    def build_index(self, **kwargs: Any) -> IndexHandle:
        self.index_calls.append(kwargs)
        corpus = kwargs["corpus_manifest"]
        self.corpus_paper_ids[corpus.corpus_id] = tuple(
            str(paper["paper_id"]) for paper in corpus.papers
        )
        manifest = IndexManifest.create(
            corpus=corpus,
            config=kwargs["config"],
            created_at="2026-08-01T12:01:00Z",
            chunk_count=len(kwargs["chunks"]),
            metadata_digest="5" * 64,
            index_sha256="6" * 64,
            metadata_sha256="7" * 64,
        )
        return IndexHandle(
            manifest=manifest,
            status=IndexLifecycleStatus(
                state=IndexLifecycleState.COMPATIBLE,
                safe_action="reuse",
                reason="offline_fixture",
            ),
            generation="fixture-generation-v1",
            metadata=(),
            faiss_index=object(),
        )

    def analyze(self, request: Any, workspace: Any, client: Any, **kwargs: Any) -> AnalysisRun:
        del client, kwargs
        self.analysis_calls.append(request.dimension)
        self.analysis_requests.append((request.corpus_id, request.index_id, request.dimension))
        logical_key = AnalysisRun.compute_logical_run_key(
            request_id=request.request_id,
            software_commit=workspace.software_commit,
            haiku_model=workspace.haiku_model,
            sonnet_model=workspace.sonnet_model,
            prompt_hashes=workspace.prompt_hashes,
            client_policy_id=workspace.client_policy_id,
        )
        workspace.reserve(logical_key)
        try:
            self.run_count += 1
            timestamp = f"2026-08-01T12:02:{self.run_count:02d}Z"
            run = AnalysisRun.from_sprint2_result(
                _analysis_result(
                    request.dimension,
                    self.corpus_paper_ids[request.corpus_id],
                ),
                corpus_id=request.corpus_id,
                index_id=request.index_id,
                software_commit=workspace.software_commit,
                started_at=timestamp,
                completed_at=timestamp,
                haiku_model=workspace.haiku_model,
                sonnet_model=workspace.sonnet_model,
                prompt_hashes=workspace.prompt_hashes,
                client_policy_id=workspace.client_policy_id,
                retrieval_policy_version=request.retrieval_policy_version,
                extraction_policy_version=request.extraction_policy_version,
                synthesis_policy_version=request.synthesis_policy_version,
                search_k=request.search_k,
                run_id=f"{logical_key[:12]}-20260801T1202{self.run_count:02d}Z-run0001",
            )
            workspace.persist(run)
            return run
        finally:
            workspace.release(logical_key)


class _FixedAdapter:
    def __init__(self) -> None:
        self.prepared: PreparedReviewSource | None = None
        self.runs: list[AnalysisRun] = []

    def prepare(self, request: GenerateReviewRequest) -> PreparedReviewSource:
        if self.prepared is None:
            raise AssertionError("fixed fixture was not initialized")
        return PreparedReviewSource(
            source_mode=ReviewSourceMode.FIXED_LOCAL,
            selected_papers=request.selected_papers,
            corpus_manifest=self.prepared.corpus_manifest,
            chunks=self.prepared.chunks,
            chunks_path=self.prepared.chunks_path,
            index_root=self.prepared.index_root,
            existing_analysis_runs=tuple(self.runs),
            persist_analysis_run=self.runs.append,
        )


def _service(
    adapter: ArxivReviewSourceAdapter,
) -> tuple[ReviewGenerationService, _FixedAdapter, _Operations]:
    fixed = _FixedAdapter()
    operations = _Operations()
    service = ReviewGenerationService(
        {ReviewSourceMode.FIXED_LOCAL: fixed, ReviewSourceMode.ARXIV: adapter},
        index_builder=operations.build_index,
        analysis_executor=operations.analyze,
    )
    return service, fixed, operations


def test_search_is_explicit_and_passive_reuse_never_calls_backend() -> None:
    workspace = new_workspace_state()
    calls: list[tuple[str, int]] = []

    def backend(request: LiteratureSearchRequest) -> LiteratureSearchResult:
        calls.append((request.topic, request.result_limit))
        return _search_result(topic=request.topic, result_limit=request.result_limit)

    assert workspace["topic_workflow"]["search"] is None
    result = search_topic(
        workspace,
        topic=f"  {TOPIC}  ",
        result_limit=10,
        search_service=backend,
    )
    assert calls == [(TOPIC, 10)]
    assert retained_topic_search(workspace) is result
    assert retained_topic_search(workspace) is result
    assert calls == [(TOPIC, 10)]


def test_generate_builds_from_retained_authority_without_silent_search() -> None:
    result = _search_result()
    workspace = _workspace(result)

    class CaptureService:
        def __init__(self) -> None:
            self.requests: list[GenerateReviewRequest] = []
            self.search_result = result

        def source_adapter(self, source_mode: Any) -> Any:
            assert ReviewSourceMode(source_mode) is ReviewSourceMode.ARXIV
            return self

        def generate(self, request: GenerateReviewRequest, **kwargs: Any) -> GenerateReviewRequest:
            del kwargs
            self.requests.append(request)
            return request

    service = CaptureService()
    generated = generate_arxiv_review(
        workspace,
        service=service,  # type: ignore[arg-type]
        index_policy=_index_policy(),
        analysis_policy=_analysis_policy(),
        dimensions=("Method",),
    )
    assert generated is service.requests[0]
    assert generated.source_mode is ReviewSourceMode.ARXIV
    assert retained_topic_search(workspace) is result


def test_generate_rejects_service_bound_to_a_different_exact_search_result(
    tmp_path: Path,
) -> None:
    retained = _search_result()
    request = LiteratureSearchRequest.create(topic=TOPIC, result_limit=10)
    different = search_literature(
        request,
        search_backend=lambda *_: [
            _metadata(PAPER_ONE, 2018, title="Different retained metadata"),
            _metadata(PAPER_TWO, 2020),
            _metadata(PAPER_THREE, 2023),
        ],
    )
    adapter = _adapter(different, tmp_path)
    service, _, operations = _service(adapter)
    with pytest.raises(ArxivReviewError) as captured:
        generate_arxiv_review(
            _workspace(retained),
            service=service,
            index_policy=_index_policy(),
            analysis_policy=_analysis_policy(),
            dimensions=("Method",),
            client=object(),
        )
    assert captured.value.code == "stale_search_result"
    assert adapter.last_plan is None
    assert operations.index_calls == []
    assert operations.analysis_calls == []


@pytest.mark.parametrize(("field", "value"), [("query", "changed"), ("result_limit", 9)])
def test_changed_search_controls_invalidate_retained_authority(field: str, value: Any) -> None:
    workspace = _workspace(_search_result())
    workspace["topic_workflow"][field] = value
    with pytest.raises(ArxivReviewError) as captured:
        build_arxiv_review_request(
            workspace,
            index_policy=_index_policy(),
            analysis_policy=_analysis_policy(),
        )
    assert captured.value.code == "stale_search_result"


def test_missing_or_substituted_runtime_search_authority_fails_closed() -> None:
    result = _search_result()
    workspace = _workspace(result)
    runtime_cache.clear_topic_resource_cache()
    with pytest.raises(ArxivReviewError) as missing:
        retained_topic_search(workspace)
    assert missing.value.code == "search_authority_missing"

    runtime_cache.cache_topic_resource("search", result.result_id, result)
    workspace["topic_workflow"]["search"] = deepcopy(result.to_dict())
    workspace["topic_workflow"]["search"]["papers"][0]["title"] = "Substituted"
    with pytest.raises(ArxivReviewError) as stale:
        retained_topic_search(workspace)
    assert stale.value.code == "stale_search_result"


@pytest.mark.parametrize(
    ("raised", "status", "code"),
    [
        (ConnectionError("offline"), SearchStatus.UNAVAILABLE, "search_unavailable"),
        (RuntimeError("private"), SearchStatus.FAILED, "search_failed"),
    ],
)
def test_unavailable_and_failed_searches_translate_to_safe_errors(
    raised: Exception,
    status: SearchStatus,
    code: str,
) -> None:
    workspace = new_workspace_state()

    def backend(request: LiteratureSearchRequest) -> LiteratureSearchResult:
        return search_literature(request, search_backend=lambda *_: (_ for _ in ()).throw(raised))

    result = search_topic(
        workspace,
        topic=TOPIC,
        result_limit=10,
        search_service=backend,
    )
    assert result.status is status
    with pytest.raises(ArxivReviewError) as captured:
        retained_topic_search(workspace)
    assert captured.value.code == code
    assert "private" not in str(captured.value)


def test_no_results_remains_distinct_at_review_authority_boundary() -> None:
    workspace = new_workspace_state()

    def backend(request: LiteratureSearchRequest) -> LiteratureSearchResult:
        return search_literature(request, search_backend=lambda *_: [])

    result = search_topic(
        workspace,
        topic=TOPIC,
        result_limit=10,
        search_service=backend,
    )

    assert result.status is SearchStatus.NO_RESULTS
    with pytest.raises(ArxivReviewError) as captured:
        retained_topic_search(workspace)
    assert captured.value.code == "no_search_results"


def test_partial_result_preserves_discovery_duplicate_and_conflict_authority() -> None:
    result = _partial_search_result()
    assert result.status is SearchStatus.PARTIAL
    assert result.duplicate_paper_ids == (PAPER_ONE,)
    assert result.conflicting_paper_ids == (PAPER_THREE,)
    assert result.excluded_result_count == 1
    request = build_arxiv_review_request(
        _workspace(result),
        index_policy=_index_policy(),
        analysis_policy=_analysis_policy(),
    )
    assert {paper.paper_id for paper in request.selected_papers} == {PAPER_ONE, PAPER_TWO}


def test_at_least_two_unique_known_papers_are_required() -> None:
    result = _search_result()
    for selected, code in [
        ([PAPER_ONE], "fewer_than_two_selected_papers"),
        ([PAPER_ONE, PAPER_ONE], "duplicate_selected_papers"),
        ([PAPER_ONE, "9999.99999v1"], "selected_paper_absent"),
    ]:
        workspace = _workspace(result)
        workspace["topic_workflow"]["selected_paper_ids"] = selected
        with pytest.raises(ArxivReviewError) as captured:
            build_arxiv_review_request(
                workspace,
                index_policy=_index_policy(),
                analysis_policy=_analysis_policy(),
            )
        assert captured.value.code == code


def test_exact_source_version_and_source_mode_fail_closed() -> None:
    result = _search_result()
    mismatched = GenerateReviewRequest.create(
        source_mode="arxiv",
        topic=TOPIC,
        selected_papers=(
            SelectedPaperIdentity.create(paper_id=PAPER_ONE, source_version="v2"),
            SelectedPaperIdentity.create(paper_id=PAPER_TWO, source_version="v1"),
        ),
        dimensions=("Method",),
        index_policy=_index_policy(),
        analysis_policy=_analysis_policy(),
    )
    with pytest.raises(ArxivReviewError) as version:
        validate_arxiv_review_authority(mismatched, result)
    assert version.value.code == "selected_source_version_mismatch"

    fixed = _request(result, source_mode="fixed_local")
    with pytest.raises(ArxivReviewError) as source:
        validate_arxiv_review_authority(fixed, result)
    assert source.value.code == "source_mode_mismatch"


def test_request_identity_normalizes_topic_order_and_selection_changes() -> None:
    result = _search_result(topic=f"  {TOPIC}  ")
    first = build_arxiv_review_request(
        _workspace(result, (PAPER_ONE, PAPER_TWO)),
        index_policy=_index_policy(),
        analysis_policy=_analysis_policy(),
    )
    reordered = build_arxiv_review_request(
        _workspace(result, (PAPER_TWO, PAPER_ONE)),
        index_policy=_index_policy(),
        analysis_policy=_analysis_policy(),
    )
    changed = build_arxiv_review_request(
        _workspace(result, (PAPER_ONE, PAPER_THREE)),
        index_policy=_index_policy(),
        analysis_policy=_analysis_policy(),
    )
    assert first.source_mode.value == "arxiv"
    assert first.topic == TOPIC
    assert first.request_id == reordered.request_id
    assert first.request_id != changed.request_id
    assert tuple(paper.paper_id for paper in first.selected_papers) == (PAPER_ONE, PAPER_TWO)


def test_default_dimensions_and_canonical_subsets_remain_supported() -> None:
    workspace = _workspace(_search_result())
    all_dimensions = build_arxiv_review_request(
        workspace,
        index_policy=_index_policy(),
        analysis_policy=_analysis_policy(),
    )
    subset = build_arxiv_review_request(
        workspace,
        index_policy=_index_policy(),
        analysis_policy=_analysis_policy(),
        dimensions=("Results", "Problem", "Method"),
    )
    assert all_dimensions.dimensions == CANONICAL_DIMENSIONS
    assert subset.dimensions == ("Problem", "Method", "Results")


def test_generate_constructs_confirms_and_prepares_one_exact_plan(tmp_path: Path) -> None:
    result = _search_result()
    downloader = _OfflineDownloader()
    adapter = _adapter(result, tmp_path, downloader=downloader)
    prepared = adapter.prepare(_request(result))
    assert adapter.last_plan is not None
    assert adapter.last_preparation_result is not None
    assert adapter.last_preparation_result.plan_id == adapter.last_plan.plan_id
    assert adapter.last_plan.selected_paper_ids == (PAPER_ONE, PAPER_TWO)
    assert {paper["paper_id"] for paper in prepared.corpus_manifest.papers} == {
        PAPER_ONE,
        PAPER_TWO,
    }
    assert {chunk["paper_id"] for chunk in prepared.chunks} == {PAPER_ONE, PAPER_TWO}


def test_cache_inspection_reuses_valid_pdf_and_acquires_only_missing(tmp_path: Path) -> None:
    result = _search_result()
    _write_pdf(tmp_path / "pdf-cache" / f"{PAPER_ONE}.pdf")
    downloader = _OfflineDownloader()
    adapter = _adapter(result, tmp_path, downloader=downloader)
    adapter.prepare(_request(result))
    assert downloader.calls == [
        (PAPER_ONE, ExpectedAcquisitionAction.CACHE_REUSE),
        (PAPER_TWO, ExpectedAcquisitionAction.DOWNLOAD),
    ]
    records = adapter.last_preparation_result.paper_records
    assert records[0].final_state is PaperPreparationState.CHUNKED
    assert PaperPreparationState.CACHED in records[0].states


def test_exact_finalized_corpus_is_reused_without_parsing(tmp_path: Path) -> None:
    result = _search_result()
    first = _adapter(result, tmp_path)
    initial = first.prepare(_request(result))
    parser = _Parser()
    downloader = _OfflineDownloader()
    second = _adapter(result, tmp_path, downloader=downloader, parser=parser)
    reused = second.prepare(_request(result))
    assert second.last_preparation_result.status.value == "reused"
    assert reused.corpus_manifest.corpus_id == initial.corpus_manifest.corpus_id
    assert parser.calls == []
    assert downloader.calls == []


def test_malformed_finalized_artifact_fails_closed_and_file_presence_is_not_reuse(
    tmp_path: Path,
) -> None:
    result = _search_result()
    first = _adapter(result, tmp_path)
    prepared = first.prepare(_request(result))
    manifest_path = tmp_path / "corpora" / prepared.corpus_manifest.corpus_id / "manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    (tmp_path / "indexes" / "unvalidated-index").mkdir(parents=True)

    second = _adapter(result, tmp_path)
    with pytest.raises(ArxivReviewError) as captured:
        second.prepare(_request(result))
    assert captured.value.code == "finalized_corpus_invalid"
    assert "tmp" not in str(captured.value)
    assert second.last_preparation_result.status.value == "failed"


def test_different_selection_changes_corpus_and_corpus_scoped_index_identity(
    tmp_path: Path,
) -> None:
    result = _search_result()
    adapter = _adapter(result, tmp_path)
    first = adapter.prepare(_request(result, (PAPER_ONE, PAPER_TWO)))
    second = adapter.prepare(_request(result, (PAPER_ONE, PAPER_THREE)))
    assert first.corpus_manifest.corpus_id != second.corpus_manifest.corpus_id
    assert first.index_root != second.index_root
    assert first.index_root.name == first.corpus_manifest.corpus_id
    assert second.index_root.name == second.corpus_manifest.corpus_id
    policy = _index_policy()
    config = IndexBuildConfig(
        provider=policy.provider,
        model=policy.model,
        revision=policy.revision,
        dimension=policy.dimension,
        normalized=policy.normalized,
        index_type=policy.index_type,
        metadata_schema_version=policy.metadata_schema_version,
    )
    operations = _Operations()
    first_index = operations.build_index(
        corpus_manifest=first.corpus_manifest,
        chunks=list(first.chunks),
        config=config,
    )
    second_index = operations.build_index(
        corpus_manifest=second.corpus_manifest,
        chunks=list(second.chunks),
        config=config,
    )
    assert first_index.manifest.index_id != second_index.manifest.index_id


def test_one_failed_selected_paper_prevents_index_analysis_and_silent_shrink(
    tmp_path: Path,
) -> None:
    result = _search_result()
    downloader = _OfflineDownloader({PAPER_THREE})
    adapter = _adapter(result, tmp_path, downloader=downloader)
    service, _, operations = _service(adapter)
    request = _request(result, (PAPER_ONE, PAPER_TWO, PAPER_THREE))
    with pytest.raises(ArxivReviewError) as captured:
        service.generate(request, client=object())
    assert captured.value.code == "download_failed"
    assert set(record.paper_id for record in captured.value.paper_records) == {
        PAPER_ONE,
        PAPER_TWO,
        PAPER_THREE,
    }
    assert PAPER_THREE not in str(captured.value)
    assert operations.index_calls == []
    assert operations.analysis_calls == []


@pytest.mark.parametrize(
    "failure", ["invalid_pdf", "scanned_unsupported", "parse_failed", "chunk_failed"]
)
def test_selected_pdf_parse_and_chunk_failures_are_safe_and_stop_operations(
    tmp_path: Path,
    failure: str,
) -> None:
    result = _search_result()
    root = tmp_path / failure
    downloader: Any = _OfflineDownloader()
    parser: Any = _Parser()
    chunker: Any = _chunker

    if failure == "invalid_pdf":

        class InvalidDownloader(_OfflineDownloader):
            def __call__(self, paper: Any, cache_dir: Path, action: Any) -> Any:
                if paper.paper_id == PAPER_ONE:
                    path = cache_dir / f"{paper.paper_id}.pdf"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"not-a-pdf" * 1200)
                    return DownloadArtifact(path, PaperPreparationState.DOWNLOADED)
                return super().__call__(paper, cache_dir, action)

        downloader = InvalidDownloader()
    elif failure == "scanned_unsupported":

        def parser(path: str) -> Any:
            if Path(path).stem == PAPER_ONE:
                return {"full_text": "", "is_scanned": True, "char_count": 0}
            return _Parser()(path)

    elif failure == "parse_failed":

        def parser(path: str) -> Any:
            return None if Path(path).stem == PAPER_ONE else _Parser()(path)

    else:

        def chunker(parsed: Any, metadata: Any, chunk_size: int, overlap: int) -> Any:
            if metadata["paper_id"] == PAPER_ONE:
                return []
            return _chunker(parsed, metadata, chunk_size, overlap)

    adapter = _adapter(
        result,
        root,
        downloader=downloader,
        parser=parser,
        chunker=chunker,
    )
    service, _, operations = _service(adapter)
    with pytest.raises(ArxivReviewError) as captured:
        service.generate(_request(result), client=object())
    assert captured.value.code == failure
    assert captured.value.to_public_dict().keys() == {"code", "message"}
    assert str(root) not in str(captured.value)
    assert any(record.error_code == failure for record in captured.value.paper_records)
    assert operations.index_calls == []
    assert operations.analysis_calls == []


def test_explicit_retry_reuses_successful_cache_then_acquires_failed_paper(
    tmp_path: Path,
) -> None:
    result = _search_result()
    downloader = _OfflineDownloader({PAPER_THREE})
    adapter = _adapter(result, tmp_path, downloader=downloader)
    request = _request(result, (PAPER_ONE, PAPER_TWO, PAPER_THREE))
    with pytest.raises(ArxivReviewError):
        adapter.prepare(request)
    first_call_count = len(downloader.calls)
    assert get_cached_path(PAPER_ONE, str(tmp_path / "pdf-cache")) is not None
    assert get_cached_path(PAPER_TWO, str(tmp_path / "pdf-cache")) is not None

    retained_topic_search(_workspace(result, (PAPER_ONE, PAPER_TWO, PAPER_THREE)))
    assert len(downloader.calls) == first_call_count
    downloader.fail_ids.clear()
    prepared = adapter.prepare(request)
    retry_calls = downloader.calls[first_call_count:]
    assert retry_calls == [
        (PAPER_ONE, ExpectedAcquisitionAction.CACHE_REUSE),
        (PAPER_TWO, ExpectedAcquisitionAction.CACHE_REUSE),
        (PAPER_THREE, ExpectedAcquisitionAction.DOWNLOAD),
    ]
    assert {paper["paper_id"] for paper in prepared.corpus_manifest.papers} == {
        PAPER_ONE,
        PAPER_TWO,
        PAPER_THREE,
    }
    assert len(adapter.preparation_history) == 2


def test_successful_arxiv_generation_uses_unified_result_and_exact_index_chunks(
    tmp_path: Path,
) -> None:
    result = _search_result()
    adapter = _adapter(result, tmp_path)
    service, _, operations = _service(adapter)
    generated = service.generate(_request(result), client=object())
    assert isinstance(generated, GenerateReviewResult)
    assert generated.request.source_mode is ReviewSourceMode.ARXIV
    assert generated.request.selected_papers == _request(result).selected_papers
    assert {chunk["paper_id"] for chunk in operations.index_calls[0]["chunks"]} == {
        PAPER_ONE,
        PAPER_TWO,
    }
    assert operations.analysis_calls == ["Method"]


def test_explicit_topic_generate_invokes_the_unified_service_end_to_end(tmp_path: Path) -> None:
    result = _search_result()
    adapter = _adapter(result, tmp_path)
    service, _, operations = _service(adapter)
    generated = generate_arxiv_review(
        _workspace(result),
        service=service,
        index_policy=_index_policy(),
        analysis_policy=_analysis_policy(),
        dimensions=("Method",),
        client=object(),
    )
    assert isinstance(generated, GenerateReviewResult)
    assert generated.request.source_mode is ReviewSourceMode.ARXIV
    assert len(operations.index_calls) == 1
    assert operations.analysis_calls == ["Method"]


def test_arxiv_and_fixed_local_share_result_contract_and_authoritative_outputs(
    tmp_path: Path,
) -> None:
    result = _search_result()
    adapter = _adapter(result, tmp_path)
    service, fixed, _ = _service(adapter)
    arxiv_request = _request(result, dimensions=("Results", "Method"))
    arxiv = service.generate(arxiv_request, client=object())
    fixed.prepared = adapter.prepare(arxiv_request)
    fixed_request = GenerateReviewRequest.create(
        source_mode="fixed_local",
        topic=TOPIC,
        selected_papers=arxiv_request.selected_papers,
        dimensions=("Results", "Method"),
        index_policy=_index_policy(),
        analysis_policy=_analysis_policy(),
    )
    fixed_result = service.generate(fixed_request, client=object())

    assert arxiv.to_dict().keys() == fixed_result.to_dict().keys()
    validate_workspace_export(arxiv.workspace_export)
    export = workspace_export_to_dict(arxiv.workspace_export)
    selected_run_ids = {item["run_id"] for item in export["literature_matrix"]["selected_run_ids"]}
    assert selected_run_ids == {run.run_id for run in arxiv.analysis_runs}
    assert render_literature_review(arxiv.workspace_export) == arxiv.literature_review


def test_compatible_completed_analysis_run_is_reused(tmp_path: Path) -> None:
    result = _search_result()
    adapter = _adapter(result, tmp_path)
    service, _, operations = _service(adapter)
    request = _request(result)
    first = service.generate(request, client=object())
    second = service.generate(request, client=object())
    assert operations.analysis_calls == ["Method"]
    assert first.analysis_runs == second.analysis_runs
    assert second.dimension_outcomes[0].reused is True


def test_external_persistence_callback_keeps_new_run_available_for_reuse(tmp_path: Path) -> None:
    result = _search_result()
    externally_persisted: list[AnalysisRun] = []
    adapter = _adapter(
        result,
        tmp_path,
        persist_analysis_run=externally_persisted.append,
    )
    service, _, operations = _service(adapter)
    request = _request(result)

    first = service.generate(request, client=object())
    second = service.generate(request, client=object())

    assert externally_persisted == list(first.analysis_runs)
    assert adapter.existing_analysis_runs == first.analysis_runs
    assert second.analysis_runs == first.analysis_runs
    assert second.dimension_outcomes[0].reused is True
    assert operations.analysis_calls == ["Method"]


def test_selection_changes_scope_retained_runs_and_switching_back_reuses(
    tmp_path: Path,
) -> None:
    result = _search_result()
    adapter = _adapter(result, tmp_path)
    service, _, operations = _service(adapter)
    request_a = _request(result, (PAPER_ONE, PAPER_TWO))
    request_b = _request(result, (PAPER_ONE, PAPER_THREE))

    first_a = service.generate(request_a, client=object())
    first_b = service.generate(request_b, client=object())
    second_a = service.generate(request_a, client=object())

    run_a = first_a.analysis_runs[0]
    run_b = first_b.analysis_runs[0]
    assert operations.analysis_calls == ["Method", "Method"]
    assert run_a.corpus_id != run_b.corpus_id
    assert first_b.dimension_outcomes[0].reused is False
    assert second_a.dimension_outcomes[0].reused is True
    assert second_a.analysis_runs == (run_a,)
    assert adapter.existing_analysis_runs == (run_a, run_b)
    assert adapter.prepare(request_a).existing_analysis_runs == (run_a,)
    assert adapter.prepare(request_b).existing_analysis_runs == (run_b,)


def test_index_policy_changes_scope_retained_runs_and_switching_back_reuses(
    tmp_path: Path,
) -> None:
    result = _search_result()
    adapter = _adapter(result, tmp_path)
    service, _, operations = _service(adapter)
    policy_a = _index_policy(model="offline-arxiv-index-a")
    policy_b = _index_policy(model="offline-arxiv-index-b")
    request_a = _request(result, index_policy=policy_a)
    request_b = _request(result, index_policy=policy_b)

    first_a = service.generate(request_a, client=object())
    first_b = service.generate(request_b, client=object())
    second_a = service.generate(request_a, client=object())

    run_a = first_a.analysis_runs[0]
    run_b = first_b.analysis_runs[0]
    assert operations.analysis_calls == ["Method", "Method"]
    assert run_a.corpus_id == run_b.corpus_id
    assert run_a.index_id != run_b.index_id
    assert first_b.dimension_outcomes[0].reused is False
    assert second_a.dimension_outcomes[0].reused is True
    assert second_a.analysis_runs == (run_a,)
    assert adapter.existing_analysis_runs == (run_a, run_b)
    assert adapter.prepare(request_a).existing_analysis_runs == (run_a,)
    assert adapter.prepare(request_b).existing_analysis_runs == (run_b,)


def test_mixed_external_runs_are_scoped_without_mutation(tmp_path: Path) -> None:
    result = _search_result()
    source = _adapter(result, tmp_path / "source")
    service, _, _ = _service(source)
    request_a = _request(result, (PAPER_ONE, PAPER_TWO))
    request_b = _request(result, (PAPER_ONE, PAPER_THREE))
    other_policy = _request(
        result,
        (PAPER_ONE, PAPER_TWO),
        index_policy=_index_policy(model="other-index-policy"),
    )
    matching = service.generate(request_a, client=object()).analysis_runs[0]
    other_corpus = service.generate(request_b, client=object()).analysis_runs[0]
    other_index = service.generate(other_policy, client=object()).analysis_runs[0]
    external = [other_corpus, matching, other_index]
    original = tuple(external)

    adapter = _adapter(
        result,
        tmp_path / "scoped",
        existing_analysis_runs=external,
    )
    prepared = adapter.prepare(request_a)

    assert prepared.existing_analysis_runs == (matching,)
    assert tuple(external) == original
    assert adapter.existing_analysis_runs == original


def test_duplicate_compatible_run_ids_remain_strictly_rejected(tmp_path: Path) -> None:
    result = _search_result()
    request = _request(result)
    source = _adapter(result, tmp_path / "source")
    source_service, _, _ = _service(source)
    run = source_service.generate(request, client=object()).analysis_runs[0]
    adapter = _adapter(
        result,
        tmp_path / "duplicate",
        existing_analysis_runs=(run, run),
    )
    service, _, operations = _service(adapter)

    with pytest.raises(ValueError, match="duplicate run IDs"):
        service.generate(request, client=object())

    assert adapter.prepare(request).existing_analysis_runs == (run, run)
    assert operations.analysis_calls == []


def test_failed_preparation_preserves_prior_compatible_reuse(tmp_path: Path) -> None:
    result = _search_result()
    downloader = _OfflineDownloader()
    adapter = _adapter(result, tmp_path, downloader=downloader)
    service, _, operations = _service(adapter)
    request_a = _request(result, (PAPER_ONE, PAPER_TWO))
    failing_request = _request(result, (PAPER_ONE, PAPER_THREE))
    first = service.generate(request_a, client=object())
    retained_before_failure = adapter.existing_analysis_runs
    downloader.fail_ids.add(PAPER_THREE)

    with pytest.raises(ArxivReviewError, match="unavailable"):
        service.generate(failing_request, client=object())

    second = service.generate(request_a, client=object())
    assert adapter.existing_analysis_runs == retained_before_failure
    assert adapter.existing_analysis_runs == first.analysis_runs
    assert operations.analysis_calls == ["Method"]
    assert second.analysis_runs == first.analysis_runs
    assert second.dimension_outcomes[0].reused is True


def test_expected_index_identity_is_pure_and_matches_manifest_lifecycle(tmp_path: Path) -> None:
    result = _search_result()
    request = _request(result)
    adapter = _adapter(result, tmp_path)
    prepared = adapter.prepare(request)
    config = _index_config(request.index_policy)
    expected = compute_index_id(
        corpus_id=prepared.corpus_manifest.corpus_id,
        config=config,
    )
    operations = _Operations()
    handle = operations.build_index(
        corpus_manifest=prepared.corpus_manifest,
        chunks=list(prepared.chunks),
        config=config,
    )

    assert expected == handle.manifest.index_id
    assert adapter.prepare(request).existing_analysis_runs == ()
    assert operations.analysis_calls == []


def test_unselected_search_result_cannot_leak_into_any_result_surface(tmp_path: Path) -> None:
    result = _search_result()
    adapter = _adapter(result, tmp_path)
    service, _, operations = _service(adapter)
    generated = service.generate(_request(result), client=object())
    serialized = generated.to_json()
    assert PAPER_THREE not in serialized
    assert PAPER_THREE not in json.dumps(operations.index_calls[0]["chunks"])
    assert PAPER_THREE not in generated.literature_review
    assert PAPER_THREE not in json.dumps(workspace_export_to_dict(generated.workspace_export))


def test_public_progress_exposes_only_accepted_high_level_stages(tmp_path: Path) -> None:
    result = _search_result()
    adapter = _adapter(result, tmp_path)
    service, _, _ = _service(adapter)
    events: list[Any] = []
    service.generate(_request(result), client=object(), progress_callback=events.append)
    assert {event.stage.value for event in events} == {
        "preparation",
        "indexing",
        "analysis",
        "matrix",
        "review_rendering",
    }
    serialized = json.dumps([event.to_dict() for event in events])
    assert "plan_id" not in serialized
    assert str(tmp_path) not in serialized


def test_modern_and_legacy_versioned_arxiv_ids_survive_all_preparation_identities(
    tmp_path: Path,
) -> None:
    result = _search_result((PAPER_ONE, LEGACY_PAPER))
    request = _request(result, (PAPER_ONE, LEGACY_PAPER))
    adapter = _adapter(result, tmp_path)
    prepared = adapter.prepare(request)
    assert {paper.paper_id for paper in request.selected_papers} == {PAPER_ONE, LEGACY_PAPER}
    assert {paper["paper_id"] for paper in prepared.corpus_manifest.papers} == {
        PAPER_ONE,
        LEGACY_PAPER,
    }
    assert {chunk["paper_id"] for chunk in prepared.chunks} == {PAPER_ONE, LEGACY_PAPER}
    assert adapter.last_plan.selected_paper_ids == tuple(
        paper.paper_id for paper in request.selected_papers
    )


def test_portable_topic_state_contains_no_runtime_handles_or_local_paths(tmp_path: Path) -> None:
    result = _search_result()
    workspace = _workspace(result)
    select_papers(workspace, (PAPER_ONE, PAPER_TWO))
    build_arxiv_review_request(
        workspace,
        index_policy=_index_policy(),
        analysis_policy=_analysis_policy(),
    )
    validate_workspace_state(workspace)
    serialized = json.dumps(workspace, sort_keys=True)
    assert str(tmp_path) not in serialized
    assert "ArxivReviewSourceAdapter" not in serialized
    assert "ReviewGenerationService" not in serialized
    assert "local_pdf_path" not in serialized


def test_application_package_exports_are_lazy_and_additive() -> None:
    import src.application as application

    assert application.ArxivReviewError is ArxivReviewError
    assert application.ArxivReviewSourceAdapter is ArxivReviewSourceAdapter
    assert "ArxivReviewSourceAdapter" in application.__all__


def test_import_construction_selection_validation_and_passive_inspection_are_inert() -> None:
    script = r"""
import socket
from pathlib import Path
from app.components.workspace import new_workspace_state
from app.runtime_cache import cache_topic_resource, clear_topic_resource_cache
from app.topic_workflow import build_arxiv_review_request, retained_topic_search, select_papers
from src.application.arxiv_review import ArxivReviewSourceAdapter, _compatible_analysis_runs
from src.application.discovery import LiteratureSearchRequest, search_literature
from src.application.index_manifest import IndexBuildConfig, compute_index_id
from src.application.models import (ReviewAnalysisPolicy, ReviewIndexPolicy,
    ReviewModelIdentity, ReviewPromptHashes)

def row(paper_id, year):
    return {'id': paper_id, 'title': paper_id, 'authors': ['Offline'], 'year': year,
        'abstract': 'offline', 'categories': ['cs.IR'],
        'source_url': f'https://arxiv.org/abs/{paper_id}',
        'pdf_url': f'https://arxiv.org/pdf/{paper_id}.pdf'}

request = LiteratureSearchRequest.create(topic='passive safety', result_limit=2)
result = search_literature(request, search_backend=lambda *_:
    [row('1809.04281v3', 2018), row('2002.00741v1', 2020)])

def forbidden(*args, **kwargs):
    raise AssertionError('passive operational boundary invoked')

socket.socket = forbidden
socket.create_connection = forbidden
socket.getaddrinfo = forbidden
import src.ingestion.arxiv_search as arxiv_search
import src.ingestion.pdf_downloader as downloader
import src.ingestion.pdf_parser as parser
import src.indexing.chunker as chunker
import src.application.index_service as index_service
import src.application.orchestrator as orchestrator
arxiv_search.search_papers = forbidden
downloader.download_pdfs = forbidden
downloader.get_cached_path = forbidden
parser.parse_pdf = forbidden
chunker.chunk_text = forbidden
index_service.build_or_load_index = forbidden
orchestrator.analyze = forbidden

clear_topic_resource_cache()
workspace = new_workspace_state()
cache_topic_resource('search', result.result_id, result)
workspace['topic_workflow'].update({'query': request.topic, 'result_limit': 2,
    'search': result.to_dict(), 'selected_paper_ids': []})
select_papers(workspace, ['1809.04281v3', '2002.00741v1'])
model = ReviewModelIdentity('offline', 'v1')
prompts = ReviewPromptHashes('d'*64, 'e'*64, 'f'*64)
index = ReviewIndexPolicy.create(provider='offline', model='offline', revision='v1',
    dimension=4, normalized=True, index_type='IndexFlatIP', metadata_schema_version=1)
analysis = ReviewAnalysisPolicy.create(software_commit='610891a', top_k=2, search_k=2,
    retrieval_policy_version='r', extraction_policy_version='e',
    synthesis_policy_version='s', client_policy_id='c'*64,
    haiku_model=model, sonnet_model=model, prompt_hashes=prompts)
assert retained_topic_search(workspace) is result
generated = build_arxiv_review_request(workspace, index_policy=index, analysis_policy=analysis)
adapter = ArxivReviewSourceAdapter(result, workspace_root=Path('never-used'))
config = IndexBuildConfig(provider='offline', model='offline', revision='v1', dimension=4,
    normalized=True, index_type='IndexFlatIP', metadata_schema_version=1)
assert len(compute_index_id(corpus_id='a'*64, config=config)) == 64
assert _compatible_analysis_runs((), corpus_id='a'*64, index_id='b'*64) == ()
assert generated.source_mode.value == 'arxiv'
assert adapter.last_plan is None and adapter.last_preparation_result is None
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert completed.returncode == 0, completed.stderr
