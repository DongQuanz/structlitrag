"""Offline contract and composition tests for unified review generation."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from src.application import (
    ANALYSIS_RUN_SCHEMA_VERSION,
    CORPUS_MANIFEST_SCHEMA_VERSION,
    WORKSPACE_SCHEMA_VERSION,
    AnalysisRun,
    ApplicationErrorRecord,
    GenerateReviewRequest,
    GenerateReviewResult,
    ReviewAnalysisPolicy,
    ReviewIndexPolicy,
    ReviewModelIdentity,
    ReviewPromptHashes,
    ReviewSourceMode,
    ReviewStatus,
    SelectedPaperIdentity,
    build_corpus_manifest,
)
from src.application.errors import ProviderCallError
from src.application.index_manifest import IndexBuildConfig, IndexManifest
from src.application.index_service import IndexHandle, IndexLifecycleState, IndexLifecycleStatus
from src.application.orchestrator import DuplicateAnalysisError
from src.application.review_generation import (
    GenerateReviewProgressEvent,
    PreparedReviewSource,
    ReviewGenerationService,
    generate_review,
)
from src.dimensions import CANONICAL_DIMENSIONS
from src.output import (
    render_literature_review,
    validate_workspace_export,
    workspace_export_to_dict,
)

FIXTURES = Path(__file__).parent / "fixtures" / "application"
SOFTWARE_COMMIT = "12047caff30e7fdeaf73542813db98a634e0fa2c"
CLIENT_POLICY_ID = "c" * 64
PROMPT_HASHES = ReviewPromptHashes("d" * 64, "e" * 64, "f" * 64)
HAIKU_MODEL = ReviewModelIdentity("claude-haiku-test", "2026-01-01")
SONNET_MODEL = ReviewModelIdentity("claude-sonnet-test", "2026-01-02")
TOPIC = "deterministic attention"
PAPER_IDENTITIES = (
    SelectedPaperIdentity.create(paper_id="1809.04281v3", source_version="v3"),
    SelectedPaperIdentity.create(paper_id="2002.00741v1", source_version="v1"),
)


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def _chunks() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "1809.04281v3:0001",
            "paper_id": "1809.04281v3",
            "title": "Synthetic Attention Study",
            "authors": ["A. Smith"],
            "year": 2018,
            "chunk_index": 0,
            "total_chunks": 1,
            "text": "Synthetic evidence about an explicit attention mechanism.",
            "token_count": 8,
            "char_offset": 0,
        },
        {
            "chunk_id": "2002.00741v1:0001",
            "paper_id": "2002.00741v1",
            "title": "Synthetic Temporal Study",
            "authors": ["B. Lee"],
            "year": 2020,
            "chunk_index": 0,
            "total_chunks": 1,
            "text": "Synthetic evidence about a contextual temporal mechanism.",
            "token_count": 8,
            "char_offset": 0,
        },
    ]


def _corpus(chunks: list[dict[str, Any]], *, content_marker: str = "1") -> Any:
    return build_corpus_manifest(
        name="Unified review fixture",
        created_at="2026-08-01T09:00:00Z",
        papers=[
            {
                "paper_id": "1809.04281v3",
                "source": "synthetic-fixture",
                "source_version": "v3",
                "title": "Synthetic Attention Study",
                "authors": ["A. Smith"],
                "year": 2018,
                "acquisition_url": "https://arxiv.org/abs/1809.04281v3",
                "license_when_known": None,
                "rights_status": "synthetic-test-fixture",
                "pdf_sha256_when_local": None,
                "content_sha256": content_marker * 64,
            },
            {
                "paper_id": "2002.00741v1",
                "source": "synthetic-fixture",
                "source_version": "v1",
                "title": "Synthetic Temporal Study",
                "authors": ["B. Lee"],
                "year": 2020,
                "acquisition_url": "https://arxiv.org/abs/2002.00741v1",
                "license_when_known": None,
                "rights_status": "synthetic-test-fixture",
                "pdf_sha256_when_local": None,
                "content_sha256": "2" * 64,
            },
        ],
        parser={
            "implementation_version": "fixture-parser-v1",
            "config": {"layout": "synthetic"},
        },
        chunking={
            "implementation_version": "fixture-chunker-v1",
            "tokenizer_id": "fixture-tokenizer-v1",
            "chunk_size": 128,
            "overlap": 16,
        },
        chunks=chunks,
        redistribution_policy="synthetic-test-fixture-only",
    )


def _index_policy(*, model: str = "fixture-embedding") -> ReviewIndexPolicy:
    return ReviewIndexPolicy.create(
        provider="deterministic-fixture",
        model=model,
        revision="v1",
        dimension=4,
        normalized=True,
        index_type="IndexFlatIP",
        metadata_schema_version=1,
    )


def _analysis_policy(*, top_k: int = 2) -> ReviewAnalysisPolicy:
    return ReviewAnalysisPolicy.create(
        software_commit=SOFTWARE_COMMIT,
        top_k=top_k,
        search_k=2,
        retrieval_policy_version="dimension-retrieval-v1",
        extraction_policy_version="haiku-extraction-v1",
        synthesis_policy_version="sonnet-synthesis-v1",
        client_policy_id=CLIENT_POLICY_ID,
        haiku_model=HAIKU_MODEL,
        sonnet_model=SONNET_MODEL,
        prompt_hashes=PROMPT_HASHES,
    )


def _request(
    source_mode: ReviewSourceMode | str = ReviewSourceMode.FIXED_LOCAL,
    *,
    dimensions: tuple[str, ...] | None = ("Method",),
    papers: tuple[SelectedPaperIdentity, ...] = PAPER_IDENTITIES,
    index_policy: ReviewIndexPolicy | None = None,
    analysis_policy: ReviewAnalysisPolicy | None = None,
) -> GenerateReviewRequest:
    return GenerateReviewRequest.create(
        source_mode=source_mode,
        topic=f"  {TOPIC}  ",
        selected_papers=papers,
        dimensions=dimensions,
        index_policy=index_policy or _index_policy(),
        analysis_policy=analysis_policy or _analysis_policy(),
    )


def _index_manifest(corpus: Any, policy: ReviewIndexPolicy) -> IndexManifest:
    return IndexManifest.create(
        corpus=corpus,
        config=IndexBuildConfig(
            provider=policy.provider,
            model=policy.model,
            revision=policy.revision,
            dimension=policy.dimension,
            normalized=policy.normalized,
            index_type=policy.index_type,
            metadata_schema_version=policy.metadata_schema_version,
        ),
        created_at="2026-08-01T09:01:00Z",
        chunk_count=2,
        metadata_digest="5" * 64,
        index_sha256="6" * 64,
        metadata_sha256="7" * 64,
    )


def _result_for(dimension: str, status: str) -> dict[str, Any]:
    result = deepcopy(_fixture(status))
    result["topic"] = TOPIC
    result["dimension"] = dimension
    result["top_k"] = 2
    snapshot: list[dict[str, Any]] = []
    registry: list[dict[str, Any]] = []
    for rank, identity in enumerate(PAPER_IDENTITIES, start=1):
        summary = result["paper_summaries"].get(identity.paper_id)
        if not isinstance(summary, dict):
            continue
        chunk_id = f"{identity.paper_id}:0001"
        retrieval_ref = f"retrieval:{rank:04d}:{chunk_id}"
        grounding_key = "Smith2018" if rank == 1 else "Lee2020"
        summary.update(
            {
                "paper_id": identity.paper_id,
                "provenance_status": "available",
                "grounding_key": grounding_key,
                "source_chunk_ids": [chunk_id],
                "retrieval_refs": [retrieval_ref],
            }
        )
        snapshot.append(
            {
                "retrieval_ref": retrieval_ref,
                "chunk_id": chunk_id,
                "paper_id": identity.paper_id,
                "score": 0.9 - rank / 10,
                "text_ref": f"chunk:{chunk_id}",
                "char_offset": rank * 10,
            }
        )
        registry.append(
            {
                "paper_id": identity.paper_id,
                "grounding_key": grounding_key,
                "render_number": rank,
            }
        )
    result["retrieval_snapshot"] = snapshot
    result["citation_registry"] = registry
    return result


@dataclass
class _SourceAdapter:
    mode: ReviewSourceMode
    corpus: Any
    chunks: list[dict[str, Any]]
    chunks_path: Path
    index_root: Path
    retained_runs: list[AnalysisRun]
    prepare_calls: int = 0
    returned_mode: ReviewSourceMode | None = None
    returned_papers: tuple[SelectedPaperIdentity, ...] | None = None

    def prepare(self, request: GenerateReviewRequest) -> PreparedReviewSource:
        self.prepare_calls += 1
        return PreparedReviewSource(
            source_mode=self.returned_mode or self.mode,
            selected_papers=self.returned_papers or request.selected_papers,
            corpus_manifest=self.corpus,
            chunks=tuple(self.chunks),
            chunks_path=self.chunks_path,
            index_root=self.index_root,
            existing_analysis_runs=tuple(self.retained_runs),
            persist_analysis_run=self.retained_runs.append,
        )


class _Operations:
    def __init__(
        self,
        handle: IndexHandle,
        *,
        statuses: dict[str, str] | None = None,
        raised_dimensions: set[str] | None = None,
        duplicate_dimension: str | None = None,
        provider_failure_dimension: str | None = None,
    ) -> None:
        self.handle = handle
        self.statuses = statuses or {}
        self.raised_dimensions = raised_dimensions or set()
        self.duplicate_dimension = duplicate_dimension
        self.provider_failure_dimension = provider_failure_dimension
        self.index_calls = 0
        self.analysis_calls: list[str] = []
        self._run_count = 0

    def build_index(self, **_: Any) -> IndexHandle:
        self.index_calls += 1
        return self.handle

    def analyze(self, request: Any, workspace: Any, _client: Any, **kwargs: Any) -> AnalysisRun:
        self.analysis_calls.append(request.dimension)
        logical_key = AnalysisRun.compute_logical_run_key(
            request_id=request.request_id,
            software_commit=workspace.software_commit,
            haiku_model=workspace.haiku_model,
            sonnet_model=workspace.sonnet_model,
            prompt_hashes=workspace.prompt_hashes,
            client_policy_id=workspace.client_policy_id,
        )
        if request.dimension == self.duplicate_dimension:
            workspace.reserve(logical_key)
            try:
                workspace.reserve(logical_key)
            finally:
                workspace.release(logical_key)
        if request.dimension == self.provider_failure_dimension:
            raise ProviderCallError(
                ApplicationErrorRecord(
                    stage="synthesis",
                    category="timeout",
                    code="provider_timeout",
                    retry_safe=True,
                    terminal=True,
                    retry_exhausted=True,
                    user_action="Retry when the provider connection is stable.",
                    provider_status_code=504,
                    provider_request_id="fixture-request-id",
                ),
                {"raw_provider_payload": "must-not-survive"},
                source_type="FixtureTimeout",
            )
        if request.dimension in self.raised_dimensions:
            raise RuntimeError("private fixture failure that must not enter the result")
        workspace.reserve(
            logical_key,
            completed_rerun_authorization=kwargs.get("completed_rerun_authorization"),
        )
        try:
            self._run_count += 1
            second = self._run_count
            started_at = f"2026-08-01T10:00:{second:02d}Z"
            result = _result_for(request.dimension, self.statuses.get(request.dimension, "success"))
            run_id = f"{logical_key[:12]}-20260801T1000{second:02d}Z-run{second:04d}"
            run = AnalysisRun.from_sprint2_result(
                result,
                corpus_id=request.corpus_id,
                index_id=request.index_id,
                software_commit=workspace.software_commit,
                started_at=started_at,
                completed_at=started_at,
                haiku_model=workspace.haiku_model,
                sonnet_model=workspace.sonnet_model,
                prompt_hashes=workspace.prompt_hashes,
                client_policy_id=workspace.client_policy_id,
                retrieval_policy_version=request.retrieval_policy_version,
                extraction_policy_version=request.extraction_policy_version,
                synthesis_policy_version=request.synthesis_policy_version,
                search_k=request.search_k,
                run_id=run_id,
            )
            workspace.persist(run)
            return run
        finally:
            workspace.release(logical_key)


@dataclass
class _Harness:
    service: ReviewGenerationService
    fixed: _SourceAdapter
    arxiv: _SourceAdapter
    operations: _Operations


def _harness(
    tmp_path: Path,
    *,
    statuses: dict[str, str] | None = None,
    raised_dimensions: set[str] | None = None,
    duplicate_dimension: str | None = None,
    provider_failure_dimension: str | None = None,
    corpus: Any = None,
    index_policy: ReviewIndexPolicy | None = None,
) -> _Harness:
    tmp_path.mkdir(parents=True, exist_ok=True)
    chunks = _chunks()
    manifest = corpus or _corpus(chunks)
    chunks_path = tmp_path / f"chunks-{manifest.corpus_id[:8]}.json"
    chunks_path.write_text(json.dumps(chunks, sort_keys=True), encoding="utf-8")
    policy = index_policy or _index_policy()
    index_manifest = _index_manifest(manifest, policy)
    handle = IndexHandle(
        manifest=index_manifest,
        status=IndexLifecycleStatus(
            state=IndexLifecycleState.COMPATIBLE,
            safe_action="reuse",
            reason="validated_fixture",
        ),
        generation="fixture-generation-v1",
        metadata=(),
        faiss_index=object(),
    )
    fixed = _SourceAdapter(
        ReviewSourceMode.FIXED_LOCAL,
        manifest,
        chunks,
        chunks_path,
        tmp_path / "fixed-index",
        [],
    )
    arxiv = _SourceAdapter(
        ReviewSourceMode.ARXIV,
        manifest,
        chunks,
        chunks_path,
        tmp_path / "arxiv-index",
        [],
    )
    operations = _Operations(
        handle,
        statuses=statuses,
        raised_dimensions=raised_dimensions,
        duplicate_dimension=duplicate_dimension,
        provider_failure_dimension=provider_failure_dimension,
    )
    service = ReviewGenerationService(
        {
            ReviewSourceMode.FIXED_LOCAL: fixed,
            ReviewSourceMode.ARXIV: arxiv,
        },
        index_builder=operations.build_index,
        analysis_executor=operations.analyze,
    )
    return _Harness(service, fixed, arxiv, operations)


def test_fixed_local_and_arxiv_return_the_same_canonical_result_shape(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    fixed = harness.service.generate(_request("fixed_local"), client=object())
    arxiv = harness.service.generate(_request("arxiv"), client=object())

    assert isinstance(fixed, GenerateReviewResult)
    assert isinstance(arxiv, GenerateReviewResult)
    assert fixed.to_dict().keys() == arxiv.to_dict().keys()
    assert fixed.request.source_mode is ReviewSourceMode.FIXED_LOCAL
    assert arxiv.request.source_mode is ReviewSourceMode.ARXIV
    assert type(fixed.workspace_export) is type(arxiv.workspace_export)
    assert fixed.status is arxiv.status is ReviewStatus.SUCCESS


def test_all_five_dimensions_are_the_default() -> None:
    request = _request(dimensions=None)
    assert request.dimensions == CANONICAL_DIMENSIONS


def test_explicit_subset_uses_canonical_identity_and_order() -> None:
    request = _request(dimensions=("Results", "Problem", "Method"))
    reordered = _request(dimensions=("Method", "Results", "Problem"))
    assert request.dimensions == ("Problem", "Method", "Results")
    assert reordered.dimensions == request.dimensions
    assert reordered.request_id == request.request_id


@pytest.mark.parametrize("dimensions", [(), ("Unknown",), ("Method", "Method")])
def test_empty_invalid_or_duplicate_dimensions_fail_before_operations(
    tmp_path: Path,
    dimensions: tuple[str, ...],
) -> None:
    harness = _harness(tmp_path)
    with pytest.raises(ValueError):
        _request(dimensions=dimensions)
    assert harness.fixed.prepare_calls == 0
    assert harness.operations.index_calls == 0
    assert harness.operations.analysis_calls == []


def test_exact_selected_paper_identities_round_trip_into_result(tmp_path: Path) -> None:
    result = _harness(tmp_path).service.generate(_request(), client=object())
    restored = GenerateReviewResult.from_json(result.to_json())
    assert result.request.selected_papers == PAPER_IDENTITIES
    assert restored == result
    assert tuple(
        (paper["paper_id"], paper["source_version"])
        for paper in result.workspace_export.corpus_manifest.papers
    ) == tuple((paper.paper_id, paper.source_version) for paper in PAPER_IDENTITIES)


def test_paper_dimension_source_and_policy_changes_alter_request_identity() -> None:
    one_paper = _request(papers=(PAPER_IDENTITIES[0],))
    two_papers = _request()
    method = _request(dimensions=("Method",))
    results = _request(dimensions=("Results",))
    fixed = _request("fixed_local")
    arxiv = _request("arxiv")
    other_index = _request(index_policy=_index_policy(model="other-embedding"))
    other_analysis = _request(analysis_policy=_analysis_policy(top_k=1))

    assert one_paper.request_id != two_papers.request_id
    assert method.request_id != results.request_id
    assert fixed.request_id != arxiv.request_id
    assert fixed.request_id != other_index.request_id
    assert fixed.request_id != other_analysis.request_id


def test_compatible_repeat_reuses_authoritative_run_without_conflicting_work(
    tmp_path: Path,
) -> None:
    harness = _harness(tmp_path)
    request = _request()
    first = harness.service.generate(request, client=object())
    second = harness.service.generate(request, client=object())

    assert harness.operations.analysis_calls == ["Method"]
    assert first.analysis_runs == second.analysis_runs
    assert first.result_id == second.result_id
    assert first.workspace_export_sha256 == second.workspace_export_sha256
    assert first.literature_review == second.literature_review
    assert first.dimension_outcomes[0].reused is False
    assert second.dimension_outcomes[0].reused is True


def test_active_duplicate_uses_existing_duplicate_protection(tmp_path: Path) -> None:
    harness = _harness(tmp_path, duplicate_dimension="Method")
    with pytest.raises(DuplicateAnalysisError):
        harness.service.generate(_request(), client=object())
    assert harness.operations.analysis_calls == ["Method"]


@pytest.mark.parametrize(
    ("dimension_status", "expected"),
    [("partial", ReviewStatus.PARTIAL), ("degraded", ReviewStatus.DEGRADED)],
)
def test_partial_and_degraded_dimension_outcomes_remain_visible(
    tmp_path: Path,
    dimension_status: str,
    expected: ReviewStatus,
) -> None:
    harness = _harness(tmp_path, statuses={"Method": dimension_status})
    result = harness.service.generate(_request(), client=object())
    assert result.status is expected
    assert result.dimension_outcomes[0].status is expected
    assert result.dimension_outcomes[0].warnings
    assert result.warnings
    assert result.analysis_runs[0].sprint2_result["status"] == dimension_status


def test_one_failed_dimension_is_isolated_and_result_is_not_false_success(tmp_path: Path) -> None:
    harness = _harness(tmp_path, raised_dimensions={"Method"})
    request = _request(dimensions=("Problem", "Method", "Results"))
    result = harness.service.generate(request, client=object())

    assert harness.operations.analysis_calls == ["Problem", "Method", "Results"]
    assert result.status is ReviewStatus.PARTIAL
    assert [outcome.status for outcome in result.dimension_outcomes] == [
        ReviewStatus.SUCCESS,
        ReviewStatus.FAILED,
        ReviewStatus.SUCCESS,
    ]
    assert result.resume_dimensions == ("Method",)
    assert "private fixture failure" not in result.to_json()


def test_safe_resume_reuses_completed_prefix_and_executes_only_missing_dimension(
    tmp_path: Path,
) -> None:
    harness = _harness(tmp_path, raised_dimensions={"Method"})
    request = _request(dimensions=("Problem", "Method", "Results"))
    first = harness.service.generate(request, client=object())
    harness.operations.raised_dimensions.clear()
    second = harness.service.generate(request, client=object())

    assert first.status is ReviewStatus.PARTIAL
    assert second.status is ReviewStatus.SUCCESS
    assert harness.operations.analysis_calls == ["Problem", "Method", "Results", "Method"]
    assert [outcome.reused for outcome in second.dimension_outcomes] == [True, False, True]
    assert second.resume_dimensions == ()


def test_provider_failure_retains_typed_diagnostic_without_raw_payload(tmp_path: Path) -> None:
    harness = _harness(tmp_path, provider_failure_dimension="Method")
    result = harness.service.generate(_request(), client=object())
    outcome = result.dimension_outcomes[0]

    assert result.status is ReviewStatus.FAILED
    assert outcome.failure is not None
    assert outcome.failure.to_dict() == {
        "stage": "synthesis",
        "category": "timeout",
        "code": "provider_timeout",
        "retry_safe": True,
        "terminal": True,
        "retry_exhausted": True,
        "user_action": "Retry when the provider connection is stable.",
        "provider_status_code": 504,
        "provider_request_id": "fixture-request-id",
    }
    assert "raw_provider_payload" not in result.to_json()


def test_authoritative_runs_drive_matrix_export_and_deterministic_review(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    request = _request(dimensions=("Results", "Method"))
    progress: list[GenerateReviewProgressEvent] = []
    result = generate_review(
        request,
        service=harness.service,
        client=object(),
        progress_callback=progress.append,
    )
    payload = workspace_export_to_dict(result.workspace_export)
    selected = payload["literature_matrix"]["selected_run_ids"]

    assert [item["dimension"] for item in selected] == ["Method", "Results"]
    assert {item["run_id"] for item in selected} == {run.run_id for run in result.analysis_runs}
    validate_workspace_export(result.workspace_export)
    assert render_literature_review(result.workspace_export) == result.literature_review
    assert render_literature_review(result.workspace_export) == result.literature_review
    assert [event.sequence for event in progress] == list(range(1, len(progress) + 1))
    assert all(
        set(event.to_dict())
        == {
            "sequence",
            "stage",
            "state",
            "dimension",
            "completed_dimensions",
            "total_dimensions",
        }
        for event in progress
    )


def test_import_construction_validation_and_passive_use_are_operationally_inert(
    tmp_path: Path,
) -> None:
    script = """
import sys
from src.application.models import (GenerateReviewRequest, ReviewAnalysisPolicy,
    ReviewIndexPolicy, ReviewModelIdentity, ReviewPromptHashes, SelectedPaperIdentity)
from src.application.review_generation import ReviewGenerationService
class Adapter:
    def __init__(self): self.calls = 0
    def prepare(self, request): self.calls += 1; raise AssertionError('operational call')
fixed, arxiv = Adapter(), Adapter()
service = ReviewGenerationService({'fixed_local': fixed, 'arxiv': arxiv})
paper = SelectedPaperIdentity.create(paper_id='fixturev1', source_version='v1')
index = ReviewIndexPolicy.create(provider='p', model='m', revision='r', dimension=1,
    normalized=True, index_type='IndexFlatIP', metadata_schema_version=1)
model = ReviewModelIdentity('model', 'revision')
prompts = ReviewPromptHashes('d'*64, 'e'*64, 'f'*64)
analysis = ReviewAnalysisPolicy.create(software_commit='12047ca', top_k=1, search_k=1,
    retrieval_policy_version='r', extraction_policy_version='e', synthesis_policy_version='s',
    client_policy_id='c'*64, haiku_model=model, sonnet_model=model, prompt_hashes=prompts)
request = GenerateReviewRequest.create(source_mode='fixed_local', topic='topic',
    selected_papers=[paper], index_policy=index, analysis_policy=analysis)
assert service.validate_request(request) == request
assert fixed.calls == arxiv.calls == 0
for forbidden in ('anthropic', 'faiss', 'sentence_transformers',
                  'src.application.index_service', 'src.application.orchestrator'):
    assert forbidden not in sys.modules, forbidden
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_source_adapter_cannot_change_source_or_paper_selection(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    harness.fixed.returned_mode = ReviewSourceMode.ARXIV
    with pytest.raises(ValueError, match="different source mode"):
        harness.service.generate(_request(), client=object())
    harness.fixed.returned_mode = None
    harness.fixed.returned_papers = (PAPER_IDENTITIES[0],)
    with pytest.raises(ValueError, match="paper selection"):
        harness.service.generate(_request(), client=object())
    assert harness.operations.index_calls == 0


def test_source_adapter_cannot_bypass_corpus_index_or_run_identity(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    foreign_corpus = _corpus(_chunks(), content_marker="9")
    foreign_index = _index_manifest(foreign_corpus, _index_policy())
    harness.operations.handle = replace(harness.operations.handle, manifest=foreign_index)
    with pytest.raises(ValueError, match="corpus identity"):
        harness.service.generate(_request(), client=object())

    harness = _harness(tmp_path / "run-case")
    policy = _analysis_policy()
    foreign_run = AnalysisRun.from_sprint2_result(
        _result_for("Method", "success"),
        corpus_id=harness.fixed.corpus.corpus_id,
        index_id="9" * 64,
        software_commit=policy.software_commit,
        started_at="2026-08-01T11:00:00Z",
        completed_at="2026-08-01T11:00:00Z",
        haiku_model=policy.haiku_model.to_dict(),
        sonnet_model=policy.sonnet_model.to_dict(),
        prompt_hashes=policy.prompt_hashes.to_dict(),
        client_policy_id=policy.client_policy_id,
        retrieval_policy_version=policy.retrieval_policy_version,
        extraction_policy_version=policy.extraction_policy_version,
        synthesis_policy_version=policy.synthesis_policy_version,
        search_k=policy.search_k,
    )
    harness.fixed.retained_runs.append(foreign_run)
    with pytest.raises(ValueError, match="different index identity"):
        harness.service.generate(_request(), client=object())


def test_corpus_and_index_changes_alter_result_identity(tmp_path: Path) -> None:
    first_harness = _harness(tmp_path / "first")
    first = first_harness.service.generate(_request(), client=object())
    changed_chunks = _chunks()
    changed_chunks[0]["text"] = "Different validated corpus evidence."
    changed_chunks[0]["token_count"] = 5
    changed_corpus = _corpus(changed_chunks, content_marker="9")
    second_harness = _harness(tmp_path / "second", corpus=changed_corpus)
    second_harness.fixed.chunks = changed_chunks
    second_harness.arxiv.chunks = changed_chunks
    second_harness.fixed.chunks_path.write_text(
        json.dumps(changed_chunks, sort_keys=True), encoding="utf-8"
    )
    second = second_harness.service.generate(_request(), client=object())

    assert first.request.request_id == second.request.request_id
    assert first.corpus_id != second.corpus_id
    assert first.index_id != second.index_id
    assert first.result_id != second.result_id


def test_existing_sprint3_schema_versions_and_exports_remain_compatible(tmp_path: Path) -> None:
    result = _harness(tmp_path).service.generate(_request(), client=object())
    assert CORPUS_MANIFEST_SCHEMA_VERSION == 1
    assert ANALYSIS_RUN_SCHEMA_VERSION == 1
    assert WORKSPACE_SCHEMA_VERSION == 1
    assert result.workspace_export.schema_version == WORKSPACE_SCHEMA_VERSION
    assert result.analysis_runs[0].schema_version == ANALYSIS_RUN_SCHEMA_VERSION
    assert GenerateReviewResult.from_dict(result.to_dict()) == result


def test_service_requires_both_exact_public_source_adapters() -> None:
    class _Adapter:
        def prepare(self, request: GenerateReviewRequest) -> PreparedReviewSource:
            raise AssertionError(request)

    with pytest.raises(ValueError, match="both required"):
        ReviewGenerationService({"fixed_local": _Adapter()})
    with pytest.raises(ValueError, match="unsupported"):
        ReviewGenerationService({"fixed_local": _Adapter(), "other": _Adapter()})
