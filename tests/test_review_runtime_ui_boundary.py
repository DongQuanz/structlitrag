from types import SimpleNamespace

from app.paper_discovery import PaperDiscoveryServices
from app.review_authority import validate_review_configuration
from app.review_runtime import (
    ReviewGenerationServices,
    ReviewRuntimeRegistry,
    run_review_generation,
)
from app.search_runtime import PaperDiscoveryRuntimeRegistry


def test_valid_result_does_not_require_all_progress_stages(monkeypatch) -> None:
    validation = validate_review_configuration(
        basket_identities=(
            {"paper_id": "2501.00001v1", "source_version": "v1"},
            {"paper_id": "2501.00002v1", "source_version": "v1"},
        ),
        topic="grounded review",
        dimensions=("Problem", "Method"),
        search_summaries=(),
        basket_runtime_ready=True,
    )
    assert validation.authority is not None

    fake_result = SimpleNamespace(result_id="result-1")
    runtime = ReviewRuntimeRegistry()
    monkeypatch.setattr(
        ReviewRuntimeRegistry,
        "_validated_result",
        staticmethod(lambda result: result),
    )
    monkeypatch.setattr(
        "app.review_runtime._validate_result_authority",
        lambda _result, _authority: None,
    )
    monkeypatch.setattr(
        "app.public_workspace_result.build_public_workspace_result",
        lambda _result, paper_order: object(),
    )

    execution = run_review_generation(
        validation.authority,
        PaperDiscoveryServices(PaperDiscoveryRuntimeRegistry(), lambda _request: None),
        ReviewGenerationServices(
            runtime,
            lambda _authority, _papers, _progress: fake_result,
        ),
    )

    assert execution.result is fake_result
    assert execution.progress_stages == ()


def test_unavailable_pdf_is_explicitly_skipped_when_two_papers_remain(monkeypatch) -> None:
    from src.application.arxiv_review import ArxivReviewError
    from src.application.corpus_preparation import (
        PaperPreparationRecord,
        PaperPreparationState,
    )

    validation = validate_review_configuration(
        basket_identities=(
            {"paper_id": "2501.00001v1", "source_version": "v1"},
            {"paper_id": "2501.00002v1", "source_version": "v1"},
            {"paper_id": "2501.00003v1", "source_version": "v1"},
        ),
        topic="grounded review",
        dimensions=("Problem", "Method"),
        search_summaries=(),
        basket_runtime_ready=True,
    )
    assert validation.authority is not None

    fake_result = SimpleNamespace(result_id="result-2")
    calls: list[tuple[tuple[str, str], ...]] = []

    def generate(authority, _papers, _progress):
        calls.append(authority.selected_papers)
        if len(authority.selected_papers) == 3:
            raise ArxivReviewError(
                "download_failed",
                "safe failure",
                paper_records=(
                    PaperPreparationRecord(
                        "2501.00001v1",
                        (PaperPreparationState.CHUNKED,),
                        chunk_count=1,
                    ),
                    PaperPreparationRecord(
                        "2501.00002v1",
                        (PaperPreparationState.DOWNLOAD_FAILED,),
                        error_code="download_failed",
                        message="safe failure",
                    ),
                    PaperPreparationRecord(
                        "2501.00003v1",
                        (PaperPreparationState.CHUNKED,),
                        chunk_count=1,
                    ),
                ),
            )
        return fake_result

    runtime = ReviewRuntimeRegistry()
    monkeypatch.setattr(
        ReviewRuntimeRegistry,
        "_validated_result",
        staticmethod(lambda result: result),
    )
    monkeypatch.setattr(
        "app.review_runtime._validate_result_authority",
        lambda _result, _authority: None,
    )
    monkeypatch.setattr(
        "app.public_workspace_result.build_public_workspace_result",
        lambda _result, paper_order: object(),
    )

    execution = run_review_generation(
        validation.authority,
        PaperDiscoveryServices(PaperDiscoveryRuntimeRegistry(), lambda _request: None),
        ReviewGenerationServices(runtime, generate),
    )

    assert calls == [
        (
            ("2501.00001v1", "v1"),
            ("2501.00002v1", "v1"),
            ("2501.00003v1", "v1"),
        ),
        (
            ("2501.00001v1", "v1"),
            ("2501.00003v1", "v1"),
        ),
    ]
    assert execution.authority.selected_papers == calls[-1]
    assert execution.skipped_papers == (("2501.00002v1", "v1"),)
    assert execution.result is fake_result
