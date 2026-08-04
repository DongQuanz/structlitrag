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
