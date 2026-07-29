"""Deterministic run identity and exact-key duplicate authorization tests."""

from __future__ import annotations

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any

import pytest

from src.application.client_policy import EVALUATION_CLIENT_POLICY
from src.application.models import AnalysisRequest, AnalysisRun
from src.application.orchestrator import (
    CANONICAL_DIMENSIONS,
    AnalysisWorkspace,
    CompletedRerunAuthorization,
    DuplicateAnalysisError,
    analyze,
)

CORPUS_ID = "a" * 64
INDEX_ID = "b" * 64
SOFTWARE_COMMIT = "1c8aee24f264e349d2201319c33a1afabf55cd2e"
HAIKU_MODEL = {"id": "claude-haiku-test", "revision": "revision-1"}
SONNET_MODEL = {"id": "claude-sonnet-test", "revision": "revision-1"}
PROMPT_HASHES = {
    "extraction": "c" * 64,
    "synthesis": "d" * 64,
    "repair": "e" * 64,
}
FIXTURE_PATH = Path(__file__).parent / "fixtures" / "application" / "success.json"


def _request(
    *,
    topic: str = "vision transformer",
    dimension: str = "Method",
    top_k: int = 5,
    corpus_id: str = CORPUS_ID,
    index_id: str = INDEX_ID,
    retrieval_policy: str = "dimension-retrieval-v1",
) -> AnalysisRequest:
    return AnalysisRequest.create(
        corpus_id=corpus_id,
        index_id=index_id,
        topic=topic,
        dimension=dimension,
        top_k=top_k,
        search_k=50,
        retrieval_policy_version=retrieval_policy,
        extraction_policy_version="haiku-extraction-v1",
        synthesis_policy_version="sonnet-synthesis-v1",
    )


def _key(
    request: AnalysisRequest,
    *,
    software_commit: str = SOFTWARE_COMMIT,
    haiku_model: dict[str, str] | None = None,
    sonnet_model: dict[str, str] | None = None,
    prompt_hashes: dict[str, str] | None = None,
    policy_id: str = EVALUATION_CLIENT_POLICY.policy_id,
) -> str:
    return AnalysisRun.compute_logical_run_key(
        request_id=request.request_id,
        software_commit=software_commit,
        haiku_model=haiku_model or HAIKU_MODEL,
        sonnet_model=sonnet_model or SONNET_MODEL,
        prompt_hashes=prompt_hashes or PROMPT_HASHES,
        client_policy_id=policy_id,
    )


def _workspace() -> AnalysisWorkspace:
    return AnalysisWorkspace(
        corpus_id=CORPUS_ID,
        index_id=INDEX_ID,
        index_dir="/runtime/location-one",
        chunks_path="/runtime/location-two/chunks.json",
        software_commit=SOFTWARE_COMMIT,
        client_policy_id=EVALUATION_CLIENT_POLICY.policy_id,
        haiku_model=HAIKU_MODEL,
        sonnet_model=SONNET_MODEL,
        prompt_hashes=PROMPT_HASHES,
    )


def _client() -> Any:
    return SimpleNamespace(
        messages=SimpleNamespace(create=lambda **_kwargs: pytest.fail("pipeline is patched")),
        max_retries=EVALUATION_CLIENT_POLICY.max_transport_retries,
        timeout=EVALUATION_CLIENT_POLICY.timeout_value,
    )


def _result(request: AnalysisRequest) -> dict[str, Any]:
    value = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    value["topic"] = request.topic
    value["dimension"] = request.dimension
    value["top_k"] = request.top_k
    return value


def test_all_five_keys_are_computed_distinctly_in_canonical_order() -> None:
    requests = [_request(dimension=dimension) for dimension in CANONICAL_DIMENSIONS]
    keys = [_key(request) for request in requests]

    assert [request.dimension for request in requests] == list(CANONICAL_DIMENSIONS)
    assert len(set(keys)) == 5
    assert keys == [_key(request) for request in requests]


@pytest.mark.parametrize(
    "changed_key",
    [
        _key(_request(topic="changed topic")),
        _key(_request(dimension="Dataset")),
        _key(_request(top_k=4)),
        _key(_request(corpus_id="f" * 64)),
        _key(_request(index_id="9" * 64)),
        _key(_request(retrieval_policy="dimension-retrieval-v2")),
        _key(_request(), haiku_model={"id": "changed-haiku", "revision": "revision-1"}),
        _key(_request(), sonnet_model={"id": "changed-sonnet", "revision": "revision-1"}),
        _key(
            _request(),
            prompt_hashes={**PROMPT_HASHES, "synthesis": "0" * 64},
        ),
        _key(_request(), policy_id="2" * 64),
        _key(_request(), software_commit="0c5388b588b7a1f331fbf3d0cd1085d64b708be6"),
    ],
)
def test_every_identity_bearing_change_changes_the_logical_key(changed_key: str) -> None:
    assert changed_key != _key(_request())


def test_paths_clients_keys_timestamps_and_random_values_do_not_enter_logical_key() -> None:
    request = _request()

    def compute_with_runtime_noise(
        *,
        index_path: str,
        chunks_path: str,
        client: object,
        api_key: str,
        timestamp: str,
        random_value: str,
    ) -> str:
        del index_path, chunks_path, client, api_key, timestamp, random_value
        return _key(request)

    first = compute_with_runtime_noise(
        index_path="/private/first/index",
        chunks_path="/private/first/chunks.json",
        client=object(),
        api_key="session-key-one",
        timestamp="2026-07-29T00:00:00Z",
        random_value="random-one",
    )
    second = compute_with_runtime_noise(
        index_path=r"C:\private\second\index",
        chunks_path=r"\\server\share\chunks.json",
        client=object(),
        api_key="session-key-two",
        timestamp="2030-01-01T00:00:00Z",
        random_value="random-two",
    )

    assert first == second == _key(request)


def test_default_service_denies_duplicate_before_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    calls: list[str] = []

    def fake_pipeline(request: AnalysisRequest, **_kwargs: Any) -> dict[str, Any]:
        calls.append(request.dimension)
        return _result(request)

    monkeypatch.setattr(orchestrator, "_execute_pipeline", fake_pipeline)
    workspace = _workspace()
    request = _request()
    first = analyze(request, workspace, _client())

    with pytest.raises(DuplicateAnalysisError):
        analyze(request, workspace, _client())

    assert calls == ["Method"]
    assert workspace.analysis_runs == [first]


def test_exact_confirmation_allows_one_completed_rerun_and_preserves_both_instances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    calls: list[str] = []
    monkeypatch.setattr(
        orchestrator,
        "_execute_pipeline",
        lambda request, **_kwargs: calls.append(request.dimension) or _result(request),
    )
    workspace = _workspace()
    request = _request()
    first = analyze(request, workspace, _client())
    authorization = CompletedRerunAuthorization((first.logical_run_key,))
    rerun = analyze(
        request,
        workspace,
        _client(),
        completed_rerun_authorization=authorization,
    )

    with pytest.raises(DuplicateAnalysisError):
        analyze(
            request,
            workspace,
            _client(),
            completed_rerun_authorization=authorization,
        )

    assert calls == ["Method", "Method"]
    assert rerun.logical_run_key == first.logical_run_key
    assert rerun.run_id != first.run_id
    assert workspace.analysis_runs == [first, rerun]


def test_wrong_key_confirmation_does_not_weaken_default_duplicate_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    calls = 0

    def fake_pipeline(request: AnalysisRequest, **_kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return _result(request)

    monkeypatch.setattr(orchestrator, "_execute_pipeline", fake_pipeline)
    workspace = _workspace()
    request = _request()
    analyze(request, workspace, _client())

    with pytest.raises(DuplicateAnalysisError):
        analyze(
            request,
            workspace,
            _client(),
            completed_rerun_authorization=CompletedRerunAuthorization(("f" * 64,)),
        )

    assert calls == 1


def test_active_identical_key_remains_blocked_even_with_fresh_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    workspace = _workspace()
    request = _request()
    first_started = Event()
    release_first = Event()
    pipeline_calls = 0

    def fake_pipeline(request: AnalysisRequest, **_kwargs: Any) -> dict[str, Any]:
        nonlocal pipeline_calls
        pipeline_calls += 1
        if pipeline_calls == 1:
            return _result(request)
        first_started.set()
        assert release_first.wait(timeout=5)
        return _result(request)

    monkeypatch.setattr(orchestrator, "_execute_pipeline", fake_pipeline)
    first = analyze(request, workspace, _client())
    first_authorization = CompletedRerunAuthorization((first.logical_run_key,))
    with ThreadPoolExecutor(max_workers=1) as executor:
        running = executor.submit(
            analyze,
            request,
            workspace,
            _client(),
            completed_rerun_authorization=first_authorization,
        )
        assert first_started.wait(timeout=2)
        try:
            with pytest.raises(DuplicateAnalysisError):
                analyze(
                    request,
                    workspace,
                    _client(),
                    completed_rerun_authorization=CompletedRerunAuthorization(
                        (first.logical_run_key,)
                    ),
                )
        finally:
            release_first.set()
        rerun = running.result(timeout=2)

    assert pipeline_calls == 2
    assert [run.run_id for run in workspace.analysis_runs] == [first.run_id, rerun.run_id]
    assert len({run.logical_run_key for run in workspace.analysis_runs}) == 1


def test_runtime_workspace_paths_and_client_changes_do_not_change_precomputed_key() -> None:
    request = _request()
    first = _workspace()
    second = copy.copy(first)
    second.index_dir = r"C:\other\runtime\index"
    second.chunks_path = r"\\server\other\chunks.json"

    first_key = _key(request)
    second_key = AnalysisRun.compute_logical_run_key(
        request_id=request.request_id,
        software_commit=second.software_commit,
        haiku_model=second.haiku_model,
        sonnet_model=second.sonnet_model,
        prompt_hashes=second.prompt_hashes,
        client_policy_id=second.client_policy_id,
    )

    assert first_key == second_key
