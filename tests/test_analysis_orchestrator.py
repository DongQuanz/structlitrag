from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from typing import Any

import pytest

from src.application.client_policy import EVALUATION_CLIENT_POLICY
from src.application.models import AnalysisRequest
from src.application.orchestrator import (
    CANONICAL_DIMENSIONS,
    AnalysisWorkspace,
    DuplicateAnalysisError,
    analyze,
    analyze_all,
    run_dimension,
)
from src.application.progress import ProgressEvent

CORPUS_ID = "a" * 64
INDEX_ID = "b" * 64
CLIENT_POLICY_ID = EVALUATION_CLIENT_POLICY.policy_id
SOFTWARE_COMMIT = "a43e1a9dcefab3f496e730df94016b059578a09a"
PROMPT_HASHES = {
    "extraction": "d" * 64,
    "synthesis": "e" * 64,
    "repair": "f" * 64,
}
HAIKU_MODEL = {"id": "claude-haiku-test", "revision": "test-revision"}
SONNET_MODEL = {"id": "claude-sonnet-test", "revision": "test-revision"}


def _request(dimension: str = "Method") -> AnalysisRequest:
    return AnalysisRequest.create(
        corpus_id=CORPUS_ID,
        index_id=INDEX_ID,
        topic="vision transformer",
        dimension=dimension,
        top_k=5,
        search_k=50,
        retrieval_policy_version="retrieval-v1",
        extraction_policy_version="extraction-v1",
        synthesis_policy_version="synthesis-v1",
    )


def _workspace() -> AnalysisWorkspace:
    return AnalysisWorkspace(
        corpus_id=CORPUS_ID,
        index_id=INDEX_ID,
        index_dir="unused-index",
        chunks_path="unused-chunks.json",
        software_commit=SOFTWARE_COMMIT,
        client_policy_id=CLIENT_POLICY_ID,
        haiku_model=HAIKU_MODEL,
        sonnet_model=SONNET_MODEL,
        prompt_hashes=PROMPT_HASHES,
    )


def _chunks(dimension: str) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": f"paper-1:{dimension}:0001",
            "paper_id": "paper-1",
            "title": "Patch Models",
            "authors": "Smith",
            "year": 2020,
            "text": "Patch evidence.",
            "score": 0.9,
            "char_offset": 10,
        },
        {
            "chunk_id": f"paper-2:{dimension}:0001",
            "paper_id": "paper-2",
            "title": "Token Models",
            "authors": "Lee",
            "year": 2021,
            "text": "Token evidence.",
            "score": 0.8,
            "char_offset": 20,
        },
    ]


def _paper_summaries(
    chunks: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for rank, chunk in enumerate(chunks, start=1):
        paper_id = str(chunk["paper_id"])
        chunk_id = str(chunk["chunk_id"])
        summaries[paper_id] = {
            "paper_id": paper_id,
            "summary": f"Evidence for {paper_id}.",
            "title": chunk["title"],
            "authors": chunk["authors"],
            "year": chunk["year"],
            "extraction_status": "success",
            "generation_mode": "claude_haiku",
            "model": "claude-haiku-test",
            "fallback_reason": None,
            "error_type": None,
            "evidence_status": "usable",
            "provenance_status": "available",
            "source_chunk_ids": [chunk_id],
            "retrieval_refs": [f"retrieval:{rank:04d}:{chunk_id}"],
            "grounding_key": f"Paper{rank}",
            "citation_render_number": rank,
        }
    return summaries


def _outcome(
    paper_summaries: dict[str, dict[str, Any]],
    *,
    status: str = "success",
) -> dict[str, Any]:
    degraded = status == "degraded"
    failed = status == "failed"
    partial = status == "partial"
    return {
        "synthesis": (
            "Insufficient context for this dimension."
            if failed
            else "A bounded synthesis [Paper1]."
        ),
        "status": status,
        "generation_mode": "local_fallback" if degraded else "claude_sonnet",
        "contract_compliant": not (degraded or failed),
        "fallback_reason": (
            "insufficient_context" if failed else "synthesis_api_error" if degraded else None
        ),
        "warnings": ["degraded"] if degraded or partial else [],
        "citations_validated": not (degraded or failed),
        "citation_registry": [
            {
                "paper_id": paper_id,
                "grounding_key": summary["grounding_key"],
                "render_number": summary["citation_render_number"],
            }
            for paper_id, summary in paper_summaries.items()
        ],
        "validation_failures": ["insufficient_context"] if failed else [],
        "observed_word_count": 4,
        "observed_sentence_count": 1,
        "observed_citations": [] if failed else ["[Paper1]"],
        "unknown_citations": [],
        "citation_validation_details": {
            "sentences": [],
            "missing_terminal_citation_indexes": [],
        },
        "model_stages": {
            "extraction": {
                "status": "degraded" if partial else "success",
                "model": "claude-haiku-test",
            },
            "synthesis": {
                "status": "not_run" if failed else "success",
                "model": "claude-sonnet-test",
                "api_completed": not failed,
            },
        },
        "extended_diagnostics": {"preserved": True},
    }


def _install_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    *,
    outcome_status: str = "success",
    fail_dimension: str | None = None,
) -> tuple[list[str], object]:
    from src.application import orchestrator

    calls: list[str] = []
    injected_client = SimpleNamespace(
        messages=SimpleNamespace(
            create=lambda **_kwargs: pytest.fail("patched pipeline must not make a model request")
        )
    )

    def fake_retrieve(**kwargs: Any) -> list[dict[str, Any]]:
        dimension = str(kwargs["dimension"])
        calls.append(f"retrieve:{dimension}")
        if dimension == fail_dimension:
            raise RuntimeError(f"retrieval failed for {dimension}")
        return _chunks(dimension)

    def fake_extract(
        chunks: list[dict[str, Any]],
        *,
        dimension: str,
        retrieval_snapshot: list[dict[str, Any]],
        client_policy: Any,
        client_context: Any,
        status_callback: Any,
    ) -> dict[str, dict[str, Any]]:
        calls.append(f"extract:{dimension}")
        assert retrieval_snapshot
        assert client_context.client is injected_client
        assert client_context.policy is client_policy
        assert status_callback is None
        return _paper_summaries(chunks)

    def fake_synthesize(
        paper_summaries: dict[str, dict[str, Any]],
        *,
        dimension: str,
        topic: str,
        client_policy: Any,
        client_context: Any,
    ) -> dict[str, Any]:
        calls.append(f"synthesize:{dimension}")
        assert topic == "vision transformer"
        assert client_context.client is injected_client
        assert client_context.policy is client_policy
        return _outcome(paper_summaries, status=outcome_status)

    monkeypatch.setattr(orchestrator, "retrieve", fake_retrieve)
    monkeypatch.setattr(orchestrator, "extract_per_paper", fake_extract)
    monkeypatch.setattr(orchestrator, "synthesize_dimension", fake_synthesize)
    return calls, injected_client


def test_analyze_runs_shared_pipeline_persists_and_emits_deterministic_progress(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls, client = _install_pipeline(monkeypatch)
    workspace = _workspace()
    events: list[ProgressEvent] = []

    run = analyze(_request(), workspace, client, progress_callback=events.append)

    assert calls == ["retrieve:Method", "extract:Method", "synthesize:Method"]
    assert workspace.analysis_runs == [run]
    assert run.request == _request()
    assert len(run.retrieval_snapshot) == 2
    assert run.sprint2_result["provenance_status"] == "available"
    assert run.sprint2_result["extended_diagnostics"] == {"preserved": True}
    assert [event.sequence for event in events] == list(range(1, 9))
    assert [(event.stage, event.state) for event in events] == [
        ("retrieval", "started"),
        ("retrieval", "completed"),
        ("extraction", "started"),
        ("extraction", "completed"),
        ("synthesis", "started"),
        ("synthesis", "completed"),
        ("persistence", "started"),
        ("persistence", "completed"),
    ]
    assert {event.logical_run_key for event in events} == {run.logical_run_key}
    assert capsys.readouterr() == ("", "")


def test_duplicate_request_is_rejected_before_pipeline_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, client = _install_pipeline(monkeypatch)
    workspace = _workspace()
    request = _request()
    first = analyze(request, workspace, client)

    with pytest.raises(DuplicateAnalysisError) as exc_info:
        analyze(request, workspace, client)

    assert exc_info.value.logical_run_key == first.logical_run_key
    assert calls == ["retrieve:Method", "extract:Method", "synthesize:Method"]
    assert workspace.analysis_runs == [first]


def test_concurrent_duplicate_is_rejected_while_first_run_is_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    calls, client = _install_pipeline(monkeypatch)
    pipeline_retrieve = orchestrator.retrieve
    workspace = _workspace()
    request = _request()
    first_retrieval_started = Event()
    finish_first_retrieval = Event()
    retrieval_attempts: list[str] = []

    def paused_retrieve(**kwargs: Any) -> list[dict[str, Any]]:
        retrieval_attempts.append(str(kwargs["dimension"]))
        if not first_retrieval_started.is_set():
            first_retrieval_started.set()
            if not finish_first_retrieval.wait(timeout=5):
                raise AssertionError("timed out waiting to finish the first retrieval")
        return pipeline_retrieve(**kwargs)

    monkeypatch.setattr(orchestrator, "retrieve", paused_retrieve)

    with ThreadPoolExecutor(max_workers=1) as executor:
        first_future = executor.submit(analyze, request, workspace, client)
        assert first_retrieval_started.wait(timeout=2)
        try:
            with pytest.raises(DuplicateAnalysisError):
                analyze(request, workspace, client)
        finally:
            finish_first_retrieval.set()
        first = first_future.result(timeout=2)

    assert retrieval_attempts == ["Method"]
    assert calls == ["retrieve:Method", "extract:Method", "synthesize:Method"]
    assert workspace.analysis_runs == [first]


def test_persistence_failure_does_not_append_and_releases_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, client = _install_pipeline(monkeypatch)
    workspace = _workspace()
    request = _request()
    events: list[ProgressEvent] = []
    persistence_attempts: list[str] = []

    def fail_persistence(run: Any) -> None:
        assert workspace.existing_run(run.logical_run_key) is None
        persistence_attempts.append(run.logical_run_key)
        raise RuntimeError("persistence unavailable")

    workspace.persist_callback = fail_persistence

    with pytest.raises(RuntimeError, match="persistence unavailable"):
        analyze(request, workspace, client, progress_callback=events.append)

    assert (events[-1].stage, events[-1].state) == ("persistence", "failed")
    assert workspace.analysis_runs == []
    assert len(persistence_attempts) == 1

    workspace.persist_callback = None
    retry = analyze(request, workspace, client)

    assert calls == [
        "retrieve:Method",
        "extract:Method",
        "synthesize:Method",
        "retrieve:Method",
        "extract:Method",
        "synthesize:Method",
    ]
    assert workspace.analysis_runs == [retry]


def test_workspace_lock_is_runtime_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _calls, client = _install_pipeline(monkeypatch)
    workspace = _workspace()

    assert workspace == _workspace()
    assert "_state_lock" not in repr(workspace)

    run = analyze(_request(), workspace, client)

    assert "_state_lock" not in run.to_json()


def test_shared_pipeline_uses_injected_client_without_printing_or_env_client(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from src.application import orchestrator
    from src.synthesis import synthesizer

    calls: list[str] = []

    class Messages:
        def create(self, **kwargs: Any) -> Any:
            calls.append(str(kwargs["model"]))
            text = (
                "This paper provides explicit dimension evidence."
                if "haiku" in str(kwargs["model"])
                else "Intentionally short synthesis."
            )
            return type(
                "Response",
                (),
                {"content": [type("Block", (), {"text": text})()]},
            )()

    client = type("Client", (), {"messages": Messages()})()
    monkeypatch.setattr(
        synthesizer,
        "_make_client",
        lambda: pytest.fail("environment client must not be created"),
    )
    monkeypatch.setattr(
        orchestrator,
        "retrieve",
        lambda **kwargs: _chunks(str(kwargs["dimension"])),
    )

    result = run_dimension(
        topic="vision transformer",
        dimension="Method",
        index_dir="unused-index",
        chunks_path="unused-chunks.json",
        client=client,
    )

    assert calls == [
        "claude-haiku-4-5-20251001",
        "claude-haiku-4-5-20251001",
        "claude-sonnet-4-6",
    ]
    assert result["status"] == "degraded"
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("status", ["partial", "degraded", "failed"])
def test_analysis_run_preserves_non_success_outcomes(
    monkeypatch: pytest.MonkeyPatch,
    status: str,
) -> None:
    _calls, client = _install_pipeline(monkeypatch, outcome_status=status)

    run = analyze(_request(), _workspace(), client)

    assert run.sprint2_result["status"] == status
    assert run.sprint2_result["model_stages"]["synthesis"]


def test_all_five_runs_in_canonical_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, client = _install_pipeline(monkeypatch)
    workspace = _workspace()
    events: list[ProgressEvent] = []

    runs = analyze_all(
        _request(),
        workspace,
        client,
        progress_callback=events.append,
    )

    assert tuple(run.request.dimension for run in runs) == CANONICAL_DIMENSIONS
    assert workspace.analysis_runs == list(runs)
    assert calls[::3] == [f"retrieve:{dimension}" for dimension in CANONICAL_DIMENSIONS]
    assert {(event.dimension_index, event.total_dimensions) for event in events} == {
        (1, 5),
        (2, 5),
        (3, 5),
        (4, 5),
        (5, 5),
    }
    assert [(event.dimension_index, event.sequence) for event in events] == [
        (dimension_index, sequence) for dimension_index in range(1, 6) for sequence in range(1, 9)
    ]


def test_failure_in_dimension_three_preserves_first_two_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, client = _install_pipeline(monkeypatch, fail_dimension="Dataset")
    workspace = _workspace()
    events: list[ProgressEvent] = []

    with pytest.raises(RuntimeError, match="Dataset"):
        analyze_all(
            _request(),
            workspace,
            client,
            progress_callback=events.append,
        )

    assert [run.request.dimension for run in workspace.analysis_runs] == [
        "Problem",
        "Method",
    ]
    assert calls[-1] == "retrieve:Dataset"
    assert events[-1].dimension == "Dataset"
    assert (events[-1].stage, events[-1].state) == ("retrieval", "failed")
    assert (events[-1].dimension_index, events[-1].total_dimensions) == (3, 5)
