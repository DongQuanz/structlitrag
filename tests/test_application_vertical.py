"""Offline proof of the Streamlit-free application-service vertical."""

from __future__ import annotations

import builtins
import json
import socket
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.application import (
    EVALUATION_CLIENT_POLICY,
    WORKSPACE_SCHEMA_VERSION,
    AnalysisRequest,
    WorkspaceExport,
    build_corpus_manifest,
    build_or_load_index,
    load_corpus_manifest,
    persist_corpus_manifest,
)
from src.application import client_policy as client_policy_module
from src.application.index_manifest import IndexBuildConfig
from src.application.index_service import (
    GENERATIONS_DIRECTORY,
    IndexLifecycleState,
    inspect_index,
)
from src.application.orchestrator import AnalysisWorkspace, analyze
from src.application.progress import ProgressEvent
from src.retrieval import retriever
from src.synthesis.synthesizer import HAIKU_MODEL, SONNET_MODEL

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "application" / "vertical_workflow.json"
ACCEPTED_T03_COMMIT = "4a833623f03e33f0a7b41066bd2480eb522c6476"


@dataclass(frozen=True)
class _TextBlock:
    text: str


class _FixtureMessages:
    def __init__(self, fixture: dict[str, Any], *, sparse_evidence: bool) -> None:
        self._fixture = fixture
        self._sparse_evidence = sparse_evidence
        self.calls: list[dict[str, Any]] = []

    def create(self, **request: Any) -> Any:
        self.calls.append(request)
        model = request["model"]
        prompt = request["messages"][0]["content"]
        expected = self._fixture["expected"]

        if model == HAIKU_MODEL:
            paper = next(paper for paper in self._fixture["papers"] if paper["title"] in prompt)
            text = (
                "N/A"
                if self._sparse_evidence and paper["paper_id"] == "fixture-beta"
                else expected["extractions"][paper["paper_id"]]
            )
        elif model == SONNET_MODEL:
            if self._sparse_evidence:
                raise AssertionError("insufficient evidence must skip the synthesis provider call")
            text = expected["success_synthesis"]
        else:
            raise AssertionError(f"unexpected model boundary: {model}")

        return SimpleNamespace(
            content=[_TextBlock(text)],
            usage=SimpleNamespace(input_tokens=11, output_tokens=7),
        )


class _FixtureClient:
    def __init__(self, fixture: dict[str, Any], *, sparse_evidence: bool = False) -> None:
        self.messages = _FixtureMessages(fixture, sparse_evidence=sparse_evidence)
        self.max_retries = EVALUATION_CLIENT_POLICY.max_transport_retries
        self.timeout = EVALUATION_CLIENT_POLICY.timeout_value


def _load_fixture() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _persist_fixture_corpus(
    fixture: dict[str, Any],
    directory: Path,
) -> tuple[Any, list[dict[str, Any]], Path]:
    chunks = fixture["chunks"]
    manifest = build_corpus_manifest(
        name=fixture["name"],
        created_at=fixture["created_at"],
        papers=fixture["papers"],
        parser=fixture["parser"],
        chunking=fixture["chunking"],
        chunks=chunks,
        redistribution_policy=fixture["redistribution_policy"],
    )
    manifest_path = directory / "corpus_manifest.json"
    chunks_path = directory / "chunks.json"
    persist_corpus_manifest(manifest, manifest_path, chunks=chunks)
    chunks_path.write_text(
        json.dumps(chunks, ensure_ascii=False, sort_keys=True, indent=2),
        encoding="utf-8",
    )
    return load_corpus_manifest(manifest_path), chunks, chunks_path


def _request(
    *,
    corpus_id: str,
    index_id: str,
    topic: str,
    dimension: str,
) -> AnalysisRequest:
    return AnalysisRequest.create(
        corpus_id=corpus_id,
        index_id=index_id,
        topic=topic,
        dimension=dimension,
        top_k=2,
        search_k=2,
        retrieval_policy_version="dimension-retrieval-v1",
        extraction_policy_version="haiku-extraction-v1",
        synthesis_policy_version="sonnet-synthesis-v1",
    )


def _assert_progress_contract(
    events: list[ProgressEvent],
    logical_run_key: str,
    *,
    synthesis_diagnostic_count: int,
) -> None:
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
    assert [event.item_count for event in events] == [None, 2, None, 2, None, 1, None, 1]
    assert {(event.dimension_index, event.total_dimensions) for event in events} == {(1, 1)}
    assert {event.logical_run_key for event in events} == {logical_run_key}
    assert len(events[3].diagnostics) == 2
    assert {diagnostic["paper_id"] for diagnostic in events[3].diagnostics} == {
        "fixture-alpha",
        "fixture-beta",
    }
    assert {diagnostic["stage"] for diagnostic in events[3].diagnostics} == {"extraction"}
    assert {diagnostic["client_policy_id"] for diagnostic in events[3].diagnostics} == {
        EVALUATION_CLIENT_POLICY.policy_id
    }
    assert len(events[5].diagnostics) == synthesis_diagnostic_count
    assert all(diagnostic["stage"] == "synthesis" for diagnostic in events[5].diagnostics)

    serialized = json.dumps(
        [asdict(event) for event in events],
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
    )
    assert [event["sequence"] for event in json.loads(serialized)] == list(range(1, 9))


def _deny_external_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".", 1)[0] == "streamlit":
            raise AssertionError("the vertical workflow must not import Streamlit")
        return real_import(name, *args, **kwargs)

    def blocked_network(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("the vertical workflow attempted network access")

    def blocked_key_lookup(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("the injected-client workflow attempted an API-key lookup")

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(builtins, "print", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(socket, "create_connection", blocked_network)
    monkeypatch.setattr(socket.socket, "connect", blocked_network)
    monkeypatch.setattr(client_policy_module.os, "getenv", blocked_key_lookup)


def test_streamlit_free_vertical_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    streamlit_modules_before = {
        name for name in sys.modules if name.split(".", 1)[0] == "streamlit"
    }
    _deny_external_boundaries(monkeypatch)
    fixture = _load_fixture()
    expected = fixture["expected"]
    corpus, chunks, chunks_path = _persist_fixture_corpus(fixture, tmp_path)

    config = IndexBuildConfig(
        provider="deterministic-fixture",
        model="fixture-embedding",
        revision="v1",
        dimension=4,
        normalized=True,
        index_type="IndexFlatIP",
        metadata_schema_version=1,
    )
    index_root = tmp_path / "index"
    initial = inspect_index(
        corpus_manifest=corpus,
        chunks=chunks,
        index_root=index_root,
        config=config,
    )
    assert initial.status.state is IndexLifecycleState.MISSING
    assert initial.status.safe_action == "build"

    embed_calls: list[tuple[str, ...]] = []

    def deterministic_embedder(records: list[dict[str, Any]]) -> np.ndarray:
        embed_calls.append(tuple(record["chunk_id"] for record in records))
        return np.asarray(
            [expected["chunk_embeddings"][record["chunk_id"]] for record in records],
            dtype=np.float32,
        )

    built = build_or_load_index(
        corpus_manifest=corpus,
        chunks=chunks,
        index_root=index_root,
        config=config,
        embedder=deterministic_embedder,
        show_progress_bar=False,
        created_at="2026-07-28T00:00:01Z",
    )
    reused = build_or_load_index(
        corpus_manifest=corpus,
        chunks=chunks,
        index_root=index_root,
        config=config,
        embedder=lambda _records: pytest.fail("compatible reuse must not embed"),
        show_progress_bar=False,
    )

    assert embed_calls == [tuple(chunk["chunk_id"] for chunk in chunks)]
    assert reused is built
    assert reused.manifest.index_id == built.manifest.index_id
    assert reused.generation == built.generation
    assert reused.status.state is IndexLifecycleState.COMPATIBLE
    assert reused.status.safe_action == "reuse"
    assert reused.status.reason == "validated_manifest_and_artifacts"

    monkeypatch.setattr(
        retriever,
        "_embed_query",
        lambda _query: np.asarray([expected["query_embedding"]], dtype=np.float32),
    )
    generation_path = index_root / GENERATIONS_DIRECTORY / reused.generation
    workspace = AnalysisWorkspace(
        corpus_id=corpus.corpus_id,
        index_id=reused.manifest.index_id,
        index_dir=generation_path,
        chunks_path=chunks_path,
        software_commit=ACCEPTED_T03_COMMIT,
        client_policy_id=EVALUATION_CLIENT_POLICY.policy_id,
    )

    success_client = _FixtureClient(fixture)
    success_events: list[ProgressEvent] = []
    success_run = analyze(
        _request(
            corpus_id=corpus.corpus_id,
            index_id=reused.manifest.index_id,
            topic=expected["success_topic"],
            dimension=expected["dimension"],
        ),
        workspace,
        success_client,
        progress_callback=success_events.append,
        client_policy=EVALUATION_CLIENT_POLICY,
    )

    assert [call["model"] for call in success_client.messages.calls] == [
        HAIKU_MODEL,
        HAIKU_MODEL,
        SONNET_MODEL,
    ]
    assert success_run.sprint2_result["status"] == "success"
    assert success_run.sprint2_result["generation_mode"] == "claude_sonnet"
    assert success_run.sprint2_result["contract_compliant"] is True
    assert success_run.sprint2_result["citations_validated"] is True
    assert success_run.sprint2_result["model_stages"]["synthesis"]["status"] == "success"
    assert len(success_run.usage["model_calls"]) == 3
    _assert_progress_contract(
        success_events,
        success_run.logical_run_key,
        synthesis_diagnostic_count=1,
    )

    sparse_client = _FixtureClient(fixture, sparse_evidence=True)
    sparse_events: list[ProgressEvent] = []
    sparse_run = analyze(
        _request(
            corpus_id=corpus.corpus_id,
            index_id=reused.manifest.index_id,
            topic=expected["non_success_topic"],
            dimension=expected["dimension"],
        ),
        workspace,
        sparse_client,
        progress_callback=sparse_events.append,
        client_policy=EVALUATION_CLIENT_POLICY,
    )

    assert [call["model"] for call in sparse_client.messages.calls] == [HAIKU_MODEL, HAIKU_MODEL]
    assert sparse_run.sprint2_result["status"] == "degraded"
    assert sparse_run.sprint2_result["generation_mode"] == "local_fallback"
    assert sparse_run.sprint2_result["contract_compliant"] is False
    assert sparse_run.sprint2_result["fallback_reason"] == "insufficient_cross_paper_evidence"
    assert sparse_run.sprint2_result["validation_failures"] == ["insufficient_cross_paper_evidence"]
    assert sparse_run.sprint2_result["model_stages"]["synthesis"]["status"] == "not_run"
    assert sparse_run.sprint2_result["model_stages"]["synthesis"]["attempts"] == 0
    assert (
        sparse_run.sprint2_result["model_stages"]["extraction"]["papers_with_unavailable_evidence"]
        == 1
    )
    assert len(sparse_run.usage["model_calls"]) == 2
    _assert_progress_contract(
        sparse_events,
        sparse_run.logical_run_key,
        synthesis_diagnostic_count=0,
    )

    assert workspace.analysis_runs == [success_run, sparse_run]
    export = WorkspaceExport(
        schema_version=WORKSPACE_SCHEMA_VERSION,
        exported_at="2026-07-28T00:01:00Z",
        corpus_manifest=corpus,
        index_id=reused.manifest.index_id,
        analysis_runs=tuple(workspace.analysis_runs),
        extensions={"index_lifecycle": reused.status.to_dict()},
    )
    serialized = export.to_json()
    export_path = tmp_path / "workspace_export.json"
    export_path.write_text(serialized, encoding="utf-8")
    persisted = export_path.read_text(encoding="utf-8")
    reloaded = WorkspaceExport.from_json(persisted)

    assert persisted == serialized
    assert reloaded == export
    assert reloaded.to_dict() == export.to_dict()
    assert reloaded.to_json() == serialized
    assert [run.sprint2_result["status"] for run in reloaded.analysis_runs] == [
        "success",
        "degraded",
    ]
    assert reloaded.extensions["index_lifecycle"] == {
        "state": "compatible",
        "safe_action": "reuse",
        "reason": "validated_manifest_and_artifacts",
    }

    restored_success = reloaded.analysis_runs[0]
    alpha_evidence = restored_success.evidence_records()["fixture-alpha"]
    source_chunk_id = alpha_evidence["source_chunk_ids"][0]
    source_chunk = next(chunk for chunk in chunks if chunk["chunk_id"] == source_chunk_id)
    snapshot = next(
        record
        for record in restored_success.retrieval_snapshot
        if record["chunk_id"] == source_chunk_id
    )
    expected_source = fixture["chunks"][0]

    assert source_chunk_id == "fixture-alpha:method:0000"
    assert alpha_evidence["retrieval_refs"] == [snapshot["retrieval_ref"]]
    assert snapshot["paper_id"] == expected_source["paper_id"]
    assert snapshot["text_ref"] == f"chunk:{source_chunk_id}"
    assert snapshot["char_offset"] == expected_source["char_offset"]
    assert source_chunk["text"] == expected_source["text"]
    assert source_chunk["title"] == expected_source["title"]
    assert source_chunk["authors"] == expected_source["authors"]
    assert source_chunk["year"] == expected_source["year"]
    assert {
        name for name in sys.modules if name.split(".", 1)[0] == "streamlit"
    } == streamlit_modules_before
