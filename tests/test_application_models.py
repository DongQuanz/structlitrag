from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

from src.application.models import (
    ANALYSIS_RUN_SCHEMA_VERSION,
    WORKSPACE_SCHEMA_VERSION,
    AnalysisRequest,
    AnalysisRun,
    CorpusManifest,
    WorkspaceExport,
    canonical_records_digest,
    identity_digest,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "application"
SOFTWARE_COMMIT = "83b1995400f304c29b9e3cb4a47bcb241890635b"
INDEX_ID = "b" * 64
CLIENT_POLICY_ID = identity_digest(
    {
        "identity_type": "client_policy",
        "identity_version": 1,
        "timeout_seconds": "60",
        "max_transport_retries": 0,
        "repair_attempt_limit": 1,
        "mode": "evaluation",
    }
)
PROMPT_HASHES = {
    "extraction": identity_digest(
        {"identity_type": "prompt", "identity_version": 1, "text": "extract"}
    ),
    "synthesis": identity_digest(
        {"identity_type": "prompt", "identity_version": 1, "text": "synthesize"}
    ),
    "repair": identity_digest({"identity_type": "prompt", "identity_version": 1, "text": "repair"}),
}
HAIKU_MODEL = {"id": "claude-haiku-test", "revision": "2026-01-01"}
SONNET_MODEL = {"id": "claude-sonnet-test", "revision": "2026-01-02"}


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _manifest(*, reverse_papers: bool = False, created_at: str = "2026-07-28T00:00:00Z"):
    papers = [
        {
            "paper_id": "1809.04281",
            "source_version": "v3",
            "content_sha256": "1" * 64,
            "title": "Synthetic Attention Study",
        },
        {
            "paper_id": "2002.00741",
            "source_version": "v1",
            "content_sha256": "2" * 64,
            "title": "Synthetic Temporal Study",
        },
    ]
    if reverse_papers:
        papers.reverse()
    chunks_digest = canonical_records_digest(
        [
            {"chunk_id": "1809.04281v3:0001", "text_sha256": "3" * 64},
            {"chunk_id": "2002.00741v1:0001", "text_sha256": "4" * 64},
        ],
        sort_key="chunk_id",
    )
    return CorpusManifest.create(
        name="StructLitRAG Sprint 2 five-paper development corpus v1",
        created_at=created_at,
        papers=papers,
        parser={"implementation_version": "pdf-parser-v1", "config": {"two_column": True}},
        chunking={
            "implementation_version": "chunker-v1",
            "tokenizer_id": "cl100k_base",
            "chunk_size": 512,
            "overlap": 64,
        },
        chunks_digest=chunks_digest,
    )


def _run(
    result: dict[str, Any],
    *,
    manifest: CorpusManifest | None = None,
    started_at: str = "2026-07-28T01:00:00Z",
    completed_at: str = "2026-07-28T01:00:03Z",
    retrieval_snapshot: list[dict[str, Any]] | None = None,
) -> AnalysisRun:
    corpus = manifest or _manifest()
    return AnalysisRun.from_sprint2_result(
        result,
        corpus_id=corpus.corpus_id,
        index_id=INDEX_ID,
        software_commit=SOFTWARE_COMMIT,
        started_at=started_at,
        completed_at=completed_at,
        haiku_model=HAIKU_MODEL,
        sonnet_model=SONNET_MODEL,
        prompt_hashes=PROMPT_HASHES,
        client_policy_id=CLIENT_POLICY_ID,
        retrieval_policy_version="dimension-retrieval-v1",
        extraction_policy_version="haiku-extraction-v1",
        synthesis_policy_version="sonnet-synthesis-v1",
        retrieval_snapshot=retrieval_snapshot,
        usage={"input_tokens": 100, "output_tokens": 50},
        latency_ms=3000,
    )


@pytest.mark.parametrize(
    ("fixture_name", "expected_status"),
    [
        ("success", "success"),
        ("partial", "partial"),
        ("degraded", "degraded"),
        ("failed", "failed"),
        ("unavailable_evidence", "failed"),
    ],
)
def test_all_sprint2_status_fixtures_round_trip_losslessly(
    fixture_name: str,
    expected_status: str,
) -> None:
    sprint2_result = _load_fixture(fixture_name)

    run = _run(sprint2_result)
    restored = AnalysisRun.from_json(run.to_json())

    assert run.schema_version == ANALYSIS_RUN_SCHEMA_VERSION
    assert run.sprint2_result["status"] == expected_status
    assert run.to_sprint2_result() == sprint2_result
    assert restored.to_dict() == run.to_dict()
    assert restored.to_sprint2_result() == sprint2_result


def test_real_sprint2_compatible_success_fixture_preserves_every_current_field() -> None:
    result = _load_fixture("success")
    expected_fields = {
        "topic",
        "dimension",
        "top_k",
        "n_papers",
        "paper_summaries",
        "synthesis",
        "status",
        "generation_mode",
        "contract_compliant",
        "fallback_reason",
        "warnings",
        "citations_validated",
        "validation_failures",
        "observed_word_count",
        "observed_sentence_count",
        "observed_citations",
        "unknown_citations",
        "citation_validation_details",
        "model_stages",
    }

    run = _run(result)

    assert set(run.to_sprint2_result()) == expected_fields
    assert run.to_sprint2_result() == result


def test_unavailable_evidence_remains_distinct_from_run_status() -> None:
    run = _run(_load_fixture("unavailable_evidence"))

    evidence_states = {
        summary["evidence_status"] for summary in run.sprint2_result["paper_summaries"].values()
    }

    assert run.sprint2_result["status"] == "failed"
    assert evidence_states == {"unavailable"}


def test_adapter_detaches_the_nested_sprint2_result() -> None:
    result = _load_fixture("success")
    run = _run(result)

    result["new_additive_field"] = {"changed_after_load": True}
    detached = run.to_sprint2_result()
    detached["paper_summaries"]["1809.04281v3"]["summary"] = "changed"

    assert "new_additive_field" not in run.sprint2_result
    assert run.sprint2_result["paper_summaries"]["1809.04281v3"]["summary"] != "changed"


def test_legacy_result_exposes_unavailable_provenance_without_fabricated_links() -> None:
    run = _run(_load_fixture("success"))

    evidence_records = run.evidence_records()

    assert set(evidence_records) == {"1809.04281v3", "2002.00741v1"}
    assert all(record["provenance_status"] == "unavailable" for record in evidence_records.values())
    assert all(record["source_chunk_ids"] == [] for record in evidence_records.values())
    assert all(record["retrieval_refs"] == [] for record in evidence_records.values())


def test_adapter_captures_embedded_snapshot_and_resolves_current_evidence() -> None:
    result = _load_fixture("success")
    result["retrieval_snapshot"] = [
        {
            "retrieval_ref": "retrieval:0001:1809.04281v3:0001",
            "chunk_id": "1809.04281v3:0001",
            "paper_id": "1809.04281v3",
            "score": 0.91,
            "text_ref": "chunk:1809.04281v3:0001",
            "char_offset": 120,
        }
    ]
    result["paper_summaries"]["1809.04281v3"].update(
        {
            "paper_id": "1809.04281v3",
            "provenance_status": "available",
            "source_chunk_ids": ["1809.04281v3:0001"],
            "retrieval_refs": ["retrieval:0001:1809.04281v3:0001"],
        }
    )

    run = _run(result)

    assert list(run.retrieval_snapshot) == result["retrieval_snapshot"]
    assert run.evidence_records()["1809.04281v3"]["source_chunk_ids"] == ["1809.04281v3:0001"]


def test_analysis_request_is_immutable_and_normalizes_topic() -> None:
    request = AnalysisRequest.create(
        corpus_id="a" * 64,
        index_id=INDEX_ID,
        topic="  cafe\u0301 transformer  ",
        dimension="Method",
        top_k=5,
        search_k=50,
        retrieval_policy_version="retrieval-v1",
        extraction_policy_version="extraction-v1",
        synthesis_policy_version="synthesis-v1",
    )

    assert request.topic == "café transformer"
    with pytest.raises(FrozenInstanceError):
        request.topic = "changed"  # type: ignore[misc]


def test_workspace_export_round_trips_only_versioned_plain_data() -> None:
    manifest = _manifest()
    run = _run(
        _load_fixture("success"),
        manifest=manifest,
        retrieval_snapshot=[
            {
                "chunk_id": "1809.04281v3:0001",
                "paper_id": "1809.04281v3",
                "score": 0.91,
                "char_offset": 120,
            }
        ],
    )
    workspace = WorkspaceExport(
        schema_version=WORKSPACE_SCHEMA_VERSION,
        exported_at="2026-07-28T01:00:04Z",
        corpus_manifest=manifest,
        index_id=INDEX_ID,
        analysis_runs=(run,),
    )

    encoded = workspace.to_json()
    restored = WorkspaceExport.from_json(encoded)
    plain = json.loads(encoded)

    assert restored.to_dict() == workspace.to_dict()
    assert plain["schema_version"] == WORKSPACE_SCHEMA_VERSION
    assert plain["analysis_runs"][0]["sprint2_result"] == _load_fixture("success")
    assert plain["analysis_runs"][0]["retrieval_snapshot"][0]["score"] == 0.91


@pytest.mark.parametrize(
    "unsafe_extension",
    [
        {"client": object()},
        {"faiss_index": object()},
        {"streamlit_state": {"page": "analysis"}},
        {"api_key": "not-allowed"},
        {"exception": RuntimeError("not serializable")},
        {"local_path": "/private/workspace"},
    ],
)
def test_workspace_rejects_clients_indexes_secrets_and_runtime_state(
    unsafe_extension: dict[str, Any],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        WorkspaceExport(
            schema_version=WORKSPACE_SCHEMA_VERSION,
            exported_at="2026-07-28T01:00:04Z",
            corpus_manifest=_manifest(),
            index_id=INDEX_ID,
            analysis_runs=(),
            extensions=unsafe_extension,
        )


def test_malformed_schema_version_and_identity_are_rejected() -> None:
    run = _run(_load_fixture("success"))
    malformed_version = run.to_dict()
    malformed_version["schema_version"] = 2
    malformed_identity = run.to_dict()
    malformed_identity["logical_run_key"] = "0" * 64

    with pytest.raises(ValueError, match="schema_version"):
        AnalysisRun.from_dict(malformed_version)
    with pytest.raises(ValueError, match="logical_run_key"):
        AnalysisRun.from_dict(malformed_identity)


def test_duplicate_json_keys_are_rejected_before_model_construction() -> None:
    duplicate = '{"schema_version":1,"schema_version":1}'

    with pytest.raises(ValueError, match="duplicate JSON object key"):
        AnalysisRun.from_json(duplicate)


def test_workspace_rejects_mismatched_run_identity() -> None:
    manifest = _manifest()
    other_manifest = _manifest(created_at="2026-07-29T00:00:00Z")
    assert other_manifest.corpus_id == manifest.corpus_id
    run = _run(_load_fixture("success"), manifest=manifest)
    wrong_index = "c" * 64

    with pytest.raises(ValueError, match="workspace index"):
        WorkspaceExport(
            schema_version=WORKSPACE_SCHEMA_VERSION,
            exported_at="2026-07-28T01:00:04Z",
            corpus_manifest=other_manifest,
            index_id=wrong_index,
            analysis_runs=(run,),
        )
