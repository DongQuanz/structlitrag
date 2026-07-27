from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.application.models import (
    AnalysisRun,
    CorpusManifest,
    canonical_json,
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
    name: identity_digest({"identity_type": "prompt", "identity_version": 1, "text": text})
    for name, text in {
        "extraction": "extract",
        "synthesis": "synthesize",
        "repair": "repair",
    }.items()
}
HAIKU_MODEL = {"id": "claude-haiku-test", "revision": "2026-01-01"}
SONNET_MODEL = {"id": "claude-sonnet-test", "revision": "2026-01-02"}


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _manifest(*, reverse_papers: bool = False) -> CorpusManifest:
    papers = [
        {
            "paper_id": "1809.04281",
            "source_version": "v3",
            "content_sha256": "1" * 64,
        },
        {
            "paper_id": "2002.00741",
            "source_version": "v1",
            "content_sha256": "2" * 64,
        },
    ]
    if reverse_papers:
        papers.reverse()
    return CorpusManifest.create(
        name="development corpus",
        created_at="2026-07-28T00:00:00Z",
        papers=papers,
        parser={"implementation_version": "parser-v1", "config": {}},
        chunking={
            "implementation_version": "chunker-v1",
            "tokenizer_id": "cl100k_base",
            "chunk_size": 512,
            "overlap": 64,
        },
        chunks_digest="3" * 64,
    )


def _run(
    result: dict[str, Any],
    *,
    started_at: str = "2026-07-28T01:00:00Z",
    completed_at: str = "2026-07-28T01:00:03Z",
) -> AnalysisRun:
    return AnalysisRun.from_sprint2_result(
        result,
        corpus_id=_manifest().corpus_id,
        index_id=INDEX_ID,
        software_commit=SOFTWARE_COMMIT,
        started_at=started_at,
        completed_at=completed_at,
        haiku_model=HAIKU_MODEL,
        sonnet_model=SONNET_MODEL,
        prompt_hashes=PROMPT_HASHES,
        client_policy_id=CLIENT_POLICY_ID,
        retrieval_policy_version="retrieval-v1",
        extraction_policy_version="extraction-v1",
        synthesis_policy_version="synthesis-v1",
    )


def test_fixed_key_order_and_unicode_nfc_vector() -> None:
    composed = {
        "identity_type": "test",
        "identity_version": 1,
        "label": "Café",
    }
    decomposed_reordered = {
        "label": "Cafe\u0301",
        "identity_version": 1,
        "identity_type": "test",
    }

    assert canonical_json(composed) == (
        '{"identity_type":"test","identity_version":1,"label":"Café"}'
    )
    assert identity_digest(composed) == identity_digest(decomposed_reordered)
    assert identity_digest(composed) == (
        "fae191ab8a857f3839a04bd061a256e4960aed55fe0eaf7312bbdcf1be8239d0"
    )


def test_set_like_paper_and_chunk_order_do_not_change_digests() -> None:
    manifest_forward = _manifest(reverse_papers=False)
    manifest_reverse = _manifest(reverse_papers=True)
    chunks = [
        {"chunk_id": "paper-b:0002", "text_sha256": "2" * 64},
        {"chunk_id": "paper-a:0001", "text_sha256": "1" * 64},
    ]

    assert manifest_forward.corpus_id == manifest_reverse.corpus_id
    assert canonical_records_digest(chunks, "chunk_id") == canonical_records_digest(
        list(reversed(chunks)),
        "chunk_id",
    )


def test_semantic_array_order_changes_identity() -> None:
    first = {
        "identity_type": "test",
        "identity_version": 1,
        "pipeline": ["retrieve", "synthesize"],
    }
    second = {
        "identity_type": "test",
        "identity_version": 1,
        "pipeline": ["synthesize", "retrieve"],
    }

    assert identity_digest(first) != identity_digest(second)


def test_timestamp_and_path_changes_do_not_change_logical_run_key_when_excluded() -> None:
    result = _load_fixture("success")
    first_runtime_context = {
        "started_at": "2026-07-28T01:00:00Z",
        "artifact_path": "/tmp/first-run.json",
    }
    second_runtime_context = {
        "started_at": "2026-07-29T02:00:00Z",
        "artifact_path": "/different-host/second-run.json",
    }
    first = _run(
        result,
        started_at=first_runtime_context["started_at"],
        completed_at="2026-07-28T01:00:03Z",
    )
    second = _run(
        result,
        started_at=second_runtime_context["started_at"],
        completed_at="2026-07-29T02:00:03Z",
    )

    assert first_runtime_context["artifact_path"] != second_runtime_context["artifact_path"]
    assert first.run_id != second.run_id
    assert first.logical_run_key == second.logical_run_key


def test_model_revision_and_prompt_text_change_logical_run_key() -> None:
    request_id = _run(_load_fixture("success")).request.request_id
    baseline = AnalysisRun.compute_logical_run_key(
        request_id=request_id,
        software_commit=SOFTWARE_COMMIT,
        haiku_model=HAIKU_MODEL,
        sonnet_model=SONNET_MODEL,
        prompt_hashes=PROMPT_HASHES,
        client_policy_id=CLIENT_POLICY_ID,
    )
    revised_model = AnalysisRun.compute_logical_run_key(
        request_id=request_id,
        software_commit=SOFTWARE_COMMIT,
        haiku_model={**HAIKU_MODEL, "revision": "2026-02-01"},
        sonnet_model=SONNET_MODEL,
        prompt_hashes=PROMPT_HASHES,
        client_policy_id=CLIENT_POLICY_ID,
    )
    revised_prompt = AnalysisRun.compute_logical_run_key(
        request_id=request_id,
        software_commit=SOFTWARE_COMMIT,
        haiku_model=HAIKU_MODEL,
        sonnet_model=SONNET_MODEL,
        prompt_hashes={
            **PROMPT_HASHES,
            "synthesis": identity_digest(
                {
                    "identity_type": "prompt",
                    "identity_version": 1,
                    "text": "changed synthesis prompt",
                }
            ),
        },
        client_policy_id=CLIENT_POLICY_ID,
    )

    assert baseline != revised_model
    assert baseline != revised_prompt


def test_float_identity_field_is_rejected() -> None:
    with pytest.raises(TypeError, match="floats are forbidden"):
        identity_digest(
            {
                "identity_type": "analysis_request",
                "identity_version": 1,
                "temperature": 0.0,
            }
        )


def test_duplicate_set_like_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate chunk_id"):
        canonical_records_digest(
            [
                {"chunk_id": "same", "value": 1},
                {"chunk_id": "same", "value": 2},
            ],
            "chunk_id",
        )
