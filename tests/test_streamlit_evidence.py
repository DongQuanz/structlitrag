"""Offline completed-run evidence and synthesis presentation tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest

from app.components.workspace import apply_readiness_patch, new_workspace_state
from app.result_presentation import (
    SourceChunk,
    SourceLookup,
    _safe_text,
    _source_views,
    build_completed_run_catalog,
    build_source_lookup,
    load_source_lookup_for_run,
)
from src.application.models import AnalysisRun

REPO_ROOT = Path(__file__).parents[1]
APP_PATH = REPO_ROOT / "tests" / "fixtures" / "technical_workspace_app.py"
FIXTURE_DIR = Path(__file__).parent / "fixtures" / "application"
CORPUS_ID = "a" * 64
OTHER_CORPUS_ID = "9" * 64
INDEX_ID = "b" * 64
SOFTWARE_COMMIT = "03c8968747629f84241ee8a7e17ab7f147e9b936"
STARTED_AT = "2026-07-29T04:00:00Z"
COMPLETED_AT = "2026-07-29T04:00:03Z"
CLIENT_POLICY_ID = "c" * 64
PROMPT_HASHES = {
    "extraction": "d" * 64,
    "synthesis": "e" * 64,
    "repair": "f" * 64,
}
HAIKU_MODEL = {"id": "claude-haiku-test", "revision": "2026-01-01"}
SONNET_MODEL = {"id": "claude-sonnet-test", "revision": "2026-01-02"}
PROVIDER_PAYLOAD_VALUES = (
    'provider_payload={"messages":[{"role":"user","content":"PRIVATE PROMPT"}]}',
    '{"messages":[{"role":"user","content":"PRIVATE PROMPT"}],"model":"claude-test"}',
    'request_body={"system":"PRIVATE SYSTEM PROMPT","messages":[]}',
    'response_body={"content":[{"type":"text","text":"PRIVATE RESPONSE"}]}',
    "raw_prompt=PRIVATE RAW PROMPT",
)
PROVIDER_PAYLOAD_VARIANTS = (
    '"provider_request":\n{"tool_calls":[{"name":"PRIVATE TOOL"}]}',
    "provider_response:\n{'response_body': {'private': true}}",
    'prefix {"prompt":"PRIVATE PROMPT"} suffix',
    '{"tool_calls":[{"function":{"name":"PRIVATE TOOL"}}]}',
    "'system_prompt' =\n'PRIVATE SYSTEM PROMPT'",
    "sdk_payload=[{'role':'user','content':'PRIVATE PROMPT'}]",
    "Message(content=[TextBlock(text='PRIVATE RESPONSE')])",
    'prefix [{"role":"user","content":"PRIVATE PROMPT"}] suffix',
    r'quoted="{\"messages\":[{\"role\":\"user\",\"content\":\"PRIVATE PROMPT\"}]}"',
)
STANDALONE_SDK_PAYLOADS = (
    "TextBlock(text='PRIVATE RESPONSE', type='text')",
    "TextBlock(citations=None, text='PRIVATE RESPONSE', type='text')",
    "ContentBlock(type='text', text='PRIVATE RESPONSE')",
    (
        "ToolUseBlock(\n"
        "    id='toolu_123',\n"
        "    input={'query': 'PRIVATE TOOL INPUT'},\n"
        "    name='search',\n"
        "    type='tool_use'\n"
        ")"
    ),
    (
        "ToolResultBlock(\n"
        "    tool_use_id='toolu_123',\n"
        "    content='PRIVATE TOOL RESULT',\n"
        "    is_error=False,\n"
        "    type='tool_result'\n"
        ")"
    ),
)
STANDALONE_SDK_SURROUNDING_VARIANTS = (
    "prefix [TextBlock(text='PRIVATE RESPONSE', type='text')] suffix",
    (
        "wrapper=(ContentBlock(type='text', text='PRIVATE RESPONSE'), "
        "ToolUseBlock(id='toolu_123', name='search', input={'query': 'PRIVATE'}))"
    ),
    (
        "MessageParam(\n"
        "    role='user',\n"
        "    content=[TextBlock(text='PRIVATE PROMPT', type='text')]\n"
        ")"
    ),
    "Message(role='assistant', content=[ContentBlock(type='text', text='PRIVATE')])",
)


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _run_record(
    result: dict[str, Any],
    *,
    suffix: str,
    completed_at: str = COMPLETED_AT,
    corpus_id: str = CORPUS_ID,
    index_id: str = INDEX_ID,
) -> dict[str, Any]:
    run = AnalysisRun.from_sprint2_result(
        result,
        corpus_id=corpus_id,
        index_id=index_id,
        software_commit=SOFTWARE_COMMIT,
        started_at=STARTED_AT,
        completed_at=completed_at,
        haiku_model=HAIKU_MODEL,
        sonnet_model=SONNET_MODEL,
        prompt_hashes=PROMPT_HASHES,
        client_policy_id=CLIENT_POLICY_ID,
        retrieval_policy_version="dimension-retrieval-v1",
        extraction_policy_version="haiku-extraction-v1",
        synthesis_policy_version="sonnet-synthesis-v1",
    )
    plain = run.to_dict()
    plain["run_id"] = f"{run.logical_run_key[:12]}-20260729T040000Z-{suffix}"
    return AnalysisRun.from_dict(plain).to_dict()


def _provenance_result() -> dict[str, Any]:
    result = _fixture("success")
    snapshot = [
        {
            "retrieval_ref": "retrieval:0001:1809.04281v3:0001",
            "chunk_id": "1809.04281v3:0001",
            "paper_id": "1809.04281v3",
            "score": 0.91,
            "text_ref": "chunk:1809.04281v3:0001",
            "char_offset": 120,
        },
        {
            "retrieval_ref": "retrieval:0002:2002.00741v1:0001",
            "chunk_id": "2002.00741v1:0001",
            "paper_id": "2002.00741v1",
            "score": 0.82,
            "text_ref": "chunk:2002.00741v1:0001",
            "char_offset": None,
        },
    ]
    result["retrieval_snapshot"] = snapshot
    links = {
        "1809.04281v3": (
            "Smith2018",
            "1809.04281v3:0001",
            "retrieval:0001:1809.04281v3:0001",
        ),
        "2002.00741v1": (
            "Lee2020",
            "2002.00741v1:0001",
            "retrieval:0002:2002.00741v1:0001",
        ),
    }
    for paper_id, (grounding_key, chunk_id, retrieval_ref) in links.items():
        result["paper_summaries"][paper_id].update(
            {
                "paper_id": paper_id,
                "provenance_status": "available",
                "grounding_key": grounding_key,
                "source_chunk_ids": [chunk_id],
                "retrieval_refs": [retrieval_ref],
            }
        )
    result["citation_registry"] = [
        {
            "paper_id": "1809.04281v3",
            "grounding_key": "Smith2018",
            "render_number": 1,
        },
        {
            "paper_id": "2002.00741v1",
            "grounding_key": "Lee2020",
            "render_number": 2,
        },
    ]
    return result


def _repair_result() -> dict[str, Any]:
    result = _provenance_result()
    result["model_stages"]["synthesis"].update(
        {
            "status": "success_after_repair",
            "api_completed": True,
            "attempts": 2,
            "repair_attempted": True,
            "repair_api_completed": True,
            "initial_validation_failures": ["missing_terminal_citation"],
            "repair_validation_failures": [],
            "initial_missing_terminal_citation_indexes": [1],
            "repair_missing_terminal_citation_indexes": [],
        }
    )
    return result


def _failed_non_insufficient_result() -> dict[str, Any]:
    result = _fixture("failed")
    result.update(
        {
            "fallback_reason": "synthesis_api_error",
            "warnings": ["Synthesis did not complete."],
            "validation_failures": ["synthesis_failed"],
        }
    )
    result["model_stages"]["synthesis"].update(
        {
            "status": "api_error",
            "attempts": 1,
            "repair_attempted": False,
        }
    )
    return result


def _provider_payload_result() -> dict[str, Any]:
    result = _provenance_result()
    first, second, third, fourth, fifth = PROVIDER_PAYLOAD_VALUES
    paper = result["paper_summaries"]["1809.04281v3"]
    paper.update(
        {
            "title": first,
            "authors": [second],
            "year": third,
            "summary": third,
            "model": fifth,
            "fallback_reason": fourth,
        }
    )
    result.update(
        {
            "synthesis": second,
            "fallback_reason": first,
            "warnings": [
                "One or more paper summaries used local extraction fallback.",
                "No relevant paper summaries were available for synthesis.",
                *PROVIDER_PAYLOAD_VALUES,
            ],
            "observed_citations": ["[Smith2018]", fourth],
            "unknown_citations": [fifth],
        }
    )
    result["citation_validation_details"]["sentences"] = [
        {
            "index": 1,
            "has_recognized_citation": True,
            "has_terminal_citation": True,
            "observed_citations": [fourth],
        }
    ]
    result["model_stages"]["extraction"].update(
        {
            "model": second,
            "fallback_reasons": ["extraction_failure", fifth],
        }
    )
    result["model_stages"]["synthesis"]["model"] = third
    return result


def _standalone_sdk_payload_result() -> dict[str, Any]:
    result = _provenance_result()
    warning, synthesis, summary, evidence_model, synthesis_model = STANDALONE_SDK_PAYLOADS
    paper = result["paper_summaries"]["1809.04281v3"]
    paper.update(
        {
            "summary": summary,
            "model": evidence_model,
        }
    )
    result.update(
        {
            "synthesis": synthesis,
            "warnings": [
                "One or more paper summaries used local extraction fallback.",
                "No relevant paper summaries were available for synthesis.",
                warning,
            ],
        }
    )
    result["model_stages"]["synthesis"]["model"] = synthesis_model
    return result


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
            "text": "EXACT ATTENTION SOURCE TEXT",
            "token_count": 5,
            "char_offset": 120,
        },
        {
            "chunk_id": "2002.00741v1:0001",
            "paper_id": "2002.00741v1",
            "title": "Synthetic Temporal Study",
            "authors": ["B. Lee"],
            "year": 2020,
            "chunk_index": 0,
            "total_chunks": 1,
            "text": "EXACT TEMPORAL SOURCE TEXT",
            "token_count": 5,
            "char_offset": None,
        },
    ]


def _catalog(
    records: list[Any],
    *,
    corpus_id: str | None = CORPUS_ID,
    index_id: str | None = INDEX_ID,
    lookup: SourceLookup | None = None,
):
    return build_completed_run_catalog(
        records,
        current_corpus_id=corpus_id,
        current_index_id=index_id,
        source_lookup=lookup,
    )


def _run_app_test(records: list[dict[str, Any]], body: str) -> None:
    setup = f"""
import importlib.abc
import json
import socket
import sys
from types import SimpleNamespace
from streamlit.testing.v1 import AppTest

FORBIDDEN_PREFIXES = {{
    "src.application.orchestrator",
    "src.application.index_service",
    "src.retrieval",
    "src.synthesis",
    "anthropic",
    "faiss",
    "sentence_transformers",
}}

def is_forbidden(name):
    return any(name == prefix or name.startswith(prefix + ".") for prefix in FORBIDDEN_PREFIXES)

class ForbiddenFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        del path, target
        if is_forbidden(fullname):
            raise ImportError("forbidden passive presentation import: " + fullname)
        return None

def reject_network(*args, **kwargs):
    del args, kwargs
    raise AssertionError("evidence UI attempted network access")

socket.create_connection = reject_network
socket.socket.connect = reject_network
sys.meta_path.insert(0, ForbiddenFinder())

import app.result_presentation as presentation
from app.components.workspace import WORKSPACE_SESSION_KEY, new_workspace_state
from app.runtime_cache import clear_source_resource_cache, get_cached_source_lookup

APP_PATH = {str(APP_PATH)!r}
CORPUS_ID = {CORPUS_ID!r}
INDEX_ID = {INDEX_ID!r}
RECORDS = json.loads({json.dumps(records)!r})
CHUNKS = json.loads({json.dumps(_chunks())!r})

def workspace_with_runs():
    workspace = new_workspace_state()
    workspace["corpus_id"] = CORPUS_ID
    workspace["index_id"] = {INDEX_ID!r}
    workspace["corpus"]["corpus_id"] = CORPUS_ID
    workspace["analysis"]["runs"] = RECORDS
    return workspace

def start_app():
    clear_source_resource_cache()
    app = AppTest.from_file(APP_PATH, default_timeout=12)
    app.run()
    assert not app.exception, [item.value for item in app.exception]
    app.session_state[WORKSPACE_SESSION_KEY] = workspace_with_runs()
    app.run()
    assert not app.exception, [item.value for item in app.exception]
    return app

def button(app, label):
    return next(item for item in app.button if item.label == label)

def run_selector(app):
    return next(item for item in app.selectbox if item.label == "Completed run")

def select_run(app, run_id):
    run_selector(app).select(run_id).run()

def rendered_text(app):
    groups = (
        app.title,
        app.subheader,
        app.markdown,
        app.caption,
        app.info,
        app.warning,
        app.error,
        app.success,
        app.text,
    )
    return "\\n".join(str(item.value) for group in groups for item in group)
"""
    result = subprocess.run(
        [sys.executable, "-c", setup + body],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, (
        f"evidence AppTest failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_completed_runs_restore_through_accepted_model_and_keep_exact_instances() -> None:
    first = _run_record(_fixture("success"), suffix="instance01")
    second = _run_record(_fixture("success"), suffix="instance02")
    assert first["logical_run_key"] == second["logical_run_key"]

    restored: list[str] = []

    def restore(record: dict[str, Any]) -> AnalysisRun:
        restored.append(record["run_id"])
        return AnalysisRun.from_dict(record)

    catalog = build_completed_run_catalog(
        [first, second],
        current_corpus_id=CORPUS_ID,
        current_index_id=INDEX_ID,
        restore_run=restore,
    )

    assert len(catalog.runs) == 2
    assert len({run.identity.run_id for run in catalog.runs}) == 2
    assert len({run.identity.logical_run_key for run in catalog.runs}) == 1
    assert catalog.selected(first["run_id"]).identity.run_id == first["run_id"]
    assert set(restored) == {first["run_id"], second["run_id"]}
    for run in catalog.runs:
        assert "Method" in run.identity.label
        assert "attention mechanism transformer" in run.identity.label
        assert run.identity.run_id[:12] in run.identity.label
        assert run.identity.logical_run_key[:12] in run.identity.label
        assert COMPLETED_AT in run.identity.label


def test_active_evidence_catalog_requires_exact_corpus_and_index_and_keeps_repeats() -> None:
    active_first = _run_record(_fixture("success"), suffix="active01")
    active_second = _run_record(_fixture("success"), suffix="active02")
    stale_index = _run_record(_fixture("success"), suffix="staleidx", index_id="8" * 64)
    stale_corpus = _run_record(
        _fixture("success"),
        suffix="stalecor",
        corpus_id=OTHER_CORPUS_ID,
        index_id="7" * 64,
    )
    history = [stale_corpus, active_first, stale_index, active_second]

    catalog = _catalog(history)

    assert {run.identity.run_id for run in catalog.runs} == {
        active_first["run_id"],
        active_second["run_id"],
    }
    assert catalog.selected(stale_index["run_id"]).identity.run_id != stale_index["run_id"]
    assert [record["run_id"] for record in history] == [
        stale_corpus["run_id"],
        active_first["run_id"],
        stale_index["run_id"],
        active_second["run_id"],
    ]


def test_identity_change_preserves_history_and_resets_active_presentation_and_outcome() -> None:
    next_index_id = "8" * 64
    old_run = _run_record(_fixture("success"), suffix="oldindex")
    active_run = _run_record(
        _fixture("degraded"),
        suffix="newindex",
        index_id=next_index_id,
    )
    workspace = new_workspace_state()
    workspace["corpus_id"] = CORPUS_ID
    workspace["index_id"] = INDEX_ID
    workspace["index_generation"] = "old-generation"
    workspace["analysis"].update(
        {
            "pending_plan": {"plan_id": "pending"},
            "active_plan": {"plan_id": "active"},
            "progress": [{"state": "running"}],
            "runs": [old_run, active_run],
        }
    )
    workspace["presentation"].update(
        {
            "selected_run_id": old_run["run_id"],
            "source_lookup_status": "available",
            "source_lookup_code": "source_lookup_available",
            "source_lookup_corpus_id": CORPUS_ID,
        }
    )
    workspace["outcome"] = {
        "state": "success",
        "run_ids": [old_run["run_id"]],
        "message": "Old active outcome.",
    }

    apply_readiness_patch(
        workspace,
        {
            "corpus": {"source_mode": "fixed_local", "corpus_id": CORPUS_ID},
            "index": {"index_id": next_index_id, "generation": "new-generation"},
            "readiness": {
                "state": "ready",
                "reason": "Exact replacement index is ready.",
                "analysis_eligible": True,
            },
            "operation": {
                "state": "idle",
                "stage": "inspection",
                "code": "index_ready",
                "message": "Exact replacement index is ready.",
            },
        },
    )

    assert workspace["analysis"]["runs"] == [old_run, active_run]
    assert workspace["analysis"]["pending_plan"] is None
    assert workspace["analysis"]["active_plan"] is None
    assert workspace["analysis"]["progress"] == []
    assert workspace["presentation"] == new_workspace_state()["presentation"]
    assert workspace["outcome"]["state"] == "degraded"
    assert workspace["outcome"]["run_ids"] == [active_run["run_id"]]


def test_catalog_fails_safely_for_missing_and_invalid_records() -> None:
    valid = _run_record(_fixture("success"), suffix="valid001")
    malformed = dict(valid)
    malformed["run_id"] = "not-a-run"

    catalog = _catalog([None, malformed, {"schema_version": 1}])

    assert catalog.runs == ()
    assert catalog.invalid_record_count == 3
    assert catalog.selected(valid["run_id"]) is None


@pytest.mark.parametrize(
    ("result", "expected_status", "insufficient", "repair"),
    [
        (_fixture("success"), "success", False, False),
        (_repair_result(), "success", False, True),
        (_fixture("partial"), "partial", False, False),
        (_fixture("degraded"), "degraded", False, False),
        (_failed_non_insufficient_result(), "failed", False, False),
        (_fixture("failed"), "failed", True, False),
        (_fixture("unavailable_evidence"), "failed", True, False),
    ],
)
def test_structured_outcome_states_remain_distinct(
    result: dict[str, Any],
    expected_status: str,
    insufficient: bool,
    repair: bool,
) -> None:
    run = _catalog([_run_record(result, suffix="state001")]).runs[0]

    assert run.identity.final_state == expected_status
    assert run.synthesis.status == expected_status
    assert run.synthesis.insufficient_evidence is insufficient
    assert run.synthesis.successful_repair is repair
    if expected_status == "partial":
        assert run.synthesis.contract_compliant is True
        assert run.synthesis.status != "success"
    if expected_status == "degraded":
        assert run.synthesis.generation_mode == "local_fallback"
        assert run.synthesis.contract_compliant is False
        assert run.synthesis.status != "success"


def test_successful_repair_is_successful_provenance_with_initial_failures() -> None:
    synthesis = _catalog([_run_record(_repair_result(), suffix="repair01")]).runs[0].synthesis

    assert synthesis.status == "success"
    assert synthesis.contract_compliant is True
    assert synthesis.successful_repair is True
    assert synthesis.synthesis_stage is not None
    assert synthesis.synthesis_stage.status == "success_after_repair"
    assert synthesis.synthesis_stage.attempts == 2
    assert synthesis.synthesis_stage.repair_attempted is True
    assert synthesis.synthesis_stage.repair_api_completed is True
    assert synthesis.synthesis_stage.initial_validation_failures == ("missing_terminal_citation",)
    assert synthesis.synthesis_stage.repair_validation_failures == ()


def test_evidence_cards_preserve_exact_fields_and_fallback_distinctions() -> None:
    partial = _catalog([_run_record(_fixture("partial"), suffix="partial1")]).runs[0]
    by_id = {record.paper_id: record for record in partial.evidence}

    fallback = by_id["1809.04281v3"]
    assert fallback.title == "Synthetic Attention Study"
    assert fallback.authors == ("A. Smith",)
    assert fallback.year == 2018
    assert fallback.evidence_status == "usable"
    assert fallback.extraction_status == "degraded"
    assert fallback.generation_mode == "local_fallback"
    assert fallback.model is None
    assert fallback.fallback_reason == "extraction_failure"

    model = by_id["2002.00741v1"]
    assert model.extraction_status == "success"
    assert model.generation_mode == "claude_haiku"
    assert model.model == "claude-haiku-test"
    assert model.fallback_reason is None


def test_unavailable_per_paper_evidence_has_no_fabricated_excerpt_or_links() -> None:
    run = _catalog([_run_record(_fixture("unavailable_evidence"), suffix="unavail1")]).runs[0]

    assert run.synthesis.insufficient_evidence is True
    for evidence in run.evidence:
        assert evidence.evidence_status == "unavailable"
        assert evidence.summary is None
        assert evidence.source_chunk_ids == ()
        assert evidence.retrieval_refs == ()
        assert evidence.sources == ()


def test_exact_source_resolution_uses_snapshot_score_offset_and_chunk_text() -> None:
    lookup = build_source_lookup(CORPUS_ID, _chunks())
    run = _catalog(
        [_run_record(_provenance_result(), suffix="source01")],
        lookup=lookup,
    ).runs[0]
    evidence = {record.paper_id: record for record in run.evidence}

    attention = evidence["1809.04281v3"]
    assert attention.grounding_key == "Smith2018"
    assert attention.source_chunk_ids == ("1809.04281v3:0001",)
    assert attention.retrieval_refs == ("retrieval:0001:1809.04281v3:0001",)
    assert attention.sources[0].status == "resolved"
    assert attention.sources[0].retrieval_score == 0.91
    assert attention.sources[0].char_offset == 120
    assert attention.sources[0].text == "EXACT ATTENTION SOURCE TEXT"

    temporal = evidence["2002.00741v1"].sources[0]
    assert temporal.status == "resolved"
    assert temporal.retrieval_score == 0.82
    assert temporal.char_offset is None
    assert temporal.text == "EXACT TEMPORAL SOURCE TEXT"


def test_source_lookup_rejects_duplicate_or_malformed_accepted_chunks() -> None:
    duplicate = _chunks()
    duplicate[1]["chunk_id"] = duplicate[0]["chunk_id"]
    malformed = _chunks()
    del malformed[0]["token_count"]

    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        build_source_lookup(CORPUS_ID, duplicate)
    with pytest.raises(ValueError, match="missing required keys"):
        build_source_lookup(CORPUS_ID, malformed)


def _one_source_view(
    *,
    snapshot: list[dict[str, Any]] | None = None,
    lookup: SourceLookup | None = None,
    current_corpus_id: str | None = CORPUS_ID,
):
    default_snapshot = _provenance_result()["retrieval_snapshot"][:1]
    return _source_views(
        paper_id="1809.04281v3",
        evidence_status="usable",
        provenance_status="available",
        source_chunk_ids=("1809.04281v3:0001",),
        retrieval_refs=("retrieval:0001:1809.04281v3:0001",),
        retrieval_snapshot=snapshot if snapshot is not None else default_snapshot,
        run_corpus_id=CORPUS_ID,
        current_corpus_id=current_corpus_id,
        source_lookup=lookup,
    )[0]


def test_missing_and_mismatched_retrieval_references_fail_explicitly() -> None:
    assert _one_source_view(snapshot=[]).status == "missing_retrieval_reference"
    mismatch = _provenance_result()["retrieval_snapshot"][:1]
    mismatch[0]["paper_id"] = "different-paper"
    assert _one_source_view(snapshot=mismatch).status == "mismatched_retrieval_reference"


def test_duplicate_retrieval_reference_fails_explicitly() -> None:
    snapshot = _provenance_result()["retrieval_snapshot"][:1]
    snapshot.append(dict(snapshot[0]))

    assert _one_source_view(snapshot=snapshot).status == "duplicate_retrieval_reference"


def test_missing_duplicate_and_mismatched_source_chunks_fail_explicitly() -> None:
    missing = SourceLookup(CORPUS_ID, MappingProxyType({}))
    duplicate_chunk = SourceChunk(
        "1809.04281v3:0001",
        "1809.04281v3",
        "EXACT ATTENTION SOURCE TEXT",
    )
    duplicate = SourceLookup(
        CORPUS_ID,
        MappingProxyType({"1809.04281v3:0001": (duplicate_chunk, duplicate_chunk)}),
    )
    mismatched = SourceLookup(
        CORPUS_ID,
        MappingProxyType(
            {
                "1809.04281v3:0001": (
                    SourceChunk(
                        "1809.04281v3:0001",
                        "different-paper",
                        "EXACT ATTENTION SOURCE TEXT",
                    ),
                )
            }
        ),
    )

    assert _one_source_view(lookup=missing).status == "missing_source_chunk"
    assert _one_source_view(lookup=duplicate).status == "duplicate_source_identity"
    assert _one_source_view(lookup=mismatched).status == "mismatched_source_paper"


def test_unloaded_lookup_and_mismatched_runtime_corpus_are_explicit() -> None:
    assert _one_source_view().status == "source_lookup_not_loaded"
    assert (
        _one_source_view(current_corpus_id=OTHER_CORPUS_ID).status == "selected_run_corpus_mismatch"
    )


def test_source_text_violating_display_safety_is_omitted() -> None:
    unsafe = replace(
        build_source_lookup(CORPUS_ID, _chunks()),
        records=MappingProxyType(
            {
                "1809.04281v3:0001": (
                    SourceChunk(
                        "1809.04281v3:0001",
                        "1809.04281v3",
                        "secret path /home/reviewer/private and api_key=top-secret",
                    ),
                )
            }
        ),
    )

    source = _one_source_view(lookup=unsafe)

    assert source.status == "source_text_omitted"
    assert source.text is None
    assert source.text_omitted is True


def test_explicit_source_load_requires_matching_identity_and_reuses_runtime_cache() -> None:
    calls: list[str] = []
    cache: dict[str, SourceLookup] = {}

    def loader(_inputs: Any):
        calls.append("load")
        return SimpleNamespace(corpus_id=CORPUS_ID), _chunks()

    mismatch = load_source_lookup_for_run(
        run_corpus_id=CORPUS_ID,
        current_corpus_id=OTHER_CORPUS_ID,
        get_cached_lookup=cache.get,
        cache_lookup=lambda lookup: cache.__setitem__(lookup.corpus_id, lookup),
        source_loader=loader,
    )
    assert mismatch.code == "selected_run_corpus_mismatch"
    assert calls == []

    loaded = load_source_lookup_for_run(
        run_corpus_id=CORPUS_ID,
        current_corpus_id=CORPUS_ID,
        get_cached_lookup=cache.get,
        cache_lookup=lambda lookup: cache.__setitem__(lookup.corpus_id, lookup),
        source_loader=loader,
    )
    reused = load_source_lookup_for_run(
        run_corpus_id=CORPUS_ID,
        current_corpus_id=CORPUS_ID,
        get_cached_lookup=cache.get,
        cache_lookup=lambda lookup: cache.__setitem__(lookup.corpus_id, lookup),
        source_loader=lambda _inputs: pytest.fail("cached source lookup must be reused"),
    )

    assert loaded.status == "available"
    assert loaded.lookup is cache[CORPUS_ID]
    assert reused.lookup is loaded.lookup
    assert calls == ["load"]


def test_wrong_loaded_manifest_identity_fails_without_caching() -> None:
    cache: dict[str, SourceLookup] = {}
    result = load_source_lookup_for_run(
        run_corpus_id=CORPUS_ID,
        current_corpus_id=CORPUS_ID,
        get_cached_lookup=cache.get,
        cache_lookup=lambda lookup: cache.__setitem__(lookup.corpus_id, lookup),
        source_loader=lambda _inputs: (
            SimpleNamespace(corpus_id=OTHER_CORPUS_ID),
            _chunks(),
        ),
    )

    assert result.status == "unavailable"
    assert result.code == "selected_run_corpus_mismatch"
    assert cache == {}


def test_synthesis_detail_and_citation_identities_are_exact_and_separate() -> None:
    view = _catalog([_run_record(_repair_result(), suffix="details1")]).runs[0].synthesis

    assert view.status == "success"
    assert view.generation_mode == "claude_sonnet"
    assert view.contract_compliant is True
    assert view.fallback_reason is None
    assert view.warnings == ()
    assert view.citations_validated is True
    assert view.validation_failures == ()
    assert view.observed_word_count == 156
    assert view.observed_sentence_count == 4
    assert view.observed_citations == ("[Smith2018]", "[Lee2020]")
    assert view.unknown_citations == ()
    assert [
        (item.paper_id, item.grounding_key, item.render_number) for item in view.citation_registry
    ] == [
        ("1809.04281v3", "Smith2018", 1),
        ("2002.00741v1", "Lee2020", 2),
    ]
    assert view.citation_registry_status == "available"
    assert view.extraction_stage is not None
    assert view.extraction_stage.papers_completed_by_model == 2
    assert view.synthesis_stage is not None
    assert view.synthesis_stage.api_completed is True
    assert view.synthesis_stage.attempts == 2


def test_unsafe_optional_values_do_not_reach_detached_views() -> None:
    result = _provenance_result()
    unsafe_values = [
        "/home/reviewer/private/result.json",
        "file:///tmp/provider.json",
        "RuntimeError: provider payload leaked",
        "Traceback (most recent call last): secret",
        "api_key=sk-ant-supersecretvalue",
    ]
    result["warnings"] = ["Safe warning.", *unsafe_values]
    result["raw_prompt"] = "provider prompt must stay private"
    result["provider_payload"] = {"request_body": "provider body must stay private"}
    result["environment_snapshot"] = {"provider_credential_note": "must stay private"}
    result["model_stages"]["synthesis"]["error_message"] = unsafe_values[2]
    result["warnings"].extend(PROVIDER_PAYLOAD_VALUES)
    record = _run_record(result, suffix="safety01")

    view = _catalog([record]).runs[0]
    detached = json.dumps(asdict(view), sort_keys=True)

    assert view.synthesis.warnings == ("Safe warning.",)
    for unsafe in (*unsafe_values, *PROVIDER_PAYLOAD_VALUES):
        assert unsafe not in detached
    for forbidden in (
        "provider prompt must stay private",
        "provider body must stay private",
        "must stay private",
        "ANTHROPIC_API_KEY",
    ):
        assert forbidden not in detached


def test_provider_payloads_are_omitted_from_every_detached_rendered_string_channel() -> None:
    record = _run_record(_provider_payload_result(), suffix="payload1")

    run = _catalog([record]).runs[0]
    detached = json.dumps(asdict(run), sort_keys=True)
    evidence = {item.paper_id: item for item in run.evidence}
    unsafe_evidence = evidence["1809.04281v3"]

    for payload in PROVIDER_PAYLOAD_VALUES:
        assert payload not in detached
    assert unsafe_evidence.title is None
    assert unsafe_evidence.authors == ()
    assert unsafe_evidence.year is None
    assert unsafe_evidence.summary is None
    assert unsafe_evidence.summary_omitted is True
    assert unsafe_evidence.model is None
    assert unsafe_evidence.fallback_reason is None
    assert run.synthesis.synthesis is None
    assert run.synthesis.synthesis_omitted is True
    assert run.synthesis.fallback_reason is None
    assert run.synthesis.warnings == (
        "One or more paper summaries used local extraction fallback.",
        "No relevant paper summaries were available for synthesis.",
    )
    assert run.synthesis.observed_citations == ("[Smith2018]",)
    assert run.synthesis.unknown_citations == ()
    assert run.synthesis.citation_sentences[0].observed_citations == ()
    assert run.synthesis.extraction_stage is not None
    assert run.synthesis.extraction_stage.model is None
    assert run.synthesis.extraction_stage.fallback_reasons == ("extraction_failure",)
    assert run.synthesis.synthesis_stage is not None
    assert run.synthesis.synthesis_stage.model is None


def test_provider_payload_multiline_quoted_json_and_sdk_variants_fail_closed() -> None:
    result = _provenance_result()
    result["warnings"] = list(PROVIDER_PAYLOAD_VARIANTS)
    record = _run_record(result, suffix="variants1")

    run = _catalog([record]).runs[0]
    detached = json.dumps(asdict(run), sort_keys=True)

    assert run.synthesis.warnings == ()
    for payload in PROVIDER_PAYLOAD_VARIANTS:
        assert payload not in detached


def test_standalone_sdk_blocks_are_omitted_from_detached_rendered_channels() -> None:
    record = _run_record(_standalone_sdk_payload_result(), suffix="sdkblock1")

    run = _catalog([record]).runs[0]
    detached = json.dumps(asdict(run), sort_keys=True)
    evidence = {item.paper_id: item for item in run.evidence}["1809.04281v3"]

    for payload in STANDALONE_SDK_PAYLOADS:
        assert payload not in detached
    assert run.synthesis.warnings == (
        "One or more paper summaries used local extraction fallback.",
        "No relevant paper summaries were available for synthesis.",
    )
    assert run.synthesis.synthesis is None
    assert run.synthesis.synthesis_omitted is True
    assert evidence.summary is None
    assert evidence.summary_omitted is True
    assert evidence.model is None
    assert run.synthesis.synthesis_stage is not None
    assert run.synthesis.synthesis_stage.model is None


def test_standalone_sdk_sanitizer_rejects_exact_and_multiline_blocks() -> None:
    for payload in STANDALONE_SDK_PAYLOADS:
        assert _safe_text(payload) is None


def test_standalone_sdk_sanitizer_rejects_nested_surrounding_list_and_tuple_forms() -> None:
    for payload in STANDALONE_SDK_SURROUNDING_VARIANTS:
        assert _safe_text(payload) is None


def test_provider_payload_topic_fails_closed_as_an_invalid_portable_run() -> None:
    result = _provenance_result()
    result["topic"] = PROVIDER_PAYLOAD_VALUES[0]
    record = _run_record(result, suffix="topic001")

    catalog = _catalog([record])

    assert catalog.runs == ()
    assert catalog.invalid_record_count == 1


def test_provider_payload_source_text_is_omitted_without_partial_redaction() -> None:
    source = SourceChunk(
        "1809.04281v3:0001",
        "1809.04281v3",
        PROVIDER_PAYLOAD_VALUES[1],
    )
    lookup = SourceLookup(
        CORPUS_ID,
        MappingProxyType({"1809.04281v3:0001": (source,)}),
    )

    view = _one_source_view(lookup=lookup)

    assert view.status == "source_text_omitted"
    assert view.text is None
    assert view.text_omitted is True


def test_safe_academic_and_json_terminology_survives_payload_boundary() -> None:
    result = _provenance_result()
    safe_json_prose = (
        'The paper discusses the JSON keys "messages", "content", input, and output '
        "without presenting a serialized provider envelope."
    )
    result["warnings"] = [
        "One or more paper summaries used local extraction fallback.",
        "No relevant paper summaries were available for synthesis.",
        safe_json_prose,
    ]
    record = _run_record(result, suffix="positive1")

    run = _catalog(
        [record],
        lookup=build_source_lookup(CORPUS_ID, _chunks()),
    ).runs[0]
    detached = json.dumps(asdict(run), sort_keys=True)

    assert safe_json_prose in run.synthesis.warnings
    for expected in (
        "One or more paper summaries used local extraction fallback.",
        "No relevant paper summaries were available for synthesis.",
        "claude-haiku-test",
        "[Smith2018]",
        "Both synthetic records report explicit attention mechanisms",
        "The paper applies self-attention to sequence modeling.",
        "EXACT ATTENTION SOURCE TEXT",
    ):
        assert expected in detached


def test_sdk_like_academic_prose_without_constructor_payload_remains_visible() -> None:
    safe_values = (
        "An ordinary text block concept remains part of the presentation.",
        "The paper content describes attention over long sequences.",
        "The TextBlock abstraction is discussed conceptually.",
        "Tool use is evaluated as a research method.",
    )
    result = _provenance_result()
    result["warnings"] = list(safe_values)
    record = _run_record(result, suffix="sdkprose1")

    run = _catalog([record]).runs[0]
    detached = json.dumps(asdict(run), sort_keys=True)

    assert run.synthesis.warnings == safe_values
    for value in safe_values:
        assert value in detached


def test_workspace_presentation_state_is_strict_json_without_runtime_sources() -> None:
    record = _run_record(_provenance_result(), suffix="session1")
    workspace = new_workspace_state()
    workspace["analysis"]["runs"] = [record]
    workspace["presentation"].update(
        {
            "selected_run_id": record["run_id"],
            "source_lookup_status": "available",
            "source_lookup_code": "source_lookup_available",
            "source_lookup_corpus_id": CORPUS_ID,
        }
    )

    encoded = json.dumps(workspace, allow_nan=False, sort_keys=True)

    assert json.loads(encoded) == workspace
    assert "EXACT ATTENTION SOURCE TEXT" not in encoded
    assert "SourceLookup" not in encoded
    assert "/home/" not in encoded


def test_passive_rerun_and_exact_selection_do_no_backend_or_source_work() -> None:
    first = _run_record(_provenance_result(), suffix="passive1")
    second = _run_record(_provenance_result(), suffix="passive2")
    second_run_id = second["run_id"]
    _run_app_test(
        [first, second],
        f"""
calls = []

def forbidden_source_loader(_inputs):
    calls.append("source")
    raise AssertionError("passive rendering loaded source chunks")

presentation._default_source_loader = forbidden_source_loader
app = start_app()
text = rendered_text(app)
assert "Canonical paper ID: 1809.04281v3" in text
assert "Final status: success" in text
assert "EXACT ATTENTION SOURCE TEXT" not in text
assert calls == []

app.run()
assert calls == []
select_run(app, {second_run_id!r})
assert app.session_state[WORKSPACE_SESSION_KEY]["presentation"]["selected_run_id"] == {second_run_id!r}
assert calls == []
assert not app.exception, [item.value for item in app.exception]
loaded_forbidden = sorted(name for name in sys.modules if is_forbidden(name))
assert loaded_forbidden == [], loaded_forbidden
""",
    )


def test_provider_payloads_do_not_reach_rendering_or_t04_session_state() -> None:
    record = _run_record(_provider_payload_result(), suffix="payload2")
    _run_app_test(
        [record],
        """
catalog = presentation.build_completed_run_catalog(
    RECORDS,
    current_corpus_id=CORPUS_ID,
    current_index_id=INDEX_ID,
)
assert len(catalog.runs) == 1
RECORDS.clear()
presentation.build_completed_run_catalog = lambda *_args, **_kwargs: catalog

app = start_app()
assert not app.exception, [item.value for item in app.exception]
text = rendered_text(app)
state_text = json.dumps(app.session_state[WORKSPACE_SESSION_KEY], sort_keys=True)
for payload in (
    'provider_payload={"messages":[{"role":"user","content":"PRIVATE PROMPT"}]}',
    '{"messages":[{"role":"user","content":"PRIVATE PROMPT"}],"model":"claude-test"}',
    'request_body={"system":"PRIVATE SYSTEM PROMPT","messages":[]}',
    'response_body={"content":[{"type":"text","text":"PRIVATE RESPONSE"}]}',
    "raw_prompt=PRIVATE RAW PROMPT",
):
    assert payload not in text
    assert payload not in state_text
assert "Synthesis text was omitted by the safe display boundary." in text
assert "Extracted evidence text was omitted by the safe display boundary." in text
assert "One or more paper summaries used local extraction fallback." in text
assert "No relevant paper summaries were available for synthesis." in text
assert "[Smith2018]" in text
""",
    )


def test_standalone_sdk_blocks_do_not_reach_rendering_or_t04_session_state() -> None:
    record = _run_record(_standalone_sdk_payload_result(), suffix="sdkblock2")
    _run_app_test(
        [record],
        f"""
catalog = presentation.build_completed_run_catalog(
    RECORDS,
    current_corpus_id=CORPUS_ID,
    current_index_id=INDEX_ID,
)
assert len(catalog.runs) == 1
RECORDS.clear()
presentation.build_completed_run_catalog = lambda *_args, **_kwargs: catalog

app = start_app()
assert not app.exception, [item.value for item in app.exception]
text = rendered_text(app)
state_text = json.dumps(app.session_state[WORKSPACE_SESSION_KEY], sort_keys=True)
for payload in {STANDALONE_SDK_PAYLOADS!r}:
    assert payload not in text
    assert payload not in state_text
assert "Synthesis text was omitted by the safe display boundary." in text
assert "Extracted evidence text was omitted by the safe display boundary." in text
assert "One or more paper summaries used local extraction fallback." in text
assert "No relevant paper summaries were available for synthesis." in text
""",
    )


def test_provider_payload_source_is_omitted_in_apptest_and_session_state() -> None:
    record = _run_record(_provenance_result(), suffix="payload3")
    payload = PROVIDER_PAYLOAD_VALUES[3]
    _run_app_test(
        [record],
        f"""
CHUNKS[0]["text"] = {payload!r}
presentation._default_source_loader = lambda _inputs: (
    SimpleNamespace(corpus_id=CORPUS_ID),
    CHUNKS,
)
app = start_app()
button(app, "Load source excerpts").click().run()
assert not app.exception, [item.value for item in app.exception]
text = rendered_text(app)
state_text = json.dumps(app.session_state[WORKSPACE_SESSION_KEY], sort_keys=True)
assert {payload!r} not in text
assert {payload!r} not in state_text
assert "The exact source text was omitted by the safe display boundary." in text
""",
    )


def test_standalone_sdk_source_is_omitted_in_apptest_and_session_state() -> None:
    record = _run_record(_provenance_result(), suffix="sdkblock3")
    payload = STANDALONE_SDK_PAYLOADS[-1]
    _run_app_test(
        [record],
        f"""
CHUNKS[0]["text"] = {payload!r}
presentation._default_source_loader = lambda _inputs: (
    SimpleNamespace(corpus_id=CORPUS_ID),
    CHUNKS,
)
app = start_app()
button(app, "Load source excerpts").click().run()
assert not app.exception, [item.value for item in app.exception]
text = rendered_text(app)
state_text = json.dumps(app.session_state[WORKSPACE_SESSION_KEY], sort_keys=True)
assert {payload!r} not in text
assert {payload!r} not in state_text
assert "The exact source text was omitted by the safe display boundary." in text
""",
    )


def test_source_text_loads_only_after_explicit_action_and_then_uses_cache() -> None:
    record = _run_record(_provenance_result(), suffix="explicit1")
    _run_app_test(
        [record],
        """
calls = []

def source_loader(_inputs):
    calls.append("source")
    return SimpleNamespace(corpus_id=CORPUS_ID), CHUNKS

presentation._default_source_loader = source_loader
app = start_app()
assert calls == []
assert "EXACT ATTENTION SOURCE TEXT" not in rendered_text(app)

button(app, "Load source excerpts").click().run()
assert not app.exception, [item.value for item in app.exception]
assert calls == ["source"]
text = rendered_text(app)
assert "EXACT ATTENTION SOURCE TEXT" in text
assert "Retrieval score: 0.91" in text
assert "Character offset: 120" in text
assert "Character offset: unavailable" in text
for forbidden in (
    "Page number",
    "Confidence",
    "Entailment score",
    "Support score",
    "Hallucination rating",
):
    assert forbidden not in text

app.run()
assert calls == ["source"]
assert "EXACT ATTENTION SOURCE TEXT" in rendered_text(app)
""",
    )


def test_reset_clears_t04_selection_and_source_cache_but_preserves_unrelated_state() -> None:
    record = _run_record(_provenance_result(), suffix="reset001")
    _run_app_test(
        [record],
        """
presentation._default_source_loader = lambda _inputs: (
    SimpleNamespace(corpus_id=CORPUS_ID),
    CHUNKS,
)
app = start_app()
button(app, "Load source excerpts").click().run()
assert get_cached_source_lookup(CORPUS_ID) is not None
assert app.session_state[WORKSPACE_SESSION_KEY]["presentation"]["selected_run_id"] == (
    RECORDS[0]["run_id"]
)
app.session_state["unrelated_t04_test"] = {"preserved": True}

button(app, "Reset workspace").click().run()
assert not app.exception, [item.value for item in app.exception]
assert get_cached_source_lookup(CORPUS_ID) is None
assert app.session_state[WORKSPACE_SESSION_KEY]["presentation"] == {
    "selected_run_id": None,
    "source_lookup_status": "not_loaded",
    "source_lookup_code": "source_lookup_not_loaded",
    "source_lookup_corpus_id": None,
}
assert "completed_run_selection" not in app.session_state
assert app.session_state["unrelated_t04_test"] == {"preserved": True}
""",
    )


def test_rendered_structured_outcomes_do_not_collapse_states() -> None:
    records = [
        _run_record(_fixture("success"), suffix="success1"),
        _run_record(_repair_result(), suffix="repair01"),
        _run_record(_fixture("partial"), suffix="partial1"),
        _run_record(_fixture("degraded"), suffix="degrade1"),
        _run_record(_failed_non_insufficient_result(), suffix="failed01"),
        _run_record(_fixture("failed"), suffix="insuff01"),
        _run_record(_fixture("unavailable_evidence"), suffix="unavail1"),
    ]
    by_suffix = {record["run_id"].rsplit("-", 1)[-1]: record["run_id"] for record in records}
    _run_app_test(
        records,
        f"""
presentation._default_source_loader = lambda _inputs: (
    (_ for _ in ()).throw(AssertionError("outcome rendering loaded sources"))
)
app = start_app()

def select(run_id):
    select_run(app, run_id)
    assert not app.exception, [item.value for item in app.exception]
    return (
        [item.value for item in app.success],
        [item.value for item in app.warning],
        [item.value for item in app.error],
        rendered_text(app),
    )

successes, warnings, errors, text = select({by_suffix["success1"]!r})
assert "Success" in successes
assert "Partial" not in warnings
assert "Degraded local fallback — non-compliant" not in warnings

successes, warnings, errors, text = select({by_suffix["repair01"]!r})
assert "Success" in successes
assert "Success after one bounded repair" in successes
assert "Initial validation failures: missing_terminal_citation" in text
assert "Failed" not in errors

successes, warnings, errors, text = select({by_suffix["partial1"]!r})
assert "Partial" in warnings
assert "Success" not in successes

successes, warnings, errors, text = select({by_suffix["degrade1"]!r})
assert "Degraded local fallback — non-compliant" in warnings
assert "Success" not in successes

successes, warnings, errors, text = select({by_suffix["failed01"]!r})
assert "Failed" in errors
assert "Insufficient evidence" not in errors
assert "Success" not in successes

successes, warnings, errors, text = select({by_suffix["insuff01"]!r})
assert "Insufficient evidence" in errors
assert "Failed" not in errors

successes, warnings, errors, text = select({by_suffix["unavail1"]!r})
assert "Insufficient evidence" in errors
assert "Evidence unavailable" in warnings
assert "No usable evidence excerpt is available for this paper." in warnings
assert "N/A" not in text
assert "Insufficient evidence." not in text
""",
    )
