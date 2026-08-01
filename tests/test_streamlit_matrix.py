"""Offline detached-view and AppTest coverage for the literature matrix."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.matrix_presentation import (
    build_matrix_view,
    build_safe_paper_registry,
    restore_completed_matrix_runs,
)
from app.result_presentation import SourceChunk, SourceLookup, build_completed_run_catalog
from src.application.models import AnalysisRun
from src.output.matrix_builder import build_literature_matrix

REPO_ROOT = Path(__file__).parents[1]
APP_PATH = REPO_ROOT / "tests" / "fixtures" / "technical_workspace_app.py"
FIXTURE_DIR = Path(__file__).parent / "fixtures" / "application"
CORPUS_ID = "a" * 64
OTHER_CORPUS_ID = "9" * 64
INDEX_ID = "b" * 64
SOFTWARE_COMMIT = "05a704b79282b97c4e0b084566671c481255dc22"
STARTED_AT = "2026-07-29T12:00:00Z"
COMPLETED_AT = "2026-07-29T12:00:03Z"
CLIENT_POLICY_ID = "c" * 64
PROMPT_HASHES = {
    "extraction": "d" * 64,
    "synthesis": "e" * 64,
    "repair": "f" * 64,
}
HAIKU_MODEL = {"id": "claude-haiku-test", "revision": "2026-01-01"}
SONNET_MODEL = {"id": "claude-sonnet-test", "revision": "2026-01-02"}
TOPIC = "matrix attention"
SYNTHESIS_MARKER = "FINAL SYNTHESIS OUTSIDE MATRIX CELLS"
PAPER_REGISTRY = [
    {
        "paper_id": "1809.04281v3",
        "title": "Synthetic Attention Study",
        "authors": ["A. Smith"],
        "year": 2018,
    },
    {
        "paper_id": "2002.00741v1",
        "title": "Synthetic Temporal Study",
        "authors": ["B. Lee"],
        "year": 2020,
    },
]


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _result(
    dimension: str = "Method",
    *,
    fixture: str = "success",
    summary: str | None = None,
) -> dict[str, Any]:
    result = _fixture(fixture)
    result["topic"] = TOPIC
    result["dimension"] = dimension
    result["synthesis"] = SYNTHESIS_MARKER
    result["retrieval_snapshot"] = [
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
    registry = []
    for render_number, (paper_id, values) in enumerate(links.items(), start=1):
        grounding_key, chunk_id, retrieval_ref = values
        paper_summary = result["paper_summaries"].get(paper_id)
        if not isinstance(paper_summary, dict):
            continue
        paper_summary.update(
            {
                "paper_id": paper_id,
                "provenance_status": "available",
                "grounding_key": grounding_key,
                "source_chunk_ids": [chunk_id],
                "retrieval_refs": [retrieval_ref],
            }
        )
        if summary is not None and paper_id == "1809.04281v3":
            paper_summary["summary"] = summary
        registry.append(
            {
                "paper_id": paper_id,
                "grounding_key": grounding_key,
                "render_number": render_number,
            }
        )
    result["citation_registry"] = registry
    return result


def _run_record(
    dimension: str = "Method",
    *,
    suffix: str,
    fixture: str = "success",
    summary: str | None = None,
    corpus_id: str = CORPUS_ID,
    index_id: str = INDEX_ID,
) -> dict[str, Any]:
    run = AnalysisRun.from_sprint2_result(
        _result(dimension, fixture=fixture, summary=summary),
        corpus_id=corpus_id,
        index_id=index_id,
        software_commit=SOFTWARE_COMMIT,
        started_at=STARTED_AT,
        completed_at=COMPLETED_AT,
        haiku_model=HAIKU_MODEL,
        sonnet_model=SONNET_MODEL,
        prompt_hashes=PROMPT_HASHES,
        client_policy_id=CLIENT_POLICY_ID,
        retrieval_policy_version="dimension-retrieval-v1",
        extraction_policy_version="haiku-extraction-v1",
        synthesis_policy_version="sonnet-synthesis-v1",
    )
    record = run.to_dict()
    record["run_id"] = f"{run.logical_run_key[:12]}-20260729T120000Z-{suffix}"
    return AnalysisRun.from_dict(record).to_dict()


def _matrix_view(
    records: list[dict[str, Any]],
    selection: dict[str, str],
    *,
    source_lookup: SourceLookup | None = None,
):
    restored = restore_completed_matrix_runs(
        records,
        current_corpus_id=CORPUS_ID,
        current_index_id=INDEX_ID,
    )
    matrix = build_literature_matrix(
        corpus_id=CORPUS_ID,
        paper_registry=PAPER_REGISTRY,
        completed_runs=restored.runs,
        selected_run_ids=selection,
        topic=TOPIC if selection else None,
    )
    catalog = build_completed_run_catalog(
        records,
        current_corpus_id=CORPUS_ID,
        current_index_id=INDEX_ID,
        source_lookup=source_lookup,
    )
    return build_matrix_view(matrix, catalog)


def test_safe_manifest_registry_is_sorted_allowlisted_and_fail_closed() -> None:
    manifest = SimpleNamespace(
        papers=[
            {
                "paper_id": "paper-b",
                "title": "Normal title",
                "authors": ["Author B"],
                "year": 2024,
                "source": "arxiv",
                "acquisition_url": "https://example.test",
            },
            {
                "paper_id": "paper-a",
                "title": "/home/private/paper.pdf",
                "authors": ['provider_payload={"messages":[{"content":"PRIVATE"}]}'],
                "year": 2023,
            },
        ]
    )

    registry = build_safe_paper_registry(manifest)

    assert registry == (
        {"paper_id": "paper-a", "title": None, "authors": [], "year": 2023},
        {
            "paper_id": "paper-b",
            "title": "Normal title",
            "authors": ["Author B"],
            "year": 2024,
        },
    )
    serialized = json.dumps(registry, sort_keys=True)
    assert "/home/private" not in serialized
    assert "provider_payload" not in serialized
    assert "acquisition_url" not in serialized
    manifest.papers[0]["paper_id"] = "raw_prompt=PRIVATE"
    with pytest.raises(ValueError, match="paper identity"):
        build_safe_paper_registry(manifest)


def test_restoration_and_detached_matrix_view_are_exact_safe_and_json_serializable() -> None:
    record = _run_record(suffix="detached")
    restored = restore_completed_matrix_runs(
        [record, {"invalid": True}],
        current_corpus_id=CORPUS_ID,
        current_index_id=INDEX_ID,
    )
    view = _matrix_view([record], {"Method": record["run_id"]})
    cell = next(
        item
        for item in view.cells
        if item.paper_id == "1809.04281v3" and item.dimension == "Method"
    )

    assert len(restored.runs) == 1
    assert restored.invalid_record_count == 1
    assert cell.run_id == record["run_id"]
    assert cell.summary == "The paper applies self-attention to sequence modeling."
    assert cell.grounding_key == "Smith2018"
    assert cell.source_chunk_ids == ("1809.04281v3:0001",)
    assert cell.retrieval_refs == ("retrieval:0001:1809.04281v3:0001",)
    detached = json.dumps(asdict(view), ensure_ascii=False, allow_nan=False, sort_keys=True)
    assert SYNTHESIS_MARKER not in detached
    assert "/home/" not in detached
    assert "confidence" not in detached.casefold()
    assert "page_number" not in detached


def test_matrix_catalog_excludes_stale_corpus_and_index_but_keeps_active_repeats() -> None:
    active_first = _run_record(suffix="active01")
    active_second = _run_record(suffix="active02")
    stale_index = _run_record(suffix="staleidx", index_id="8" * 64)
    stale_corpus = _run_record(
        suffix="stalecor",
        corpus_id=OTHER_CORPUS_ID,
        index_id="7" * 64,
    )

    catalog = restore_completed_matrix_runs(
        [stale_corpus, active_first, stale_index, active_second],
        current_corpus_id=CORPUS_ID,
        current_index_id=INDEX_ID,
    )

    assert {run.run_id for run in catalog.runs} == {
        active_first["run_id"],
        active_second["run_id"],
    }
    assert catalog.topics() == (TOPIC,)
    assert {run.run_id for run in catalog.candidates(topic=TOPIC, dimension="Method")} == {
        active_first["run_id"],
        active_second["run_id"],
    }


@pytest.mark.parametrize(
    "unsafe",
    [
        "/home/reviewer/private.txt",
        r"C:\Users\reviewer\private.txt",
        r"\\server\share\private.txt",
        "file:///home/reviewer/private.txt",
        "Traceback (most recent call last):\nRuntimeError: PRIVATE",
        "ANTHROPIC_API_KEY=sk-ant-PRIVATEVALUE123",
        "raw_prompt=PRIVATE RAW PROMPT",
        'provider_payload={"messages":[{"role":"user","content":"PRIVATE"}]}',
        "TextBlock(text='PRIVATE RESPONSE', type='text')",
    ],
)
def test_unsafe_matrix_summary_is_omitted_without_partial_redaction(unsafe: str) -> None:
    record = _run_record(suffix="unsafe01", summary=unsafe)
    view = _matrix_view([record], {"Method": record["run_id"]})
    cell = next(
        item
        for item in view.cells
        if item.paper_id == "1809.04281v3" and item.dimension == "Method"
    )
    serialized = json.dumps(asdict(view), ensure_ascii=False, sort_keys=True)

    assert cell.summary is None
    assert cell.summary_omitted is True
    assert unsafe not in serialized
    assert "PRIVATE" not in serialized


def test_safe_academic_matrix_values_and_exact_cached_source_remain_unchanged() -> None:
    safe_summary = (
        "The TextBlock abstraction is discussed conceptually; content is an academic term "
        "and citation [Smith2018] remains structural."
    )
    record = _run_record(suffix="safeview", summary=safe_summary)
    lookup = SourceLookup(
        corpus_id=CORPUS_ID,
        records={
            "1809.04281v3:0001": (
                SourceChunk(
                    chunk_id="1809.04281v3:0001",
                    paper_id="1809.04281v3",
                    text="EXACT ATTENTION SOURCE TEXT",
                ),
            )
        },
    )
    view = _matrix_view(
        [record],
        {"Method": record["run_id"]},
        source_lookup=lookup,
    )
    cell = next(
        item
        for item in view.cells
        if item.paper_id == "1809.04281v3" and item.dimension == "Method"
    )
    source = cell.sources[0]

    assert cell.summary == safe_summary
    assert cell.model == "claude-haiku-test"
    assert cell.grounding_key == "Smith2018"
    assert source.status == "resolved"
    assert source.retrieval_score == 0.91
    assert source.char_offset == 120
    assert source.text == "EXACT ATTENTION SOURCE TEXT"


def _run_app_test(body: str, *, records: list[dict[str, Any]] | None = None) -> None:
    setup = f"""
import copy
import json
import socket
from streamlit.testing.v1 import AppTest

def reject_network(*args, **kwargs):
    del args, kwargs
    raise AssertionError("matrix AppTest attempted network access")

socket.create_connection = reject_network
socket.socket.connect = reject_network

import app.analysis as analysis
import app.readiness as readiness
import app.result_presentation as presentation
import app.runtime_cache as runtime_cache
from app.components.matrix import MATRIX_WIDGET_KEYS
from app.components.workspace import WORKSPACE_SESSION_KEY, new_workspace_state
from app.result_presentation import build_source_lookup

APP_PATH = {str(APP_PATH)!r}
CORPUS_ID = {CORPUS_ID!r}
OTHER_CORPUS_ID = {OTHER_CORPUS_ID!r}
INDEX_ID = {INDEX_ID!r}
PAPER_REGISTRY = json.loads({json.dumps(PAPER_REGISTRY)!r})
RUN_RECORDS = json.loads({json.dumps(records or [])!r})

calls = {{"inspect": 0, "build": 0, "prepare": 0, "execute": 0, "source": 0}}

def forbidden_inspect():
    calls["inspect"] += 1
    raise AssertionError("matrix rendering inspected corpus readiness")

def forbidden_build(**kwargs):
    del kwargs
    calls["build"] += 1
    raise AssertionError("matrix rendering built an index")

def forbidden_prepare(*args, **kwargs):
    del args, kwargs
    calls["prepare"] += 1
    raise AssertionError("matrix filtering prepared analysis")

def forbidden_execute(*args, **kwargs):
    del args, kwargs
    calls["execute"] += 1
    raise AssertionError("matrix filtering executed analysis")

def forbidden_source(_inputs):
    calls["source"] += 1
    raise AssertionError("matrix rendering loaded source excerpts")

readiness.inspect_fixed_local_readiness = forbidden_inspect
readiness.build_fixed_local_index = forbidden_build
analysis.prepare_analysis_plan = forbidden_prepare
analysis.execute_prepared_plan = forbidden_execute
presentation._default_source_loader = forbidden_source

def matrix_workspace(records=None, corpus_id=CORPUS_ID):
    workspace = new_workspace_state()
    workspace["corpus_id"] = corpus_id
    workspace["index_id"] = INDEX_ID
    workspace["index_generation"] = "matrix-generation"
    workspace["corpus"].update(
        {{
            "corpus_id": corpus_id,
            "fingerprint": corpus_id[:12],
            "name": "Matrix fixture corpus",
            "paper_count": len(PAPER_REGISTRY),
            "chunk_count": 2,
            "paper_registry": copy.deepcopy(PAPER_REGISTRY),
        }}
    )
    workspace["index"].update(
        {{
            "index_id": INDEX_ID,
            "generation": "matrix-generation",
            "lifecycle_state": "compatible",
            "safe_action": "reuse",
        }}
    )
    workspace["readiness"] = {{
        "state": "ready",
        "reason": "Compatible matrix fixture.",
        "analysis_eligible": True,
    }}
    workspace["analysis"]["runs"] = copy.deepcopy(RUN_RECORDS if records is None else records)
    return workspace

def start_app(workspace=None):
    runtime_cache.clear_readiness_resource_cache()
    runtime_cache.clear_analysis_resource_cache()
    runtime_cache.clear_source_resource_cache()
    app = AppTest.from_file(APP_PATH, default_timeout=15)
    app.run()
    assert not app.exception, [item.value for item in app.exception]
    if workspace is not None:
        app.session_state[WORKSPACE_SESSION_KEY] = workspace
        app.run()
        assert not app.exception, [item.value for item in app.exception]
    return app

def button(app, label):
    return next(item for item in app.button if item.label == label)

def selectbox(app, label):
    return next(item for item in app.selectbox if item.label == label)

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
        app.metric,
    )
    values = [str(item.value) for group in groups for item in group]
    values.extend(str(item.label) for item in app.metric)
    values.extend(str(item.label) for item in app.expander)
    return "\\n".join(values)

def matrix_text(app):
    values = []
    for item in app.expander:
        if "×" not in item.label:
            continue
        values.append(str(item.label))
        for group_name in (
            "markdown",
            "caption",
            "info",
            "warning",
            "error",
            "success",
            "text",
        ):
            values.extend(
                str(child.value) for child in getattr(item, group_name, ())
            )
    return "\\n".join(values)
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
        f"matrix AppTest failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_cold_startup_and_ready_empty_matrix_are_passive_and_explicit() -> None:
    _run_app_test(
        """
app = start_app()
assert calls == {"inspect": 0, "build": 0, "prepare": 0, "execute": 0, "source": 0}
app.run()
assert calls == {"inspect": 0, "build": 0, "prepare": 0, "execute": 0, "source": 0}

app.session_state[WORKSPACE_SESSION_KEY] = matrix_workspace([])
app.run()
assert not app.exception, [item.value for item in app.exception]
text = rendered_text(app)
assert "Evidence-derived literature matrix" in text
assert "not_run" in text
assert "Evidence unavailable" not in text
assert calls == {"inspect": 0, "build": 0, "prepare": 0, "execute": 0, "source": 0}
workspace_text = json.dumps(app.session_state[WORKSPACE_SESSION_KEY], sort_keys=True)
assert "source lookup" not in workspace_text.casefold()
assert "EXACT ATTENTION SOURCE TEXT" not in workspace_text
json.dumps(app.session_state.filtered_state, sort_keys=True)
"""
    )


def test_one_method_selection_filters_and_duplicate_instances_make_zero_calls() -> None:
    first = _run_record(suffix="first001", summary="FIRST EXACT EXTRACTION")
    second = copy.deepcopy(first)
    second["run_id"] = f"{first['logical_run_key'][:12]}-20260729T120000Z-second02"
    second["sprint2_result"]["paper_summaries"]["1809.04281v3"]["summary"] = (
        "SECOND EXACT EXTRACTION"
    )
    second = AnalysisRun.from_dict(second).to_dict()
    _run_app_test(
        f"""
app = start_app(matrix_workspace())
text = matrix_text(app)
assert "SECOND EXACT EXTRACTION" in text
assert "FIRST EXACT EXTRACTION" not in text
assert "× Method — evidence" in text
assert "× Problem — not_run" in text
assert {second["run_id"]!r} in text
assert calls == {{"inspect": 0, "build": 0, "prepare": 0, "execute": 0, "source": 0}}

selectbox(app, "Matrix Method run").select({first["run_id"]!r}).run()
assert not app.exception, [item.value for item in app.exception]
text = matrix_text(app)
assert "FIRST EXACT EXTRACTION" in text
assert "SECOND EXACT EXTRACTION" not in text
assert {first["run_id"]!r} in text
assert calls == {{"inspect": 0, "build": 0, "prepare": 0, "execute": 0, "source": 0}}

selectbox(app, "Matrix paper filter").select("1809.04281v3").run()
selectbox(app, "Matrix dimension filter").select("Method").run()
selectbox(app, "Matrix state filter").select("evidence").run()
labels = [item.label for item in app.expander if "×" in item.label]
assert labels == ["1809.04281v3 × Method — evidence"]
assert calls == {{"inspect": 0, "build": 0, "prepare": 0, "execute": 0, "source": 0}}
""",
        records=[first, second],
    )


def test_all_five_mixed_states_keep_canonical_columns_and_exact_extraction_state() -> None:
    fixtures = {
        "Problem": "success",
        "Method": "partial",
        "Dataset": "degraded",
        "Results": "unavailable_evidence",
        "Limitations": "success",
    }
    records = [
        _run_record(
            dimension,
            suffix=f"mixed{index:02d}",
            fixture=fixtures[dimension],
        )
        for index, dimension in enumerate(
            ("Problem", "Method", "Dataset", "Results", "Limitations"),
            start=1,
        )
    ]
    _run_app_test(
        """
app = start_app(matrix_workspace())
labels = [item.label for item in app.expander if "1809.04281v3 ×" in item.label]
assert labels == [
    "1809.04281v3 × Problem — evidence",
    "1809.04281v3 × Method — evidence",
    "1809.04281v3 × Dataset — evidence",
    "1809.04281v3 × Results — unavailable",
    "1809.04281v3 × Limitations — evidence",
]
text = rendered_text(app)
assert "Local extraction fallback" in text
assert "Evidence unavailable" in text
assert "FINAL SYNTHESIS OUTSIDE MATRIX CELLS" in text
assert "Confidence" not in text
assert "Page number" not in text
assert "Entailment" not in text
assert "Support score" not in text
assert "Hallucination" not in text
assert "Factuality" not in text
assert calls == {"inspect": 0, "build": 0, "prepare": 0, "execute": 0, "source": 0}
""",
        records=records,
    )


def test_matrix_reuses_loaded_exact_source_but_never_loads_or_crosses_corpus() -> None:
    record = _run_record(suffix="source01")
    _run_app_test(
        """
app = start_app(matrix_workspace())
assert "EXACT ATTENTION SOURCE TEXT" not in rendered_text(app)
assert calls["source"] == 0

lookup = build_source_lookup(
    CORPUS_ID,
    [
        {
            "chunk_id": "1809.04281v3:0001",
            "paper_id": "1809.04281v3",
            "title": "Synthetic Attention Study",
            "authors": ["A. Smith"],
            "year": 2018,
            "chunk_index": 0,
            "total_chunks": 1,
            "text": "EXACT ATTENTION SOURCE TEXT",
            "token_count": 4,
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
            "token_count": 4,
            "char_offset": None,
        },
    ],
)
runtime_cache.cache_source_lookup(lookup)
app.run()
text = matrix_text(app)
assert "EXACT ATTENTION SOURCE TEXT" in text
assert "Retrieval score: 0.91" in text
assert "Character offset: 120" in text
assert "Character offset: unavailable" in text
assert calls["source"] == 0

app.session_state[WORKSPACE_SESSION_KEY]["corpus_id"] = OTHER_CORPUS_ID
app.session_state[WORKSPACE_SESSION_KEY]["corpus"]["corpus_id"] = OTHER_CORPUS_ID
app.run()
assert "EXACT ATTENTION SOURCE TEXT" not in matrix_text(app)
assert calls["source"] == 0
""",
        records=[record],
    )


def test_matrix_reset_clears_owned_widget_state_without_backend_calls() -> None:
    record = _run_record(suffix="reset001")
    _run_app_test(
        """
app = start_app(matrix_workspace())
selectbox(app, "Matrix paper filter").select("1809.04281v3").run()
app.session_state["unrelated_matrix_value"] = "preserved"
assert any(key in app.session_state for key in MATRIX_WIDGET_KEYS)

button(app, "Reset workspace").click().run()
assert not app.exception, [item.value for item in app.exception]
assert all(key not in app.session_state for key in MATRIX_WIDGET_KEYS)
assert app.session_state["unrelated_matrix_value"] == "preserved"
assert app.session_state[WORKSPACE_SESSION_KEY]["analysis"]["runs"] == []
assert app.session_state[WORKSPACE_SESSION_KEY]["corpus"]["paper_registry"] == []
assert calls == {"inspect": 0, "build": 0, "prepare": 0, "execute": 0, "source": 0}
""",
        records=[record],
    )
