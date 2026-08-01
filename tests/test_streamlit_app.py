"""Integrated offline AppTest coverage for the accepted fixed/local vertical slice."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).parents[1]
APP_PATH = REPO_ROOT / "tests" / "fixtures" / "technical_workspace_app.py"
FIXTURE_DIR = Path(__file__).parent / "fixtures" / "application"


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _provenance_result() -> dict[str, Any]:
    result = _fixture("success")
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


FIXTURES = {
    "success": _provenance_result(),
    "repair": _repair_result(),
    "partial": _fixture("partial"),
    "degraded": _fixture("degraded"),
    "failed": _fixture("failed"),
    "unavailable": _fixture("unavailable_evidence"),
}


def _run_app_test(body: str, *, timeout: int = 90) -> None:
    setup = f"""
import copy
import json
import socket
from dataclasses import replace
from types import SimpleNamespace
from streamlit.testing.v1 import AppTest

def reject_network(*args, **kwargs):
    del args, kwargs
    raise AssertionError("integrated AppTest attempted network access")

socket.create_connection = reject_network
socket.socket.connect = reject_network

import app.analysis as analysis_adapter
import app.readiness as readiness_adapter
import app.result_presentation as presentation_adapter
import app.runtime_cache as runtime_cache
from app.components.workspace import WORKSPACE_SESSION_KEY, new_workspace_state
from app.readiness import ReadinessResult
from src.application import orchestrator
from src.application.client_policy import INTERACTIVE_CLIENT_POLICY
from src.application.errors import ApplicationErrorRecord, ProviderCallError
from src.dimensions import CANONICAL_DIMENSIONS

APP_PATH = {str(APP_PATH)!r}
FIXTURES = json.loads({json.dumps(FIXTURES)!r})
CORPUS_ID = {"a" * 64!r}
INDEX_ID = {"b" * 64!r}
GENERATION = "integrated-generation"
SOFTWARE_COMMIT = {"f67e0bbd4d000af0eae3bea0fc076d43fc341837"!r}

calls = {{
    "inspect": 0,
    "build": 0,
    "prepare": 0,
    "execute": 0,
    "analysis_service": 0,
    "pipeline": [],
    "source": 0,
}}
inspection_result = [None]
build_result = [None]
pipeline_results = {{}}
pipeline_failure_dimension = [None]
provider_failure = [None]
analysis_cache_keys = []

def handle():
    return SimpleNamespace(
        manifest=SimpleNamespace(corpus_id=CORPUS_ID, index_id=INDEX_ID),
        status=SimpleNamespace(state="compatible", safe_action="reuse"),
        generation=GENERATION,
    )

def corpus_view():
    return {{
        "source_mode": "fixed_local",
        "corpus_id": CORPUS_ID,
        "fingerprint": CORPUS_ID[:12],
        "name": "Integrated fixed/local corpus",
        "paper_count": 2,
        "chunk_count": 2,
        "redistribution_policy": "local-only",
        "rights_statuses": ["review-required"],
        "licenses": ["CC-BY-4.0"],
        "policy_warnings": ["Source records remain local-only."],
    }}

def empty_index(state, action):
    return {{
        "index_id": None,
        "fingerprint": None,
        "generation": None,
        "lifecycle_state": state,
        "safe_action": action,
        "disposition": None,
        "embedding_provider": None,
        "embedding_model": None,
        "embedding_revision": None,
        "vector_dimension": None,
        "normalized": None,
        "index_type": None,
        "metadata_schema_version": None,
        "chunk_count": None,
            "reason_code": (state + "_fixture") if state is not None else None,
        "warning": "Explicit index action is required.",
    }}

def compatible_result(disposition="reused"):
    return ReadinessResult(
        corpus=corpus_view(),
        index={{
            "index_id": INDEX_ID,
            "fingerprint": INDEX_ID[:12],
            "generation": GENERATION,
            "lifecycle_state": "compatible",
            "safe_action": "reuse",
            "disposition": disposition,
            "embedding_provider": "fixture-provider",
            "embedding_model": "fixture-model",
            "embedding_revision": "fixture-revision",
            "vector_dimension": 4,
            "normalized": True,
            "index_type": "IndexFlatIP",
            "metadata_schema_version": 1,
            "chunk_count": 2,
            "reason_code": "validated_manifest_and_artifacts",
            "warning": "The active generation passed validation.",
        }},
        readiness={{
            "state": "ready",
            "reason": "The exact fixed/local corpus has a compatible validated index.",
            "analysis_eligible": True,
        }},
        operation={{
            "state": "idle",
            "stage": "index_inspection",
            "code": (
                "inspection_completed"
                if disposition == "reused"
                else disposition + "_compatible_index"
            ),
            "message": "The explicit index operation completed.",
        }},
        handle=handle(),
    )

def lifecycle_result(state):
    action = "build" if state == "missing" else "rebuild"
    return ReadinessResult(
        corpus=corpus_view(),
        index=empty_index(state, action),
        readiness={{
            "state": "not_ready",
            "reason": "Index action required: " + action + ".",
            "analysis_eligible": False,
        }},
        operation={{
            "state": "idle",
            "stage": "index_inspection",
            "code": "inspection_completed",
            "message": "Inspection completed.",
        }},
    )

def failed_result(code="inspection_failed", stage="index_inspection"):
    return ReadinessResult(
        corpus=corpus_view(),
        index=empty_index(None, "inspect"),
        readiness={{
            "state": "not_ready",
            "reason": "A validated compatible index is required.",
            "analysis_eligible": False,
        }},
        operation={{
            "state": "failed",
            "stage": stage,
            "code": code,
            "message": "The explicit operation failed safely.",
        }},
    )

def inspect():
    calls["inspect"] += 1
    result = inspection_result[0]
    if isinstance(result, BaseException):
        raise result
    assert result is not None
    return result

def build(**kwargs):
    calls["build"] += 1
    assert kwargs["expected_corpus_id"] == CORPUS_ID
    assert kwargs["prior_lifecycle_state"] in {{"missing", "stale", "corrupt"}}
    result = build_result[0]
    if isinstance(result, BaseException):
        raise result
    assert result is not None
    return result

readiness_adapter.inspect_fixed_local_readiness = inspect
readiness_adapter.build_fixed_local_index = build

def fixture_for(request):
    template = pipeline_results.get(request.dimension, FIXTURES["success"])
    result = copy.deepcopy(template)
    result["topic"] = request.topic
    result["dimension"] = request.dimension
    result["top_k"] = request.top_k
    return result

def fake_pipeline(request, *, emitter, **kwargs):
    del kwargs
    calls["pipeline"].append(request.dimension)
    emitter.emit("retrieval", "started")
    failure = provider_failure[0]
    if failure is not None:
        raise ProviderCallError(
            failure,
            {{
                "error": failure.to_dict(),
                "provider_payload": {{"messages": ["PRIVATE"]}},
            }},
            source_type="FixtureProviderError",
        )
    if request.dimension == pipeline_failure_dimension[0]:
        raise RuntimeError(
            "failure at /home/reviewer/private Traceback (most recent call last)"
        )
    emitter.emit("retrieval", "completed", item_count=request.top_k)
    emitter.emit("extraction", "started")
    emitter.emit("extraction", "completed", item_count=request.top_k)
    emitter.emit("synthesis", "started")
    emitter.emit("synthesis", "completed", item_count=1)
    return fixture_for(request)

orchestrator._execute_pipeline = fake_pipeline
base_services = analysis_adapter._default_execution_services()
client = SimpleNamespace(
    messages=SimpleNamespace(
        create=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("patched pipeline reached provider")
        )
    ),
    max_retries=INTERACTIVE_CLIENT_POLICY.max_transport_retries,
    timeout=INTERACTIVE_CLIENT_POLICY.timeout_value,
)

def analyze_one(request, workspace, _client=None, **kwargs):
    del _client
    calls["analysis_service"] += 1
    return base_services.analyze(request, workspace, client, **kwargs)

def analyze_all(request, workspace, _client=None, **kwargs):
    del _client
    calls["analysis_service"] += 1
    return base_services.analyze_all(request, workspace, client, **kwargs)

execution_services = replace(
    base_services,
    analyze=analyze_one,
    analyze_all=analyze_all,
)
real_prepare = analysis_adapter.prepare_analysis_plan
real_execute = analysis_adapter.execute_prepared_plan

def prepare(workspace, **kwargs):
    calls["prepare"] += 1
    return real_prepare(
        workspace,
        **kwargs,
        software_commit_resolver=lambda: SOFTWARE_COMMIT,
    )

def execute(workspace, **kwargs):
    calls["execute"] += 1
    original_cache = kwargs["cache_workspace"]

    def capture_cache(key, value):
        if key not in analysis_cache_keys:
            analysis_cache_keys.append(key)
        original_cache(key, value)

    kwargs["cache_workspace"] = capture_cache
    return real_execute(
        workspace,
        **kwargs,
        execution_services=execution_services,
        software_commit_resolver=lambda: SOFTWARE_COMMIT,
        client=client,
    )

analysis_adapter.prepare_analysis_plan = prepare
analysis_adapter.execute_prepared_plan = execute

CHUNKS = [
    {{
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
    }},
    {{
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
    }},
]

def source_loader(_inputs):
    calls["source"] += 1
    return SimpleNamespace(corpus_id=CORPUS_ID), copy.deepcopy(CHUNKS)

presentation_adapter._default_source_loader = source_loader

def start_app():
    runtime_cache.clear_readiness_resource_cache()
    runtime_cache.clear_analysis_resource_cache()
    runtime_cache.clear_source_resource_cache()
    app = AppTest.from_file(APP_PATH, default_timeout=15)
    app.run()
    assert not app.exception, [item.value for item in app.exception]
    return app

def button(app, label):
    return next(item for item in app.button if item.label == label)

def text_input(app, label):
    return next(item for item in app.text_input if item.label == label)

def selectbox(app, label):
    return next(item for item in app.selectbox if item.label == label)

def number_input(app, label):
    return next(item for item in app.number_input if item.label == label)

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
    return "\\n".join(values)

def load_ready(app):
    inspection_result[0] = compatible_result()
    button(app, "Load and inspect fixed/local corpus").click().run()
    assert not app.exception, [item.value for item in app.exception]
    workspace = app.session_state[WORKSPACE_SESSION_KEY]
    assert workspace["readiness"]["analysis_eligible"] is True
    return workspace

def prepare_one(app, topic="integrated attention", dimension="Method", top_k=5):
    text_input(app, "Topic").input(topic).run()
    selectbox(app, "Canonical dimension").select(dimension).run()
    current = number_input(app, "top_k").value
    while current < top_k:
        number_input(app, "top_k").increment().run()
        current += 1
    while current > top_k:
        number_input(app, "top_k").decrement().run()
        current -= 1
    button(app, "Prepare one dimension").click().run()
    assert not app.exception, [item.value for item in app.exception]

def prepare_all(app, topic="integrated attention", top_k=5):
    text_input(app, "Topic").input(topic).run()
    selectbox(app, "Canonical dimension").select("Problem").run()
    current = number_input(app, "top_k").value
    while current < top_k:
        number_input(app, "top_k").increment().run()
        current += 1
    while current > top_k:
        number_input(app, "top_k").decrement().run()
        current -= 1
    button(app, "Prepare all five dimensions").click().run()
    assert not app.exception, [item.value for item in app.exception]

def confirm(app):
    button(app, "Confirm and execute prepared analysis").click().run()
    assert not app.exception, [item.value for item in app.exception]
"""
    result = subprocess.run(
        [sys.executable, "-c", setup + body],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert result.returncode == 0, (
        f"integrated AppTest failed (setup lines: {len(setup.splitlines())})"
        f"\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_fixed_local_readiness_actions_are_explicit_and_passive() -> None:
    _run_app_test(
        """
app = start_app()
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert workspace["readiness"]["state"] == "not_ready"
assert calls == {
    "inspect": 0,
    "build": 0,
    "prepare": 0,
    "execute": 0,
    "analysis_service": 0,
    "pipeline": [],
    "source": 0,
}

app.run()
assert calls["inspect"] == calls["build"] == 0
load_ready(app)
assert calls["inspect"] == 1
assert calls["build"] == 0
assert runtime_cache.get_cached_index_handle(CORPUS_ID, INDEX_ID, GENERATION) is not None

app.run()
assert calls["inspect"] == 1
assert calls["build"] == 0
"""
    )


@pytest.mark.parametrize("state", ["missing", "stale", "corrupt"])
def test_missing_stale_and_corrupt_indexes_require_one_explicit_action(state: str) -> None:
    action = "Build compatible index" if state == "missing" else "Rebuild index"
    disposition = "built" if state == "missing" else "rebuilt"
    _run_app_test(
        f"""
inspection_result[0] = lifecycle_result({state!r})
build_result[0] = compatible_result({disposition!r})
app = start_app()
button(app, "Load and inspect fixed/local corpus").click().run()
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert calls == {{**calls, "inspect": 1}}
assert calls["build"] == 0
assert workspace["index"]["lifecycle_state"] == {state!r}
assert workspace["readiness"]["analysis_eligible"] is False
assert button(app, {action!r})

app.run()
assert calls["build"] == 0
button(app, {action!r}).click().run()
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert calls["build"] == 1
assert workspace["index"]["disposition"] == {disposition!r}
assert workspace["readiness"]["analysis_eligible"] is True

app.run()
assert calls["inspect"] == 1
assert calls["build"] == 1
"""
    )


def test_failed_inspection_build_and_lost_handle_never_recover_automatically() -> None:
    _run_app_test(
        """
inspection_result[0] = failed_result()
app = start_app()
button(app, "Load and inspect fixed/local corpus").click().run()
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert workspace["operation"]["code"] == "inspection_failed"
assert workspace["readiness"]["analysis_eligible"] is False
assert calls["inspect"] == 1

inspection_result[0] = lifecycle_result("stale")
button(app, "Load and inspect fixed/local corpus").click().run()
build_result[0] = failed_result("rebuild_failed", "index_build")
button(app, "Rebuild index").click().run()
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert workspace["operation"]["code"] == "rebuild_failed"
assert workspace["readiness"]["analysis_eligible"] is False
assert calls["build"] == 1
app.run()
assert calls["inspect"] == 2
assert calls["build"] == 1

load_ready(app)
prepare_one(app)
runtime_cache.clear_readiness_resource_cache()
confirm(app)
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert workspace["operation"]["code"] == "cached_handle_unavailable"
assert workspace["readiness"]["state"] == "not_ready"
assert calls["analysis_service"] == 0
app.run()
assert calls["inspect"] == 3
assert calls["build"] == 1
"""
    )


def test_complete_method_flow_persists_selects_and_resolves_exact_source() -> None:
    _run_app_test(
        """
pipeline_results["Method"] = FIXTURES["success"]
app = start_app()
assert calls["source"] == 0
load_ready(app)
prepare_one(app, topic="exact integrated topic", dimension="Method", top_k=5)

workspace = app.session_state[WORKSPACE_SESSION_KEY]
plan = workspace["analysis"]["pending_plan"]
assert plan["topic"] == "exact integrated topic"
assert plan["dimensions"] == ["Method"]
assert plan["call_bound"]["logical_model_calls"] == 7
assert plan["call_bound"]["provider_attempts"] == 14
assert "Logical model-call upper bound" in rendered_text(app)
assert calls["analysis_service"] == 0

confirm(app)
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert calls["analysis_service"] == 1, (calls, workspace)
assert calls["pipeline"] == ["Method"]
assert len(workspace["analysis"]["runs"]) == 1
run = workspace["analysis"]["runs"][0]
assert run["request"]["topic"] == "exact integrated topic"
assert run["request"]["dimension"] == "Method"
assert run["logical_run_key"] == plan["logical_run_keys"][0]
assert workspace["outcome"] == {
    "state": "success",
    "run_ids": [run["run_id"]],
    "message": "The confirmed analysis completed and its portable runs were preserved.",
}
assert workspace["operation"]["code"] == "analysis_completed"
assert workspace["analysis"]["active_plan"] is None
assert [(item["stage"], item["state"]) for item in workspace["analysis"]["progress"]] == [
    ("retrieval", "started"),
    ("retrieval", "completed"),
    ("extraction", "started"),
    ("extraction", "completed"),
    ("synthesis", "started"),
    ("synthesis", "completed"),
    ("persistence", "started"),
    ("persistence", "completed"),
]

selectbox(app, "Completed run").select(run["run_id"]).run()
assert app.session_state[WORKSPACE_SESSION_KEY]["presentation"]["selected_run_id"] == run["run_id"]
text = rendered_text(app)
assert "Canonical paper ID: 1809.04281v3" in text
assert "Final status: success" in text
assert "EXACT ATTENTION SOURCE TEXT" not in text
assert calls["source"] == 0

app.run()
assert calls["analysis_service"] == 1
assert calls["source"] == 0
button(app, "Load source excerpts").click().run()
text = rendered_text(app)
assert calls["source"] == 1
assert "Source chunk ID: 1809.04281v3:0001" in text
assert "Retrieval reference: retrieval:0001:1809.04281v3:0001" in text
assert "Retrieval score: 0.91" in text
assert "Character offset: 120" in text
assert "Character offset: unavailable" in text
assert "EXACT ATTENTION SOURCE TEXT" in text
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert json.loads(json.dumps(workspace, allow_nan=False)) == workspace
assert "EXACT ATTENTION SOURCE TEXT" not in json.dumps(workspace)
assert all(
    "EXACT ATTENTION SOURCE TEXT" not in json.dumps(cache_key)
    for cache_key in analysis_cache_keys
)
for forbidden in (
    "Confidence",
    "Page number",
    "Entailment",
    "Support score",
    "Hallucination",
    "Factuality",
):
    assert forbidden not in text

app.run()
assert calls["analysis_service"] == 1
assert calls["source"] == 1
"""
    )


def test_all_five_mixed_outcomes_preserve_exact_order_and_states() -> None:
    _run_app_test(
        """
pipeline_results.update({
    "Problem": FIXTURES["success"],
    "Method": FIXTURES["repair"],
    "Dataset": FIXTURES["partial"],
    "Results": FIXTURES["degraded"],
    "Limitations": FIXTURES["unavailable"],
})
app = start_app()
load_ready(app)
prepare_all(app, topic="mixed canonical topic")
plan = app.session_state[WORKSPACE_SESSION_KEY]["analysis"]["pending_plan"]
assert plan["dimensions"] == list(CANONICAL_DIMENSIONS)
confirm(app)

workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert calls["analysis_service"] == 1
assert calls["pipeline"] == list(CANONICAL_DIMENSIONS)
runs = workspace["analysis"]["runs"]
assert [run["request"]["dimension"] for run in runs] == list(CANONICAL_DIMENSIONS)
assert [run["sprint2_result"]["status"] for run in runs] == [
    "success",
    "success",
    "partial",
    "degraded",
    "failed",
]
assert workspace["outcome"]["state"] == "partial"
assert workspace["outcome"]["run_ids"] == [run["run_id"] for run in runs]
assert len({run["run_id"] for run in runs}) == 5
assert len({run["logical_run_key"] for run in runs}) == 5

by_dimension = {run["request"]["dimension"]: run for run in runs}
selectbox(app, "Completed run").select(by_dimension["Method"]["run_id"]).run()
method_text = rendered_text(app)
assert "Success after one bounded repair" in method_text
assert "Initial validation failures: missing_terminal_citation" in method_text

selectbox(app, "Completed run").select(by_dimension["Dataset"]["run_id"]).run()
assert "Partial" in [item.value for item in app.warning]
assert "Success" not in [item.value for item in app.success]

selectbox(app, "Completed run").select(by_dimension["Results"]["run_id"]).run()
assert "Degraded local fallback — non-compliant" in [item.value for item in app.warning]
assert "Success" not in [item.value for item in app.success]

selectbox(app, "Completed run").select(by_dimension["Limitations"]["run_id"]).run()
assert "Insufficient evidence" in [item.value for item in app.error]
assert "Evidence unavailable" in [item.value for item in app.warning]
"""
    )


@pytest.mark.parametrize(
    ("failure_dimension", "expected_completed", "expected_outcome"),
    [
        ("Dataset", ["Problem", "Method"], "partial"),
        ("Problem", [], "failed"),
    ],
)
def test_all_five_failure_preserves_only_completed_prefix(
    failure_dimension: str,
    expected_completed: list[str],
    expected_outcome: str,
) -> None:
    expected_operation_code = (
        "partial_all_dimension_run" if expected_completed else "analysis_failed"
    )
    _run_app_test(
        f"""
pipeline_failure_dimension[0] = {failure_dimension!r}
app = start_app()
load_ready(app)
prepare_all(app)
confirm(app)
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert calls["pipeline"] == list(CANONICAL_DIMENSIONS[: {len(expected_completed) + 1}])
assert [run["request"]["dimension"] for run in workspace["analysis"]["runs"]] == {expected_completed!r}
assert workspace["outcome"]["state"] == {expected_outcome!r}
assert workspace["outcome"]["run_ids"] == [
    run["run_id"] for run in workspace["analysis"]["runs"]
]
assert workspace["analysis"]["active_plan"] is None
assert workspace["operation"]["code"] == {expected_operation_code!r}
portable = json.dumps(workspace, sort_keys=True)
assert "/home/reviewer/private" not in portable
assert "Traceback" not in portable
app.run()
assert calls["analysis_service"] == 1
"""
    )


def test_duplicate_confirmation_spends_once_and_keeps_both_exact_instances() -> None:
    _run_app_test(
        """
app = start_app()
load_ready(app)
prepare_one(app, topic="duplicate topic")
first_plan = copy.deepcopy(app.session_state[WORKSPACE_SESSION_KEY]["analysis"]["pending_plan"])
confirm(app)
first = app.session_state[WORKSPACE_SESSION_KEY]["analysis"]["runs"][0]
assert calls["analysis_service"] == 1
assert calls["pipeline"] == ["Method"]

app.run()
selectbox(app, "Canonical dimension").select("Dataset").run()
assert calls["analysis_service"] == 1
selectbox(app, "Canonical dimension").select("Method").run()
prepare_one(app, topic="duplicate topic")
duplicate_plan = app.session_state[WORKSPACE_SESSION_KEY]["analysis"]["pending_plan"]
assert duplicate_plan["logical_run_keys"] == first_plan["logical_run_keys"]
assert duplicate_plan["duplicate_logical_run_keys"] == [first["logical_run_key"]]
assert calls["analysis_service"] == 1

number_input(app, "top_k").increment().run()
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert workspace["analysis"]["pending_plan"] is None
assert workspace["operation"]["code"] == "prepared_plan_stale"
assert calls["analysis_service"] == 1
number_input(app, "top_k").decrement().run()
prepare_one(app, topic="duplicate topic")
assert calls["analysis_service"] == 1
confirm(app)

workspace = app.session_state[WORKSPACE_SESSION_KEY]
runs = workspace["analysis"]["runs"]
assert calls["analysis_service"] == 2
assert calls["pipeline"] == ["Method", "Method"]
assert len(runs) == 2
assert runs[0]["logical_run_key"] == runs[1]["logical_run_key"]
assert runs[0]["run_id"] != runs[1]["run_id"]
selectbox(app, "Completed run").select(runs[0]["run_id"]).run()
assert app.session_state[WORKSPACE_SESSION_KEY]["presentation"]["selected_run_id"] == (
    runs[0]["run_id"]
)
selectbox(app, "Completed run").select(runs[1]["run_id"]).run()
assert app.session_state[WORKSPACE_SESSION_KEY]["presentation"]["selected_run_id"] == (
    runs[1]["run_id"]
)
assert button(app, "Confirm and execute prepared analysis").disabled is True
app.run()
app.run()
assert calls["analysis_service"] == 2
assert calls["pipeline"] == ["Method", "Method"]
"""
    )


@pytest.mark.parametrize(
    ("category", "code", "action"),
    [
        (
            "configuration",
            "client_configuration_invalid",
            "Configure a valid Anthropic client and API key, then retry.",
        ),
        (
            "authentication",
            "provider_authentication_failed",
            "Check the Anthropic API key and retry.",
        ),
        (
            "rate_limit",
            "provider_rate_limited",
            "Wait for provider capacity or quota, then retry.",
        ),
        (
            "timeout",
            "provider_timeout",
            "Retry when the provider connection is stable.",
        ),
        (
            "transport",
            "transport_unavailable",
            "Check network connectivity and retry.",
        ),
    ],
)
def test_provider_failures_preserve_safe_code_action_and_never_retry_passively(
    category: str,
    code: str,
    action: str,
) -> None:
    _run_app_test(
        f"""
provider_failure[0] = ApplicationErrorRecord(
    stage="synthesis",
    category={category!r},
    code={code!r},
    retry_safe={category in {"rate_limit", "timeout", "transport"}!r},
    terminal=True,
    retry_exhausted=True,
    user_action={action!r},
)
app = start_app()
load_ready(app)
prepare_one(app, topic="safe provider failure")
confirm(app)
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert workspace["operation"]["code"] == {code!r}
assert workspace["operation"]["message"] == {action!r}
assert workspace["outcome"]["state"] == "failed"
assert workspace["analysis"]["runs"] == []
assert calls["analysis_service"] == 1
assert calls["pipeline"] == ["Method"]
portable = json.dumps(workspace, sort_keys=True)
rendered = rendered_text(app)
for forbidden in (
    "PRIVATE",
    "provider_payload",
    "/home/",
    "Traceback",
    "sk-ant-",
):
    assert forbidden not in portable
    assert forbidden not in rendered
app.run()
assert calls["analysis_service"] == 1
assert calls["pipeline"] == ["Method"]
"""
    )


def test_provider_and_sdk_payloads_fail_before_portable_run_persistence() -> None:
    _run_app_test(
        """
unsafe = copy.deepcopy(FIXTURES["success"])
windows_path = "C:" + chr(92) + "Users" + chr(92) + "Reviewer" + chr(92) + "private"
unc_path = chr(92) * 2 + "server" + chr(92) + "share" + chr(92) + "private"
unsafe["warnings"] = [
    'provider_payload={"messages":[{"role":"user","content":"PRIVATE PROMPT"}]}',
    "TextBlock(text='PRIVATE RESPONSE', type='text')",
    "/home/reviewer/private/provider.json",
    windows_path,
    unc_path,
    "file:///tmp/private-provider.json",
    "Traceback (most recent call last): RuntimeError: PRIVATE ERROR",
    "api_key=sk-ant-privatecredential1234567890",
]
unsafe["synthesis"] = "raw_prompt=PRIVATE RAW PROMPT"
unsafe["paper_summaries"]["1809.04281v3"]["summary"] = (
    "ContentBlock(type='text', text='PRIVATE RESPONSE')"
)
unsafe["paper_summaries"]["1809.04281v3"]["fallback_reason"] = (
    'response_body={"content":[{"type":"text","text":"PRIVATE RESPONSE"}]}'
)
unsafe["paper_summaries"]["1809.04281v3"]["extraction_model"] = windows_path
unsafe["model_stages"]["synthesis"]["model"] = (
    "ToolUseBlock(id='toolu_123', name='search', input={'query': 'PRIVATE'})"
)
unsafe["model_stages"]["extraction"]["model"] = (
    "ToolResultBlock(tool_use_id='toolu_123', content='PRIVATE RESULT', is_error=False)"
)
pipeline_results["Method"] = unsafe

app = start_app()
unrelated_key = ("unrelated-t05-cache-entry",)
unrelated_value = object()
runtime_cache.cache_analysis_workspace(unrelated_key, unrelated_value)
load_ready(app)
prepare_one(app, topic="portable payload boundary")
confirm(app)
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert workspace["analysis"]["runs"] == []
assert workspace["outcome"]["state"] == "failed"
assert workspace["operation"]["code"] == "persistence_failed"
portable = json.dumps(workspace, sort_keys=True)
assert json.loads(json.dumps(workspace, allow_nan=False)) == workspace
rendered = rendered_text(app)
for forbidden in (
    "PRIVATE PROMPT",
    "PRIVATE RESPONSE",
    "provider_payload",
    "raw_prompt",
    "TextBlock(",
    "ContentBlock(",
    "ToolUseBlock(",
    "ToolResultBlock(",
    "/home/reviewer",
    "C:" + chr(92) + "Users",
    chr(92) * 2 + "server",
    "file://",
    "Traceback",
    "sk-ant-",
):
    assert forbidden not in portable
    assert forbidden not in rendered

runtime = runtime_cache.get_cached_analysis_workspace(analysis_cache_keys[0])
assert runtime.analysis_runs == []
assert runtime.persist_callback is None
assert runtime_cache.get_cached_analysis_workspace(unrelated_key) is unrelated_value
before_retry = copy.deepcopy(calls)
app.run()
assert calls == before_retry

pipeline_results["Method"] = FIXTURES["success"]
prepare_one(app, topic="portable payload boundary")
retry_plan = app.session_state[WORKSPACE_SESSION_KEY]["analysis"]["pending_plan"]
assert retry_plan["duplicate_logical_run_keys"] == []
confirm(app)
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert calls["analysis_service"] == 2
assert calls["pipeline"] == ["Method", "Method"]
assert len(workspace["analysis"]["runs"]) == 1
assert len(runtime.analysis_runs) == 1
assert runtime.analysis_runs[0].run_id == workspace["analysis"]["runs"][0]["run_id"]
assert runtime.persist_callback is None
assert runtime_cache.get_cached_analysis_workspace(unrelated_key) is unrelated_value
"""
    )


def test_all_five_unsafe_dataset_preserves_safe_prefix_and_stops() -> None:
    _run_app_test(
        """
unsafe_dataset = copy.deepcopy(FIXTURES["partial"])
unsafe_dataset["warnings"] = [
    'provider_payload={"messages":[{"content":"PRIVATE DATASET PROMPT"}]}'
]
pipeline_results.update({
    "Problem": FIXTURES["success"],
    "Method": FIXTURES["repair"],
    "Dataset": unsafe_dataset,
    "Results": FIXTURES["success"],
    "Limitations": FIXTURES["success"],
})
app = start_app()
unrelated_key = ("unrelated-prefix-cache-entry",)
unrelated_value = object()
runtime_cache.cache_analysis_workspace(unrelated_key, unrelated_value)
load_ready(app)
prepare_all(app, topic="unsafe dataset prefix")
confirm(app)

workspace = app.session_state[WORKSPACE_SESSION_KEY]
runs = workspace["analysis"]["runs"]
runtime = runtime_cache.get_cached_analysis_workspace(analysis_cache_keys[0])
assert calls["pipeline"] == ["Problem", "Method", "Dataset"]
assert [run["request"]["dimension"] for run in runs] == ["Problem", "Method"]
assert [run.request.dimension for run in runtime.analysis_runs] == ["Problem", "Method"]
assert [run.run_id for run in runtime.analysis_runs] == [run["run_id"] for run in runs]
assert [run.logical_run_key for run in runtime.analysis_runs] == [
    run["logical_run_key"] for run in runs
]
assert workspace["outcome"]["state"] == "partial"
assert workspace["outcome"]["run_ids"] == [run["run_id"] for run in runs]
assert workspace["operation"] == {
    "state": "failed",
    "stage": "analysis_execution",
    "code": "partial_all_dimension_run",
    "message": "The all-dimension run stopped safely after preserving completed work.",
}
assert runtime.persist_callback is None
assert runtime_cache.get_cached_analysis_workspace(unrelated_key) is unrelated_value
portable = json.dumps(workspace, sort_keys=True)
rendered = rendered_text(app)
cache_identities = json.dumps(analysis_cache_keys)
for forbidden in ("PRIVATE DATASET PROMPT", "provider_payload", '"messages"'):
    assert forbidden not in portable
    assert forbidden not in rendered
    assert forbidden not in cache_identities
before = copy.deepcopy(calls)
app.run()
assert calls == before
"""
    )


def test_all_five_unsafe_problem_recovers_as_safe_problem_without_reset() -> None:
    _run_app_test(
        """
unsafe_problem = copy.deepcopy(FIXTURES["success"])
unsafe_problem["synthesis"] = "raw_prompt=PRIVATE PROBLEM PROMPT"
pipeline_results["Problem"] = unsafe_problem
app = start_app()
load_ready(app)
prepare_all(app, topic="unsafe first dimension")
confirm(app)

workspace = app.session_state[WORKSPACE_SESSION_KEY]
runtime = runtime_cache.get_cached_analysis_workspace(analysis_cache_keys[0])
assert calls["pipeline"] == ["Problem"]
assert workspace["analysis"]["runs"] == []
assert runtime.analysis_runs == []
assert runtime.persist_callback is None
assert workspace["outcome"] == {
    "state": "failed",
    "run_ids": [],
    "message": "No new analysis run completed.",
}
assert workspace["operation"]["code"] == "persistence_failed"
before_retry = copy.deepcopy(calls)
app.run()
assert calls == before_retry

pipeline_results["Problem"] = FIXTURES["success"]
prepare_one(app, topic="unsafe first dimension", dimension="Problem")
retry_plan = app.session_state[WORKSPACE_SESSION_KEY]["analysis"]["pending_plan"]
assert retry_plan["duplicate_logical_run_keys"] == []
confirm(app)
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert calls["pipeline"] == ["Problem", "Problem"]
assert calls["analysis_service"] == 2
assert len(workspace["analysis"]["runs"]) == 1
assert workspace["analysis"]["runs"][0]["request"]["dimension"] == "Problem"
assert [run.run_id for run in runtime.analysis_runs] == [
    workspace["analysis"]["runs"][0]["run_id"]
]
assert runtime.persist_callback is None
assert "PRIVATE PROBLEM PROMPT" not in json.dumps(workspace)
assert "PRIVATE PROBLEM PROMPT" not in rendered_text(app)
"""
    )


def test_prior_accepted_run_survives_unsafe_new_run_and_remains_renderable() -> None:
    _run_app_test(
        """
app = start_app()
load_ready(app)
prepare_one(app, topic="preserve accepted run", dimension="Method")
confirm(app)
workspace = app.session_state[WORKSPACE_SESSION_KEY]
prior = copy.deepcopy(workspace["analysis"]["runs"][0])
runtime = runtime_cache.get_cached_analysis_workspace(analysis_cache_keys[0])
selectbox(app, "Completed run").select(prior["run_id"]).run()
assert "Canonical paper ID: 1809.04281v3" in rendered_text(app)

unsafe_dataset = copy.deepcopy(FIXTURES["partial"])
unsafe_dataset["paper_summaries"]["1809.04281v3"]["summary"] = (
    "TextBlock(text='PRIVATE REJECTED SUMMARY', type='text')"
)
pipeline_results["Dataset"] = unsafe_dataset
prepare_one(app, topic="preserve accepted run", dimension="Dataset")
confirm(app)

workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert calls["pipeline"] == ["Method", "Dataset"]
assert workspace["operation"]["code"] == "persistence_failed"
assert workspace["analysis"]["runs"] == [prior]
assert [run.run_id for run in runtime.analysis_runs] == [prior["run_id"]]
assert runtime.persist_callback is None
assert workspace["presentation"]["selected_run_id"] == prior["run_id"]
assert "Canonical paper ID: 1809.04281v3" in rendered_text(app)
assert "PRIVATE REJECTED SUMMARY" not in json.dumps(workspace)
assert "PRIVATE REJECTED SUMMARY" not in rendered_text(app)
"""
    )


def test_reset_clears_all_owned_runtime_resources_and_preserves_unrelated_state() -> None:
    _run_app_test(
        """
app = start_app()
load_ready(app)
prepare_one(app, topic="reset integrated state")
confirm(app)
run = app.session_state[WORKSPACE_SESSION_KEY]["analysis"]["runs"][0]
button(app, "Load source excerpts").click().run()
assert calls["source"] == 1
assert runtime_cache.get_cached_index_handle(CORPUS_ID, INDEX_ID, GENERATION) is not None
assert analysis_cache_keys
assert runtime_cache.get_cached_analysis_workspace(analysis_cache_keys[0]) is not None
assert runtime_cache.get_cached_source_lookup(CORPUS_ID) is not None
assert app.session_state[WORKSPACE_SESSION_KEY]["presentation"]["selected_run_id"] == run["run_id"]
app.session_state["unrelated_t05"] = {"preserved": True}
before = copy.deepcopy(calls)

button(app, "Reset workspace").click().run()
assert app.session_state[WORKSPACE_SESSION_KEY] == new_workspace_state()
assert app.session_state["unrelated_t05"] == {"preserved": True}
assert runtime_cache.get_cached_index_handle(CORPUS_ID, INDEX_ID, GENERATION) is None
assert runtime_cache.get_cached_analysis_workspace(analysis_cache_keys[0]) is None
assert runtime_cache.get_cached_source_lookup(CORPUS_ID) is None
assert "completed_run_selection" not in app.session_state
assert calls == before
"""
    )
