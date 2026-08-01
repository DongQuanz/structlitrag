"""Offline preparation, execution, and Streamlit analysis-control tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import app.analysis as analysis_adapter
from app.analysis import (
    SCOPE_ALL,
    SCOPE_ONE,
    AnalysisContracts,
    conservative_call_bound,
    execute_prepared_plan,
    invalidate_pending_plan,
    pending_plan_matches_controls,
    prepare_analysis_plan,
)
from app.components.workspace import new_workspace_state
from src.application.client_policy import INTERACTIVE_CLIENT_POLICY

REPO_ROOT = Path(__file__).parents[1]
APP_PATH = REPO_ROOT / "tests" / "fixtures" / "technical_workspace_app.py"
FIXTURE_PATH = Path(__file__).parent / "fixtures" / "application" / "success.json"
CORPUS_ID = "a" * 64
INDEX_ID = "b" * 64
GENERATION = "compatible-generation"
SOFTWARE_COMMIT = "47e752a5882c2b9c5c6262e9171b0ba8d353b2c7"


def _handle(
    *,
    corpus_id: str = CORPUS_ID,
    index_id: str = INDEX_ID,
    generation: str = GENERATION,
    state: str = "compatible",
    safe_action: str = "reuse",
) -> Any:
    return SimpleNamespace(
        manifest=SimpleNamespace(corpus_id=corpus_id, index_id=index_id),
        status=SimpleNamespace(state=state, safe_action=safe_action),
        generation=generation,
    )


def _ready_workspace() -> dict[str, Any]:
    workspace = new_workspace_state()
    workspace["corpus_id"] = CORPUS_ID
    workspace["index_id"] = INDEX_ID
    workspace["index_generation"] = GENERATION
    workspace["corpus"]["corpus_id"] = CORPUS_ID
    workspace["index"].update(
        {
            "index_id": INDEX_ID,
            "generation": GENERATION,
            "lifecycle_state": "compatible",
            "safe_action": "reuse",
        }
    )
    workspace["readiness"] = {
        "state": "ready",
        "reason": "Compatible validated handle.",
        "analysis_eligible": True,
    }
    return workspace


def _getter(handle: Any):
    return lambda corpus_id, index_id, generation: (
        handle if (corpus_id, index_id, generation) == (CORPUS_ID, INDEX_ID, GENERATION) else None
    )


def _runtime_cache() -> tuple[
    dict[tuple[str, ...], Any],
    Any,
    Any,
]:
    cache: dict[tuple[str, ...], Any] = {}
    return cache, cache.get, lambda key, value: cache.__setitem__(key, value)


def _result(request: Any) -> dict[str, Any]:
    value = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    value["topic"] = request.topic
    value["dimension"] = request.dimension
    value["top_k"] = request.top_k
    return value


def _interactive_client() -> Any:
    return SimpleNamespace(
        messages=SimpleNamespace(create=lambda **_kwargs: pytest.fail("pipeline is patched")),
        max_retries=INTERACTIVE_CLIENT_POLICY.max_transport_retries,
        timeout=INTERACTIVE_CLIENT_POLICY.timeout_value,
    )


def _prepare(
    workspace: dict[str, Any],
    *,
    scope: str = SCOPE_ONE,
    topic: str = "  cafe\u0301 transformer  ",
    dimension: str = "Method",
    top_k: int = 5,
    handle: Any | None = None,
    software_commit: str = SOFTWARE_COMMIT,
) -> dict[str, Any] | None:
    return prepare_analysis_plan(
        workspace,
        scope=scope,
        topic=topic,
        dimension=dimension,
        top_k=top_k,
        get_index_handle=_getter(handle or _handle()),
        software_commit_resolver=lambda: software_commit,
    )


def _install_fake_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_dimension: str | None = None,
) -> list[str]:
    from src.application import orchestrator

    calls: list[str] = []

    def fake_pipeline(request: Any, *, emitter: Any, **_kwargs: Any) -> dict[str, Any]:
        calls.append(request.dimension)
        emitter.emit("retrieval", "started")
        if request.dimension == fail_dimension:
            raise RuntimeError("failure at /home/example/private Traceback (most recent call last)")
        emitter.emit("retrieval", "completed", item_count=request.top_k)
        emitter.emit("extraction", "started")
        emitter.emit("extraction", "completed", item_count=request.top_k)
        emitter.emit("synthesis", "started")
        emitter.emit("synthesis", "completed", item_count=1)
        return _result(request)

    monkeypatch.setattr(orchestrator, "_execute_pipeline", fake_pipeline)
    return calls


def _execute(
    workspace: dict[str, Any],
    *,
    scope: str,
    topic: str,
    dimension: str,
    top_k: int,
    cache_get: Any,
    cache_set: Any,
    handle: Any | None = None,
) -> list[dict[str, Any]]:
    return execute_prepared_plan(
        workspace,
        scope=scope,
        topic=topic,
        dimension=dimension,
        top_k=top_k,
        get_index_handle=_getter(handle or _handle()),
        get_cached_workspace=cache_get,
        cache_workspace=cache_set,
        software_commit_resolver=lambda: SOFTWARE_COMMIT,
        client=_interactive_client(),
    )


def _forbidden_execution_services(calls: Counter[str]) -> Any:
    def forbidden(name: str):
        def call(*_args: Any, **_kwargs: Any) -> Any:
            calls[name] += 1
            raise AssertionError(f"tampered plan crossed runtime boundary: {name}")

        return call

    return analysis_adapter.ExecutionServices(
        workspace_factory=forbidden("workspace_factory"),
        authorization_factory=forbidden("authorization_factory"),
        analyze=forbidden("analyze"),
        analyze_all=forbidden("analyze_all"),
        restore_request=forbidden("restore_request"),
        restore_run=forbidden("restore_run"),
        interactive_policy=SimpleNamespace(),
        generations_directory="generations",
        duplicate_error_type=RuntimeError,
        provider_error_type=RuntimeError,
    )


def _execute_tampered_plan(
    workspace: dict[str, Any],
    calls: Counter[str],
    *,
    contracts: AnalysisContracts | None = None,
) -> list[dict[str, Any]]:
    def cached_handle(*_args: Any) -> Any:
        calls["cached_handle"] += 1
        return _handle()

    def cached_workspace(*_args: Any) -> Any:
        calls["cached_workspace"] += 1
        raise AssertionError("tampered plan accessed runtime workspace cache")

    def cache_workspace(*_args: Any) -> None:
        calls["cache_workspace"] += 1
        raise AssertionError("tampered plan mutated runtime workspace cache")

    return execute_prepared_plan(
        workspace,
        scope=SCOPE_ONE,
        topic="vision transformer",
        dimension="Method",
        top_k=5,
        get_index_handle=cached_handle,
        get_cached_workspace=cached_workspace,
        cache_workspace=cache_workspace,
        contracts=contracts,
        execution_services=_forbidden_execution_services(calls),
        software_commit_resolver=lambda: SOFTWARE_COMMIT,
        client=SimpleNamespace(
            messages=SimpleNamespace(create=lambda **_kwargs: calls.update(provider_activity=1))
        ),
    )


def _string_values(value: Any):
    if isinstance(value, dict):
        for item in value.values():
            yield from _string_values(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _string_values(item)
    elif isinstance(value, str):
        yield value


def _run_app_test(body: str, *, forbid_backend: bool = False) -> None:
    forbidden = (
        "src.application.orchestrator",
        "src.application.index_service",
        "src.retrieval",
        "src.synthesis",
        "anthropic",
        "faiss",
        "sentence_transformers",
    )
    guard = (
        f"""
import importlib.abc
import sys

FORBIDDEN_PREFIXES = {forbidden!r}

def is_forbidden(name):
    return any(name == prefix or name.startswith(prefix + ".") for prefix in FORBIDDEN_PREFIXES)

class ForbiddenFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        del path, target
        if is_forbidden(fullname):
            raise ImportError("forbidden passive analysis import: " + fullname)
        return None

sys.meta_path.insert(0, ForbiddenFinder())
"""
        if forbid_backend
        else ""
    )
    setup = f"""
import json
import socket
from types import SimpleNamespace
from streamlit.testing.v1 import AppTest

def reject_network(*args, **kwargs):
    del args, kwargs
    raise AssertionError("analysis UI attempted network access")

socket.create_connection = reject_network
socket.socket.connect = reject_network

import app.analysis as analysis_adapter
from app.components.workspace import WORKSPACE_SESSION_KEY, new_workspace_state
from app.runtime_cache import (
    cache_analysis_workspace,
    cache_index_handle,
    clear_analysis_resource_cache,
    clear_readiness_resource_cache,
    get_cached_analysis_workspace,
    get_cached_index_handle,
)

APP_PATH = {str(APP_PATH)!r}
CORPUS_ID = {"a" * 64!r}
INDEX_ID = {"b" * 64!r}
GENERATION = {GENERATION!r}

def handle():
    return SimpleNamespace(
        manifest=SimpleNamespace(corpus_id=CORPUS_ID, index_id=INDEX_ID),
        status=SimpleNamespace(state="compatible", safe_action="reuse"),
        generation=GENERATION,
    )

def ready_workspace():
    workspace = new_workspace_state()
    workspace["corpus_id"] = CORPUS_ID
    workspace["index_id"] = INDEX_ID
    workspace["index_generation"] = GENERATION
    workspace["corpus"]["corpus_id"] = CORPUS_ID
    workspace["index"].update(
        {{
            "index_id": INDEX_ID,
            "generation": GENERATION,
            "lifecycle_state": "compatible",
            "safe_action": "reuse",
        }}
    )
    workspace["readiness"] = {{
        "state": "ready",
        "reason": "Compatible validated handle.",
        "analysis_eligible": True,
    }}
    return workspace

def start_app():
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.run()
    assert not app.exception, [item.value for item in app.exception]
    return app

def start_ready_app():
    clear_readiness_resource_cache()
    clear_analysis_resource_cache()
    app = start_app()
    app.session_state[WORKSPACE_SESSION_KEY] = ready_workspace()
    cache_index_handle(handle())
    app.run()
    assert not app.exception, [item.value for item in app.exception]
    return app

def button(app, label):
    return next(item for item in app.button if item.label == label)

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
        app.metric,
    )
    values = [str(item.value) for group in groups for item in group]
    values.extend(str(item.label) for item in app.metric)
    return "\\n".join(values)
"""
    footer = (
        """
loaded_forbidden = sorted(name for name in sys.modules if is_forbidden(name))
assert loaded_forbidden == [], loaded_forbidden
"""
        if forbid_backend
        else ""
    )
    result = subprocess.run(
        [sys.executable, "-c", guard + setup + body + footer],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, (
        f"analysis AppTest failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_call_bound_formulas_keep_logical_and_transport_attempts_separate() -> None:
    assert conservative_call_bound(SCOPE_ONE, 5) == {
        "kind": "conservative_upper_bound",
        "dimension_count": 1,
        "haiku_extraction_logical_calls": 5,
        "sonnet_synthesis_logical_calls": 1,
        "sonnet_repair_logical_calls": 1,
        "logical_model_calls": 7,
        "provider_attempts": 14,
    }
    assert conservative_call_bound(SCOPE_ALL, 5) == {
        "kind": "conservative_upper_bound",
        "dimension_count": 5,
        "haiku_extraction_logical_calls": 25,
        "sonnet_synthesis_logical_calls": 5,
        "sonnet_repair_logical_calls": 5,
        "logical_model_calls": 35,
        "provider_attempts": 70,
    }


def test_prepare_one_and_all_make_zero_provider_calls_and_compute_exact_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "src.application.client_policy.os.getenv",
        lambda _name: pytest.fail("preparation must not resolve provider configuration"),
    )
    workspace = _ready_workspace()
    one = _prepare(workspace)

    assert one is not None
    assert one["topic"] == "café transformer"
    assert one["dimensions"] == ["Method"]
    assert len(one["logical_run_keys"]) == 1
    assert one["call_bound"]["logical_model_calls"] == 7
    assert one["client_policy"] == {
        "mode": "interactive",
        "timeout_seconds": "60",
        "max_transport_retries": 1,
        "repair_attempt_limit": 1,
        "policy_id": one["client_policy_id"],
    }

    all_plan = _prepare(workspace, scope=SCOPE_ALL, topic="vision transformer", top_k=3)
    assert all_plan is not None
    assert all_plan["dimensions"] == [
        "Problem",
        "Method",
        "Dataset",
        "Results",
        "Limitations",
    ]
    assert len(set(all_plan["logical_run_keys"])) == 5
    assert all_plan["call_bound"]["logical_model_calls"] == 25
    assert all_plan["call_bound"]["provider_attempts"] == 50


@pytest.mark.parametrize(
    ("workspace_factory", "handle", "expected_code"),
    [
        (new_workspace_state, None, "analysis_not_ready"),
        (_ready_workspace, None, "cached_handle_unavailable"),
        (
            _ready_workspace,
            _handle(index_id="c" * 64),
            "cached_handle_mismatch",
        ),
        (
            _ready_workspace,
            _handle(state="stale", safe_action="rebuild"),
            "cached_handle_mismatch",
        ),
    ],
)
def test_readiness_and_exact_cached_handle_gate(
    workspace_factory: Any,
    handle: Any,
    expected_code: str,
) -> None:
    workspace = workspace_factory()
    getter = (lambda *_args: None) if handle is None else (lambda *_args: handle)

    plan = prepare_analysis_plan(
        workspace,
        scope=SCOPE_ONE,
        topic="vision transformer",
        dimension="Method",
        top_k=5,
        get_index_handle=getter,
        software_commit_resolver=lambda: SOFTWARE_COMMIT,
    )

    assert plan is None
    assert workspace["operation"]["code"] == expected_code
    assert workspace["analysis"]["pending_plan"] is None
    if expected_code != "analysis_not_ready":
        assert workspace["readiness"]["analysis_eligible"] is False


@pytest.mark.parametrize("topic", ["", "   ", "path=/home/example/private"])
def test_invalid_topics_fail_before_provider_or_runtime_work(topic: str) -> None:
    workspace = _ready_workspace()
    plan = _prepare(workspace, topic=topic)

    assert plan is None
    assert workspace["operation"]["code"] == "invalid_input"
    assert workspace["analysis"]["runs"] == []


def test_pending_plan_is_passive_and_control_changes_invalidate_it() -> None:
    workspace = _ready_workspace()
    plan = _prepare(workspace, topic="vision transformer")
    assert plan is not None

    encoded_before = json.dumps(workspace, sort_keys=True)
    assert pending_plan_matches_controls(
        workspace,
        topic="vision transformer",
        dimension="Method",
        top_k=5,
    )
    assert json.dumps(workspace, sort_keys=True) == encoded_before
    assert not pending_plan_matches_controls(
        workspace,
        topic="changed",
        dimension="Method",
        top_k=5,
    )

    invalidate_pending_plan(workspace)
    assert workspace["analysis"]["pending_plan"] is None
    assert workspace["operation"]["code"] == "prepared_plan_stale"


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(
            lambda plan: plan["requests"][0].__setitem__("topic", "tampered-request-topic"),
            id="request-topic",
        ),
        pytest.param(
            lambda plan: plan["requests"][0].__setitem__("dimension", "Results"),
            id="request-dimension",
        ),
        pytest.param(
            lambda plan: plan["requests"][0].__setitem__("top_k", 10),
            id="request-top-k",
        ),
        pytest.param(
            lambda plan: plan["requests"][0].__setitem__("search_k", 99),
            id="request-search-k",
        ),
        pytest.param(
            lambda plan: plan["requests"][0].__setitem__("request_id", "0" * 64),
            id="request-id",
        ),
        pytest.param(
            lambda plan: plan["requests"][0].__setitem__(
                "retrieval_policy_version", "tampered-retrieval-policy"
            ),
            id="request-retrieval-policy",
        ),
        pytest.param(
            lambda plan: plan["requests"][0].__setitem__(
                "extraction_policy_version", "tampered-extraction-policy"
            ),
            id="request-extraction-policy",
        ),
        pytest.param(
            lambda plan: plan["requests"][0].__setitem__(
                "synthesis_policy_version", "tampered-synthesis-policy"
            ),
            id="request-synthesis-policy",
        ),
        pytest.param(
            lambda plan: plan.__setitem__("corpus_id", "c" * 64),
            id="corpus-id",
        ),
        pytest.param(
            lambda plan: plan.__setitem__("index_id", "d" * 64),
            id="index-id",
        ),
        pytest.param(
            lambda plan: plan.__setitem__("index_generation", "tampered-generation"),
            id="index-generation",
        ),
        pytest.param(
            lambda plan: plan.__setitem__("software_commit", "e" * 40),
            id="software-commit",
        ),
        pytest.param(
            lambda plan: plan["haiku_model"].__setitem__("revision", "tampered-haiku-revision"),
            id="haiku-model",
        ),
        pytest.param(
            lambda plan: plan["sonnet_model"].__setitem__("revision", "tampered-sonnet-revision"),
            id="sonnet-model",
        ),
        pytest.param(
            lambda plan: plan["prompt_hashes"].__setitem__("extraction", "1" * 64),
            id="extraction-prompt-hash",
        ),
        pytest.param(
            lambda plan: plan["prompt_hashes"].__setitem__("synthesis", "2" * 64),
            id="synthesis-prompt-hash",
        ),
        pytest.param(
            lambda plan: plan["prompt_hashes"].__setitem__("repair", "3" * 64),
            id="repair-prompt-hash",
        ),
        pytest.param(
            lambda plan: plan.__setitem__("client_policy_id", "4" * 64),
            id="client-policy-id",
        ),
        pytest.param(
            lambda plan: plan["logical_run_keys"].__setitem__(0, "5" * 64),
            id="logical-run-key",
        ),
        pytest.param(
            lambda plan: plan["duplicate_logical_run_keys"].append(plan["logical_run_keys"][0]),
            id="duplicate-run-key-list",
        ),
        pytest.param(
            lambda plan: plan["call_bound"].__setitem__("logical_model_calls", 99),
            id="logical-call-bound",
        ),
        pytest.param(
            lambda plan: plan["call_bound"].__setitem__("provider_attempts", 198),
            id="provider-attempt-bound",
        ),
        pytest.param(
            lambda plan: plan["client_policy"].__setitem__("max_transport_retries", 9),
            id="displayed-transport-retries",
        ),
        pytest.param(
            lambda plan: plan["client_policy"].__setitem__("repair_attempt_limit", 9),
            id="displayed-repair-limit",
        ),
        pytest.param(
            lambda plan: plan["client_policy"].__setitem__("timeout_seconds", "999"),
            id="displayed-timeout",
        ),
        pytest.param(
            lambda plan: plan.__setitem__("scope", SCOPE_ALL),
            id="scope",
        ),
        pytest.param(
            lambda plan: plan.__setitem__("selected_dimension", "Results"),
            id="selected-dimension",
        ),
        pytest.param(
            lambda plan: plan["dimensions"].append("Results"),
            id="dimensions",
        ),
        pytest.param(
            lambda plan: plan.pop("search_k"),
            id="missing-field",
        ),
        pytest.param(
            lambda plan: plan.__setitem__("unknown_field", "tampered-unknown"),
            id="unknown-field",
        ),
        pytest.param(
            lambda plan: plan.__setitem__("requests", {"tampered": True}),
            id="malformed-request-list",
        ),
        pytest.param(
            lambda plan: plan.__setitem__("plan_id", "7" * 64),
            id="altered-plan-id",
        ),
    ],
)
def test_stored_pending_plan_tampering_fails_before_runtime_boundaries(
    mutate: Any,
) -> None:
    workspace = _ready_workspace()
    assert _prepare(workspace, topic="vision transformer") is not None
    pending = workspace["analysis"]["pending_plan"]
    original_plan_id = pending["plan_id"]
    mutate(pending)
    if "plan_id" in pending and pending["plan_id"] == original_plan_id:
        assert pending["plan_id"] == original_plan_id
    calls: Counter[str] = Counter()

    result = _execute_tampered_plan(workspace, calls)

    assert result == []
    assert workspace["operation"] == {
        "state": "failed",
        "stage": "analysis_execution",
        "code": "prepared_plan_stale",
        "message": "The prepared plan changed or is malformed. Prepare the exact plan again.",
    }
    assert workspace["analysis"]["pending_plan"] is None
    assert workspace["analysis"]["active_plan"] is None
    assert workspace["analysis"]["runs"] == []
    assert workspace["outcome"]["state"] == "not_run"
    assert calls == Counter()
    portable_text = "\n".join(_string_values(workspace))
    assert "tampered-" not in portable_text
    assert json.loads(json.dumps(workspace, allow_nan=False)) == workspace


def test_recomputed_tampered_digest_still_fails_full_plan_equality() -> None:
    workspace = _ready_workspace()
    contracts = analysis_adapter._default_analysis_contracts()
    assert _prepare(workspace, topic="vision transformer") is not None
    pending = workspace["analysis"]["pending_plan"]
    pending["haiku_model"]["revision"] = "tampered-authenticated-revision"
    pending["plan_id"] = analysis_adapter._plan_id(
        {key: value for key, value in pending.items() if key != "plan_id"}
    )
    calls: Counter[str] = Counter()

    result = _execute_tampered_plan(workspace, calls, contracts=contracts)

    assert result == []
    assert workspace["operation"]["code"] == "prepared_plan_stale"
    assert workspace["analysis"]["pending_plan"] is None
    assert calls == Counter({"cached_handle": 1})
    assert "tampered-authenticated-revision" not in "\n".join(_string_values(workspace))


def test_removing_required_duplicate_key_fails_before_authorization_or_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline_calls = _install_fake_pipeline(monkeypatch)
    workspace = _ready_workspace()
    _cache, cache_get, cache_set = _runtime_cache()
    assert _prepare(workspace, topic="vision transformer") is not None
    first = _execute(
        workspace,
        scope=SCOPE_ONE,
        topic="vision transformer",
        dimension="Method",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )[0]
    duplicate_plan = _prepare(workspace, topic="vision transformer")
    assert duplicate_plan is not None
    assert duplicate_plan["duplicate_logical_run_keys"] == [first["logical_run_key"]]
    duplicate_plan["duplicate_logical_run_keys"].clear()
    pipeline_calls.clear()
    calls: Counter[str] = Counter()

    result = _execute_tampered_plan(workspace, calls)

    assert result == []
    assert workspace["operation"]["code"] == "prepared_plan_stale"
    assert workspace["analysis"]["pending_plan"] is None
    assert [run["run_id"] for run in workspace["analysis"]["runs"]] == [first["run_id"]]
    assert calls == Counter()
    assert pipeline_calls == []


def test_adding_unrelated_completed_key_fails_before_authorization_or_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline_calls = _install_fake_pipeline(monkeypatch)
    workspace = _ready_workspace()
    _cache, cache_get, cache_set = _runtime_cache()
    assert _prepare(workspace, topic="unrelated completed topic") is not None
    unrelated = _execute(
        workspace,
        scope=SCOPE_ONE,
        topic="unrelated completed topic",
        dimension="Method",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )[0]
    target_plan = _prepare(workspace, topic="vision transformer")
    assert target_plan is not None
    assert target_plan["duplicate_logical_run_keys"] == []
    assert unrelated["logical_run_key"] not in target_plan["logical_run_keys"]
    target_plan["duplicate_logical_run_keys"].append(unrelated["logical_run_key"])
    pipeline_calls.clear()
    calls: Counter[str] = Counter()

    result = _execute_tampered_plan(workspace, calls)

    assert result == []
    assert workspace["operation"]["code"] == "prepared_plan_stale"
    assert workspace["analysis"]["pending_plan"] is None
    assert [run["run_id"] for run in workspace["analysis"]["runs"]] == [unrelated["run_id"]]
    assert calls == Counter()
    assert pipeline_calls == []


def test_displayed_top_k_bound_cannot_execute_a_different_stored_top_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline_calls = _install_fake_pipeline(monkeypatch)
    workspace = _ready_workspace()
    plan = _prepare(workspace, topic="vision transformer", top_k=5)
    assert plan is not None
    assert plan["call_bound"]["logical_model_calls"] == 7
    assert plan["call_bound"]["provider_attempts"] == 14
    plan["requests"][0]["top_k"] = 10
    calls: Counter[str] = Counter()

    result = _execute_tampered_plan(workspace, calls)

    assert result == []
    assert workspace["operation"]["code"] == "prepared_plan_stale"
    assert workspace["analysis"]["pending_plan"] is None
    assert calls == Counter()
    assert pipeline_calls == []


def test_untouched_authenticated_pending_plan_executes_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline_calls = _install_fake_pipeline(monkeypatch)
    workspace = _ready_workspace()
    _cache, cache_get, cache_set = _runtime_cache()
    assert _prepare(workspace, topic="vision transformer") is not None

    result = _execute(
        workspace,
        scope=SCOPE_ONE,
        topic="vision transformer",
        dimension="Method",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )

    assert len(result) == 1
    assert pipeline_calls == ["Method"]
    assert workspace["operation"]["code"] == "analysis_completed"
    assert workspace["analysis"]["pending_plan"] is None


def test_run_one_uses_shared_service_once_and_preserves_structured_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_pipeline(monkeypatch)
    workspace = _ready_workspace()
    assert _prepare(workspace, topic="vision transformer") is not None
    _cache, cache_get, cache_set = _runtime_cache()

    new_runs = _execute(
        workspace,
        scope=SCOPE_ONE,
        topic="vision transformer",
        dimension="Method",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )

    assert calls == ["Method"]
    assert len(new_runs) == 1
    assert workspace["outcome"]["state"] == "success"
    assert workspace["operation"]["code"] == "analysis_completed"
    assert workspace["analysis"]["pending_plan"] is None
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
    assert {
        (item["dimension"], item["dimension_index"], item["total_dimensions"])
        for item in workspace["analysis"]["progress"]
    } == {("Method", 1, 1)}
    assert json.loads(json.dumps(workspace, allow_nan=False)) == workspace


def test_duplicate_requires_new_prepare_and_exact_confirmation_allows_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_pipeline(monkeypatch)
    workspace = _ready_workspace()
    _cache, cache_get, cache_set = _runtime_cache()
    assert _prepare(workspace, topic="vision transformer") is not None
    first = _execute(
        workspace,
        scope=SCOPE_ONE,
        topic="vision transformer",
        dimension="Method",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )[0]

    duplicate_plan = _prepare(workspace, topic="vision transformer")
    assert duplicate_plan is not None
    assert duplicate_plan["duplicate_logical_run_keys"] == [first["logical_run_key"]]
    rerun = _execute(
        workspace,
        scope=SCOPE_ONE,
        topic="vision transformer",
        dimension="Method",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )[0]
    second_attempt = _execute(
        workspace,
        scope=SCOPE_ONE,
        topic="vision transformer",
        dimension="Method",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )

    assert calls == ["Method", "Method"]
    assert rerun["logical_run_key"] == first["logical_run_key"]
    assert rerun["run_id"] != first["run_id"]
    assert [item["run_id"] for item in workspace["analysis"]["runs"]] == [
        first["run_id"],
        rerun["run_id"],
    ]
    assert second_attempt == []
    assert workspace["operation"]["code"] == "prepared_plan_stale"


def test_changed_inputs_consume_no_confirmation_and_make_zero_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_pipeline(monkeypatch)
    workspace = _ready_workspace()
    _cache, cache_get, cache_set = _runtime_cache()
    assert _prepare(workspace, topic="vision transformer") is not None

    result = _execute(
        workspace,
        scope=SCOPE_ONE,
        topic="changed topic",
        dimension="Method",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )

    assert result == []
    assert calls == []
    assert workspace["operation"]["code"] == "prepared_plan_stale"
    assert workspace["analysis"]["pending_plan"] is None


@pytest.mark.parametrize(
    "identity_change",
    ["software_commit", "haiku_model", "prompt_hash", "client_policy"],
)
def test_identity_drift_invalidates_confirmation_before_shared_service(
    monkeypatch: pytest.MonkeyPatch,
    identity_change: str,
) -> None:
    calls = _install_fake_pipeline(monkeypatch)
    workspace = _ready_workspace()
    contracts = analysis_adapter._default_analysis_contracts()
    assert (
        prepare_analysis_plan(
            workspace,
            scope=SCOPE_ONE,
            topic="vision transformer",
            dimension="Method",
            top_k=5,
            get_index_handle=_getter(_handle()),
            contracts=contracts,
            software_commit_resolver=lambda: SOFTWARE_COMMIT,
        )
        is not None
    )
    changed_contracts: AnalysisContracts = contracts
    changed_commit = SOFTWARE_COMMIT
    if identity_change == "software_commit":
        changed_commit = "4a833623f03e33f0a7b41066bd2480eb522c6476"
    elif identity_change == "haiku_model":
        changed_contracts = replace(
            contracts,
            haiku_model={**contracts.haiku_model, "revision": "changed-revision"},
        )
    elif identity_change == "prompt_hash":
        changed_contracts = replace(
            contracts,
            prompt_hashes={**contracts.prompt_hashes, "repair": "f" * 64},
        )
    else:
        changed_policy_id = "9" * 64
        changed_contracts = replace(
            contracts,
            client_policy_id=changed_policy_id,
            client_policy={
                **contracts.client_policy,
                "policy_id": changed_policy_id,
            },
        )
    _cache, cache_get, cache_set = _runtime_cache()

    result = execute_prepared_plan(
        workspace,
        scope=SCOPE_ONE,
        topic="vision transformer",
        dimension="Method",
        top_k=5,
        get_index_handle=_getter(_handle()),
        get_cached_workspace=cache_get,
        cache_workspace=cache_set,
        contracts=changed_contracts,
        software_commit_resolver=lambda: changed_commit,
        client=_interactive_client(),
    )

    assert result == []
    assert calls == []
    assert workspace["operation"]["code"] == "prepared_plan_stale"


def test_new_software_identity_preserves_prior_portable_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = _ready_workspace()
    cache, cache_get, cache_set = _runtime_cache()
    calls = _install_fake_pipeline(monkeypatch)
    assert _prepare(workspace) is not None
    first = _execute(
        workspace,
        scope=SCOPE_ONE,
        topic="  cafe\u0301 transformer  ",
        dimension="Method",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )

    changed_commit = "2" * 40
    assert _prepare(workspace, software_commit=changed_commit) is not None
    second = execute_prepared_plan(
        workspace,
        scope=SCOPE_ONE,
        topic="  cafe\u0301 transformer  ",
        dimension="Method",
        top_k=5,
        get_index_handle=_getter(_handle()),
        get_cached_workspace=cache_get,
        cache_workspace=cache_set,
        software_commit_resolver=lambda: changed_commit,
        client=_interactive_client(),
    )

    assert calls == ["Method", "Method"]
    assert len(first) == len(second) == 1
    assert first[0]["logical_run_key"] != second[0]["logical_run_key"]
    assert [record["run_id"] for record in workspace["analysis"]["runs"]] == [
        first[0]["run_id"],
        second[0]["run_id"],
    ]
    assert [record["software_commit"] for record in workspace["analysis"]["runs"]] == [
        SOFTWARE_COMMIT,
        changed_commit,
    ]
    assert len(cache) == 2


def test_scope_drift_invalidates_confirmation_before_shared_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_pipeline(monkeypatch)
    workspace = _ready_workspace()
    _cache, cache_get, cache_set = _runtime_cache()
    assert _prepare(workspace, topic="vision transformer") is not None

    result = _execute(
        workspace,
        scope=SCOPE_ALL,
        topic="vision transformer",
        dimension="Method",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )

    assert result == []
    assert calls == []
    assert workspace["operation"]["code"] == "prepared_plan_stale"


def test_lost_cached_handle_after_prepare_blocks_execution_without_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_pipeline(monkeypatch)
    workspace = _ready_workspace()
    _cache, cache_get, cache_set = _runtime_cache()
    assert _prepare(workspace, topic="vision transformer") is not None

    result = execute_prepared_plan(
        workspace,
        scope=SCOPE_ONE,
        topic="vision transformer",
        dimension="Method",
        top_k=5,
        get_index_handle=lambda *_args: None,
        get_cached_workspace=cache_get,
        cache_workspace=cache_set,
        software_commit_resolver=lambda: SOFTWARE_COMMIT,
        client=_interactive_client(),
    )

    assert result == []
    assert calls == []
    assert workspace["readiness"]["state"] == "not_ready"
    assert workspace["operation"]["code"] == "cached_handle_unavailable"


def test_all_dimension_success_uses_all_five_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_pipeline(monkeypatch)
    workspace = _ready_workspace()
    _cache, cache_get, cache_set = _runtime_cache()
    assert _prepare(
        workspace,
        scope=SCOPE_ALL,
        topic="vision transformer",
        dimension="Problem",
    )

    new_runs = _execute(
        workspace,
        scope=SCOPE_ALL,
        topic="vision transformer",
        dimension="Problem",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )

    assert calls == ["Problem", "Method", "Dataset", "Results", "Limitations"]
    assert [record["request"]["dimension"] for record in new_runs] == calls
    assert workspace["outcome"]["state"] == "success"
    assert {
        (record["dimension"], record["dimension_index"], record["total_dimensions"])
        for record in workspace["analysis"]["progress"]
    } == {
        ("Problem", 1, 5),
        ("Method", 2, 5),
        ("Dataset", 3, 5),
        ("Results", 4, 5),
        ("Limitations", 5, 5),
    }


def test_all_dimension_failure_preserves_completed_prefix_and_stops_later_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_pipeline(monkeypatch, fail_dimension="Dataset")
    workspace = _ready_workspace()
    _cache, cache_get, cache_set = _runtime_cache()
    assert _prepare(
        workspace,
        scope=SCOPE_ALL,
        topic="vision transformer",
        dimension="Problem",
    )

    new_runs = _execute(
        workspace,
        scope=SCOPE_ALL,
        topic="vision transformer",
        dimension="Problem",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )

    assert calls == ["Problem", "Method", "Dataset"]
    assert [record["request"]["dimension"] for record in new_runs] == ["Problem", "Method"]
    assert [record["request"]["dimension"] for record in workspace["analysis"]["runs"]] == [
        "Problem",
        "Method",
    ]
    assert workspace["outcome"]["state"] == "partial"
    assert workspace["operation"]["code"] == "partial_all_dimension_run"
    portable = "\n".join(_string_values(workspace))
    assert "/home/example/private" not in portable
    assert "Traceback" not in portable


def test_first_dimension_failure_is_failed_without_invented_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_pipeline(monkeypatch, fail_dimension="Problem")
    workspace = _ready_workspace()
    _cache, cache_get, cache_set = _runtime_cache()
    assert _prepare(
        workspace,
        scope=SCOPE_ALL,
        topic="vision transformer",
        dimension="Problem",
    )

    new_runs = _execute(
        workspace,
        scope=SCOPE_ALL,
        topic="vision transformer",
        dimension="Problem",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )

    assert calls == ["Problem"]
    assert new_runs == []
    assert workspace["analysis"]["runs"] == []
    assert workspace["outcome"]["state"] == "failed"
    assert workspace["operation"]["code"] == "analysis_failed"


def test_rejected_portable_run_does_not_poison_runtime_duplicate_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    unsafe_result = [True]
    calls: list[str] = []

    def pipeline(request: Any, *, emitter: Any, **_kwargs: Any) -> dict[str, Any]:
        calls.append(request.dimension)
        emitter.emit("retrieval", "started")
        emitter.emit("retrieval", "completed", item_count=request.top_k)
        emitter.emit("extraction", "started")
        emitter.emit("extraction", "completed", item_count=request.top_k)
        emitter.emit("synthesis", "started")
        emitter.emit("synthesis", "completed", item_count=1)
        result = _result(request)
        if unsafe_result[0]:
            result["warnings"] = ['provider_payload={"messages":[{"content":"PRIVATE PROMPT"}]}']
        return result

    monkeypatch.setattr(orchestrator, "_execute_pipeline", pipeline)
    workspace = _ready_workspace()
    runtime_cache, cache_get, cache_set = _runtime_cache()
    assert _prepare(workspace, topic="recover exact identity") is not None

    rejected = _execute(
        workspace,
        scope=SCOPE_ONE,
        topic="recover exact identity",
        dimension="Method",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )

    runtime = next(iter(runtime_cache.values()))
    assert rejected == []
    assert workspace["operation"]["code"] == "persistence_failed"
    assert workspace["analysis"]["runs"] == []
    assert runtime.analysis_runs == []
    assert runtime.persist_callback is None

    unsafe_result[0] = False
    retry_plan = _prepare(workspace, topic="recover exact identity")
    assert retry_plan is not None
    assert retry_plan["duplicate_logical_run_keys"] == []
    recovered = _execute(
        workspace,
        scope=SCOPE_ONE,
        topic="recover exact identity",
        dimension="Method",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )

    assert calls == ["Method", "Method"]
    assert len(recovered) == 1
    assert workspace["analysis"]["runs"] == recovered
    assert runtime.analysis_runs[0].run_id == recovered[0]["run_id"]
    assert runtime.persist_callback is None


def test_per_run_persistence_preserves_prior_runs_callback_and_idempotent_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    unsafe_dimensions: set[str] = set()
    calls: list[str] = []

    def pipeline(request: Any, *, emitter: Any, **_kwargs: Any) -> dict[str, Any]:
        calls.append(request.dimension)
        emitter.emit("retrieval", "started")
        emitter.emit("retrieval", "completed", item_count=request.top_k)
        emitter.emit("extraction", "started")
        emitter.emit("extraction", "completed", item_count=request.top_k)
        emitter.emit("synthesis", "started")
        emitter.emit("synthesis", "completed", item_count=1)
        result = _result(request)
        if request.dimension in unsafe_dimensions:
            result["warnings"] = ["raw_prompt=PRIVATE DATASET PROMPT"]
        return result

    monkeypatch.setattr(orchestrator, "_execute_pipeline", pipeline)
    workspace = _ready_workspace()
    runtime_cache, cache_get, cache_set = _runtime_cache()
    unrelated_key = ("unrelated-runtime-entry",)
    unrelated_value = object()
    runtime_cache[unrelated_key] = unrelated_value

    assert _prepare(workspace, topic="preserve prior", dimension="Method") is not None
    prior = _execute(
        workspace,
        scope=SCOPE_ONE,
        topic="preserve prior",
        dimension="Method",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )[0]
    runtime = next(value for key, value in runtime_cache.items() if key != unrelated_key)
    prior_callback_calls: list[str] = []

    def prior_callback(run: Any) -> None:
        prior_callback_calls.append(run.run_id)

    runtime.persist_callback = prior_callback
    unsafe_dimensions.add("Dataset")
    assert _prepare(workspace, topic="preserve prior", dimension="Dataset") is not None
    rejected = _execute(
        workspace,
        scope=SCOPE_ONE,
        topic="preserve prior",
        dimension="Dataset",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )

    assert rejected == []
    assert workspace["operation"]["code"] == "persistence_failed"
    assert [record["run_id"] for record in workspace["analysis"]["runs"]] == [prior["run_id"]]
    assert [run.run_id for run in runtime.analysis_runs] == [prior["run_id"]]
    assert runtime.persist_callback is prior_callback
    assert prior_callback_calls == []
    assert runtime_cache[unrelated_key] is unrelated_value

    unsafe_dimensions.clear()
    retry_plan = _prepare(workspace, topic="preserve prior", dimension="Dataset")
    assert retry_plan is not None
    assert retry_plan["duplicate_logical_run_keys"] == []
    recovered = _execute(
        workspace,
        scope=SCOPE_ONE,
        topic="preserve prior",
        dimension="Dataset",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )

    assert calls == ["Method", "Dataset", "Dataset"]
    assert len(recovered) == 1
    assert [record["run_id"] for record in workspace["analysis"]["runs"]] == [
        prior["run_id"],
        recovered[0]["run_id"],
    ]
    assert [run.run_id for run in runtime.analysis_runs] == [
        prior["run_id"],
        recovered[0]["run_id"],
    ]
    assert prior_callback_calls == [recovered[0]["run_id"]]
    assert runtime.persist_callback is prior_callback
    assert runtime_cache[unrelated_key] is unrelated_value

    analysis_adapter._sync_portable_runs(workspace, runtime)
    analysis_adapter._sync_portable_runs(workspace, runtime)
    assert [record["run_id"] for record in workspace["analysis"]["runs"]] == [
        prior["run_id"],
        recovered[0]["run_id"],
    ]


def test_all_dimension_persistence_commits_each_safe_run_before_next_dimension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    workspace = _ready_workspace()
    observed_prefixes: list[tuple[str, list[str]]] = []

    def pipeline(request: Any, *, emitter: Any, **_kwargs: Any) -> dict[str, Any]:
        observed_prefixes.append(
            (
                request.dimension,
                [record["request"]["dimension"] for record in workspace["analysis"]["runs"]],
            )
        )
        emitter.emit("retrieval", "started")
        emitter.emit("retrieval", "completed", item_count=request.top_k)
        emitter.emit("extraction", "started")
        emitter.emit("extraction", "completed", item_count=request.top_k)
        emitter.emit("synthesis", "started")
        emitter.emit("synthesis", "completed", item_count=1)
        result = _result(request)
        if request.dimension == "Dataset":
            result["warnings"] = ["raw_prompt=PRIVATE DATASET PROMPT"]
        return result

    monkeypatch.setattr(orchestrator, "_execute_pipeline", pipeline)
    runtime_cache, cache_get, cache_set = _runtime_cache()
    assert (
        _prepare(
            workspace,
            scope=SCOPE_ALL,
            topic="per-run prefix timing",
            dimension="Problem",
        )
        is not None
    )

    completed = _execute(
        workspace,
        scope=SCOPE_ALL,
        topic="per-run prefix timing",
        dimension="Problem",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )

    runtime = next(iter(runtime_cache.values()))
    assert observed_prefixes == [
        ("Problem", []),
        ("Method", ["Problem"]),
        ("Dataset", ["Problem", "Method"]),
    ]
    assert [record["request"]["dimension"] for record in completed] == [
        "Problem",
        "Method",
    ]
    assert [run.request.dimension for run in runtime.analysis_runs] == [
        "Problem",
        "Method",
    ]
    assert runtime.persist_callback is None
    assert workspace["outcome"]["state"] == "partial"
    assert workspace["operation"]["code"] == "partial_all_dimension_run"


def test_session_state_contains_only_portable_analysis_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_pipeline(monkeypatch)
    workspace = _ready_workspace()
    runtime_cache, cache_get, cache_set = _runtime_cache()
    assert _prepare(workspace, topic="vision transformer") is not None
    _execute(
        workspace,
        scope=SCOPE_ONE,
        topic="vision transformer",
        dimension="Method",
        top_k=5,
        cache_get=cache_get,
        cache_set=cache_set,
    )

    encoded = json.dumps(workspace, ensure_ascii=False, allow_nan=False, sort_keys=True)
    assert runtime_cache
    assert "AnalysisWorkspace" not in encoded
    assert "IndexHandle" not in encoded
    assert "faiss" not in encoded.casefold()
    assert "client_context" not in encoded.casefold()
    assert "api_key" not in encoded.casefold()
    assert "chunk text" not in encoded.casefold()
    assert "/data/" not in encoded
    assert r"C:\\" not in encoded


def test_passive_apptest_startup_rerun_and_widget_changes_make_zero_calls() -> None:
    _run_app_test(
        """
calls = {"prepare": 0, "execute": 0}

def prepare(*args, **kwargs):
    del args, kwargs
    calls["prepare"] += 1

def execute(*args, **kwargs):
    del args, kwargs
    calls["execute"] += 1

analysis_adapter.prepare_analysis_plan = prepare
analysis_adapter.execute_prepared_plan = execute
app = start_app()
app.run()
app.text_input[0].input("vision transformer").run()
app.selectbox[0].select("Dataset").run()
app.number_input[0].increment().run()

assert not app.exception, [item.value for item in app.exception]
assert calls == {"prepare": 0, "execute": 0}
""",
        forbid_backend=True,
    )


def test_apptest_prepare_renders_exact_bound_and_policy_without_execution() -> None:
    _run_app_test(
        """
from src.application import client_policy

def reject_client_resolution(*args, **kwargs):
    del args, kwargs
    raise AssertionError("preparation must not resolve a provider client")

client_policy.resolve_client = reject_client_resolution
client_policy.build_anthropic_client = reject_client_resolution
app = start_ready_app()
app.text_input[0].input("vision transformer")
app.number_input[0].set_value(5)
button(app, "Prepare one dimension").click().run()

assert not app.exception, [item.value for item in app.exception]
workspace = app.session_state[WORKSPACE_SESSION_KEY]
pending = workspace["analysis"]["pending_plan"]
assert pending["call_bound"]["logical_model_calls"] == 7
assert pending["call_bound"]["provider_attempts"] == 14
assert workspace["analysis"]["runs"] == []
rendered = rendered_text(app)
for expected in (
    "Logical model-call upper bound",
    "Provider-attempt upper bound",
    "Conservative upper bound",
    "timeout 60 seconds",
    "maximum transport retries 1",
    "maximum semantic repair attempts 1",
):
    assert expected in rendered

app.run()
assert app.session_state[WORKSPACE_SESSION_KEY]["analysis"]["runs"] == []
"""
    )


def test_apptest_missing_cached_handle_fails_safely_without_reload() -> None:
    _run_app_test(
        """
clear_readiness_resource_cache()
clear_analysis_resource_cache()
app = start_app()
app.session_state[WORKSPACE_SESSION_KEY] = ready_workspace()
app.run()
app.text_input[0].input("vision transformer")
button(app, "Prepare one dimension").click().run()

workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert workspace["operation"]["code"] == "cached_handle_unavailable"
assert workspace["readiness"]["analysis_eligible"] is False
assert workspace["analysis"]["pending_plan"] is None
"""
    )


def test_apptest_confirmation_invokes_execution_once_and_not_on_rerun() -> None:
    _run_app_test(
        """
app = start_ready_app()
app.text_input[0].input("vision transformer")
button(app, "Prepare one dimension").click().run()
calls = {"execute": 0}

def fake_execute(workspace, **kwargs):
    del kwargs
    calls["execute"] += 1
    workspace["analysis"]["pending_plan"] = None
    workspace["analysis"]["active_plan"] = None
    workspace["operation"] = {
        "state": "idle",
        "stage": "analysis_execution",
        "code": "analysis_completed",
        "message": "Completed.",
    }
    return []

analysis_adapter.execute_prepared_plan = fake_execute
button(app, "Confirm and execute prepared analysis").click().run()

assert not app.exception, [item.value for item in app.exception]
assert calls["execute"] == 1
app.run()
assert calls["execute"] == 1
"""
    )


def test_apptest_raw_execution_exception_is_never_rendered_or_serialized() -> None:
    _run_app_test(
        """
app = start_ready_app()
app.text_input[0].input("vision transformer")
button(app, "Prepare one dimension").click().run()

def fail_execute(*args, **kwargs):
    del args, kwargs
    raise RuntimeError(
        "provider failed at /home/example/private Traceback (most recent call last)"
    )

analysis_adapter.execute_prepared_plan = fail_execute
button(app, "Confirm and execute prepared analysis").click().run()

assert not app.exception, [item.value for item in app.exception]
workspace_text = json.dumps(
    dict(app.session_state[WORKSPACE_SESSION_KEY]),
    ensure_ascii=False,
    sort_keys=True,
)
rendered = rendered_text(app)
for unsafe in ("/home/example/private", "Traceback", "provider failed"):
    assert unsafe not in workspace_text
    assert unsafe not in rendered
assert app.session_state[WORKSPACE_SESSION_KEY]["operation"]["code"] == "analysis_failed"
"""
    )


def test_apptest_running_operation_disables_all_analysis_actions() -> None:
    _run_app_test(
        """
app = start_ready_app()
workspace = app.session_state[WORKSPACE_SESSION_KEY]
workspace["operation"] = {
    "state": "running",
    "stage": "analysis_execution",
    "code": "analysis_running",
    "message": "Running.",
}
app.session_state[WORKSPACE_SESSION_KEY] = workspace
app.run()

assert button(app, "Prepare one dimension").disabled
assert button(app, "Prepare all five dimensions").disabled
assert button(app, "Confirm and execute prepared analysis").disabled
"""
    )


def test_apptest_reset_clears_t03_cache_and_state_but_preserves_unrelated() -> None:
    _run_app_test(
        """
app = start_ready_app()
key = ("runtime-analysis-key",)
cache_analysis_workspace(key, object())
workspace = app.session_state[WORKSPACE_SESSION_KEY]
workspace["analysis"]["progress"] = [
    {
        "sequence": 1,
        "stage": "retrieval",
        "state": "started",
        "dimension": "Method",
        "dimension_index": 1,
        "total_dimensions": 1,
        "item_count": None,
        "logical_run_key": "f" * 64,
    }
]
app.session_state[WORKSPACE_SESSION_KEY] = workspace
app.session_state["unrelated"] = "preserved"

button(app, "Reset workspace").click().run()

assert not app.exception, [item.value for item in app.exception]
assert app.session_state[WORKSPACE_SESSION_KEY] == new_workspace_state()
assert app.session_state["unrelated"] == "preserved"
assert get_cached_analysis_workspace(key) is None
assert get_cached_index_handle(CORPUS_ID, INDEX_ID, GENERATION) is None
"""
    )
