from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).parents[1]
APP_PATH = REPO_ROOT / "tests" / "fixtures" / "technical_workspace_app.py"
FORBIDDEN_BACKEND_PREFIXES = (
    "src.application.orchestrator",
    "src.application.index_service",
    "src.retrieval",
    "src.synthesis",
    "anthropic",
    "faiss",
    "sentence_transformers",
)


def _run_cold_python(body: str) -> None:
    guard = f"""
import importlib.abc
import sys

FORBIDDEN_BACKEND_PREFIXES = {FORBIDDEN_BACKEND_PREFIXES!r}

def is_forbidden(name):
    return any(
        name == prefix or name.startswith(prefix + ".")
        for prefix in FORBIDDEN_BACKEND_PREFIXES
    )

class ForbiddenBackendFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        del path, target
        if is_forbidden(fullname):
            raise ImportError("forbidden passive-shell backend import: " + fullname)
        return None

sys.meta_path.insert(0, ForbiddenBackendFinder())
"""
    footer = """
loaded_forbidden = sorted(name for name in sys.modules if is_forbidden(name))
assert loaded_forbidden == [], loaded_forbidden
"""
    result = subprocess.run(
        [sys.executable, "-c", guard + body + footer],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, (
        f"cold Python check failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def _run_app_test(body: str) -> None:
    app_test_setup = f"""
import json
import socket
from streamlit.testing.v1 import AppTest

def reject_network(*args, **kwargs):
    del args, kwargs
    raise AssertionError("passive shell attempted a network connection")

socket.create_connection = reject_network

from app.components.workspace import WORKSPACE_SESSION_KEY, new_workspace_state
from src.dimensions import CANONICAL_DIMENSIONS

APP_PATH = {str(APP_PATH)!r}

def start_app():
    app = AppTest.from_file(APP_PATH, default_timeout=10)
    app.run()
    assert not app.exception, [item.value for item in app.exception]
    return app

def rendered_text(app):
    element_groups = (
        app.title,
        app.subheader,
        app.markdown,
        app.caption,
        app.info,
        app.warning,
        app.error,
        app.success,
    )
    return "\\n".join(str(element.value) for group in element_groups for element in group)
"""
    _run_cold_python(app_test_setup + body)


def test_workspace_import_is_dependency_free() -> None:
    _run_cold_python(
        """
import app.components.workspace
from src.dimensions import CANONICAL_DIMENSIONS

assert CANONICAL_DIMENSIONS == (
    "Problem",
    "Method",
    "Dataset",
    "Results",
    "Limitations",
)
"""
    )


def test_cold_shell_startup_and_passive_rerun_are_backend_and_network_free() -> None:
    _run_app_test(
        """
app = start_app()
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert workspace == new_workspace_state()
encoded = json.dumps(workspace, sort_keys=True)
assert json.loads(encoded) == workspace
assert "api_key" not in encoded
assert "client" not in encoded
assert "handle" not in encoded

app.run()
assert not app.exception, [item.value for item in app.exception]
assert app.session_state[WORKSPACE_SESSION_KEY] == new_workspace_state()
"""
    )


def test_session_workspace_is_serializable_and_contains_no_key_or_runtime_handle() -> None:
    from app.components.workspace import (
        WORKSPACE_SESSION_KEY,
        initialize_workspace_state,
    )

    session_state: dict[str, Any] = {
        "api_key": "retired-secret",
        "api_key_input": "retired-widget-secret",
        "papers": [{"title": "mock"}],
        "chunks": [object()],
        "index_ready": True,
    }

    workspace = initialize_workspace_state(session_state)
    encoded = json.dumps(workspace, sort_keys=True)

    assert json.loads(encoded) == workspace
    assert workspace["corpus_id"] is None
    assert workspace["index_id"] is None
    assert workspace["index_generation"] is None
    assert "api_key" not in encoded
    assert "client" not in encoded
    assert "handle" not in encoded
    assert set(session_state) == {WORKSPACE_SESSION_KEY}


def test_shell_uses_exact_canonical_dimensions_and_has_no_mock_rows() -> None:
    _run_app_test(
        """
app = start_app()
rendered = rendered_text(app)

assert CANONICAL_DIMENSIONS == (
    "Problem",
    "Method",
    "Dataset",
    "Results",
    "Limitations",
)
assert " · ".join(CANONICAL_DIMENSIONS) in rendered
assert "Fixed/local literature workspace" in rendered
assert not app.dataframe
for stale_claim in (
    "Search & Ingest",
    "Preview (mock data)",
    "Paper A",
    "Metric · Contribution",
    "pipeline not connected",
    "Sprint 2",
):
    assert stale_claim not in rendered
"""
    )


def test_not_ready_workspace_displays_truthful_guidance() -> None:
    _run_app_test(
        """
app = start_app()
rendered = rendered_text(app)

assert any(element.value == "Not ready" for element in app.warning)
assert "No fixed/local corpus is active" in rendered
assert any(element.value == "Idle" for element in app.info)
assert any(element.value == "Not run" for element in app.info)
"""
    )


def test_ready_workspace_has_no_contradictory_not_ready_claim() -> None:
    _run_app_test(
        """
app = start_app()
workspace = new_workspace_state()
workspace["corpus_id"] = "a" * 64
workspace["index_id"] = "b" * 64
workspace["readiness"] = {
    "state": "ready",
    "reason": "The fixed/local corpus and index are compatible.",
}
app.session_state[WORKSPACE_SESSION_KEY] = workspace

app.run()
rendered = rendered_text(app)

assert not app.exception, [item.value for item in app.exception]
assert any(element.value == "Ready" for element in app.success)
assert "Not ready" not in rendered
assert "No fixed/local corpus is active" not in rendered
assert "The fixed/local corpus and compatible index are ready." in rendered
"""
    )


def test_operation_failure_and_outcome_remain_independent_of_readiness() -> None:
    _run_app_test(
        """
app = start_app()
workspace = new_workspace_state()
workspace["readiness"] = {"state": "ready", "reason": "compatible"}
workspace["operation"] = {
    "state": "failed",
    "stage": "analysis",
    "message": "The last explicit operation failed.",
}
workspace["outcome"] = {
    "state": "degraded",
    "run_ids": ["run-1"],
    "message": "A prior run used bounded fallback.",
}
app.session_state[WORKSPACE_SESSION_KEY] = workspace

app.run()
rendered = rendered_text(app)

assert not app.exception, [item.value for item in app.exception]
assert any(element.value == "Ready" for element in app.success)
assert any(element.value == "Operation failed" for element in app.error)
assert any(element.value == "Degraded" for element in app.warning)
assert "Not ready" not in rendered
"""
    )


def test_reset_is_explicit_and_restores_only_initial_workspace_state() -> None:
    _run_app_test(
        """
app = start_app()
workspace = new_workspace_state()
workspace["corpus_id"] = "a" * 64
workspace["index_id"] = "b" * 64
workspace["readiness"] = {"state": "ready", "reason": "compatible"}
workspace["operation"] = {"state": "failed", "stage": "retrieval", "message": "failed"}
workspace["outcome"] = {"state": "failed", "run_ids": ["run-1"], "message": "failed"}
app.session_state[WORKSPACE_SESSION_KEY] = workspace
app.session_state["unrelated_widget"] = "preserved"

app.run()
next(item for item in app.button if item.label == "Reset workspace").click().run()

assert not app.exception, [item.value for item in app.exception]
assert app.session_state[WORKSPACE_SESSION_KEY] == new_workspace_state()
assert app.session_state["unrelated_widget"] == "preserved"
"""
    )
