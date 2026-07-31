"""Offline focused coverage for the maintained topic-to-review entry flow."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

import app.runtime_cache as runtime_cache
import app.topic_workflow as topic_workflow
from app.components.workspace import WORKSPACE_SESSION_KEY, new_workspace_state
from src.application.discovery import LiteratureSearchRequest, search_literature

APP_PATH = Path(__file__).parents[1] / "app" / "streamlit_app.py"


def _backend(_topic: str, _limit: int):
    return [
        {
            "id": "2401.00001v1",
            "title": "Deterministic Topic Study",
            "authors": ["A. Author"],
            "year": 2024,
            "abstract": "A deterministic abstract for offline topic workflow testing.",
            "categories": ["cs.IR"],
            "source_url": "https://arxiv.org/abs/2401.00001v1",
            "pdf_url": "https://arxiv.org/pdf/2401.00001v1.pdf",
        },
        {
            "id": "2401.00002v2",
            "title": "Evidence-Centered Review Study",
            "authors": ["B. Author"],
            "year": 2023,
            "abstract": "A second deterministic abstract for explicit selection.",
            "categories": ["cs.CL"],
            "source_url": "https://arxiv.org/abs/2401.00002v2",
            "pdf_url": "https://arxiv.org/pdf/2401.00002v2.pdf",
        },
    ]


def _result(request: LiteratureSearchRequest):
    return search_literature(request, search_backend=_backend)


def _element(elements, label: str):
    return next(element for element in elements if element.label == label)


def test_topic_adapter_search_selection_and_plan_are_explicit_and_portable() -> None:
    workspace = new_workspace_state()
    calls = 0

    def service(request: LiteratureSearchRequest):
        nonlocal calls
        calls += 1
        return _result(request)

    result = topic_workflow.search_topic(
        workspace,
        topic="  retrieval augmented reviews  ",
        result_limit=7,
        search_service=service,
    )
    assert calls == 1
    assert workspace["topic_workflow"]["search"] == result.to_dict()
    assert "workspace_dir" not in str(workspace)

    selected = [paper.paper_id for paper in result.papers]
    topic_workflow.select_papers(workspace, selected)
    plan = topic_workflow.prepare_topic_corpus_plan(workspace)
    assert plan.selected_paper_ids == tuple(selected)
    assert workspace["topic_workflow"]["pending_plan"] == plan.to_dict()

    topic_workflow.select_papers(workspace, selected[:-1])
    assert workspace["topic_workflow"]["pending_plan"] is None
    assert calls == 1


def test_actual_entry_searches_once_and_passive_rerun_has_zero_calls() -> None:
    body = f"""
import socket
from streamlit.testing.v1 import AppTest
import app.topic_workflow as topic_workflow
from app.components.workspace import WORKSPACE_SESSION_KEY
from src.application.discovery import search_literature

def reject_network(*args, **kwargs):
    raise AssertionError("application network call attempted")

socket.create_connection = reject_network
socket.socket.connect = reject_network
calls = {{"search": 0}}

def backend(_topic, _limit):
    return [
        {{
            "id": "2401.00001v1", "title": "First Study", "authors": ["A. Author"],
            "year": 2024, "abstract": "First offline abstract.", "categories": ["cs.IR"],
            "source_url": "https://arxiv.org/abs/2401.00001v1",
            "pdf_url": "https://arxiv.org/pdf/2401.00001v1.pdf",
        }},
        {{
            "id": "2401.00002v2", "title": "Second Study", "authors": ["B. Author"],
            "year": 2023, "abstract": "Second offline abstract.", "categories": ["cs.CL"],
            "source_url": "https://arxiv.org/abs/2401.00002v2",
            "pdf_url": "https://arxiv.org/pdf/2401.00002v2.pdf",
        }},
    ]

def service(request):
    calls["search"] += 1
    return search_literature(request, search_backend=backend)

topic_workflow.search_literature = service
app = AppTest.from_file({str(APP_PATH)!r}, default_timeout=15).run()
next(x for x in app.radio if x.label == "Workflow").set_value("Topic to review").run()
next(x for x in app.text_input if x.label == "Research topic").input("offline topic").run()
next(x for x in app.button if x.label == "Search arXiv metadata").click().run()
assert not app.exception, [x.value for x in app.exception]
assert calls["search"] == 1, calls
state = app.session_state[WORKSPACE_SESSION_KEY]["topic_workflow"]
assert state["search"]["status"] == "success"
assert len(state["search"]["papers"]) == 2
app.run()
assert calls["search"] == 1, calls
"""
    result = subprocess.run(
        [sys.executable, "-c", body],
        cwd=APP_PATH.parents[1],
        env={**os.environ, "PYTHONPATH": str(APP_PATH.parents[1])},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_reset_clears_runtime_topic_state_without_deleting_local_corpora(
    monkeypatch,
    tmp_path,
) -> None:
    marker = tmp_path / "corpora" / "retained.txt"
    marker.parent.mkdir()
    marker.write_text("retained", encoding="utf-8")
    monkeypatch.setattr(topic_workflow, "TOPIC_WORKSPACE_ROOT", tmp_path)
    runtime_cache.clear_topic_resource_cache()
    app = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    _element(app.button, "Reset workspace").click().run()
    assert not app.exception
    assert marker.read_text(encoding="utf-8") == "retained"
    assert app.session_state[WORKSPACE_SESSION_KEY] == new_workspace_state()
