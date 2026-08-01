"""Offline focused coverage for the maintained topic-to-review entry flow."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

import app.components.topic_workflow as topic_component
import app.runtime_cache as runtime_cache
import app.topic_workflow as topic_workflow
from app.components.workspace import WORKSPACE_SESSION_KEY, new_workspace_state
from src.application.corpus_preparation import (
    CORPUS_PREPARATION_SCHEMA_VERSION,
    CorpusPreparationResult,
    CorpusPreparationStatus,
    ExpectedAcquisitionAction,
    PaperPreparationState,
)
from src.application.discovery import LiteratureSearchRequest, search_literature

APP_PATH = Path(__file__).parents[1] / "tests" / "fixtures" / "technical_workspace_app.py"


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


def _write_pdf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"%PDF-1.7\n" + b"x" * (10 * 1024))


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


def test_topic_plan_inspects_valid_cache_and_rejects_invalid_cache_without_paths(
    tmp_path: Path,
) -> None:
    workspace = new_workspace_state()
    result = topic_workflow.search_topic(
        workspace,
        topic="cache-aware review",
        result_limit=2,
        search_service=_result,
    )
    selected = [paper.paper_id for paper in result.papers]
    topic_workflow.select_papers(workspace, selected)
    cache_root = tmp_path / "pdf-cache"
    _write_pdf(cache_root / f"{selected[0]}.pdf")
    cache_root.joinpath(f"{selected[1]}.pdf").write_bytes(b"not a pdf")

    availability = topic_workflow.inspect_selected_pdf_cache(
        workspace,
        workspace_root=tmp_path,
    )
    plan = topic_workflow.prepare_topic_corpus_plan(workspace, workspace_root=tmp_path)

    assert availability == {selected[0]: True, selected[1]: False}
    assert dict(plan.expected_actions) == {
        selected[0]: ExpectedAcquisitionAction.CACHE_REUSE,
        selected[1]: ExpectedAcquisitionAction.DOWNLOAD,
    }
    assert str(tmp_path) not in json.dumps(workspace, sort_keys=True)


def test_cache_change_invalidates_pending_exact_plan(tmp_path: Path) -> None:
    workspace = new_workspace_state()
    result = topic_workflow.search_topic(
        workspace,
        topic="cache identity",
        result_limit=2,
        search_service=_result,
    )
    selected = [paper.paper_id for paper in result.papers]
    topic_workflow.select_papers(workspace, selected)
    topic_workflow.prepare_topic_corpus_plan(workspace, workspace_root=tmp_path)
    assert topic_workflow.pending_topic_corpus_plan_matches(
        workspace,
        workspace_root=tmp_path,
    )

    _write_pdf(tmp_path / "pdf-cache" / f"{selected[0]}.pdf")

    assert not topic_workflow.pending_topic_corpus_plan_matches(
        workspace,
        workspace_root=tmp_path,
    )
    topic_workflow.invalidate_topic_corpus_plan(workspace)
    assert workspace["topic_workflow"]["pending_plan"] is None


def test_confirmation_is_the_only_path_that_supplies_preparation_progress(
    tmp_path: Path,
) -> None:
    workspace = new_workspace_state()
    result = topic_workflow.search_topic(
        workspace,
        topic="explicit progress",
        result_limit=2,
        search_service=_result,
    )
    selected = [paper.paper_id for paper in result.papers]
    topic_workflow.select_papers(workspace, selected)
    plan = topic_workflow.prepare_topic_corpus_plan(workspace, workspace_root=tmp_path)
    calls: list[object] = []
    surfaced: list[tuple[str, PaperPreparationState]] = []

    def execute_service(
        supplied_plan,
        *,
        confirmed_plan_id,
        workspace_root,
        progress_callback,
    ):
        del workspace_root
        calls.append(progress_callback)
        assert supplied_plan is plan
        assert confirmed_plan_id == plan.plan_id
        progress_callback(selected[0], PaperPreparationState.SELECTED)
        progress_callback(selected[0], PaperPreparationState.DOWNLOAD_FAILED)
        return CorpusPreparationResult(
            schema_version=CORPUS_PREPARATION_SCHEMA_VERSION,
            plan_id=plan.plan_id,
            status=CorpusPreparationStatus.INSUFFICIENT,
            paper_records=(),
            error_code="fewer_than_two_usable_papers",
            message="Not enough usable selected papers.",
        )

    assert calls == []
    topic_workflow.confirm_topic_corpus(
        workspace,
        confirmed_plan_id=plan.plan_id,
        workspace_root=tmp_path,
        execute_service=execute_service,
        progress_callback=lambda paper_id, state: surfaced.append((paper_id, state)),
    )

    assert len(calls) == 1
    assert surfaced == [
        (selected[0], PaperPreparationState.SELECTED),
        (selected[0], PaperPreparationState.DOWNLOAD_FAILED),
    ]
    assert workspace["topic_workflow"]["pending_plan"] is None


def test_progress_display_surfaces_bounded_states_in_selected_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    updates: list[dict[str, object]] = []
    markdown: list[str] = []
    progress_values: list[float] = []
    status = SimpleNamespace(update=lambda **values: updates.append(values))
    progress = SimpleNamespace(progress=lambda value: progress_values.append(value))
    rows = SimpleNamespace(markdown=lambda value: markdown.append(value))
    monkeypatch.setattr(topic_component.st, "status", lambda *_args, **_kwargs: status)
    monkeypatch.setattr(topic_component.st, "progress", lambda value: progress)
    monkeypatch.setattr(topic_component.st, "empty", lambda: rows)
    paper_ids = ("2401.00001v1", "2401.00002v2")

    display = topic_component.create_preparation_progress_display(paper_ids)
    display.callback(paper_ids[0], PaperPreparationState.SELECTED)
    display.callback(paper_ids[0], PaperPreparationState.CACHED)
    display.callback(paper_ids[0], PaperPreparationState.CHUNKED)
    display.callback(paper_ids[1], PaperPreparationState.DOWNLOAD_FAILED)
    display.finish("ready")

    assert markdown[-1].splitlines() == [
        "- `2401.00001v1` — chunked",
        "- `2401.00002v2` — download_failed",
    ]
    assert progress_values == [0.0, 0.0, 0.5, 1.0]
    assert [update["label"] for update in updates[:4]] == [
        "Preparing corpus: 2401.00001v1 — selected",
        "Preparing corpus: 2401.00001v1 — cached",
        "Preparing corpus: 2401.00001v1 — chunked",
        "Preparing corpus: 2401.00002v2 — download_failed",
    ]
    assert updates[-1]["state"] == "complete"


def test_actual_entry_searches_once_and_passive_rerun_has_zero_calls() -> None:
    body = f"""
import socket
from streamlit.testing.v1 import AppTest
import app.analysis as analysis
import app.readiness as readiness
import app.topic_workflow as topic_workflow
from app.components.workspace import WORKSPACE_SESSION_KEY
from src.application.discovery import search_literature
import src.ingestion.pdf_downloader as pdf_downloader
import src.ingestion.pdf_parser as pdf_parser
import src.indexing.chunker as chunker

def reject_network(*args, **kwargs):
    raise AssertionError("application network call attempted")

socket.create_connection = reject_network
socket.socket.connect = reject_network
calls = {{
    "search": 0,
    "download": 0,
    "parse": 0,
    "chunk": 0,
    "index": 0,
    "provider": 0,
}}

def forbidden(name):
    def call(*args, **kwargs):
        del args, kwargs
        calls[name] += 1
        raise AssertionError("passive rerun invoked " + name)
    return call

pdf_downloader.download_pdfs = forbidden("download")
pdf_parser.parse_pdf = forbidden("parse")
chunker.chunk_text = forbidden("chunk")
topic_workflow.build_prepared_corpus_index = forbidden("index")
readiness.inspect_fixed_local_readiness = forbidden("index")
readiness.build_fixed_local_index = forbidden("index")
analysis.execute_prepared_plan = forbidden("provider")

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
assert calls == {{
    "search": 1,
    "download": 0,
    "parse": 0,
    "chunk": 0,
    "index": 0,
    "provider": 0,
}}, calls
"""
    result = subprocess.run(
        [sys.executable, "-c", body],
        cwd=Path(__file__).parents[1],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1])},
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
