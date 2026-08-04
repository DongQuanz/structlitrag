from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import gradio as gr
import pytest

from app.gradio_app import (
    build_app,
    component_inventory,
    passive_appearance_transition,
    passive_locale_transition,
    passive_navigation_transition,
    shell_view,
)
from app.gradio_state import new_gradio_state, validate_gradio_state

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _populated_state() -> dict[str, object]:
    state = new_gradio_state()
    state.update(
        {
            "source_mode": "arxiv",
            "search_summaries": [
                {
                    "search_id": "a" * 64,
                    "query": "retrieval augmented generation",
                    "status": "success",
                    "result_count": 5,
                }
            ],
            "basket_identities": [
                {"paper_id": "1809.04281v3", "source_version": "v3"},
                {"paper_id": "2002.00741v1", "source_version": "v1"},
            ],
            "review_configuration": {
                "topic": "Compare retrieval methods",
                "dimensions": ["Method", "Results"],
            },
            "result_reference": {"result_id": "b" * 64, "request_id": "c" * 64},
        }
    )
    validate_gradio_state(state)
    return state


def test_dependency_is_exactly_pinned() -> None:
    requirements = (REPOSITORY_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    gradio_lines = [line for line in requirements if line.strip().casefold().startswith("gradio")]
    assert gradio_lines == ["gradio==6.22.0"]
    assert gr.__version__ == "6.22.0"


def test_empty_shell_inventory_has_exactly_three_primary_panes() -> None:
    inventory = component_inventory()
    assert inventory == {
        "schema_version": 1,
        "framework": "gradio",
        "primary_panes": [
            {"id": "papers", "position": 1, "operational_controls": ["search"]},
            {
                "id": "configuration",
                "position": 2,
                "operational_controls": [],
                "configuration_fields": ["main_review_topic", "canonical_dimensions"],
            },
            {
                "id": "review",
                "position": 3,
                "operational_controls": ["generate"],
                "downloads": ["markdown", "bibtex", "latex"],
            },
        ],
        "passive_controls": [
            "locale",
            "appearance",
            "back",
            "next",
            "source_switch",
            "basket_add",
            "basket_remove",
            "basket_reorder",
            "configuration_edit",
            "return_to_papers",
            "start_another_review",
        ],
        "operational_actions": [
            "explicit_arxiv_search",
            "explicit_arxiv_retry",
            "explicit_generate_review",
            "explicit_generate_retry",
        ],
        "appearance_modes": ["system", "light", "dark"],
        "locales": ["en", "vi"],
        "accessibility": {
            "native_keyboard_controls": True,
            "skip_link": True,
            "visible_focus": True,
            "live_status_regions": ["papers", "basket", "configuration", "result", "progress"],
            "semantic_regions": ["paper_cards", "downloads", "warning"],
            "responsive_breakpoints_px": [900, 680],
        },
        "recovery_actions": [
            "retry_arxiv_search",
            "retry_review_generation",
            "start_another_review",
        ],
        "source_modes": ["fixed_local", "arxiv"],
        "canonical_dimensions": [
            "Problem",
            "Method",
            "Dataset",
            "Results",
            "Limitations",
        ],
        "public_backend_controls": [],
    }
    json.dumps(inventory, allow_nan=False, sort_keys=True)


def test_gradio_component_tree_contains_exact_primary_pane_contract() -> None:
    demo = build_app()
    assert isinstance(demo, gr.Blocks)
    components = demo.config["components"]
    primary = [
        component
        for component in components
        if "slr-primary-pane" in component.get("props", {}).get("elem_classes", [])
    ]
    assert [component["type"] for component in primary] == ["group", "group", "group"]
    assert [component["props"].get("elem_id") for component in primary] == [None, None, None]
    assert [component["props"]["elem_classes"][-1] for component in primary] == [
        "slr-pane-papers",
        "slr-pane-configuration",
        "slr-pane-review",
    ]
    assert [component["props"]["visible"] for component in primary] == [True, False, False]
    assert len(demo.config["dependencies"]) == 17
    assert [dependency["show_progress"] for dependency in demo.config["dependencies"]].count(
        "minimal"
    ) == 1
    assert [dependency["show_progress"] for dependency in demo.config["dependencies"]].count(
        "hidden"
    ) == 16
    assert sum(dependency["queue"] is True for dependency in demo.config["dependencies"]) == 4
    assert demo.config["dependencies"][-1]["queue"] is True


def test_locale_appearance_and_navigation_callbacks_preserve_business_state() -> None:
    state = _populated_state()
    original = deepcopy(state)

    localized = passive_locale_transition("vi", state)
    assert localized["state"]["locale"] == "vi"
    assert localized["title"] == "StructLitRAG"
    assert localized["panes"]["papers"]["title"] == "1. Bài báo"
    assert localized["state"]["basket_identities"] == original["basket_identities"]
    assert localized["state"]["review_configuration"] == original["review_configuration"]
    assert localized["state"]["result_reference"] is None

    themed = passive_appearance_transition("dark", localized["state"])
    assert themed["state"]["appearance"] == "dark"
    assert themed["state"]["locale"] == "vi"
    assert "prefers-color-scheme" not in themed["appearance_style"]

    configured = passive_navigation_transition(1, themed["state"])
    assert configured["state"]["active_pane"] == "configuration"
    assert configured["panes"]["configuration"]["visible"] is True
    reviewed = passive_navigation_transition(1, configured["state"])
    assert reviewed["state"]["active_pane"] == "configuration"
    assert reviewed["next_interactive"] is False
    assert state == original


def test_passive_callbacks_have_zero_operational_call_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import discovery, index_service, orchestrator, review_generation
    from src.ingestion import pdf_downloader, pdf_parser
    from src.retrieval import retriever

    counts = {
        "search": 0,
        "download": 0,
        "parse": 0,
        "index": 0,
        "retrieve": 0,
        "analyze": 0,
        "generate": 0,
    }

    def tripwire(name: str) -> object:
        def counted(*args: object, **kwargs: object) -> None:
            counts[name] += 1
            raise AssertionError(f"passive callback invoked {name}")

        return counted

    monkeypatch.setattr(discovery, "search_literature", tripwire("search"))
    monkeypatch.setattr(pdf_downloader, "download_pdfs", tripwire("download"))
    monkeypatch.setattr(pdf_parser, "parse_pdf", tripwire("parse"))
    monkeypatch.setattr(index_service, "build_or_load_index", tripwire("index"))
    monkeypatch.setattr(retriever, "retrieve", tripwire("retrieve"))
    monkeypatch.setattr(orchestrator, "analyze", tripwire("analyze"))
    monkeypatch.setattr(review_generation, "generate_review", tripwire("generate"))

    state = _populated_state()
    state = passive_locale_transition("vi", state)["state"]
    state = passive_appearance_transition("dark", state)["state"]
    state = passive_navigation_transition(1, state)["state"]
    build_app(state)

    assert counts == {key: 0 for key in counts}


def test_locale_switch_has_no_mixed_application_copy() -> None:
    view = shell_view(passive_locale_transition("vi", new_gradio_state())["state"])
    rendered = json.dumps(view, ensure_ascii=False)
    for english_only in (
        "Build a literature-review draft",
        "Language",
        "Appearance",
        "Paper discovery and selection are not active",
        "Review configuration",
        "Review and exports",
        "Back",
        "Next",
    ):
        assert english_only not in rendered


def test_adapter_imports_only_gradio_and_pure_shell_contracts() -> None:
    tree = ast.parse((REPOSITORY_ROOT / "app" / "gradio_app.py").read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imported.update(
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    )
    assert imported <= {
        "__future__",
        "collections.abc",
        "typing",
        "gradio",
        "app.gradio_state",
        "app.i18n",
        "app.theme",
        "app.components.gradio_papers",
        "app.components.gradio_configuration",
        "app.components.gradio_result",
        "functools",
        "html",
    }


def test_fresh_process_construction_and_passive_callbacks_load_no_operational_modules() -> None:
    script = r"""
import json
import socket
import gradio

def forbidden(*args, **kwargs):
    raise AssertionError("network operation attempted")

socket.create_connection = forbidden
socket.getaddrinfo = forbidden

from app.gradio_app import (
    build_app,
    passive_appearance_transition,
    passive_locale_transition,
    passive_navigation_transition,
)
from app.gradio_state import new_gradio_state

state = new_gradio_state()
demo = build_app(state)
state = passive_locale_transition("vi", state)["state"]
state = passive_appearance_transition("dark", state)["state"]
state = passive_navigation_transition(1, state)["state"]

forbidden_prefixes = (
    "src.application.discovery",
    "src.application.review_generation",
    "src.application.index_service",
    "src.ingestion",
    "src.indexing",
    "src.retrieval",
    "src.synthesis",
)
loaded = sorted(name for name in sys.modules if name.startswith(forbidden_prefixes))
print(json.dumps({"loaded": loaded, "pane": state["active_pane"], "components": len(demo.config["components"])}))
"""
    script = "import sys\n" + script
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(REPOSITORY_ROOT)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPOSITORY_ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    assert result == {"loaded": [], "pane": "papers", "components": 65}
