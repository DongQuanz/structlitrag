"""Final offline acceptance for the sole default Gradio application."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import pytest

from app.components.gradio_configuration import configure_review, validate_review_configuration
from app.components.gradio_papers import add_discovery_papers, submit_arxiv_search
from app.components.gradio_result import default_pane3_services, generate_result
from app.default_services import _combined_arxiv_authority
from app.gradio_app import (
    build_app,
    passive_appearance_transition,
    passive_locale_transition,
    shell_view,
)
from tests.test_gradio_generation import (
    _downloads,
    _generation_services,
    _paper_services,
)
from tests.test_gradio_search_journey import _arxiv_state, _services

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
STREAMLIT_ADAPTER_PATHS = (
    "app/streamlit_app.py",
    "app/simple_review.py",
    "app/components/analysis_controls.py",
    "app/components/corpus_panel.py",
    "app/components/evidence.py",
    "app/components/index_panel.py",
    "app/components/matrix.py",
    "app/components/paper_selector.py",
    "app/components/review_export.py",
    "app/components/review_result.py",
    "app/components/simple_review.py",
    "app/components/status.py",
    "app/components/synthesis.py",
    "app/components/topic_workflow.py",
)


def test_gradio_is_the_only_documented_and_executable_default() -> None:
    requirements = (REPOSITORY_ROOT / "requirements.txt").read_text(encoding="utf-8")
    readme = (REPOSITORY_ROOT / "README.md").read_text(encoding="utf-8")
    usage = (REPOSITORY_ROOT / "docs" / "application-usage.md").read_text(encoding="utf-8")

    assert "gradio==6.22.0" in requirements
    assert "streamlit" not in requirements.casefold()
    assert "python -m app.gradio_app" in readme
    assert "python -m app.gradio_app" in usage
    assert "streamlit run" not in readme.casefold()
    assert "streamlit run" not in usage.casefold()
    assert (REPOSITORY_ROOT / "app" / "gradio_app.py").is_file()
    assert all(not (REPOSITORY_ROOT / path).exists() for path in STREAMLIT_ADAPTER_PATHS)


def test_default_launch_is_local_private_and_error_safe() -> None:
    tree = ast.parse((REPOSITORY_ROOT / "app" / "gradio_app.py").read_text(encoding="utf-8"))
    launch = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "launch"
    )
    values = {keyword.arg: ast.literal_eval(keyword.value) for keyword in launch.keywords}
    assert values == {"server_name": "127.0.0.1", "share": False, "show_error": False}


def test_locale_callback_updates_the_document_language() -> None:
    source = (REPOSITORY_ROOT / "app" / "gradio_app.py").read_text(encoding="utf-8")

    assert "document.documentElement.lang = locale" in source


def test_default_generate_boundary_is_wired_to_the_unified_service() -> None:
    assert default_pane3_services().generate.__name__ == "_default_generation"


def test_multi_query_basket_builds_one_local_exact_generation_authority() -> None:
    services, calls = _services()
    first = submit_arxiv_search("first discovery topic", _arxiv_state(services), services)
    first_key = next(value for label, value in first["discovery_choices"] if "First" in label)
    selected = add_discovery_papers([first_key], first["state"], services)
    second = submit_arxiv_search("second discovery topic", selected["state"], services)
    third_key = next(value for label, value in second["discovery_choices"] if "Third" in label)
    selected = add_discovery_papers([third_key], second["state"], services)
    configured = configure_review(
        "Independent main review topic",
        ["Method"],
        selected["state"],
        basket_markdown=selected["basket_markdown"],
        basket_runtime_ready=True,
    )
    authority = validate_review_configuration(configured["state"]).authority
    assert authority is not None

    combined = _combined_arxiv_authority(authority, services)

    assert calls == {"search": 2}
    assert combined.request.topic == "Independent main review topic"
    assert {(paper.paper_id, paper.source_version) for paper in combined.papers} == set(
        authority.selected_papers
    )


@pytest.mark.parametrize("source_mode", ["fixed_local", "arxiv"])
@pytest.mark.parametrize("locale", ["en", "vi"])
@pytest.mark.parametrize("appearance", ["system", "light", "dark"])
def test_dual_source_bilingual_appearance_review_journey(
    tmp_path: Path,
    source_mode: str,
    locale: str,
    appearance: str,
) -> None:
    papers, state = _paper_services(source_mode)
    results, calls = _generation_services(tmp_path / f"{source_mode}-{locale}-{appearance}")
    state = passive_locale_transition(locale, state, papers, results)["state"]
    state = passive_appearance_transition(appearance, state, papers, results)["state"]

    generated = generate_result(state, papers, results)
    view = shell_view(generated["state"], papers, results)

    assert calls == {"generate": 1}
    assert generated["has_result"] is True
    assert generated["state"]["locale"] == locale
    assert generated["state"]["appearance"] == appearance
    assert generated["state"]["source_mode"] == source_mode
    assert view["panes"]["review"]["visible"] is True
    assert set(filename for filename, _mime in _downloads(generated)) == {
        "structlitrag-literature-review.md",
        "structlitrag-references.bib",
        "structlitrag-literature-review.tex",
    }


@pytest.mark.parametrize("source_mode", ["fixed_local", "arxiv"])
def test_exports_and_repeated_generation_are_deterministic_and_duplicate_safe(
    tmp_path: Path,
    source_mode: str,
) -> None:
    papers, state = _paper_services(source_mode)
    results, calls = _generation_services(tmp_path / source_mode)
    first = generate_result(state, papers, results)
    repeated = generate_result(state, papers, results)
    localized = passive_locale_transition("vi", first["state"], papers, results)
    themed = passive_appearance_transition("dark", localized["state"], papers, results)

    first_downloads = _downloads(first)
    assert calls == {"generate": 1}
    assert _downloads(repeated) == first_downloads
    assert _downloads(localized["result_view"]) == first_downloads
    assert _downloads(themed["result_view"]) == first_downloads
    assert {key: hashlib.sha256(value).hexdigest() for key, value in first_downloads.items()} == {
        key: hashlib.sha256(value).hexdigest() for key, value in _downloads(repeated).items()
    }


def test_app_construction_retains_three_panes_and_never_imports_streamlit() -> None:
    demo = build_app()
    primary = [
        component
        for component in demo.config["components"]
        if "slr-primary-pane" in component.get("props", {}).get("elem_classes", [])
    ]
    assert [component["props"]["elem_classes"][-1] for component in primary] == [
        "slr-pane-papers",
        "slr-pane-configuration",
        "slr-pane-review",
    ]
    for source in (REPOSITORY_ROOT / "app").rglob("*.py"):
        module = ast.parse(source.read_text(encoding="utf-8"))
        imported = {
            alias.name.split(".", 1)[0]
            for node in ast.walk(module)
            if isinstance(node, ast.Import)
            for alias in node.names
        } | {
            (node.module or "").split(".", 1)[0]
            for node in ast.walk(module)
            if isinstance(node, ast.ImportFrom)
        }
        assert "streamlit" not in imported, source.relative_to(REPOSITORY_ROOT)


def test_public_docs_describe_complete_gradio_contract() -> None:
    documents = "\n".join(
        (REPOSITORY_ROOT / path).read_text(encoding="utf-8").casefold()
        for path in ("README.md", "docs/application-usage.md", "docs/architecture.md")
    )
    for phrase in (
        "three-pane",
        "english",
        "vietnamese",
        "system, light, and dark",
        "markdown",
        "bibtex",
        "latex",
        "human verification",
    ):
        assert phrase in documents
