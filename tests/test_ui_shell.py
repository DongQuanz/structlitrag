from app.paper_discovery import PaperDiscoveryServices
from app.review_runtime import ReviewGenerationServices, ReviewRuntimeRegistry
from app.search_runtime import PaperDiscoveryRuntimeRegistry
from app.ui.app import build_app


def test_new_shell_has_three_steps_and_no_source_selector() -> None:
    app = build_app(
        paper_services=PaperDiscoveryServices(PaperDiscoveryRuntimeRegistry(), lambda _request: None),
        review_services=ReviewGenerationServices(
            ReviewRuntimeRegistry(),
            lambda _authority, _papers, _progress: None,
        ),
    )
    inventory = app.structlitrag_inventory
    assert inventory["steps"] == ("papers", "configuration", "results")
    assert inventory["public_source"] == "arxiv"
    assert inventory["result_views"][0] == "matrix"
    config = app.get_config_file()
    elem_ids = {
        component.get("props", {}).get("elem_id")
        for component in config["components"]
    }
    assert "structlitrag-paper-source" not in elem_ids
    assert "structlitrag-locale" in elem_ids
    assert "structlitrag-appearance" in elem_ids
    assert "structlitrag-result-view" in elem_ids


def test_shell_css_contains_gradient_pills_and_matrix() -> None:
    app = build_app(
        paper_services=PaperDiscoveryServices(PaperDiscoveryRuntimeRegistry(), lambda _request: None),
        review_services=ReviewGenerationServices(
            ReviewRuntimeRegistry(),
            lambda _authority, _papers, _progress: None,
        ),
    )
    css = app.structlitrag_css
    assert "linear-gradient" in css
    assert "border-radius: var(--slr-radius-button)" in css
    assert ".slr-matrix" in css
    assert ":focus-visible" in css
