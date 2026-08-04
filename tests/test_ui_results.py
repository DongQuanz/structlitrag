"""Product-contract tests for the Matrix-first result workspace."""

from app.ui.app import component_inventory
from app.ui.copy import text
from app.ui.styles import BASE_CSS, appearance_style


def test_result_workspace_is_matrix_first_and_has_six_public_exports() -> None:
    inventory = component_inventory()

    assert inventory["result_views"] == (
        "matrix",
        "related_work",
        "references",
    )
    assert inventory["exports"] == (
        "matrix_csv",
        "matrix_markdown",
        "matrix_latex",
        "related_work_markdown",
        "related_work_latex",
        "references_bibtex",
    )
    assert inventory["status_bar"] is False
    assert text("en", "results.matrix") == "Literature Matrix"
    assert text("vi", "results.matrix") == "Ma trận tổng quan"


def test_public_style_is_full_screen_responsive_and_uses_pill_actions() -> None:
    folded = BASE_CSS.casefold()
    assert "linear-gradient" in folded
    assert "max-width: none" in folded
    assert "min-height: 100dvh" in folded
    assert "overflow-y: auto" in folded
    assert "\n  height: 100dvh !important;" not in BASE_CSS
    assert ".slr-workspace" in folded
    assert "overflow: visible !important" in folded
    assert "auto-fit" in folded
    assert "border-radius: 999px" in folded
    assert ".slr-topbar" in folded
    assert "background: transparent" in folded
    assert ".slr-wordmark" in folded
    assert "-webkit-text-fill-color: var(--slr-brand)" in folded
    assert ".slr-search-results .block" in folded
    assert ".slr-result-content .block" in folded
    assert ".slr-result-content :is(.block, .form, .panel" in folded
    assert "#structlitrag-appearance" in folded
    assert "#structlitrag-search" in folded
    assert "label > span:has(svg)" in folded
    assert ".slr-workspace" in folded
    assert "border-radius: 0" in folded
    assert ".slr-pane" in folded
    assert "rgba(255, 255, 255, 0.88)" in appearance_style("light")
    assert ":focus-visible" in folded
    assert "prefers-reduced-motion" in folded
