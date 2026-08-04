"""Product-contract tests for the Matrix-first result workspace."""

from app.ui.app import component_inventory
from app.ui.copy import text
from app.ui.styles import BASE_CSS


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
    assert ":focus-visible" in folded
    assert "prefers-reduced-motion" in folded
