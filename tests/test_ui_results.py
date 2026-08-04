"""Product-contract tests for the Matrix-first result workspace."""

from __future__ import annotations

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
    assert text("en", "results.matrix") == "Literature Matrix"
    assert text("vi", "results.matrix") == "Ma trận tổng quan"


def test_public_style_uses_restrained_gradient_and_pill_actions() -> None:
    assert "linear-gradient" in BASE_CSS
    assert "#6d5dfb" in BASE_CSS.casefold()
    assert "#4f8ef7" in BASE_CSS.casefold()
    assert "#25c2d8" in BASE_CSS.casefold()
    assert "border-radius: 999px" in BASE_CSS
    assert ":focus-visible" in BASE_CSS
    assert "prefers-reduced-motion" in BASE_CSS
