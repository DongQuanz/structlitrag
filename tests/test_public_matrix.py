"""Focused public Literature Matrix rendering tests."""

from __future__ import annotations

from app.public_matrix import (
    PUBLIC_MATRIX_SCHEMA_VERSION,
    PublicLiteratureMatrix,
    PublicMatrixCell,
    PublicMatrixRow,
    public_matrix_csv_bytes,
    public_matrix_latex_bytes,
    public_matrix_markdown_bytes,
    render_public_matrix_html,
)


def _matrix() -> PublicLiteratureMatrix:
    return PublicLiteratureMatrix(
        schema_version=PUBLIC_MATRIX_SCHEMA_VERSION,
        topic="temporal grounding",
        dimensions=("Problem", "Method"),
        rows=(
            PublicMatrixRow(
                citation_number=1,
                paper_id="2501.00001v2",
                source_version="v2",
                title="A <Grounded> Study",
                authors=("A. Author", "B. Author"),
                year=2025,
                cells=(
                    PublicMatrixCell("Problem", "Defines the task."),
                    PublicMatrixCell("Method", "Uses a | structured model."),
                ),
            ),
            PublicMatrixRow(
                citation_number=2,
                paper_id="2501.00002v1",
                source_version="v1",
                title="A Second Study",
                authors=("C. Author",),
                year=2024,
                cells=(
                    PublicMatrixCell("Problem", None),
                    PublicMatrixCell("Method", "Uses retrieval."),
                ),
            ),
        ),
    )


def test_public_matrix_html_is_safe_and_hides_internal_identity() -> None:
    rendered = render_public_matrix_html(
        _matrix(),
        paper_label="Paper",
        unavailable_label="No grounded evidence.",
        dimension_labels={"Problem": "Problem", "Method": "Method"},
    )

    assert '<table class="slr-matrix">' in rendered
    assert "A &lt;Grounded&gt; Study" in rendered
    assert "No grounded evidence." in rendered
    assert "2501.00001v2" not in rendered
    assert "source_version" not in rendered
    assert "run_id" not in rendered
    assert "grounding_key" not in rendered


def test_public_matrix_exports_are_deterministic_and_dimension_bounded() -> None:
    matrix = _matrix()

    csv_first = public_matrix_csv_bytes(matrix)
    markdown_first = public_matrix_markdown_bytes(matrix)
    latex_first = public_matrix_latex_bytes(matrix)

    assert csv_first == public_matrix_csv_bytes(matrix)
    assert markdown_first == public_matrix_markdown_bytes(matrix)
    assert latex_first == public_matrix_latex_bytes(matrix)
    assert b"Problem,Method" in csv_first
    assert b"Dataset" not in csv_first
    assert b"Uses a \\| structured model." in markdown_first
    assert b"2501.00001v2" not in markdown_first
    assert b"2501.00001v2" not in latex_first
    assert b"run_id" not in csv_first + markdown_first + latex_first
