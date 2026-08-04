"""Safe public Literature Matrix projected from one canonical review result."""

from __future__ import annotations

import csv
import html
import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from app.result_presentation import is_safe_presentation_text

PUBLIC_MATRIX_SCHEMA_VERSION = 1


class PublicMatrixError(ValueError):
    """Content-free failure at the public matrix boundary."""


@dataclass(frozen=True, slots=True)
class PublicMatrixCell:
    dimension: str
    summary: str | None


@dataclass(frozen=True, slots=True)
class PublicMatrixRow:
    citation_number: int
    paper_id: str
    source_version: str
    title: str
    authors: tuple[str, ...]
    year: int | str | None
    cells: tuple[PublicMatrixCell, ...]


@dataclass(frozen=True, slots=True)
class PublicLiteratureMatrix:
    schema_version: int
    topic: str
    dimensions: tuple[str, ...]
    rows: tuple[PublicMatrixRow, ...]


def _safe_summary(value: Any) -> str | None:
    if value is None:
        return None
    if not is_safe_presentation_text(value):
        raise PublicMatrixError("matrix_summary_unsafe")
    compact = " ".join(str(value).split())
    return compact or None


def build_public_literature_matrix(
    result: Any,
    *,
    paper_order: Sequence[tuple[str, str]] | None = None,
) -> PublicLiteratureMatrix:
    """Project the accepted internal matrix without exposing technical authority."""

    from src.application.models import GenerateReviewResult
    from src.output import (
        build_workspace_citation_records,
        validate_workspace_export,
        workspace_export_to_dict,
    )

    if type(result) is not GenerateReviewResult:
        raise TypeError("result must be an exact GenerateReviewResult")

    try:
        validated = GenerateReviewResult.from_dict(result.to_dict())
        validate_workspace_export(validated.workspace_export)
        payload = workspace_export_to_dict(validated.workspace_export)
        citation_records = build_workspace_citation_records(
            validated.workspace_export
        )
    except Exception as exc:
        raise PublicMatrixError("canonical_result_invalid") from exc

    matrix = payload.get("literature_matrix")
    if not isinstance(matrix, Mapping):
        raise PublicMatrixError("matrix_missing")
    papers_payload = matrix.get("papers")
    cells_payload = matrix.get("cells")
    if not isinstance(papers_payload, list) or not isinstance(cells_payload, list):
        raise PublicMatrixError("matrix_invalid")

    papers: dict[str, Mapping[str, Any]] = {}
    for paper in papers_payload:
        if not isinstance(paper, Mapping):
            raise PublicMatrixError("matrix_invalid")
        paper_id = paper.get("paper_id")
        if not isinstance(paper_id, str) or paper_id in papers:
            raise PublicMatrixError("matrix_invalid")
        papers[paper_id] = paper

    cells: dict[tuple[str, str], Mapping[str, Any]] = {}
    for cell in cells_payload:
        if not isinstance(cell, Mapping):
            raise PublicMatrixError("matrix_invalid")
        coordinate = (cell.get("paper_id"), cell.get("dimension"))
        if (
            not all(isinstance(value, str) for value in coordinate)
            or coordinate in cells
        ):
            raise PublicMatrixError("matrix_invalid")
        cells[coordinate] = cell

    citation_by_id = {record.paper_id: record for record in citation_records}
    requested_by_id = {
        paper.paper_id: paper.source_version
        for paper in validated.request.selected_papers
    }
    if set(requested_by_id) != set(papers) or set(citation_by_id) != set(papers):
        raise PublicMatrixError("matrix_selection_mismatch")

    if paper_order is None:
        ordered_ids = tuple(
            record.paper_id
            for record in sorted(
                citation_records,
                key=lambda record: record.render_number,
            )
        )
    else:
        supplied = tuple(paper_order)
        if len(supplied) != len(set(supplied)):
            raise PublicMatrixError("matrix_order_invalid")
        if {paper_id for paper_id, _version in supplied} != set(papers):
            raise PublicMatrixError("matrix_order_invalid")
        if any(
            requested_by_id.get(paper_id) != source_version
            for paper_id, source_version in supplied
        ):
            raise PublicMatrixError("matrix_order_invalid")
        ordered_ids = tuple(paper_id for paper_id, _version in supplied)

    dimensions = tuple(validated.request.dimensions)
    rows: list[PublicMatrixRow] = []
    for paper_id in ordered_ids:
        paper = papers[paper_id]
        citation = citation_by_id[paper_id]
        title = paper.get("title") or citation.title or paper_id
        if not is_safe_presentation_text(title):
            raise PublicMatrixError("matrix_metadata_unsafe")
        raw_authors = paper.get("authors")
        authors = tuple(raw_authors) if isinstance(raw_authors, list) else ()
        if any(not is_safe_presentation_text(author) for author in authors):
            raise PublicMatrixError("matrix_metadata_unsafe")
        row_cells: list[PublicMatrixCell] = []
        for dimension in dimensions:
            cell = cells.get((paper_id, dimension))
            if cell is None:
                raise PublicMatrixError("matrix_coordinate_missing")
            summary = (
                _safe_summary(cell.get("summary"))
                if cell.get("state") == "evidence"
                else None
            )
            row_cells.append(PublicMatrixCell(dimension, summary))
        rows.append(
            PublicMatrixRow(
                citation_number=citation.render_number,
                paper_id=paper_id,
                source_version=requested_by_id[paper_id],
                title=str(title),
                authors=tuple(str(author) for author in authors),
                year=paper.get("year"),
                cells=tuple(row_cells),
            )
        )

    return PublicLiteratureMatrix(
        schema_version=PUBLIC_MATRIX_SCHEMA_VERSION,
        topic=validated.request.topic,
        dimensions=dimensions,
        rows=tuple(rows),
    )


def render_public_matrix_html(
    matrix: PublicLiteratureMatrix,
    *,
    paper_label: str,
    unavailable_label: str,
    dimension_labels: Mapping[str, str],
) -> str:
    headings = "".join(
        f"<th>{html.escape(dimension_labels.get(dimension, dimension))}</th>"
        for dimension in matrix.dimensions
    )
    rows: list[str] = []
    for row in matrix.rows:
        author_text = ", ".join(row.authors[:3])
        if len(row.authors) > 3:
            author_text += " et al."
        metadata = " · ".join(
            value for value in (author_text, str(row.year) if row.year else "") if value
        )
        cells = "".join(
            f"<td>{html.escape(cell.summary or unavailable_label)}</td>"
            for cell in row.cells
        )
        rows.append(
            "<tr>"
            f'<th scope="row"><span class="slr-citation">[{row.citation_number}]</span>'
            f"<strong>{html.escape(row.title)}</strong>"
            f'<small>{html.escape(metadata)}</small></th>{cells}</tr>'
        )
    return (
        '<div class="slr-matrix-wrap">'
        '<table class="slr-matrix">'
        f"<thead><tr><th>{html.escape(paper_label)}</th>{headings}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


def public_matrix_csv_bytes(matrix: PublicLiteratureMatrix) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        ["Citation", "Paper", "Authors", "Year", *matrix.dimensions]
    )
    for row in matrix.rows:
        writer.writerow(
            [
                f"[{row.citation_number}]",
                row.title,
                "; ".join(row.authors),
                "" if row.year is None else row.year,
                *(cell.summary or "" for cell in row.cells),
            ]
        )
    return buffer.getvalue().encode("utf-8")


def _markdown_cell(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")


def public_matrix_markdown_bytes(matrix: PublicLiteratureMatrix) -> bytes:
    headers = ["Paper", *matrix.dimensions]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in matrix.rows:
        paper = f"[{row.citation_number}] {row.title}"
        lines.append(
            "| "
            + " | ".join(
                [_markdown_cell(paper)]
                + [_markdown_cell(cell.summary or "Unavailable") for cell in row.cells]
            )
            + " |"
        )
    text = f"# Literature Matrix: {matrix.topic}\n\n" + "\n".join(lines) + "\n"
    return text.encode("utf-8")


def public_matrix_latex_bytes(matrix: PublicLiteratureMatrix) -> bytes:
    from src.output import escape_latex

    column_spec = "p{0.22\\textwidth}" + "".join(
        "p{0.14\\textwidth}" for _ in matrix.dimensions
    )
    headings = " & ".join(
        ["Paper", *(escape_latex(dimension) for dimension in matrix.dimensions)]
    )
    rows = []
    for row in matrix.rows:
        values = [
            escape_latex(f"[{row.citation_number}] {row.title}"),
            *(escape_latex(cell.summary or "Unavailable") for cell in row.cells),
        ]
        rows.append(" & ".join(values) + r" \\")
    document = "\n".join(
        [
            r"\documentclass{article}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage[utf8]{inputenc}",
            r"\usepackage{booktabs}",
            r"\usepackage{array}",
            r"\usepackage[margin=1.5cm]{geometry}",
            r"\begin{document}",
            rf"\section*{{Literature Matrix: {escape_latex(matrix.topic)}}}",
            rf"\begin{{tabular}}{{{column_spec}}}",
            r"\toprule",
            headings + r" \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{document}",
            "",
        ]
    )
    return document.encode("utf-8")


__all__ = [
    "PUBLIC_MATRIX_SCHEMA_VERSION",
    "PublicLiteratureMatrix",
    "PublicMatrixCell",
    "PublicMatrixError",
    "PublicMatrixRow",
    "build_public_literature_matrix",
    "public_matrix_csv_bytes",
    "public_matrix_latex_bytes",
    "public_matrix_markdown_bytes",
    "render_public_matrix_html",
]
