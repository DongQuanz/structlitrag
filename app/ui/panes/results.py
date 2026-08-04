"""Pure result-pane presentation and download helpers."""

from __future__ import annotations

import base64
import html

from app.public_workspace_result import PublicExportArtifact, PublicWorkspaceResult
from app.ui.copy import text


def result_view_choices(locale: str) -> tuple[tuple[str, str], ...]:
    return (
        (text(locale, "results.matrix"), "matrix"),
        (text(locale, "results.related_work"), "related_work"),
        (text(locale, "results.references"), "references"),
    )


def export_choices(locale: str) -> tuple[tuple[str, str], ...]:
    return tuple(
        (text(locale, f"export.{key}"), key)
        for key in (
            "matrix_csv",
            "matrix_markdown",
            "matrix_latex",
            "related_work_markdown",
            "related_work_latex",
            "references_bibtex",
        )
    )


def references_markdown(public: PublicWorkspaceResult) -> str:
    return "\n\n".join(public.related_work.references)


def download_html(artifact: PublicExportArtifact, *, locale: str) -> str:
    encoded = base64.b64encode(artifact.payload).decode("ascii")
    return (
        f'<a class="slr-export-link" download="{html.escape(artifact.filename)}" '
        f'href="data:{html.escape(artifact.mime)};base64,{encoded}">'
        f"{html.escape(text(locale, 'results.export_action'))}</a>"
    )


__all__ = [
    "download_html",
    "export_choices",
    "references_markdown",
    "result_view_choices",
]
