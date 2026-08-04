"""Lazy public output contracts that preserve passive-shell import boundaries."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTER_NAMES = frozenset(
    {
        "WORKSPACE_EXPORT_FIELDS",
        "WORKSPACE_EXPORT_KIND",
        "WORKSPACE_EXPORT_SCHEMA_VERSION",
        "WorkspaceExport",
        "WorkspaceExportValidationError",
        "build_workspace_export",
        "validate_workspace_export",
        "workspace_export_to_dict",
    }
)
_JSON_EXPORT_NAMES = frozenset(
    {
        "WorkspaceExportWriteError",
        "canonical_workspace_json_bytes",
        "load_workspace_export",
        "write_workspace_export_atomic",
    }
)
_MARKDOWN_EXPORT_NAMES = frozenset(
    {
        "MARKDOWN_FORMAT_VERSION",
        "WorkspaceMarkdownError",
        "render_workspace_markdown",
        "render_workspace_markdown_from_json",
        "workspace_markdown_bytes",
    }
)
_CITATION_EXPORT_NAMES = frozenset(
    {
        "CITATION_EXPORT_FORMAT_VERSION",
        "CitationExportRecord",
        "WorkspaceCitationError",
        "build_workspace_citation_records",
        "render_workspace_bibtex",
        "render_workspace_bibtex_from_json",
        "render_workspace_citations",
        "render_workspace_citations_from_json",
        "workspace_bibtex_bytes",
    }
)
_MATRIX_NAMES = frozenset(
    {
        "MATRIX_SCHEMA_VERSION",
        "LiteratureMatrix",
        "MatrixCell",
        "MatrixPaper",
        "build_literature_matrix",
    }
)
_REVIEW_NAMES = frozenset(
    {
        "LITERATURE_REVIEW_FORMAT_VERSION",
        "literature_review_bytes",
        "render_literature_review",
        "render_literature_review_from_json",
    }
)
_LATEX_EXPORT_NAMES = frozenset(
    {
        "LATEX_EXPORT_FORMAT_VERSION",
        "MAX_LATEX_DOCUMENT_CHARACTERS",
        "MAX_LATEX_FIELD_CHARACTERS",
        "LatexExportError",
        "LatexReviewDocument",
        "LatexReviewSection",
        "escape_latex",
        "render_review_latex",
        "review_latex_bytes",
    }
)

__all__ = sorted(
    _CITATION_EXPORT_NAMES
    | _EXPORTER_NAMES
    | _JSON_EXPORT_NAMES
    | _MARKDOWN_EXPORT_NAMES
    | _MATRIX_NAMES
    | _REVIEW_NAMES
    | _LATEX_EXPORT_NAMES
)


def __getattr__(name: str) -> Any:
    """Load only the requested output surface."""
    if name in _EXPORTER_NAMES:
        return getattr(import_module("src.output.exporter"), name)
    if name in _JSON_EXPORT_NAMES:
        return getattr(import_module("src.output.json_export"), name)
    if name in _MARKDOWN_EXPORT_NAMES:
        return getattr(import_module("src.output.markdown_export"), name)
    if name in _CITATION_EXPORT_NAMES:
        return getattr(import_module("src.output.citation_export"), name)
    if name in _MATRIX_NAMES:
        return getattr(import_module("src.output.matrix_builder"), name)
    if name in _REVIEW_NAMES:
        return getattr(import_module("src.output.literature_review"), name)
    if name in _LATEX_EXPORT_NAMES:
        return getattr(import_module("src.output.latex_export"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
