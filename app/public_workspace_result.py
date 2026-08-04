"""Complete public product result: Literature Matrix, Related Work, and exports."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.public_matrix import (
    PublicLiteratureMatrix,
    build_public_literature_matrix,
    public_matrix_csv_bytes,
    public_matrix_latex_bytes,
    public_matrix_markdown_bytes,
)
from app.review_result import (
    PublicReviewResult,
    PublicReviewResultError,
    build_degraded_public_review_result,
    build_public_review_result,
)


@dataclass(frozen=True, slots=True)
class PublicExportArtifact:
    key: str
    filename: str
    mime: str
    payload: bytes


@dataclass(frozen=True, slots=True)
class PublicWorkspaceResult:
    matrix: PublicLiteratureMatrix
    related_work: PublicReviewResult
    related_work_markdown: str
    exports: tuple[PublicExportArtifact, ...]

    def export(self, key: str) -> PublicExportArtifact:
        for artifact in self.exports:
            if artifact.key == key:
                return artifact
        raise KeyError(key)


def _related_work_markdown(public: PublicReviewResult, topic: str) -> str:
    sections = "\n\n".join(
        f"## {dimension}\n\n{narrative}"
        for dimension, narrative in public.sections
    )
    references = "\n".join(public.references)
    quality = f"\n\n> {public.quality_notice}" if public.quality_notice else ""
    return (
        f"# Related Work Draft: {topic}\n\n"
        f"{sections}\n\n"
        f"## References\n\n{references}"
        f"{quality}\n\n"
        f"> {public.disclaimer}\n"
    )


def build_public_workspace_result(
    result: Any,
    *,
    paper_order: Sequence[tuple[str, str]] | None = None,
) -> PublicWorkspaceResult:
    """Build all public outputs from one exact validated generation result."""

    from src.application.models import GenerateReviewResult

    if type(result) is not GenerateReviewResult:
        raise TypeError("result must be an exact GenerateReviewResult")
    validated = GenerateReviewResult.from_dict(result.to_dict())
    matrix = build_public_literature_matrix(
        validated,
        paper_order=paper_order,
    )
    try:
        related_work = build_public_review_result(validated)
    except PublicReviewResultError:
        # Presentation failures must not invalidate a canonical Matrix result.
        # Keep the workspace usable with explicit unavailable Related Work
        # sections and the validated reference authority.
        related_work = build_degraded_public_review_result(validated)
    related_markdown = _related_work_markdown(
        related_work,
        validated.request.topic,
    )

    exports = (
        PublicExportArtifact(
            "matrix_csv",
            "structlitrag-literature-matrix.csv",
            "text/csv",
            public_matrix_csv_bytes(matrix),
        ),
        PublicExportArtifact(
            "matrix_markdown",
            "structlitrag-literature-matrix.md",
            "text/markdown",
            public_matrix_markdown_bytes(matrix),
        ),
        PublicExportArtifact(
            "matrix_latex",
            "structlitrag-literature-matrix.tex",
            "application/x-tex",
            public_matrix_latex_bytes(matrix),
        ),
        PublicExportArtifact(
            "related_work_markdown",
            "structlitrag-related-work.md",
            "text/markdown",
            related_markdown.encode("utf-8"),
        ),
        PublicExportArtifact(
            "related_work_latex",
            "structlitrag-related-work.tex",
            "application/x-tex",
            related_work.latex_bytes,
        ),
        PublicExportArtifact(
            "references_bibtex",
            "structlitrag-references.bib",
            "application/x-bibtex",
            related_work.bibtex_bytes,
        ),
    )
    return PublicWorkspaceResult(
        matrix=matrix,
        related_work=related_work,
        related_work_markdown=related_markdown,
        exports=exports,
    )


__all__ = [
    "PublicExportArtifact",
    "PublicWorkspaceResult",
    "build_public_workspace_result",
]
