"""Pane 3 public result projection regressions."""

from __future__ import annotations

import pytest

from app.review_result import PublicReviewResultError, convert_public_citations
from src.output import CitationExportRecord


def _citation(paper_id: str, grounding_key: str, render_number: int) -> CitationExportRecord:
    return CitationExportRecord(
        paper_id=paper_id,
        grounding_key=grounding_key,
        render_number=render_number,
        bibtex_key=f"bib-paper-{render_number}",
        title=f"Paper {render_number}",
        authors=(f"Author {render_number}",),
        year=2020 + render_number,
        source="arxiv",
        source_version="v1",
        acquisition_url=f"https://arxiv.org/abs/2001.0000{render_number}v1",
        license_when_known=None,
        rights_status="review-required",
        registry_status="registered",
        metadata_diagnostics=(),
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Adjacent [Smith2018][Lee2020].", "Adjacent [1][2]."),
        ("Comma grouped [Smith2018, Lee2020].", "Comma grouped [1] [2]."),
        ("Semicolon grouped [Smith2018; Lee2020].", "Semicolon grouped [1] [2]."),
    ],
)
def test_public_projection_accepts_adjacent_and_grouped_grounding_citations(
    source: str,
    expected: str,
) -> None:
    authority = (
        _citation("2001.00001v1", "Smith2018", 1),
        _citation("2001.00002v1", "Lee2020", 2),
    )
    assert convert_public_citations(source, authority) == expected


@pytest.mark.parametrize(
    "source",
    [
        "Unknown [Other2024].",
        "Mixed [Smith2018, Other2024].",
        "Mixed [Smith2018; Other2024].",
    ],
)
def test_public_projection_rejects_unknown_grounding_authority(source: str) -> None:
    authority = (
        _citation("2001.00001v1", "Smith2018", 1),
        _citation("2001.00002v1", "Lee2020", 2),
    )
    with pytest.raises(PublicReviewResultError) as caught:
        convert_public_citations(source, authority)
    assert caught.value.code == "citation_unknown"
