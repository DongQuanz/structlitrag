from app.review_result import convert_public_citations
from src.output import CitationExportRecord


def _record(paper_id: str, key: str, number: int) -> CitationExportRecord:
    return CitationExportRecord(
        paper_id=paper_id,
        grounding_key=key,
        render_number=number,
        bibtex_key=f"bib-paper-{number}",
        title=f"Paper {number}",
        authors=("A. Smith",),
        year=2024,
        source="arxiv",
        source_version="v1",
        acquisition_url=f"https://arxiv.org/abs/{paper_id}",
        license_when_known=None,
        rights_status=None,
        registry_status="registered",
        metadata_diagnostics=(),
    )


def test_subset_local_grounding_key_maps_to_workspace_render_number() -> None:
    records = (
        _record("2501.00001v1", "Smith2024a", 1),
        _record("2501.00002v1", "Smith2024b", 2),
    )

    rendered = convert_public_citations(
        "The observed paper reports the result [Smith2024].",
        records,
        aliases={"Smith2024": 2},
    )

    assert rendered == "The observed paper reports the result [2]."


def test_bare_grounding_key_in_prose_does_not_fail_conversion() -> None:
    records = (_record("2501.00001v1", "Smith2024", 1),)

    rendered = convert_public_citations(
        "Smith2024 names the retained evidence, which is cited here [Smith2024].",
        records,
    )

    assert rendered == "Smith2024 names the retained evidence, which is cited here [1]."


def test_grouped_and_terminal_punctuation_variants_convert_deterministically() -> None:
    records = (
        _record("2501.00001v1", "Smith2024", 1),
        _record("2501.00002v1", "Lee2025", 2),
    )

    assert (
        convert_public_citations(
            "Combined evidence [Smith2024, Lee2025.].",
            records,
        )
        == "Combined evidence [1] [2]."
    )
    assert (
        convert_public_citations(
            "Combined evidence [Smith2024 and Lee2025].",
            records,
        )
        == "Combined evidence [1] [2]."
    )
