"""Golden and semantic tests for the deterministic literature-review draft."""

from __future__ import annotations

import unicodedata
from pathlib import Path

from src.output import (
    canonical_workspace_json_bytes,
    literature_review_bytes,
    load_workspace_export,
    render_literature_review,
    render_literature_review_from_json,
    render_workspace_bibtex,
    render_workspace_citations,
    render_workspace_markdown,
    workspace_export_to_dict,
)

ROOT = Path(__file__).parents[1]
GOLDEN_JSON = ROOT / "tests" / "fixtures" / "exports" / "workspace-v1.json"
REQUIRED_HEADINGS = (
    "## Research Problems",
    "## Methods",
    "## Datasets and Evaluation Settings",
    "## Reported Results",
    "## Limitations and Research Gaps",
    "## Evidence Matrix",
    "## References",
)


def _export():
    return load_workspace_export(GOLDEN_JSON.read_bytes())


def test_review_has_exact_structure_truthful_label_and_deterministic_bytes() -> None:
    export = _export()
    first = literature_review_bytes(export)
    second = literature_review_bytes(export)
    review = first.decode("utf-8")

    assert first == second
    assert b"\r" not in first
    assert first.endswith(b"\n") and not first.endswith(b"\n\n")
    assert unicodedata.is_normalized("NFC", review)
    assert review.startswith("# Literature Review: deterministic attention\n")
    assert [review.index(heading) for heading in REQUIRED_HEADINGS] == sorted(
        review.index(heading) for heading in REQUIRED_HEADINGS
    )
    assert "Generated draft requiring human verification" in review
    assert "not a systematic review" in review
    assert "not a systematic review or publication-ready manuscript" in review
    assert "validated JSON WorkspaceExport" in review


def test_review_retains_selected_syntheses_states_and_uses_cell_summaries() -> None:
    export = _export()
    payload = workspace_export_to_dict(export)
    review = render_literature_review(export)
    selected = {
        item["dimension"]: item["run_id"]
        for item in payload["literature_matrix"]["selected_run_ids"]
    }
    runs = {run["run_id"]: run for run in payload["analysis_runs"]}
    for run_id in selected.values():
        result = runs[run_id]["sprint2_result"]
        assert result["synthesis"] in review
        if result["status"] != "success":
            assert f"Selected run state is {result['status']}." in review
    assert "No selected completed run is available for this dimension." in review
    for cell in payload["literature_matrix"]["cells"]:
        if cell["summary"] is not None:
            assert cell["summary"] in review


def test_all_derived_formats_describe_same_canonical_workspace() -> None:
    export = _export()
    canonical = canonical_workspace_json_bytes(export)
    review = render_literature_review_from_json(canonical)
    workspace_markdown = render_workspace_markdown(export)
    citations = render_workspace_citations(export)
    bibtex = render_workspace_bibtex(export)

    for paper in workspace_export_to_dict(export)["paper_registry"]:
        assert paper["paper_id"] in review
        assert paper["paper_id"] in workspace_markdown
        assert paper["paper_id"] in citations
        assert paper["paper_id"] in bibtex
    assert review == render_literature_review(export)
    assert "DOI" not in review
    assert "confidence" not in review.casefold()
    assert "entailment" not in review.casefold()
