"""Offline S4-R1-T05 review-first result and dual-mode UI acceptance."""

from __future__ import annotations

import builtins
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import app.runtime_cache as runtime_cache
from app.review_result import (
    BIBTEX_FILENAME,
    BIBTEX_MIME,
    HUMAN_VERIFICATION_DISCLAIMER,
    QUALITY_NOTICE,
    REVIEW_MARKDOWN_FILENAME,
    REVIEW_MARKDOWN_MIME,
    PublicReviewResultError,
    build_public_review_markdown,
    build_public_review_result,
    convert_public_citations,
    format_public_reference,
)
from app.simple_review import (
    ARXIV_SOURCE,
    FIXED_SOURCE,
    SIMPLE_REVIEW_SESSION_KEY,
    clear_simple_review_runtime,
    resolve_review_result,
    set_simple_review_services_for_testing,
    validate_simple_review_state,
)
from src.application import GenerateReviewResult
from src.dimensions import CANONICAL_DIMENSIONS
from src.output import (
    CitationExportRecord,
    build_workspace_citation_records,
    literature_review_bytes,
    workspace_bibtex_bytes,
)
from tests.test_review_generation_service import (
    TOPIC,
    _harness,
    _request,
)
from tests.test_streamlit_simple_review import (
    APP_PATH,
    SAFE_TITLES,
    TECHNICAL_LABELS,
    _choose_two_papers,
    _element,
    _guided_fixture,
    _start_app,
    _switch_to_arxiv_and_search,
)

REPO_ROOT = Path(__file__).parents[1]
UNSELECTED_TITLE = "Excluded Control Paper"
EXPECTED_SYNTHESIS = (
    "Both synthetic records report explicit attention mechanisms [Smith2018] [Lee2020]."
)
EXPECTED_PUBLIC_SYNTHESIS = "Both synthetic records report explicit attention mechanisms [1] [2]."
EXPECTED_REVIEW_SHA256 = "15351a10f0a85493a57ff63ceef14ac3f96ce8c3d2762c9ee87ef29de701e718"
EXPECTED_BIBTEX_SHA256 = "fc77b0e0de1929c3dd415f73eb1782428031ee0f88dfca401ee25bccc1db0249"
PUBLIC_REVIEW_FORBIDDEN = (
    "Canonical source of truth",
    "WorkspaceExport",
    "Review format version",
    "Evidence Matrix",
    "Validation state:",
    "> Warning:",
    "## References",
    "grounding_key",
    "retrieval",
    "run_id",
    "corpus_id",
    "index_id",
    "index generation",
    "1809.04281v3",
    "2002.00741v1",
    "Smith2018",
    "Lee2020",
    HUMAN_VERIFICATION_DISCLAIMER,
    QUALITY_NOTICE,
)


@pytest.fixture(autouse=True)
def _isolated_result_runtime() -> Any:
    set_simple_review_services_for_testing(None)
    clear_simple_review_runtime()
    runtime_cache.clear_topic_resource_cache()
    yield
    set_simple_review_services_for_testing(None)
    clear_simple_review_runtime()
    runtime_cache.clear_topic_resource_cache()


def _result(
    tmp_path: Path,
    *,
    statuses: dict[str, str] | None = None,
    dimensions: tuple[str, ...] | None = None,
    corpus: Any = None,
) -> GenerateReviewResult:
    harness = _harness(tmp_path, statuses=statuses, corpus=corpus)
    result = harness.service.generate(
        _request(FIXED_SOURCE, dimensions=dimensions),
        client=object(),
    )
    assert type(result) is GenerateReviewResult
    return result


def _download_elements(app: Any) -> list[Any]:
    return list(app.get("download_button"))


def _session_keys(app: Any) -> set[str]:
    return set(app.session_state._state.filtered_state)


def _public_inventory(app: Any) -> dict[str, Any]:
    downloads = _download_elements(app)
    structural_values = (
        [item.value for item in app.title]
        + [item.value for item in app.header]
        + [item.value for item in app.subheader]
        + [item.label for item in app.radio]
        + [item.label for item in app.text_input]
        + [item.label for item in app.checkbox]
        + [item.label for item in app.multiselect]
        + [item.label for item in app.button]
        + [item.proto.label for item in downloads]
    )
    structural = "\n".join(str(value) for value in structural_values).casefold()
    return {
        "page_title": [item.value for item in app.title],
        "step_headings": [item.value for item in app.header[:3]],
        "result_heading": app.header[3].value if len(app.header) > 3 else None,
        "selected_papers_heading": next(
            (item.value for item in app.subheader if item.value == "Selected papers"),
            None,
        ),
        "references_heading": next(
            (item.value for item in app.subheader if item.value == "References"),
            None,
        ),
        "visible_inputs": {
            "radio": [item.label for item in app.radio],
            "text_input": [item.label for item in app.text_input],
            "checkbox": [item.label for item in app.checkbox],
            "multiselect": [item.label for item in app.multiselect],
        },
        "visible_actions": [item.label for item in app.button],
        "download_labels": [item.proto.label for item in downloads],
        "quality_warning_count": sum(item.value == QUALITY_NOTICE for item in app.warning),
        "disclaimer_count": sum(
            item.value == HUMAN_VERIFICATION_DISCLAIMER for item in app.caption
        ),
        "tabs": len(app.tabs),
        "expanders": len(app.expander),
        "sidebar_children": len(app.sidebar.children),
        "technical_controls_present": [
            label for label in TECHNICAL_LABELS if label.casefold() in structural
        ],
    }


def _review_markdown(app: Any) -> str:
    candidates = [
        item.value
        for item in app.markdown
        if isinstance(item.value, str)
        and any(f"## {dimension}" in item.value for dimension in CANONICAL_DIMENSIONS)
    ]
    assert len(candidates) == 1
    return candidates[0]


def _assert_public_review_markdown(markdown: str, dimensions: tuple[str, ...]) -> None:
    headings = tuple(
        line.removeprefix("## ") for line in markdown.splitlines() if line.startswith("## ")
    )
    assert headings == dimensions
    assert EXPECTED_SYNTHESIS not in markdown
    assert all(
        f"## {dimension}" not in markdown
        for dimension in CANONICAL_DIMENSIONS
        if dimension not in dimensions
    )
    folded = markdown.casefold()
    assert not any(token.casefold() in folded for token in PUBLIC_REVIEW_FORBIDDEN)
    assert "[1]" in markdown and "[2]" in markdown


def _assert_result_order(app: Any, *, quality_notice: bool = False) -> None:
    children = list(app.main.children.values())
    review_markdown = _review_markdown(app)

    def position(predicate: Any) -> int:
        return next(index for index, child in enumerate(children) if predicate(child))

    result_heading = position(
        lambda child: child.type == "header" and child.value == "Literature review"
    )
    review = position(lambda child: child.type == "markdown" and child.value == review_markdown)
    disclaimer = position(
        lambda child: child.type == "caption" and child.value == HUMAN_VERIFICATION_DISCLAIMER
    )
    papers = position(lambda child: child.type == "subheader" and child.value == "Selected papers")
    references = position(lambda child: child.type == "subheader" and child.value == "References")
    review_download = position(
        lambda child: (
            child.type == "download_button" and child.proto.label == "Download review Markdown"
        )
    )
    bibtex_download = position(
        lambda child: child.type == "download_button" and child.proto.label == "Download BibTeX"
    )
    reset = position(lambda child: child.type == "button" and child.label == "Start another review")
    assert (
        result_heading
        < review
        < disclaimer
        < papers
        < references
        < review_download
        < bibtex_download
        < reset
    )
    warnings = [child for child in children if child.type == "warning"]
    assert len(warnings) == int(quality_notice)
    if quality_notice:
        assert result_heading < children.index(warnings[0]) < review


def test_pure_success_result_uses_exact_canonical_sources_and_downloads(tmp_path: Path) -> None:
    result = _result(tmp_path)
    public = build_public_review_result(result)
    records = build_workspace_citation_records(result.workspace_export)

    assert public.review_markdown == result.literature_review
    assert public.review_markdown_bytes == literature_review_bytes(result.workspace_export)
    assert public.review_markdown_bytes == result.literature_review.encode("utf-8")
    assert public.review_markdown_sha256 == result.literature_review_sha256
    assert public.bibtex_bytes == workspace_bibtex_bytes(result.workspace_export)
    assert public.bibtex_sha256 == hashlib.sha256(public.bibtex_bytes).hexdigest()
    assert public.selected_titles == SAFE_TITLES
    assert public.references == (
        "[1] A. Smith. “Synthetic Attention Study.” 2018. https://arxiv.org/abs/1809.04281v3",
        "[2] B. Lee. “Synthetic Temporal Study.” 2020. https://arxiv.org/abs/2002.00741v1",
    )
    assert tuple(record.render_number for record in records) == (1, 2)
    assert public.quality_notice is None
    assert public.disclaimer == HUMAN_VERIFICATION_DISCLAIMER
    assert public.review_display_markdown.count(HUMAN_VERIFICATION_DISCLAIMER) == 0
    assert public.review_markdown.count(HUMAN_VERIFICATION_DISCLAIMER) == 1
    assert REVIEW_MARKDOWN_FILENAME == "structlitrag-literature-review.md"
    assert REVIEW_MARKDOWN_MIME == "text/markdown"
    assert BIBTEX_FILENAME == "structlitrag-references.bib"
    assert BIBTEX_MIME == "application/x-bibtex"


def test_repeated_pure_derivation_is_byte_and_hash_identical(tmp_path: Path) -> None:
    result = _result(tmp_path)

    first = build_public_review_result(result)
    second = build_public_review_result(result)

    assert first == second
    assert first.review_markdown_bytes == second.review_markdown_bytes
    assert first.bibtex_bytes == second.bibtex_bytes
    assert first.review_markdown_sha256 == hashlib.sha256(first.review_markdown_bytes).hexdigest()
    assert second.bibtex_sha256 == hashlib.sha256(second.bibtex_bytes).hexdigest()


@pytest.mark.parametrize(
    "dimensions",
    [
        CANONICAL_DIMENSIONS,
        ("Method",),
        ("Problem", "Results"),
    ],
    ids=("all-five", "one", "two-non-adjacent"),
)
def test_public_review_projection_uses_only_selected_structured_syntheses(
    tmp_path: Path,
    dimensions: tuple[str, ...],
) -> None:
    result = _result(tmp_path, dimensions=dimensions)
    records = build_workspace_citation_records(result.workspace_export)

    first = build_public_review_result(result)
    second = build_public_review_markdown(result, records)
    expected = (
        "\n\n".join(f"## {dimension}\n\n{EXPECTED_PUBLIC_SYNTHESIS}" for dimension in dimensions)
        + "\n"
    )

    assert first.review_display_markdown == second == expected
    _assert_public_review_markdown(first.review_display_markdown, dimensions)
    for dimension in dimensions:
        synthesis = next(
            run.sprint2_result["synthesis"]
            for run in result.analysis_runs
            if run.request.dimension == dimension
        )
        assert synthesis == EXPECTED_SYNTHESIS


def test_public_citation_conversion_is_exact_repeated_unicode_safe_and_token_aware(
    tmp_path: Path,
) -> None:
    result = _result(tmp_path, dimensions=("Problem",))
    records = build_workspace_citation_records(result.workspace_export)
    source = (
        "Café evidence [Smith2018] repeats [Smith2018] and extends [Lee2020]; "
        "see [Table 1], [Section 2], [optional], and [2024]."
    )

    assert convert_public_citations(source, records) == (
        "Café evidence [1] repeats [1] and extends [2]; "
        "see [Table 1], [Section 2], [optional], and [2024]."
    )


def test_public_citation_conversion_rejects_unknown_duplicate_and_malformed_authority(
    tmp_path: Path,
) -> None:
    result = _result(tmp_path, dimensions=("Problem",))
    records = build_workspace_citation_records(result.workspace_export)
    duplicate_key = (records[0], replace(records[1], grounding_key=records[0].grounding_key))
    duplicate_number = (records[0], replace(records[1], render_number=records[0].render_number))
    malformed = deepcopy(records[0])
    object.__setattr__(malformed, "render_number", 0)

    cases = (
        ("Unknown authority [Other2024].", records, "citation_unknown"),
        (EXPECTED_SYNTHESIS, duplicate_key, "citation_authority_invalid"),
        (EXPECTED_SYNTHESIS, duplicate_number, "citation_authority_invalid"),
        ("Known [Smith2018].", (malformed, records[1]), "citation_authority_invalid"),
    )
    for text, authority, code in cases:
        with pytest.raises(PublicReviewResultError) as failure:
            convert_public_citations(text, authority)
        assert failure.value.code == code
        assert text not in str(failure.value)

    noncanonical = (replace(records[0], grounding_key="Other2018"), records[1])
    with pytest.raises(PublicReviewResultError) as mismatch:
        build_public_review_markdown(result, noncanonical)
    assert mismatch.value.code == "citation_authority_mismatch"


@pytest.mark.parametrize("status", ("degraded", "partial", "failed"))
def test_incomplete_public_projection_keeps_narrative_without_backend_diagnostics(
    tmp_path: Path,
    status: str,
) -> None:
    result = _result(
        tmp_path,
        statuses={"Results": status},
        dimensions=("Problem", "Results"),
    )
    public = build_public_review_result(result)
    records = build_workspace_citation_records(result.workspace_export)

    assert public.quality_notice == QUALITY_NOTICE
    _assert_public_review_markdown(public.review_display_markdown, ("Problem", "Results"))
    runs = {run.run_id: run for run in result.analysis_runs}
    expected_sections = []
    for outcome in result.dimension_outcomes:
        assert outcome.run_id is not None
        narrative = convert_public_citations(
            str(runs[outcome.run_id].sprint2_result["synthesis"]), records
        )
        expected_sections.append(f"## {outcome.dimension}\n\n{narrative}")
    assert public.review_display_markdown == "\n\n".join(expected_sections) + "\n"
    assert status not in public.review_display_markdown.casefold()
    assert "dimension_failed" not in public.review_display_markdown
    assert "provider" not in public.review_display_markdown.casefold()
    assert "exception" not in public.review_display_markdown.casefold()


def test_public_projection_preserves_original_candidate_download_hashes(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    result = harness.service.generate(_request(FIXED_SOURCE), client=object())
    public = build_public_review_result(result)

    assert hashlib.sha256(public.review_markdown_bytes).hexdigest() == EXPECTED_REVIEW_SHA256
    assert hashlib.sha256(public.bibtex_bytes).hexdigest() == EXPECTED_BIBTEX_SHA256


def test_selected_only_authority_excludes_unselected_paper_from_every_public_view(
    tmp_path: Path,
) -> None:
    public = build_public_review_result(_result(tmp_path))

    assert UNSELECTED_TITLE not in public.selected_titles
    assert all(UNSELECTED_TITLE not in reference for reference in public.references)
    assert UNSELECTED_TITLE.encode() not in public.review_markdown_bytes
    assert UNSELECTED_TITLE.encode() not in public.bibtex_bytes
    assert len(public.selected_titles) == len(set(public.selected_titles)) == 2


def test_missing_optional_reference_metadata_is_omitted_without_inference(tmp_path: Path) -> None:
    record = CitationExportRecord(
        paper_id="1809.04281v3",
        grounding_key="Smith2018",
        render_number=1,
        bibtex_key="bib-smith-2018-synthetic",
        title="Synthetic Attention Study",
        authors=(),
        year=None,
        source=None,
        source_version=None,
        acquisition_url=None,
        license_when_known=None,
        rights_status=None,
        registry_status="registered",
        metadata_diagnostics=(
            "authors unavailable",
            "year unavailable",
            "source unavailable",
            "acquisition URL unavailable",
        ),
    )
    public = build_public_review_result(_result(tmp_path))
    reference = format_public_reference(record)
    bibtex = public.bibtex_bytes.decode("utf-8")

    assert reference == "[1] “Synthetic Attention Study.”"
    assert "Unavailable" not in reference
    forbidden = ("doi", "venue", "journal", "conference", "pages", "publication status")
    assert not any(token in reference.casefold() for token in forbidden)
    assert bibtex.count("@misc{") == 2
    assert not any(f"\n  {field} =" in bibtex for field in ("doi", "journal", "booktitle", "pages"))


@pytest.mark.parametrize(
    ("statuses", "dimensions", "expected_warning"),
    [
        ({}, ("Method",), False),
        ({"Method": "degraded"}, ("Method",), True),
        ({"Method": "partial"}, ("Method",), True),
        ({"Method": "failed"}, ("Problem", "Method"), True),
        ({"Method": "failed"}, ("Method",), True),
    ],
    ids=("success", "degraded", "partial", "mixed-failed", "all-failed"),
)
def test_quality_notice_is_exactly_one_dimension_outcome_summary(
    tmp_path: Path,
    statuses: dict[str, str],
    dimensions: tuple[str, ...],
    expected_warning: bool,
) -> None:
    public = build_public_review_result(_result(tmp_path, statuses=statuses, dimensions=dimensions))

    assert public.quality_notice == (QUALITY_NOTICE if expected_warning else None)
    assert public.disclaimer == HUMAN_VERIFICATION_DISCLAIMER
    visible_notices = tuple(item for item in (public.quality_notice,) if item is not None)
    assert len(visible_notices) == int(expected_warning)
    notice_text = "\n".join(visible_notices).casefold()
    assert not any(
        token in notice_text
        for token in ("provider_timeout", "exception", "/home/", "run id", "provider name")
    )


def test_arbitrary_or_mismatched_result_authority_fails_closed(tmp_path: Path) -> None:
    class Lookalike:
        literature_review = "lookalike"
        workspace_export = object()

    with pytest.raises(TypeError, match="exact GenerateReviewResult"):
        build_public_review_result(Lookalike())  # type: ignore[arg-type]

    mismatched = deepcopy(_result(tmp_path))
    object.__setattr__(
        mismatched.request,
        "selected_papers",
        mismatched.request.selected_papers[:1],
    )
    with pytest.raises(PublicReviewResultError) as failure:
        build_public_review_result(mismatched)
    assert failure.value.code == "canonical_result_invalid"
    assert "/" not in str(failure.value)


def test_presentation_derivation_performs_no_network_or_filesystem_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _result(tmp_path)

    def reject(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("presentation attempted operational work")

    monkeypatch.setattr(builtins, "open", reject)
    monkeypatch.setattr(socket, "socket", reject)
    monkeypatch.setattr(socket, "create_connection", reject)
    monkeypatch.setattr(socket, "getaddrinfo", reject)
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", reject)
    monkeypatch.setattr(Path, "read_bytes", reject)
    monkeypatch.setattr(Path, "read_text", reject)
    monkeypatch.setattr(Path, "write_bytes", reject)
    monkeypatch.setattr(Path, "write_text", reject)

    public = build_public_review_result(result)
    assert public.review_markdown_bytes
    assert public.bibtex_bytes


def test_fixed_corpus_full_review_first_journey_and_reset(tmp_path: Path) -> None:
    fixture = _guided_fixture(tmp_path)
    marker = tmp_path / "persistent-local-artifact.txt"
    marker.write_text("preserve", encoding="utf-8")
    app = _start_app(fixture)
    assert fixture.calls["generation"] == fixture.calls["search"] == 0
    assert app.multiselect[0].value == list(CANONICAL_DIMENSIONS)

    _element(app.text_input, "Topic").input(TOPIC).run()
    _choose_two_papers(app)
    app.multiselect[0].set_value(["Problem", "Results"]).run()
    _element(app.button, "Generate literature review").click().run()
    assert not app.exception
    assert fixture.calls["generation"] == 1
    assert fixture.calls["search"] == 0
    state = app.session_state[SIMPLE_REVIEW_SESSION_KEY]
    result = resolve_review_result(state)
    assert type(result) is GenerateReviewResult
    public = build_public_review_result(result)
    review_markdown = _review_markdown(app)
    assert review_markdown == public.review_display_markdown.rstrip("\n")
    _assert_public_review_markdown(review_markdown, ("Problem", "Results"))
    assert [item.value for item in app.text[:2]] == list(public.selected_titles)
    assert [item.value for item in app.text[2:]] == list(public.references)
    assert [item.value for item in app.subheader].count("References") == 1
    assert all(review_markdown.count(reference) == 0 for reference in public.references)
    assert all(
        [item.value for item in app.text].count(reference) == 1 for reference in public.references
    )
    assert [item.proto.label for item in _download_elements(app)] == [
        "Download review Markdown",
        "Download BibTeX",
    ]
    _assert_result_order(app)
    urls = [item.proto.url for item in _download_elements(app)]
    old_paper_keys = {key for key in _session_keys(app) if key.startswith("simple_review_paper_")}
    retained_state = deepcopy(state)

    app.run()
    assert not app.exception
    assert fixture.calls["generation"] == 1
    assert fixture.calls["search"] == 0
    assert [item.proto.url for item in _download_elements(app)] == urls

    _element(app.button, "Start another review").click().run()
    assert not app.exception
    fresh = app.session_state[SIMPLE_REVIEW_SESSION_KEY]
    validate_simple_review_state(fresh)
    assert fresh["source_mode"] == FIXED_SOURCE
    assert fresh["topic"] == ""
    assert fresh["search"] is None
    assert fresh["selected_paper_ids"] == []
    assert fresh["dimensions"] == list(CANONICAL_DIMENSIONS)
    assert fresh["result_ref"] is fresh["notice"] is None
    assert _element(app.radio, "Source").value == FIXED_SOURCE
    assert _element(app.text_input, "Topic").value == ""
    assert app.multiselect[0].value == list(CANONICAL_DIMENSIONS)
    assert not old_paper_keys & _session_keys(app)
    assert not any(
        key in _session_keys(app)
        for key in (
            "simple_review_download_markdown",
            "simple_review_download_bibtex",
            "simple_review_start_another",
        )
    )
    assert not _download_elements(app)
    assert not app.subheader
    assert resolve_review_result(retained_state) is None
    assert marker.read_text(encoding="utf-8") == "preserve"
    assert fixture.calls["generation"] == 1
    assert fixture.calls["search"] == 0


def test_arxiv_full_review_first_journey_never_repeats_search_and_resets(
    tmp_path: Path,
) -> None:
    fixture = _guided_fixture(tmp_path)
    app = _start_app(fixture)
    _element(app.radio, "Source").set_value(ARXIV_SOURCE).run()
    _element(app.text_input, "Topic").input(TOPIC).run()
    app.run()
    assert fixture.calls["search"] == 0
    _element(app.button, "Search papers").click().run()
    assert fixture.calls["search"] == 1
    search_id = app.session_state[SIMPLE_REVIEW_SESSION_KEY]["search"]["result_id"]
    _choose_two_papers(app)
    app.multiselect[0].set_value(["Problem", "Results"]).run()
    _element(app.button, "Generate literature review").click().run()

    assert not app.exception
    assert fixture.calls["search"] == fixture.calls["generation"] == 1
    state = app.session_state[SIMPLE_REVIEW_SESSION_KEY]
    result = resolve_review_result(state)
    assert type(result) is GenerateReviewResult
    public = build_public_review_result(result)
    review_markdown = _review_markdown(app)
    assert review_markdown == public.review_display_markdown.rstrip("\n")
    _assert_public_review_markdown(review_markdown, ("Problem", "Results"))
    assert [item.value for item in app.text[:2]] == list(public.selected_titles)
    assert [item.value for item in app.text[2:]] == list(public.references)
    assert [item.value for item in app.subheader].count("References") == 1
    assert all(review_markdown.count(reference) == 0 for reference in public.references)
    assert all(
        [item.value for item in app.text].count(reference) == 1 for reference in public.references
    )
    _assert_result_order(app)
    urls = [item.proto.url for item in _download_elements(app)]
    old_paper_keys = {key for key in _session_keys(app) if key.startswith("simple_review_paper_")}
    retained_state = deepcopy(state)

    app.run()
    assert fixture.calls["search"] == fixture.calls["generation"] == 1
    assert [item.proto.url for item in _download_elements(app)] == urls

    _element(app.button, "Start another review").click().run()
    assert not app.exception
    fresh = app.session_state[SIMPLE_REVIEW_SESSION_KEY]
    validate_simple_review_state(fresh)
    assert fresh["source_mode"] == FIXED_SOURCE
    assert fresh["topic"] == ""
    assert fresh["search"] is None
    assert fresh["selected_paper_ids"] == []
    assert fresh["dimensions"] == list(CANONICAL_DIMENSIONS)
    assert fresh["result_ref"] is fresh["notice"] is None
    assert not old_paper_keys & _session_keys(app)
    assert runtime_cache.get_cached_topic_resource("search", search_id) is None
    assert resolve_review_result(retained_state) is None
    assert not _download_elements(app)
    assert fixture.calls["search"] == fixture.calls["generation"] == 1


def test_cross_mode_public_inventory_is_source_neutral_and_has_no_backend_controls(
    tmp_path: Path,
) -> None:
    inventories: list[dict[str, Any]] = []
    result_types: list[type[Any]] = []
    for mode in (FIXED_SOURCE, ARXIV_SOURCE):
        clear_simple_review_runtime()
        runtime_cache.clear_topic_resource_cache()
        fixture = _guided_fixture(tmp_path / mode)
        app = _start_app(fixture)
        if mode == ARXIV_SOURCE:
            _switch_to_arxiv_and_search(app)
        else:
            _element(app.text_input, "Topic").input(TOPIC).run()
        _choose_two_papers(app)
        _element(app.button, "Generate literature review").click().run()
        result = resolve_review_result(app.session_state[SIMPLE_REVIEW_SESSION_KEY])
        result_types.append(type(result))
        inventory = _public_inventory(app)
        inventories.append(inventory)
        assert inventory == {
            "page_title": ["StructLitRAG"],
            "step_headings": [
                "1. Choose source and topic",
                "2. Choose papers",
                "3. Choose dimensions and generate",
            ],
            "result_heading": "Literature review",
            "selected_papers_heading": "Selected papers",
            "references_heading": "References",
            "visible_inputs": {
                "radio": ["Source"],
                "text_input": ["Topic"],
                "checkbox": list(SAFE_TITLES if mode == FIXED_SOURCE else reversed(SAFE_TITLES)),
                "multiselect": ["Canonical dimensions"],
            },
            "visible_actions": (
                ["Generate literature review", "Start another review"]
                if mode == FIXED_SOURCE
                else ["Search papers", "Generate literature review", "Start another review"]
            ),
            "download_labels": ["Download review Markdown", "Download BibTeX"],
            "quality_warning_count": 0,
            "disclaimer_count": 1,
            "tabs": 0,
            "expanders": 0,
            "sidebar_children": 0,
            "technical_controls_present": [],
        }
    assert result_types == [GenerateReviewResult, GenerateReviewResult]
    shared_fields = (
        "page_title",
        "step_headings",
        "result_heading",
        "selected_papers_heading",
        "references_heading",
        "download_labels",
        "quality_warning_count",
        "disclaimer_count",
        "tabs",
        "expanders",
        "sidebar_children",
        "technical_controls_present",
    )
    assert all(inventories[0][field] == inventories[1][field] for field in shared_fields)


def test_degraded_apptest_has_one_notice_and_one_disclaimer(tmp_path: Path) -> None:
    fixture = _guided_fixture(tmp_path, statuses={"Method": "degraded"})
    app = _start_app(fixture)
    _element(app.text_input, "Topic").input(TOPIC).run()
    _choose_two_papers(app)
    app.multiselect[0].set_value(["Method"]).run()
    _element(app.button, "Generate literature review").click().run()

    inventory = _public_inventory(app)
    assert inventory["quality_warning_count"] == 1
    assert inventory["disclaimer_count"] == 1
    assert [item.value for item in app.warning] == [QUALITY_NOTICE]
    review_markdown = _review_markdown(app)
    _assert_public_review_markdown(review_markdown, ("Method",))
    assert "degraded" not in review_markdown.casefold()
    assert "validation state" not in review_markdown.casefold()
    _assert_result_order(app, quality_notice=True)


def test_retained_result_download_rendering_and_reset_hit_no_operation_tripwire() -> None:
    script = f"""
import builtins
import importlib.abc
import json
import socket
import tempfile
from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.simple_review import (
    SIMPLE_REVIEW_SESSION_KEY,
    SimpleReviewServices,
    _cache_runtime,
    control_authority_id,
    new_simple_review_state,
    set_simple_review_services_for_testing,
)
from src.application.fixed_corpus_selection import _catalog_from_validated
from tests.test_review_generation_service import TOPIC, _harness, _request

fixture_root = Path(tempfile.mkdtemp())
harness = _harness(fixture_root)
result = harness.service.generate(_request("fixed_local"), client=object())
catalog = _catalog_from_validated(harness.fixed.corpus)
state = new_simple_review_state()
state["topic"] = TOPIC
state["fixed_catalog"] = catalog.to_dict()
state["selected_paper_ids"] = [paper.paper_id for paper in result.request.selected_papers]
state["result_ref"] = {{
    "result_id": result.result_id,
    "request_id": result.request.request_id,
    "authority_id": control_authority_id(state),
    "status": result.status.value,
}}
_cache_runtime("catalog", catalog.catalog_id, catalog)
_cache_runtime("result", result.result_id, result)
calls = {{"catalog": 0}}

def catalog_loader():
    calls["catalog"] += 1
    return catalog

set_simple_review_services_for_testing(SimpleReviewServices(fixed_catalog_loader=catalog_loader))

def reject(*args, **kwargs):
    del args, kwargs
    raise AssertionError("passive operation attempted")

blocked = ("anthropic", "faiss", "sentence_transformers")
class RejectOperationalImport(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        del path, target
        if any(fullname == item or fullname.startswith(item + ".") for item in blocked):
            raise AssertionError("passive operational import: " + fullname)
        return None
sys_meta = __import__("sys").meta_path
sys_meta.insert(0, RejectOperationalImport())

socket.socket = reject
socket.create_connection = reject
socket.getaddrinfo = reject

original_open = builtins.open
def reject_writes(file, mode="r", *args, **kwargs):
    if any(token in mode for token in ("w", "a", "x", "+")):
        reject(file, mode)
    return original_open(file, mode, *args, **kwargs)
builtins.open = reject_writes
Path.write_text = reject
Path.write_bytes = reject
tempfile.NamedTemporaryFile = reject
tempfile.mkstemp = reject

import src.application.fixed_corpus_selection as fixed
import src.application.index_manifest as manifest
import src.application.index_service as index_service
import src.application.review_generation as generation
import src.ingestion.arxiv_search as arxiv_search
import src.ingestion.pdf_downloader as downloader
import src.ingestion.pdf_parser as parser
import src.indexing.chunker as chunker

fixed.derive_selected_subcorpus = reject
fixed.persist_selected_subcorpus = reject
fixed.prepare_selected_subcorpus = reject
manifest.persist_corpus_manifest = reject
manifest.persist_index_manifest = reject
generation.ReviewGenerationService.generate = reject
arxiv_search.search_arxiv = reject
downloader.download_pdfs = reject
parser.parse_pdf = reject
chunker.chunk_papers = reject
harness.operations.build_index = reject
harness.operations.analyze = reject
index_service.build_or_load_index = reject

app = AppTest.from_file({str(APP_PATH)!r}, default_timeout=20)
app.session_state[SIMPLE_REVIEW_SESSION_KEY] = state
app.run()
assert not app.exception, [item.value for item in app.exception]
downloads = app.get("download_button")
assert [item.proto.label for item in downloads] == [
    "Download review Markdown",
    "Download BibTeX",
]
urls = [item.proto.url for item in downloads]
app.run()
assert not app.exception, [item.value for item in app.exception]
assert [item.proto.url for item in app.get("download_button")] == urls
next(item for item in app.button if item.label == "Start another review").click().run()
assert not app.exception, [item.value for item in app.exception]
assert not app.get("download_button")
fresh = app.session_state[SIMPLE_REVIEW_SESSION_KEY]
assert fresh["topic"] == ""
assert fresh["selected_paper_ids"] == []
assert fresh["result_ref"] is None
assert calls["catalog"] == 1
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert result.returncode == 0, (
        f"result/reset tripwire failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_public_inventory_rejects_non_public_downloads_and_workspace_controls(
    tmp_path: Path,
) -> None:
    fixture = _guided_fixture(tmp_path)
    app = _start_app(fixture)
    _element(app.text_input, "Topic").input(TOPIC).run()
    _choose_two_papers(app)
    _element(app.button, "Generate literature review").click().run()
    inventory = _public_inventory(app)
    encoded = json.dumps(inventory, ensure_ascii=False).casefold()

    assert inventory["download_labels"] == ["Download review Markdown", "Download BibTeX"]
    assert inventory["technical_controls_present"] == []
    assert not any(
        label.casefold() in encoded
        for label in (
            "Download canonical JSON",
            "Download workspace Markdown",
            "Download citation text",
            "Load and inspect fixed/local corpus",
            "Build compatible index",
            "Rebuild index",
            "Prepare corpus",
            "Confirm plan",
            "Activate corpus",
            "Prepare analysis",
            "Confirm analysis",
            "Run one dimension",
            "Run all dimensions",
            "top_k",
            "top-k",
            "chunk size",
            "overlap",
            "corpus ID",
            "index ID",
            "run ID",
            "plan ID",
            "index generation",
            "retrieval snapshot",
            "evidence panel",
            "matrix controls",
            "provider diagnostics",
            "canonical JSON",
        )
    )
    assert inventory["tabs"] == inventory["expanders"] == inventory["sidebar_children"] == 0
