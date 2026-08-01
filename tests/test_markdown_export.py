"""Deterministic Markdown derivation tests for canonical workspace exports."""

from __future__ import annotations

import copy
import importlib
import socket
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import pytest

from scripts.check_artifacts import scan_paths
from src.application.index_manifest import IndexManifest
from src.application.models import AnalysisRun, CorpusManifest, WorkspaceExport
from src.dimensions import CANONICAL_DIMENSIONS
from src.output import (
    MARKDOWN_FORMAT_VERSION,
    WorkspaceExportValidationError,
    WorkspaceMarkdownError,
    build_literature_matrix,
    build_workspace_export,
    load_workspace_export,
    render_workspace_markdown,
    render_workspace_markdown_from_json,
    validate_workspace_export,
    workspace_export_to_dict,
    workspace_markdown_bytes,
)

REPOSITORY_ROOT = Path(__file__).parents[1]
GOLDEN_JSON = REPOSITORY_ROOT / "tests" / "fixtures" / "exports" / "workspace-v1.json"
GOLDEN_MARKDOWN = REPOSITORY_ROOT / "tests" / "fixtures" / "exports" / "expected_workspace.md"
METHOD_RUN_ID = "bc5dd305e8f2-20260729T100001Z-repair01"
METHOD_ALTERNATIVE_RUN_ID = "bc5dd305e8f2-20260729T100001Z-dupe002"
PAPER_ID = "1809.04281v3"


def _golden_export() -> WorkspaceExport:
    return load_workspace_export(GOLDEN_JSON.read_bytes())


def _reverse_mappings(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_mappings(item) for key, item in reversed(tuple(value.items()))}
    if isinstance(value, list):
        return [_reverse_mappings(item) for item in value]
    return value


def _rebuild(
    mutate: Callable[[dict[str, Any]], None] | None = None,
    *,
    reverse_mappings: bool = False,
) -> WorkspaceExport:
    payload = copy.deepcopy(workspace_export_to_dict(_golden_export()))
    if mutate is not None:
        mutate(payload)
    if reverse_mappings:
        payload = _reverse_mappings(payload)
    corpus = CorpusManifest.from_dict(payload["corpus_manifest"])
    index = IndexManifest.from_dict(payload["index_manifest"])
    runs = [AnalysisRun.from_dict(record) for record in payload["analysis_runs"]]
    selections = {
        item["dimension"]: item["run_id"]
        for item in payload["literature_matrix"]["selected_run_ids"]
    }
    registry = [
        {
            "paper_id": paper["paper_id"],
            "title": paper.get("title"),
            "authors": paper.get("authors", []),
            "year": paper.get("year"),
        }
        for paper in corpus.papers
    ]
    matrix = build_literature_matrix(
        corpus_id=corpus.corpus_id,
        paper_registry=registry,
        completed_runs=runs,
        selected_run_ids=selections,
        topic=payload["literature_matrix"]["topic"],
    )
    return build_workspace_export(
        exported_at=payload["exported_at"],
        corpus_manifest=corpus,
        index_manifest=index,
        completed_analyses=runs,
        outcome=payload["outcome"],
        literature_matrix=matrix,
        paper_registry=registry,
    )


def _run_record(payload: dict[str, Any], run_id: str = METHOD_RUN_ID) -> dict[str, Any]:
    return next(record for record in payload["analysis_runs"] if record["run_id"] == run_id)


def _unsafe_export(location: str, value: str) -> WorkspaceExport:
    export = _golden_export()
    if location in {
        "warning",
        "synthesis",
        "fallback_reason",
        "extraction_summary",
        "model_stage",
        "analysis_extension",
    }:
        runs = list(export.analysis_runs)
        run_index = next(index for index, run in enumerate(runs) if run.run_id == METHOD_RUN_ID)
        record = runs[run_index].to_dict()
        result = record["sprint2_result"]
        if location == "warning":
            result["warnings"] = [value]
        elif location == "synthesis":
            result["synthesis"] = value
        elif location == "fallback_reason":
            result["fallback_reason"] = value
        elif location == "extraction_summary":
            result["paper_summaries"][PAPER_ID]["summary"] = value
        elif location == "model_stage":
            result["model_stages"]["synthesis"]["safe_note"] = value
        else:
            record["extensions"]["safe_note"] = value
        runs[run_index] = AnalysisRun.from_dict(record)
        return replace(export, analysis_runs=tuple(runs))
    if location in {"title", "author", "manifest_extension"}:
        manifest = export.corpus_manifest.to_dict()
        if location == "title":
            manifest["papers"][0]["title"] = value
        elif location == "author":
            manifest["papers"][0]["authors"] = [value]
        else:
            manifest["extensions"]["safe_note"] = value
        return replace(export, corpus_manifest=CorpusManifest.from_dict(manifest))
    if location == "outcome":
        extensions = copy.deepcopy(export.extensions)
        extensions["outcome"]["message"] = value
        return replace(export, extensions=extensions)
    raise AssertionError(f"unsupported test location: {location}")


def _unsafe_key_export(key: str) -> WorkspaceExport:
    export = _golden_export()
    runs = list(export.analysis_runs)
    run_index = next(index for index, run in enumerate(runs) if run.run_id == METHOD_RUN_ID)
    record = runs[run_index].to_dict()
    record["extensions"][key] = "private serialized data"
    runs[run_index] = AnalysisRun.from_dict(record)
    return replace(export, analysis_runs=tuple(runs))


def test_lazy_public_markdown_api_is_available_without_eager_streamlit_import() -> None:
    output = importlib.import_module("src.output")

    assert MARKDOWN_FORMAT_VERSION == 1
    assert output.render_workspace_markdown is render_workspace_markdown
    assert output.workspace_markdown_bytes is workspace_markdown_bytes
    assert output.render_workspace_markdown_from_json is render_workspace_markdown_from_json


def test_renderer_accepts_only_a_validated_workspace_export() -> None:
    export = _golden_export()
    validate_workspace_export(export)

    report = render_workspace_markdown(export)

    assert report.startswith("# StructLitRAG Workspace Report\n")
    with pytest.raises(WorkspaceExportValidationError) as mapping_error:
        render_workspace_markdown(workspace_export_to_dict(export))  # type: ignore[arg-type]
    with pytest.raises(WorkspaceExportValidationError) as invalid_error:
        render_workspace_markdown(
            replace(export, extensions={"export_kind": "structlitrag.workspace_export"})
        )
    assert mapping_error.value.code == "workspace_export_type_invalid"
    assert invalid_error.value.code == "workspace_extensions_invalid"


def test_report_has_exact_fixed_document_structure() -> None:
    report = render_workspace_markdown(_golden_export())

    expected = [
        "## 1. Report Identity",
        "## 2. Workspace Outcome",
        "## 3. Corpus and Index Manifests",
        "## 4. Paper Registry",
        "## 5. Selected Dimension Overview",
        "## 6. Per-Dimension Synthesis",
        "## 7. Evidence-Derived Literature Matrix",
        "## 8. Evidence and Provenance Details",
        "## 9. Complete Analysis-Run Inventory",
        "## 10. Report Limitations",
    ]
    positions = [report.index(heading) for heading in expected]
    assert positions == sorted(positions)
    assert "JSON WorkspaceExport is canonical" in report
    assert "- Markdown format version: 1" in report
    assert report.count("- Exported at:") == 1
    assert "Rendered at:" not in report


def test_utf8_newline_whitespace_and_repeated_rendering_are_exact() -> None:
    export = _golden_export()
    first = workspace_markdown_bytes(export)
    second = workspace_markdown_bytes(export)

    assert first == second
    assert first == render_workspace_markdown(export).encode("utf-8")
    assert not first.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in first
    assert first.endswith(b"\n")
    assert not first.endswith(b"\n\n")
    assert all(not line.endswith(b" ") for line in first.splitlines())
    first.decode("utf-8", errors="strict")


def test_mapping_order_and_nfc_equivalence_do_not_change_markdown() -> None:
    assert workspace_markdown_bytes(_rebuild()) == workspace_markdown_bytes(
        _rebuild(reverse_mappings=True)
    )

    decomposed = _rebuild(
        lambda payload: payload["corpus_manifest"].update({"name": "Cafe\u0301 study"})
    )
    composed = _rebuild(lambda payload: payload["corpus_manifest"].update({"name": "Café study"}))
    assert workspace_markdown_bytes(decomposed) == workspace_markdown_bytes(composed)


def test_rendering_does_not_mutate_the_workspace_export() -> None:
    export = _golden_export()
    before = workspace_export_to_dict(export)

    render_workspace_markdown(export)

    assert workspace_export_to_dict(export) == before


def test_strict_json_convenience_api_delegates_through_t02_loader() -> None:
    data = GOLDEN_JSON.read_bytes()

    assert render_workspace_markdown_from_json(data) == render_workspace_markdown(
        load_workspace_export(data)
    )
    with pytest.raises(WorkspaceExportValidationError) as caught:
        render_workspace_markdown_from_json(data + b"\n")
    assert caught.value.code == "canonical_bytes_required"


def test_golden_markdown_is_exact_and_artifact_policy_safe() -> None:
    expected = workspace_markdown_bytes(_golden_export())
    actual = GOLDEN_MARKDOWN.read_text(encoding="utf-8").encode("utf-8")

    assert actual == expected
    scan = scan_paths([GOLDEN_JSON, GOLDEN_MARKDOWN])
    assert scan.files_scanned == 2
    assert scan.findings == ()


def test_canonical_json_identities_metadata_and_outcome_are_preserved() -> None:
    export = _golden_export()
    payload = workspace_export_to_dict(export)
    report = render_workspace_markdown(export)

    for identity in (
        payload["corpus_id"],
        payload["index_id"],
        payload["corpus_manifest"]["chunks_digest"],
        payload["index_manifest"]["metadata_digest"],
    ):
        assert identity in report
    assert "**Outcome: PARTIAL**" in report
    assert payload["outcome"]["message"] in report
    expected_run_order = "; ".join(payload["outcome"]["run_ids"])
    assert f"- Associated run IDs: {expected_run_order}" in report
    assert set(payload["paper_registry"][0]) == {"paper_id", "title", "authors", "year"}
    assert "- Source: arxiv" in report
    assert "- Source version: v3" in report
    assert "- Acquisition URL: https://arxiv.org/abs/1809.04281v3" in report
    assert "- License when known: Unavailable" in report
    assert "- Rights status: review-required" in report
    assert payload["corpus_manifest"]["papers"][0]["content_sha256"] in report
    assert payload["corpus_manifest"]["papers"][0]["pdf_sha256_when_local"] in report


def test_paper_registry_order_and_optional_metadata_rule_are_honest() -> None:
    report = render_workspace_markdown(_golden_export())
    first = report.index("- Paper ID: 1809.04281v3")
    second = report.index("- Paper ID: 2002.00741v1")
    paper_two = report[second : report.index("## 5. Selected Dimension Overview")]

    assert first < second
    assert "- Source: arxiv" not in paper_two
    assert "- DOI:" not in report
    assert "- Venue:" not in report
    assert "IEEE" not in report
    assert "APA" not in report
    assert "MLA" not in report
    assert "final publication" not in report.casefold()
    assert "peer review" not in report.casefold()


def test_selected_dimensions_use_exact_matrix_selection_and_not_newest_run() -> None:
    report = render_workspace_markdown(_golden_export())
    overview = report[
        report.index("## 5. Selected Dimension Overview") : report.index(
            "## 6. Per-Dimension Synthesis"
        )
    ]
    method = report[
        report.index("### Method", report.index("## 6. Per-Dimension Synthesis")) : report.index(
            "### Dataset", report.index("## 6. Per-Dimension Synthesis")
        )
    ]

    assert METHOD_RUN_ID in overview
    assert METHOD_ALTERNATIVE_RUN_ID not in overview
    assert f"- Selected run ID: {METHOD_RUN_ID}" in method
    assert METHOD_ALTERNATIVE_RUN_ID not in method
    assert "| Limitations | **NOT RUN** |" in overview
    assert "### Limitations\n\n**State: NOT RUN**" in report


def test_all_run_matrix_and_repair_states_remain_distinguishable() -> None:
    report = render_workspace_markdown(_golden_export())

    for label in (
        "State: SUCCESS",
        "Run status: PARTIAL",
        "Run status: DEGRADED",
        "Run status: FAILED",
        "State: NOT RUN",
        "EVIDENCE UNAVAILABLE",
        "LOCAL FALLBACK",
        "DEGRADED EXTRACTION",
        "SUCCESS AFTER REPAIR",
        "Repair attempted: Yes",
        "Attempts: 2",
        "Initial validation failures: missing\\_terminal\\_citation",
    ):
        assert label in report


def test_warnings_and_fallbacks_stay_adjacent_to_affected_synthesis() -> None:
    report = render_workspace_markdown(_golden_export())
    dataset = report[
        report.index("### Dataset", report.index("## 6. Per-Dimension Synthesis")) : report.index(
            "### Results", report.index("## 6. Per-Dimension Synthesis")
        )
    ]
    results = report[
        report.index("### Results", report.index("## 6. Per-Dimension Synthesis")) : report.index(
            "### Limitations", report.index("## 6. Per-Dimension Synthesis")
        )
    ]

    assert "State: PARTIAL" in dataset
    assert "One or more paper summaries used local extraction fallback." in dataset
    assert dataset.index("Warnings:") < dataset.index("Synthesis:")
    assert "State: DEGRADED" in results
    assert "Fallback reason: synthesis\\_api\\_error" in results
    assert "local fallback was returned." in results


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ("provenance_unavailable", "PROVENANCE UNAVAILABLE"),
        ("structural_error", "STRUCTURAL ERROR"),
    ],
)
def test_valid_export_edge_states_are_labelled_without_fabrication(
    state: str,
    expected: str,
) -> None:
    def mutate(payload: dict[str, Any]) -> None:
        record = _run_record(payload, "be40597b4fa5-20260729T100000Z-problem1")
        summary = record["sprint2_result"]["paper_summaries"][PAPER_ID]
        if state == "provenance_unavailable":
            summary["provenance_status"] = "unavailable"
            summary["source_chunk_ids"] = []
            summary["retrieval_refs"] = []
        else:
            summary["summary"] = ""

    report = render_workspace_markdown(_rebuild(mutate))

    assert expected in report
    if state == "provenance_unavailable":
        assert "Source-reference pairs: Unavailable" in report


def test_duplicate_logical_runs_remain_selected_and_alternative_instances() -> None:
    export = _golden_export()
    runs = {run.run_id: run for run in export.analysis_runs}
    assert runs[METHOD_RUN_ID].logical_run_key == runs[METHOD_ALTERNATIVE_RUN_ID].logical_run_key

    report = render_workspace_markdown(export)

    assert report.count(METHOD_RUN_ID) > 1
    assert report.count(METHOD_ALTERNATIVE_RUN_ID) > 1
    selected_line = next(
        line for line in report.splitlines() if METHOD_RUN_ID in line and "| Method |" in line
    )
    assert METHOD_ALTERNATIVE_RUN_ID not in selected_line
    inventory = report[report.index("## 9. Complete Analysis-Run Inventory") :]
    assert METHOD_RUN_ID in inventory
    assert METHOD_ALTERNATIVE_RUN_ID in inventory
    assert "SELECTED" in inventory
    assert "ALTERNATIVE" in inventory


def test_matrix_and_selected_synthesis_remain_strictly_separate() -> None:
    synthesis_marker = "FINAL SYNTHESIS UNIQUE MARKER"
    extraction_marker = "EXTRACTION UNIQUE MARKER"

    def mutate(payload: dict[str, Any]) -> None:
        record = _run_record(payload)
        record["sprint2_result"]["synthesis"] = synthesis_marker
        record["sprint2_result"]["paper_summaries"][PAPER_ID]["summary"] = extraction_marker

    report = render_workspace_markdown(_rebuild(mutate))
    synthesis = report[
        report.index("## 6. Per-Dimension Synthesis") : report.index(
            "## 7. Evidence-Derived Literature Matrix"
        )
    ]
    matrix = report[
        report.index("## 7. Evidence-Derived Literature Matrix") : report.index(
            "## 8. Evidence and Provenance Details"
        )
    ]

    assert synthesis_marker in synthesis
    assert synthesis_marker not in matrix
    assert extraction_marker in matrix


def test_exact_method_evidence_trace_is_visible() -> None:
    report = render_workspace_markdown(_golden_export())
    trace_values = (
        METHOD_RUN_ID,
        PAPER_ID,
        "retrieval:0001:1809.04281v3:0001",
        "1809.04281v3:0001",
        "Stored character offset: 120",
        "Retrieval score: 0.91",
    )

    assert all(value in report for value in trace_values)
    assert "Stored character offset: Unavailable" in report
    assert "confidence score" not in report.casefold()
    assert "entailment score" not in report.casefold()


def test_every_matrix_coordinate_and_exact_summary_is_rendered() -> None:
    export = _golden_export()
    payload = workspace_export_to_dict(export)
    report = render_workspace_markdown(export)
    matrix = report[
        report.index("## 7. Evidence-Derived Literature Matrix") : report.index(
            "## 8. Evidence and Provenance Details"
        )
    ]

    assert matrix.count("| Problem |") == len(payload["paper_registry"])
    assert matrix.count("| Method |") == len(payload["paper_registry"])
    assert matrix.count("| Dataset |") == len(payload["paper_registry"])
    assert matrix.count("| Results |") == len(payload["paper_registry"])
    assert matrix.count("| Limitations |") == len(payload["paper_registry"])
    for cell in payload["literature_matrix"]["cells"]:
        if cell["summary"] is not None:
            assert cell["summary"] in matrix
    matrix_rows = [
        line.split("|", maxsplit=2)[1].strip()
        for line in matrix.splitlines()
        if any(line.startswith(f"| {dimension} |") for dimension in CANONICAL_DIMENSIONS)
    ]
    assert matrix_rows == list(CANONICAL_DIMENSIONS) * len(payload["paper_registry"])


def test_markdown_injection_strings_cannot_change_generated_structure() -> None:
    formatting_sensitive = (
        "# heading\r\n- list\n> quote\n[link](target) | table | `code` "
        "*stars* _under_ <script> Cafe\u0301"
    )
    base = render_workspace_markdown(_golden_export())
    injected = render_workspace_markdown(
        _rebuild(lambda payload: payload["corpus_manifest"].update({"name": formatting_sensitive}))
    )
    base_headings = [line for line in base.splitlines() if line.startswith("#")]
    injected_headings = [line for line in injected.splitlines() if line.startswith("#")]

    assert injected_headings == base_headings
    assert "\n- list" not in injected
    assert "\n> quote" not in injected
    assert "\\[link\\]\\(target\\)" in injected
    assert "\\| table \\|" in injected
    assert "\\`code\\`" in injected
    assert "\\*stars\\*" in injected
    assert "\\_under\\_" in injected
    assert "<script>" not in injected
    assert "&lt;script&gt;" in injected
    assert " ⏎ " in injected
    assert "Café" in injected


@pytest.mark.parametrize(
    "value",
    [
        "/home/example/private/report.md",
        r"C:\Users\Example\private\report.md",
        r"\\server\private\report.md",
        "../data/private.json",
        "file:///tmp/private.json",
        "sk-ant-exampleCredential123456",
        "Traceback (most recent call last): private",
        "ValueError: private",
        'raw_prompt={"role":"user","content":"private"}',
        'provider_request_body={"messages":[{"role":"user","content":"private"}]}',
        'response_body={"content":[{"text":"private"}]}',
        'Message(role="assistant", content=[TextBlock(text="private")])',
        "%PDF-1.7 private",
    ],
)
def test_t02_security_rejects_prohibited_values_before_markdown(value: str) -> None:
    unsafe = _unsafe_export("warning", value)

    with pytest.raises(WorkspaceExportValidationError) as caught:
        render_workspace_markdown(unsafe)

    assert caught.value.code == "prohibited_content"
    assert value not in str(caught.value)
    assert "/home/example" not in str(caught.value)
    assert "private" not in str(caught.value).casefold()


@pytest.mark.parametrize(
    "location",
    [
        "title",
        "author",
        "warning",
        "synthesis",
        "fallback_reason",
        "extraction_summary",
        "model_stage",
        "outcome",
        "manifest_extension",
        "analysis_extension",
    ],
)
def test_security_rejection_is_fail_closed_across_rendered_fields(location: str) -> None:
    prohibited = "sk-ant-fieldCredential123456"
    unsafe = _unsafe_export(location, prohibited)

    with pytest.raises(WorkspaceExportValidationError) as caught:
        render_workspace_markdown(unsafe)

    assert prohibited not in str(caught.value)
    assert caught.value.code in {
        "prohibited_content",
        "paper_registry_manifest_mismatch",
        "matrix_content_mismatch",
    }


@pytest.mark.parametrize(
    "key",
    [
        "source_text",
        "full_text",
        "chunk_text",
        "source_lookup",
        "provider_payload",
        "sdk_payload",
        "pdf_bytes",
        "cache_object",
        "index_binary",
    ],
)
def test_prohibited_source_provider_pdf_cache_and_index_keys_remain_rejected(
    key: str,
) -> None:
    with pytest.raises(WorkspaceExportValidationError) as caught:
        render_workspace_markdown(_unsafe_key_export(key))

    assert caught.value.code == "prohibited_content"
    assert "private serialized data" not in str(caught.value)


def test_positive_security_regressions_remain_readable() -> None:
    academic_prose = "Ordinary academic prose compares naïve attention variants [Smith2018]."
    report = render_workspace_markdown(
        _rebuild(lambda payload: payload["outcome"].update({"message": academic_prose}))
    )

    assert "Ordinary academic prose compares naïve attention variants" in report
    assert "\\[Smith2018\\]" in report
    assert "claude-haiku-test" in report
    assert "The paper applies self-attention to sequence modeling." in report
    assert "1809.04281v3:0001" in report
    assert "Retrieval score: 0.91" in report
    assert "Stored character offset: Unavailable" in report


def test_nested_citation_diagnostics_from_valid_runs_render_deterministically() -> None:
    def mutate(payload: dict[str, Any]) -> None:
        record = _run_record(payload)
        record["sprint2_result"]["citation_validation_details"]["sentences"] = [
            {
                "index": 1,
                "has_recognized_citation": True,
                "has_terminal_citation": True,
                "observed_citations": ["Smith2018"],
            }
        ]

    report = render_workspace_markdown(_rebuild(mutate))

    assert "Citation validation detail sentences:" in report
    assert "has\\_recognized\\_citation" in report
    assert "\\[\\&quot;Smith2018\\&quot;\\]" not in report
    assert "\\[Smith2018\\]" in report


@pytest.mark.parametrize(
    ("target", "unknown"),
    [
        ("model_stage", "mystery_stage"),
        ("extraction", "mystery_extraction"),
    ],
)
def test_unknown_accepted_nested_state_values_fail_closed(
    target: str,
    unknown: str,
) -> None:
    def mutate(payload: dict[str, Any]) -> None:
        record = _run_record(payload)
        if target == "model_stage":
            record["sprint2_result"]["model_stages"]["synthesis"]["status"] = unknown
        else:
            record["sprint2_result"]["paper_summaries"][PAPER_ID]["extraction_status"] = unknown

    export = _rebuild(mutate)
    with pytest.raises(WorkspaceMarkdownError) as caught:
        render_workspace_markdown(export)

    assert unknown not in str(caught.value)
    assert caught.value.code in {
        "model_stage_state_unknown",
        "extraction_state_unknown",
    }


def test_rendering_uses_no_filesystem_loader_socket_or_runtime_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    export = _golden_export()

    monkeypatch.setattr(
        "src.output.markdown_export.load_workspace_export",
        lambda _: (_ for _ in ()).throw(AssertionError("loader call")),
    )
    monkeypatch.setattr(
        socket,
        "socket",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("network call")),
    )

    assert render_workspace_markdown(export).startswith("# StructLitRAG Workspace Report")


def test_output_layer_has_no_app_runtime_provider_or_network_dependency() -> None:
    source = (REPOSITORY_ROOT / "src" / "output" / "markdown_export.py").read_text(encoding="utf-8")
    imports = [
        line.strip() for line in source.splitlines() if line.startswith(("import ", "from "))
    ]

    for forbidden in (
        "import streamlit",
        "from app",
        "import app",
        "orchestrator",
        "index_service",
        "source_loader",
        "anthropic",
        "requests",
        "httpx",
        "urllib",
    ):
        assert not any(line.startswith(forbidden) for line in imports)


def test_report_excludes_raw_source_and_runtime_artifact_content() -> None:
    report = render_workspace_markdown(_golden_export())

    for prohibited in (
        "%PDF",
        "source_lookup",
        "provider_payload",
        "sdk_payload",
        "index_binary",
        "cache_object",
        "/home/",
        r"C:\Users",
        "file://",
    ):
        assert prohibited not in report
    assert "Source PDFs and full source chunk text are not embedded." in report
