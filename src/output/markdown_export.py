"""Deterministic human-readable reports derived from canonical workspace exports.

The canonical JSON workspace remains the source of truth. This module validates and
reads only detached persistent models; it performs no retrieval, synthesis, model,
filesystem, cache, UI, or network work.
"""

from __future__ import annotations

import json
import math
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from src.application.models import AnalysisRun, WorkspaceExport
from src.dimensions import CANONICAL_DIMENSIONS
from src.output.exporter import validate_workspace_export, workspace_export_to_dict
from src.output.json_export import load_workspace_export

MARKDOWN_FORMAT_VERSION = 1

_RUN_STATE_LABELS = {
    "not_run": "NOT RUN",
    "success": "SUCCESS",
    "partial": "PARTIAL",
    "degraded": "DEGRADED",
    "failed": "FAILED",
}
_MATRIX_STATE_LABELS = {
    "not_run": "NOT RUN",
    "unavailable": "EVIDENCE UNAVAILABLE",
    "evidence": "EVIDENCE",
    "structural_error": "STRUCTURAL ERROR",
}
_EVIDENCE_STATE_LABELS = {
    "usable": "USABLE EVIDENCE",
    "unavailable": "EVIDENCE UNAVAILABLE",
}
_EXTRACTION_STATE_LABELS = {
    "success": "MODEL SUCCESS",
    "degraded": "DEGRADED EXTRACTION",
    "not_run": "EXTRACTION NOT PERFORMED",
}
_PROVENANCE_STATE_LABELS = {
    "available": "PROVENANCE AVAILABLE",
    "unavailable": "PROVENANCE UNAVAILABLE",
}
_GENERATION_MODE_LABELS = {
    "claude_haiku": "CLAUDE HAIKU",
    "claude_sonnet": "CLAUDE SONNET",
    "local_fallback": "LOCAL FALLBACK",
    "none": "NOT PERFORMED",
}
_MODEL_STAGE_LABELS = {
    "success": "SUCCESS",
    "success_after_repair": "SUCCESS AFTER REPAIR",
    "degraded": "DEGRADED",
    "not_run": "NOT RUN",
    "api_error": "API ERROR",
    "validation_failed": "VALIDATION FAILED",
    "repair_api_error": "REPAIR API ERROR",
    "validation_failed_after_repair": "VALIDATION FAILED AFTER REPAIR",
    "unknown": "UNKNOWN",
}
_PAPER_METADATA_FIELDS = (
    ("title", "Title"),
    ("authors", "Authors"),
    ("year", "Year"),
    ("source", "Source"),
    ("source_version", "Source version"),
    ("acquisition_url", "Acquisition URL"),
    ("license_when_known", "License when known"),
    ("rights_status", "Rights status"),
    ("content_sha256", "Content digest"),
    ("pdf_sha256_when_local", "Local PDF digest identity"),
)


class WorkspaceMarkdownError(ValueError):
    """Stable, content-free rejection raised by the Markdown renderer."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"workspace markdown rendering failed: {code}")


def _fail(code: str) -> None:
    raise WorkspaceMarkdownError(code)


def _label(value: Any, labels: Mapping[str, str], code: str) -> str:
    if not isinstance(value, str) or value not in labels:
        _fail(code)
    return labels[value]


def _optional_label(value: Any, labels: Mapping[str, str], code: str) -> str:
    if value is None:
        return "Unavailable"
    return _label(value, labels, code)


def _escape_inline(value: str) -> str:
    """Escape one dynamic value without allowing it to create Markdown structure."""
    if not isinstance(value, str):
        _fail("text_type_invalid")
    text = unicodedata.normalize("NFC", value).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\n", " ⏎ ").replace("\t", " ⇥ ")
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    for character in ("\\", "`", "*", "_", "[", "]", "(", ")", "|", "!"):
        text = text.replace(character, f"\\{character}")
    leading = len(text) - len(text.lstrip(" "))
    trailing = len(text) - len(text.rstrip(" "))
    if leading:
        text = "&#32;" * leading + text[leading:]
    if trailing:
        text = text[:-trailing] + "&#32;" * trailing
    return text


def _number(value: int | float) -> str:
    if isinstance(value, bool) or not isinstance(value, int | float):
        _fail("number_type_invalid")
    if isinstance(value, float) and not math.isfinite(value):
        _fail("number_non_finite")
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _scalar(value: Any) -> str:
    if value is None:
        return "Unavailable"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, int | float) and not isinstance(value, bool):
        return _number(value)
    if isinstance(value, str):
        return _escape_inline(value)
    _fail("scalar_type_invalid")


def _sequence(value: Any, *, empty: str = "None") -> str:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        _fail("sequence_type_invalid")
    return "; ".join(_scalar(item) for item in value) if value else empty


def _mapping_value(value: Any) -> str:
    if value is None or isinstance(value, bool | int | float | str):
        return _scalar(value)
    if isinstance(value, list):
        if all(item is None or isinstance(item, bool | int | float | str) for item in value):
            return _sequence(value)
        try:
            encoded = json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError):
            _fail("mapping_value_invalid")
        return _escape_inline(encoded)
    if isinstance(value, Mapping):
        normalized = {str(key): value[key] for key in sorted(value) if isinstance(key, str)}
        if len(normalized) != len(value):
            _fail("mapping_key_invalid")
        try:
            encoded = json.dumps(
                normalized,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError):
            _fail("mapping_value_invalid")
        return _escape_inline(encoded)
    _fail("mapping_value_invalid")


def _append_mapping(
    lines: list[str],
    mapping: Any,
    *,
    label: str,
) -> None:
    if not isinstance(mapping, Mapping):
        _fail("mapping_type_invalid")
    if not mapping:
        lines.append(f"- {label}: None")
        return
    for key in sorted(mapping):
        if not isinstance(key, str):
            _fail("mapping_key_invalid")
        lines.append(f"- {label} {_escape_inline(key)}: {_mapping_value(mapping[key])}")


def _required_mapping(value: Any, code: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(code)
    return value


def _optional_list(value: Any, code: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        _fail(code)
    return value


def _bool_or_unavailable(value: Any, code: str) -> str:
    if value is None:
        return "Unavailable"
    if not isinstance(value, bool):
        _fail(code)
    return "Yes" if value else "No"


def _selected_runs(matrix: Mapping[str, Any]) -> dict[str, str]:
    selections = matrix.get("selected_run_ids")
    if not isinstance(selections, list):
        _fail("matrix_selection_invalid")
    selected: dict[str, str] = {}
    for item in selections:
        if not isinstance(item, Mapping):
            _fail("matrix_selection_invalid")
        dimension = item.get("dimension")
        run_id = item.get("run_id")
        if (
            not isinstance(dimension, str)
            or dimension not in CANONICAL_DIMENSIONS
            or not isinstance(run_id, str)
            or not run_id
            or dimension in selected
        ):
            _fail("matrix_selection_invalid")
        selected[dimension] = run_id
    return selected


def _run_by_id(export: WorkspaceExport) -> dict[str, AnalysisRun]:
    return {run.run_id: run for run in export.analysis_runs}


def _render_report_identity(lines: list[str], payload: Mapping[str, Any]) -> None:
    lines.extend(
        [
            "## 1. Report Identity",
            "",
            f"- Workspace schema version: {_scalar(payload['workspace_schema_version'])}",
            f"- Markdown format version: {MARKDOWN_FORMAT_VERSION}",
            f"- Exported at: {_scalar(payload['exported_at'])}",
            f"- Corpus ID: {_escape_inline(payload['corpus_id'])}",
            f"- Index ID: {_escape_inline(payload['index_id'])}",
            f"- Matrix schema version: {_scalar(payload['matrix_schema_version'])}",
            "- Canonical source: The JSON WorkspaceExport is canonical; this Markdown "
            "report is a deterministic derived view.",
            "",
        ]
    )


def _render_outcome(lines: list[str], payload: Mapping[str, Any]) -> None:
    outcome = _required_mapping(payload["outcome"], "outcome_invalid")
    lines.extend(
        [
            "## 2. Workspace Outcome",
            "",
            f"**Outcome: {_label(outcome.get('state'), _RUN_STATE_LABELS, 'outcome_state_unknown')}**",
            "",
            f"- Associated run IDs: {_sequence(outcome.get('run_ids'), empty='None')}",
            f"- Outcome message: {_scalar(outcome.get('message'))}",
            "",
        ]
    )


def _render_manifests(lines: list[str], payload: Mapping[str, Any]) -> None:
    corpus = _required_mapping(payload["corpus_manifest"], "corpus_manifest_invalid")
    index = _required_mapping(payload["index_manifest"], "index_manifest_invalid")
    parser = _required_mapping(corpus.get("parser"), "corpus_parser_invalid")
    chunking = _required_mapping(corpus.get("chunking"), "corpus_chunking_invalid")
    embedding = _required_mapping(index.get("embedding"), "index_embedding_invalid")
    index_config = _required_mapping(index.get("index"), "index_config_invalid")
    artifacts = _required_mapping(index.get("artifacts"), "index_artifacts_invalid")

    lines.extend(
        [
            "## 3. Corpus and Index Manifests",
            "",
            "### Corpus",
            "",
            f"- Name: {_scalar(corpus.get('name'))}",
            f"- Corpus ID: {_escape_inline(corpus['corpus_id'])}",
            f"- Schema version: {_scalar(corpus.get('schema_version'))}",
            f"- Created at: {_scalar(corpus.get('created_at'))}",
            f"- Paper count: {_number(len(corpus.get('papers', [])))}",
            f"- Chunk count: {_scalar(_required_mapping(corpus.get('extensions'), 'corpus_extensions_invalid').get('chunk_count'))}",
            f"- Chunk digest: {_escape_inline(corpus['chunks_digest'])}",
            f"- Parser implementation: {_scalar(parser.get('implementation_version'))}",
        ]
    )
    _append_mapping(
        lines,
        parser.get("config"),
        label="Parser configuration",
    )
    lines.extend(
        [
            f"- Chunking implementation: {_scalar(chunking.get('implementation_version'))}",
            f"- Tokenizer: {_scalar(chunking.get('tokenizer_id'))}",
            f"- Chunk size: {_scalar(chunking.get('chunk_size'))}",
            f"- Chunk overlap: {_scalar(chunking.get('overlap'))}",
        ]
    )
    _append_mapping(lines, corpus.get("extensions"), label="Corpus extension")
    lines.extend(
        [
            "",
            "### Index",
            "",
            f"- Index ID: {_escape_inline(index['index_id'])}",
            f"- Corpus ID: {_escape_inline(index['corpus_id'])}",
            f"- Schema version: {_scalar(index.get('schema_version'))}",
            f"- Created at: {_scalar(index.get('created_at'))}",
            f"- Chunk count: {_scalar(index.get('chunk_count'))}",
            f"- Chunk digest: {_escape_inline(index['chunks_digest'])}",
            f"- Metadata digest: {_escape_inline(index['metadata_digest'])}",
            f"- Embedding provider: {_scalar(embedding.get('provider'))}",
            f"- Embedding model: {_scalar(embedding.get('model'))}",
            f"- Embedding revision: {_scalar(embedding.get('revision'))}",
            f"- Vector dimension: {_scalar(embedding.get('dimension'))}",
            f"- Embeddings normalized: {_bool_or_unavailable(embedding.get('normalized'), 'embedding_normalization_invalid')}",
            f"- Index type: {_scalar(index_config.get('type'))}",
            f"- Metadata schema version: {_scalar(index_config.get('metadata_schema_version'))}",
            f"- Index artifact digest: {_escape_inline(artifacts['index_sha256'])}",
            f"- Metadata artifact digest: {_escape_inline(artifacts['metadata_sha256'])}",
        ]
    )
    _append_mapping(lines, index.get("extensions"), label="Index extension")
    lines.append("")


def _render_papers(lines: list[str], payload: Mapping[str, Any]) -> None:
    corpus = _required_mapping(payload["corpus_manifest"], "corpus_manifest_invalid")
    papers = corpus.get("papers")
    if not isinstance(papers, list):
        _fail("corpus_papers_invalid")
    lines.extend(["## 4. Paper Registry", ""])
    for ordinal, paper in enumerate(papers, start=1):
        record = _required_mapping(paper, "corpus_paper_invalid")
        lines.extend(
            [
                f"### Paper {ordinal}",
                "",
                f"- Paper ID: {_escape_inline(record['paper_id'])}",
            ]
        )
        for field_name, label in _PAPER_METADATA_FIELDS:
            if field_name not in record:
                continue
            value = record[field_name]
            if field_name == "authors":
                rendered = _sequence(value, empty="Unavailable")
            elif field_name in {"content_sha256", "pdf_sha256_when_local"} and value is not None:
                rendered = _escape_inline(value)
            else:
                rendered = _scalar(value)
            lines.append(f"- {label}: {rendered}")
        lines.append("")


def _render_selection(
    lines: list[str],
    selected: Mapping[str, str],
) -> None:
    lines.extend(
        [
            "## 5. Selected Dimension Overview",
            "",
            "| Dimension | Selected run ID |",
            "| --- | --- |",
        ]
    )
    for dimension in CANONICAL_DIMENSIONS:
        run_id = selected.get(dimension)
        rendered = _escape_inline(run_id) if run_id is not None else "**NOT RUN**"
        lines.append(f"| {dimension} | {rendered} |")
    lines.append("")


def _render_model_stages(lines: list[str], result: Mapping[str, Any]) -> None:
    stages = result.get("model_stages")
    if stages is None:
        lines.append("- Model stages: Unavailable")
        return
    if not isinstance(stages, Mapping):
        _fail("model_stages_invalid")
    for stage_name in ("extraction", "synthesis"):
        stage = stages.get(stage_name)
        if stage is None:
            lines.append(f"- {stage_name.title()} stage: Unavailable")
            continue
        record = _required_mapping(stage, "model_stage_invalid")
        status = _label(
            record.get("status"),
            _MODEL_STAGE_LABELS,
            "model_stage_state_unknown",
        )
        lines.append(f"- {stage_name.title()} stage: {status}")
        for field_name, label in (
            ("model", "Model"),
            ("attempts", "Attempts"),
            ("repair_attempted", "Repair attempted"),
            ("repair_api_completed", "Repair API completed"),
            ("api_completed", "API completed"),
            ("initial_validation_failures", "Initial validation failures"),
            ("repair_validation_failures", "Repair validation failures"),
            (
                "initial_missing_terminal_citation_indexes",
                "Initial missing terminal citation indexes",
            ),
            (
                "repair_missing_terminal_citation_indexes",
                "Repair missing terminal citation indexes",
            ),
            ("papers_total", "Papers total"),
            ("papers_completed_by_model", "Papers completed by model"),
            ("papers_using_fallback", "Papers using fallback"),
            ("papers_with_usable_evidence", "Papers with usable evidence"),
            (
                "papers_with_unavailable_evidence",
                "Papers with unavailable evidence",
            ),
            ("fallback_reasons", "Fallback reasons"),
            ("error_type", "Safe error type"),
        ):
            if field_name in record:
                lines.append(f"  - {label}: {_mapping_value(record[field_name])}")


def _render_syntheses(
    lines: list[str],
    selected: Mapping[str, str],
    runs: Mapping[str, AnalysisRun],
) -> None:
    lines.extend(["## 6. Per-Dimension Synthesis", ""])
    for dimension in CANONICAL_DIMENSIONS:
        lines.extend([f"### {dimension}", ""])
        run_id = selected.get(dimension)
        if run_id is None:
            lines.extend(["**State: NOT RUN**", "", "- Selected run ID: Unavailable", ""])
            continue
        run = runs.get(run_id)
        if run is None:
            _fail("selected_run_missing")
        result = run.sprint2_result
        warnings = _optional_list(result.get("warnings"), "warnings_invalid")
        failures = _optional_list(
            result.get("validation_failures"),
            "validation_failures_invalid",
        )
        lines.extend(
            [
                f"**State: {_label(result.get('status'), _RUN_STATE_LABELS, 'run_state_unknown')}**",
                "",
                f"- Selected run ID: {_escape_inline(run.run_id)}",
                f"- Generation mode: {_optional_label(result.get('generation_mode'), _GENERATION_MODE_LABELS, 'generation_mode_unknown')}",
                f"- Contract compliant: {_bool_or_unavailable(result.get('contract_compliant'), 'contract_compliance_invalid')}",
                f"- Fallback reason: {_scalar(result.get('fallback_reason'))}",
                f"- Warnings: {_sequence(warnings)}",
                f"- Citations validated: {_bool_or_unavailable(result.get('citations_validated'), 'citation_validation_invalid')}",
                f"- Validation failures: {_sequence(failures)}",
            ]
        )
        _render_model_stages(lines, result)
        lines.extend(
            [
                "",
                f"Synthesis: {_scalar(result.get('synthesis'))}",
                "",
            ]
        )


def _matrix_cell_details(cell: Mapping[str, Any]) -> str:
    state = _label(cell.get("state"), _MATRIX_STATE_LABELS, "matrix_state_unknown")
    details = [state]
    if cell.get("run_status") is not None:
        details.append(f"Run: {_label(cell['run_status'], _RUN_STATE_LABELS, 'run_state_unknown')}")
    if cell.get("evidence_status") is not None:
        details.append(
            _label(
                cell["evidence_status"],
                _EVIDENCE_STATE_LABELS,
                "evidence_state_unknown",
            )
        )
    if cell.get("extraction_status") is not None:
        details.append(
            _label(
                cell["extraction_status"],
                _EXTRACTION_STATE_LABELS,
                "extraction_state_unknown",
            )
        )
    if cell.get("generation_mode") is not None:
        details.append(
            _label(
                cell["generation_mode"],
                _GENERATION_MODE_LABELS,
                "generation_mode_unknown",
            )
        )
    if cell.get("model") is not None:
        details.append(f"Model: {_scalar(cell['model'])}")
    if cell.get("fallback_reason") is not None:
        details.append(f"Fallback: {_scalar(cell['fallback_reason'])}")
    return "; ".join(details)


def _matrix_provenance(cell: Mapping[str, Any]) -> str:
    status = cell.get("provenance_status")
    if status is None:
        return "PROVENANCE UNAVAILABLE"
    rendered = [_label(status, _PROVENANCE_STATE_LABELS, "provenance_state_unknown")]
    if cell.get("grounding_key") is not None:
        rendered.append(f"Grounding key: {_scalar(cell['grounding_key'])}")
    if cell.get("render_number") is not None:
        rendered.append(f"Render number: {_scalar(cell['render_number'])}")
    source_ids = cell.get("source_chunk_ids")
    refs = cell.get("retrieval_refs")
    if not isinstance(source_ids, list) or not isinstance(refs, list):
        _fail("matrix_provenance_invalid")
    if len(source_ids) != len(refs):
        _fail("matrix_provenance_invalid")
    if source_ids:
        rendered.append(
            "; ".join(
                f"{_escape_inline(source_id)} ↔ {_escape_inline(ref)}"
                for source_id, ref in zip(source_ids, refs, strict=True)
            )
        )
    else:
        rendered.append("No source-reference pairs")
    return "; ".join(rendered)


def _render_matrix(lines: list[str], payload: Mapping[str, Any]) -> None:
    matrix = _required_mapping(payload["literature_matrix"], "matrix_invalid")
    papers = matrix.get("papers")
    cells = matrix.get("cells")
    if not isinstance(papers, list) or not isinstance(cells, list):
        _fail("matrix_invalid")
    cell_index = {
        (cell["paper_id"], cell["dimension"]): cell for cell in cells if isinstance(cell, Mapping)
    }
    if len(cell_index) != len(cells):
        _fail("matrix_cells_invalid")
    lines.extend(["## 7. Evidence-Derived Literature Matrix", ""])
    for ordinal, paper in enumerate(papers, start=1):
        record = _required_mapping(paper, "matrix_paper_invalid")
        paper_id = record.get("paper_id")
        if not isinstance(paper_id, str):
            _fail("matrix_paper_invalid")
        lines.extend(
            [
                f"### Matrix Paper {ordinal}",
                "",
                f"- Paper ID: {_escape_inline(paper_id)}",
                f"- Title: {_scalar(record.get('title'))}",
                "",
                "| Dimension | State and fallback | Run identity | Provenance | Extraction summary |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for dimension in CANONICAL_DIMENSIONS:
            cell = cell_index.get((paper_id, dimension))
            if cell is None:
                _fail("matrix_cell_missing")
            run_id = cell.get("run_id")
            run_parts = [_escape_inline(run_id)] if run_id is not None else ["Unavailable"]
            if cell.get("logical_run_key") is not None:
                run_parts.append(f"Logical key: {_escape_inline(cell['logical_run_key'])}")
            if cell.get("topic") is not None:
                run_parts.append(f"Topic: {_scalar(cell['topic'])}")
            run_text = "; ".join(run_parts)
            lines.append(
                "| "
                + " | ".join(
                    (
                        dimension,
                        _matrix_cell_details(cell),
                        run_text,
                        _matrix_provenance(cell),
                        _scalar(cell.get("summary")),
                    )
                )
                + " |"
            )
        lines.append("")


def _render_citation_identities(lines: list[str], result: Mapping[str, Any]) -> None:
    registry = result.get("citation_registry")
    if registry is None:
        lines.append("- Citation identities: Unavailable")
        return
    if not isinstance(registry, list):
        _fail("citation_registry_invalid")
    if not registry:
        lines.append("- Citation identities: None")
        return
    lines.append("- Citation identities:")
    for item in registry:
        record = _required_mapping(item, "citation_registry_invalid")
        lines.append(
            "  - "
            f"Paper {_escape_inline(record.get('paper_id'))}; "
            f"grounding key {_escape_inline(record.get('grounding_key'))}; "
            f"render number {_scalar(record.get('render_number'))}"
        )


def _render_retrieval_snapshot(lines: list[str], run: AnalysisRun) -> None:
    lines.extend(["", "#### Retrieval Snapshot", ""])
    if not run.retrieval_snapshot:
        lines.extend(["No retrieval records.", ""])
        return
    for ordinal, item in enumerate(run.retrieval_snapshot, start=1):
        record = _required_mapping(item, "retrieval_record_invalid")
        lines.extend(
            [
                f"##### Retrieval Record {ordinal}",
                "",
                f"- Retrieval reference: {_scalar(record.get('retrieval_ref'))}",
                f"- Paper ID: {_scalar(record.get('paper_id'))}",
                f"- Source chunk ID: {_scalar(record.get('chunk_id'))}",
                f"- Retrieval score: {_scalar(record.get('score'))}",
                f"- Text reference: {_scalar(record.get('text_ref'))}",
                f"- Stored character offset: {_scalar(record.get('char_offset'))}",
                "",
            ]
        )


def _render_extraction_records(
    lines: list[str],
    run: AnalysisRun,
    paper_ids: Sequence[str],
) -> None:
    try:
        records = run.evidence_records()
    except Exception:
        _fail("evidence_records_invalid")
    lines.extend(["#### Per-Paper Extraction Records", ""])
    if not records:
        lines.extend(["No extraction records.", ""])
        return
    ordinal = 0
    for paper_id in paper_ids:
        record = records.get(paper_id)
        if record is None:
            continue
        ordinal += 1
        source_ids = record.get("source_chunk_ids")
        refs = record.get("retrieval_refs")
        if not isinstance(source_ids, list) or not isinstance(refs, list):
            _fail("evidence_provenance_invalid")
        if len(source_ids) != len(refs):
            _fail("evidence_provenance_invalid")
        lines.extend(
            [
                f"##### Extraction Record {ordinal}",
                "",
                f"- Paper ID: {_escape_inline(paper_id)}",
                f"- Evidence status: {_optional_label(record.get('evidence_status'), _EVIDENCE_STATE_LABELS, 'evidence_state_unknown')}",
                f"- Extraction status: {_optional_label(record.get('extraction_status'), _EXTRACTION_STATE_LABELS, 'extraction_state_unknown')}",
                f"- Generation mode: {_optional_label(record.get('generation_mode'), _GENERATION_MODE_LABELS, 'generation_mode_unknown')}",
                f"- Extraction model: {_scalar(record.get('model'))}",
                f"- Fallback reason: {_scalar(record.get('fallback_reason'))}",
                f"- Provenance status: {_optional_label(record.get('provenance_status'), _PROVENANCE_STATE_LABELS, 'provenance_state_unknown')}",
                f"- Grounding key: {_scalar(record.get('grounding_key'))}",
                "- Source-reference pairs: "
                + (
                    "; ".join(
                        f"{_escape_inline(source_id)} ↔ {_escape_inline(ref)}"
                        for source_id, ref in zip(source_ids, refs, strict=True)
                    )
                    if source_ids
                    else "Unavailable"
                ),
                f"- Extraction summary: {_scalar(record.get('summary'))}",
                "",
            ]
        )


def _render_run_details(
    lines: list[str],
    export: WorkspaceExport,
    selected: Mapping[str, str],
    paper_ids: Sequence[str],
) -> None:
    lines.extend(["## 8. Evidence and Provenance Details", ""])
    selected_ids = set(selected.values())
    for ordinal, run in enumerate(export.analysis_runs, start=1):
        request = run.request
        result = run.sprint2_result
        warnings = _optional_list(result.get("warnings"), "warnings_invalid")
        failures = _optional_list(
            result.get("validation_failures"),
            "validation_failures_invalid",
        )
        prompt_versions = run.extensions.get("prompt_versions")
        if prompt_versions is None:
            prompt_versions = {}
        if not isinstance(prompt_versions, Mapping):
            _fail("prompt_versions_invalid")
        lines.extend(
            [
                f"### Analysis Run {ordinal}",
                "",
                f"- Run ID: {_escape_inline(run.run_id)}",
                f"- Logical run key: {_escape_inline(run.logical_run_key)}",
                f"- Matrix role: {'SELECTED' if run.run_id in selected_ids else 'ALTERNATIVE'}",
                f"- Corpus ID: {_escape_inline(run.corpus_id)}",
                f"- Index ID: {_escape_inline(run.index_id)}",
                f"- Topic: {_scalar(request.topic)}",
                f"- Dimension: {_scalar(request.dimension)}",
                f"- Run status: {_label(result.get('status'), _RUN_STATE_LABELS, 'run_state_unknown')}",
                f"- Request ID: {_escape_inline(request.request_id)}",
                f"- Top K: {_number(request.top_k)}",
                f"- Search K: {_number(request.search_k)}",
                f"- Retrieval policy version: {_scalar(request.retrieval_policy_version)}",
                f"- Extraction policy version: {_scalar(request.extraction_policy_version)}",
                f"- Synthesis policy version: {_scalar(request.synthesis_policy_version)}",
                f"- Software commit: {_escape_inline(run.software_commit)}",
                f"- Haiku model: {_scalar(run.haiku_model['id'])}",
                f"- Haiku revision: {_scalar(run.haiku_model['revision'])}",
                f"- Sonnet model: {_scalar(run.sonnet_model['id'])}",
                f"- Sonnet revision: {_scalar(run.sonnet_model['revision'])}",
                f"- Client-policy ID: {_escape_inline(run.client_policy_id)}",
                f"- Started at: {_scalar(run.started_at)}",
                f"- Completed at: {_scalar(run.completed_at)}",
                f"- Latency milliseconds: {_scalar(run.latency_ms)}",
                f"- Generation mode: {_optional_label(result.get('generation_mode'), _GENERATION_MODE_LABELS, 'generation_mode_unknown')}",
                f"- Contract compliant: {_bool_or_unavailable(result.get('contract_compliant'), 'contract_compliance_invalid')}",
                f"- Fallback reason: {_scalar(result.get('fallback_reason'))}",
                f"- Warnings: {_sequence(warnings)}",
                f"- Citations validated: {_bool_or_unavailable(result.get('citations_validated'), 'citation_validation_invalid')}",
                f"- Validation failures: {_sequence(failures)}",
                f"- Paper count: {_scalar(result.get('n_papers'))}",
                f"- Observed word count: {_scalar(result.get('observed_word_count'))}",
                f"- Observed sentence count: {_scalar(result.get('observed_sentence_count'))}",
                f"- Observed citations: {_sequence(_optional_list(result.get('observed_citations'), 'observed_citations_invalid'))}",
                f"- Unknown citations: {_sequence(_optional_list(result.get('unknown_citations'), 'unknown_citations_invalid'))}",
            ]
        )
        citation_details = result.get("citation_validation_details")
        if citation_details is None:
            lines.append("- Citation validation details: Unavailable")
        else:
            _append_mapping(
                lines,
                citation_details,
                label="Citation validation detail",
            )
        _append_mapping(lines, run.prompt_hashes, label="Prompt hash")
        _append_mapping(lines, prompt_versions, label="Prompt version")
        _append_mapping(lines, run.usage, label="Usage")
        _render_citation_identities(lines, result)
        _render_model_stages(lines, result)
        lines.append(f"- Final synthesis: {_scalar(result.get('synthesis'))}")
        _render_retrieval_snapshot(lines, run)
        _render_extraction_records(lines, run, paper_ids)


def _render_inventory(
    lines: list[str],
    export: WorkspaceExport,
    selected: Mapping[str, str],
) -> None:
    selected_ids = set(selected.values())
    lines.extend(
        [
            "## 9. Complete Analysis-Run Inventory",
            "",
            "| Run ID | Logical run key | Topic | Dimension | State | Matrix role |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for run in export.analysis_runs:
        lines.append(
            "| "
            + " | ".join(
                (
                    _escape_inline(run.run_id),
                    _escape_inline(run.logical_run_key),
                    _scalar(run.request.topic),
                    _scalar(run.request.dimension),
                    _label(
                        run.sprint2_result.get("status"),
                        _RUN_STATE_LABELS,
                        "run_state_unknown",
                    ),
                    "SELECTED" if run.run_id in selected_ids else "ALTERNATIVE",
                )
            )
            + " |"
        )
    lines.append("")


def _render_limitations(lines: list[str]) -> None:
    lines.extend(
        [
            "## 10. Report Limitations",
            "",
            "- This Markdown report is derived from the canonical JSON WorkspaceExport.",
            "- Provenance demonstrates evidence-set derivation, not claim-level entailment.",
            "- Retrieval scores are retrieval scores only; they are not confidence, support, factuality, or correctness scores.",
            "- No page number is shown unless it is explicitly stored in the canonical export.",
            "- Source PDFs and full source chunk text are not embedded.",
            "- Missing, unavailable, partial, degraded, failed, fallback, not-run, and structural states are retained.",
            "- Absent DOI, venue, and publication metadata is not inferred.",
            "- BibTeX and citation-style rendering are outside this report format.",
            "",
        ]
    )


def render_workspace_markdown(export: WorkspaceExport) -> str:
    """Render one validated canonical workspace as deterministic Markdown."""
    validate_workspace_export(export)
    payload = workspace_export_to_dict(export)
    matrix = _required_mapping(payload["literature_matrix"], "matrix_invalid")
    selected = _selected_runs(matrix)
    runs = _run_by_id(export)
    paper_registry = payload.get("paper_registry")
    if not isinstance(paper_registry, list):
        _fail("paper_registry_invalid")
    paper_ids: list[str] = []
    for record in paper_registry:
        paper = _required_mapping(record, "paper_registry_invalid")
        paper_id = paper.get("paper_id")
        if not isinstance(paper_id, str):
            _fail("paper_registry_invalid")
        paper_ids.append(paper_id)

    lines = ["# StructLitRAG Workspace Report", ""]
    _render_report_identity(lines, payload)
    _render_outcome(lines, payload)
    _render_manifests(lines, payload)
    _render_papers(lines, payload)
    _render_selection(lines, selected)
    _render_syntheses(lines, selected, runs)
    _render_matrix(lines, payload)
    _render_run_details(lines, export, selected, paper_ids)
    _render_inventory(lines, export, selected)
    _render_limitations(lines)

    text = unicodedata.normalize("NFC", "\n".join(lines))
    normalized_lines = [line.rstrip(" ") for line in text.splitlines()]
    return "\n".join(normalized_lines).rstrip("\n") + "\n"


def workspace_markdown_bytes(export: WorkspaceExport) -> bytes:
    """Return exact NFC UTF-8 report bytes with one terminal LF."""
    return render_workspace_markdown(export).encode("utf-8")


def render_workspace_markdown_from_json(
    data: bytes | bytearray | memoryview,
) -> str:
    """Strict-load canonical JSON bytes before rendering the derived report."""
    return render_workspace_markdown(load_workspace_export(data))


__all__ = [
    "MARKDOWN_FORMAT_VERSION",
    "WorkspaceMarkdownError",
    "render_workspace_markdown",
    "render_workspace_markdown_from_json",
    "workspace_markdown_bytes",
]
