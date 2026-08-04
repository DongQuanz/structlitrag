"""Deterministic literature-review draft derived from canonical workspace exports."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from typing import Any

from src.application.models import WorkspaceExport
from src.dimensions import CANONICAL_DIMENSIONS

from .citation_export import CitationExportRecord, build_workspace_citation_records
from .exporter import validate_workspace_export, workspace_export_to_dict
from .json_export import load_workspace_export

LITERATURE_REVIEW_FORMAT_VERSION = 1

_HEADINGS = {
    "Problem": "Research Problems",
    "Method": "Methods",
    "Dataset": "Datasets and Evaluation Settings",
    "Results": "Reported Results",
    "Limitations": "Limitations and Research Gaps",
}
_BRACKET_TOKEN_RE = re.compile(r"\[([^\[\]\r\n]+)\]")


def _escape(value: Any, *, table: bool = False) -> str:
    if value is None:
        return "Unavailable"
    text = unicodedata.normalize("NFC", str(value)).replace("\r\n", "\n").replace("\r", "\n")
    text = " ".join(text.splitlines()).strip()
    for token in ("\\", "`", "*", "_", "[", "]", "<", ">"):
        text = text.replace(token, "\\" + token)
    if table:
        text = text.replace("|", "\\|")
    return text or "Unavailable"


def _paragraph(value: Any) -> str:
    """Retain validated synthesis/citation text while enforcing one safe paragraph."""
    if value is None:
        return "Unavailable"
    text = unicodedata.normalize("NFC", str(value)).replace("\r\n", "\n").replace("\r", "\n")
    return " ".join(text.splitlines()).strip() or "Unavailable"


def _selected_runs(payload: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    matrix = payload["literature_matrix"]
    selected = {record["dimension"]: record["run_id"] for record in matrix["selected_run_ids"]}
    runs = {run["run_id"]: run for run in payload["analysis_runs"]}
    return {dimension: runs[run_id] for dimension, run_id in selected.items() if run_id in runs}


def _canonicalize_run_citations(
    value: Any,
    run: Mapping[str, Any],
    records: tuple[CitationExportRecord, ...],
) -> str:
    text = _paragraph(value)
    canonical_by_paper = {record.paper_id: record.grounding_key for record in records}
    aliases = {record.grounding_key: record.grounding_key for record in records}
    supplied = run["sprint2_result"].get("citation_registry")
    if isinstance(supplied, list):
        for item in supplied:
            if not isinstance(item, Mapping):
                continue
            paper_id = item.get("paper_id")
            grounding_key = item.get("grounding_key")
            if (
                isinstance(paper_id, str)
                and paper_id in canonical_by_paper
                and isinstance(grounding_key, str)
                and grounding_key
            ):
                aliases[grounding_key] = canonical_by_paper[paper_id]

    def replace_token(match: re.Match[str]) -> str:
        token = match.group(1).strip()
        if token in aliases:
            return f"[{aliases[token]}]"
        segments = tuple(part.strip() for part in re.split(r"[;,]", token))
        if len(segments) > 1 and all(segment in aliases for segment in segments):
            return "[" + ", ".join(aliases[segment] for segment in segments) + "]"
        return match.group(0)

    return _BRACKET_TOKEN_RE.sub(replace_token, text)


def _render_dimension(
    lines: list[str],
    dimension: str,
    run: Mapping[str, Any] | None,
    records: tuple[CitationExportRecord, ...],
) -> None:
    lines.extend([f"## {_HEADINGS[dimension]}", ""])
    if run is None:
        lines.extend(
            [
                "> Warning: No selected completed run is available for this dimension.",
                "",
                "Unavailable.",
                "",
            ]
        )
        return
    result = run["sprint2_result"]
    status = result["status"]
    if status != "success":
        lines.extend(
            [
                f"> Warning: Selected run state is {_escape(status)}.",
                "",
            ]
        )
    for warning in result.get("warnings", []):
        lines.extend([f"> Warning: {_escape(warning)}", ""])
    for failure in result.get("validation_failures", []):
        lines.extend([f"> Validation state: {_escape(failure)}", ""])
    lines.extend([_canonicalize_run_citations(result.get("synthesis"), run, records), ""])


def _render_matrix(lines: list[str], payload: Mapping[str, Any]) -> None:
    matrix = payload["literature_matrix"]
    lines.extend(
        [
            "## Evidence Matrix",
            "",
            "| Paper | Dimension | State | Evidence summary | Citation |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for cell in matrix["cells"]:
        citation = (
            f"[{cell['grounding_key']}]" if cell.get("grounding_key") is not None else "Unavailable"
        )
        lines.append(
            "| "
            + " | ".join(
                (
                    _escape(cell["paper_id"], table=True),
                    _escape(cell["dimension"], table=True),
                    _escape(cell["state"], table=True),
                    _escape(cell.get("summary"), table=True),
                    _escape(citation, table=True),
                )
            )
            + " |"
        )
    lines.append("")


def _render_references(lines: list[str], export: WorkspaceExport) -> None:
    lines.extend(["## References", ""])
    records = build_workspace_citation_records(export)
    if not records:
        lines.extend(["No registered citations are available.", ""])
        return
    for record in records:
        authors = "; ".join(_escape(author) for author in record.authors) or "Unavailable"
        title = _escape(record.title)
        year = _escape(record.year)
        source = _escape(record.acquisition_url or record.paper_id)
        lines.append(
            f"{record.render_number}. {authors}. ({year}). {title}. "
            f"{source}. [{_escape(record.grounding_key)}]"
        )
    lines.append("")


def render_literature_review(export: WorkspaceExport) -> str:
    """Render a version-1 draft without acquisition, retrieval, model, or index work."""
    validate_workspace_export(export)
    payload = workspace_export_to_dict(export)
    matrix = payload["literature_matrix"]
    topic = _escape(matrix.get("topic"))
    selected = _selected_runs(payload)
    citation_records = build_workspace_citation_records(export)
    lines = [
        f"# Literature Review: {topic}",
        "",
        (
            "> Generated draft requiring human verification. This is not a systematic "
            "review or publication-ready manuscript."
        ),
        "",
        (
            "Canonical source of truth: validated JSON WorkspaceExport. "
            f"Review format version: {LITERATURE_REVIEW_FORMAT_VERSION}."
        ),
        "",
    ]
    for dimension in CANONICAL_DIMENSIONS:
        _render_dimension(lines, dimension, selected.get(dimension), citation_records)
    _render_matrix(lines, payload)
    _render_references(lines, export)
    text = unicodedata.normalize("NFC", "\n".join(lines))
    return "\n".join(line.rstrip(" ") for line in text.splitlines()).rstrip("\n") + "\n"


def literature_review_bytes(export: WorkspaceExport) -> bytes:
    """Return exact NFC UTF-8 review bytes with one terminal LF."""
    return render_literature_review(export).encode("utf-8")


def render_literature_review_from_json(data: bytes | bytearray | memoryview) -> str:
    """Strict-load canonical JSON before rendering the derived draft."""
    return render_literature_review(load_workspace_export(data))


__all__ = [
    "LITERATURE_REVIEW_FORMAT_VERSION",
    "literature_review_bytes",
    "render_literature_review",
    "render_literature_review_from_json",
]
