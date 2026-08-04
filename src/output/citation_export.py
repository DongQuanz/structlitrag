"""Deterministic citation and BibTeX views of canonical workspace exports.

Canonical JSON remains the source of truth. This module consumes only validated,
detached workspace models and performs no filesystem, UI, retrieval, model, provider,
index, source-loading, or network work.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from src.application.models import WorkspaceExport
from src.output.exporter import validate_workspace_export, workspace_export_to_dict
from src.output.json_export import load_workspace_export
from src.synthesis.citation_registry import CitationRegistry

CITATION_EXPORT_FORMAT_VERSION = 1

_BIBTEX_KEY_RE = re.compile(r"^[a-z][a-z0-9-]*$")
_YEAR_RE = re.compile(r"\d{4}")
_REGISTRY_STATUS_LABELS = {
    "registered": "REGISTERED IN ANALYSIS",
    "not_observed": "NOT OBSERVED IN ANALYSIS",
}
_DIAGNOSTIC_FIELDS = (
    ("title", "title unavailable"),
    ("authors", "authors unavailable"),
    ("year", "year unavailable"),
    ("source", "source unavailable"),
    ("acquisition_url", "acquisition URL unavailable"),
)
_BIBTEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "%": r"\%",
    "&": r"\&",
    "_": r"\_",
    "#": r"\#",
    "$": r"\$",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    '"': r"\textquotedbl{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
}


class WorkspaceCitationError(ValueError):
    """Stable, content-free citation/BibTeX rendering rejection."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"workspace citation rendering failed: {code}")


def _fail(code: str) -> None:
    raise WorkspaceCitationError(code)


def _required_text(value: Any, code: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(code)
    return unicodedata.normalize("NFC", value)


def _optional_text(value: Any, code: str) -> str | None:
    if value is None:
        return None
    return _required_text(value, code)


def _authors(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list | tuple):
        _fail("authors_invalid")
    return tuple(_required_text(author, "authors_invalid") for author in value)


def _year(value: Any) -> int | str | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | str):
        _fail("year_invalid")
    if isinstance(value, str):
        return _required_text(value, "year_invalid")
    return value


def _plain_text(value: str) -> str:
    text = unicodedata.normalize("NFC", value).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\n", " ⏎ ").replace("\t", " ⇥ ")
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _display(value: str | int | None) -> str:
    if value is None:
        return "Unavailable"
    return _plain_text(str(value))


def _ascii_words(value: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_value = normalized.encode("ascii", "ignore").decode("ascii").casefold()
    return re.findall(r"[a-z0-9]+", ascii_value)


def _author_key_token(authors: tuple[str, ...]) -> str:
    if not authors:
        return "anon"
    first = authors[0]
    family = first.split(",", 1)[0] if "," in first else first.split()[-1]
    words = _ascii_words(family)
    return "".join(words) or "anon"


def _year_key_token(year: int | str | None) -> str:
    if year is None:
        return "nd"
    match = _YEAR_RE.search(str(year))
    return match.group(0) if match else "nd"


def _title_key_token(title: str | None) -> str:
    if title is None:
        return "untitled"
    words = _ascii_words(title)
    return words[0] if words else "untitled"


def _key_bases(
    papers: list[tuple[str, tuple[str, ...], int | str | None, str | None]],
) -> dict[str, str]:
    grouped: dict[str, list[str]] = {}
    for paper_id, authors, year, title in papers:
        base = f"bib-{_author_key_token(authors)}-{_year_key_token(year)}-{_title_key_token(title)}"
        grouped.setdefault(base, []).append(paper_id)

    keys: dict[str, str] = {}
    for base in sorted(grouped):
        paper_ids = sorted(grouped[base])
        if len(paper_ids) == 1:
            keys[paper_ids[0]] = base
            continue
        for collision_number, paper_id in enumerate(paper_ids, start=1):
            keys[paper_id] = f"{base}-{collision_number}"
    return keys


@dataclass(frozen=True, slots=True)
class CitationExportRecord:
    """One bounded derived citation identity plus exact canonical metadata."""

    paper_id: str
    grounding_key: str
    render_number: int
    bibtex_key: str
    title: str | None
    authors: tuple[str, ...]
    year: int | str | None
    source: str | None
    source_version: str | None
    acquisition_url: str | None
    license_when_known: str | None
    rights_status: str | None
    registry_status: str
    metadata_diagnostics: tuple[str, ...]

    def __post_init__(self) -> None:
        _required_text(self.paper_id, "citation_record_invalid")
        _required_text(self.grounding_key, "citation_record_invalid")
        if (
            isinstance(self.render_number, bool)
            or not isinstance(self.render_number, int)
            or self.render_number < 1
        ):
            _fail("citation_record_invalid")
        if (
            not isinstance(self.bibtex_key, str)
            or _BIBTEX_KEY_RE.fullmatch(self.bibtex_key) is None
        ):
            _fail("bibtex_key_invalid")
        if self.registry_status not in _REGISTRY_STATUS_LABELS:
            _fail("citation_record_invalid")

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "grounding_key": self.grounding_key,
            "render_number": self.render_number,
            "bibtex_key": self.bibtex_key,
            "title": self.title,
            "authors": list(self.authors),
            "year": self.year,
            "source": self.source,
            "source_version": self.source_version,
            "acquisition_url": self.acquisition_url,
            "license_when_known": self.license_when_known,
            "rights_status": self.rights_status,
            "registry_status": self.registry_status,
            "metadata_diagnostics": list(self.metadata_diagnostics),
        }


def _observed_registry_papers(
    export: WorkspaceExport,
    canonical: Mapping[str, Any],
    summaries: Mapping[str, Mapping[str, Any]],
) -> set[str]:
    """Validate each run-local citation registry against its observed subset.

    Analysis runs are dimension-specific. A retrieval may legitimately observe only a
    subset of the selected papers, so its local render numbers can start at one even
    when those papers have different render numbers in the complete workspace
    registry. The run-local identity remains valid when it is exactly the deterministic
    registry for that observed subset. Public renderers later translate those local
    grounding keys onto the complete workspace numbering.
    """

    observed: set[str] = set()
    for run in export.analysis_runs:
        supplied = run.sprint2_result.get("citation_registry")
        if supplied is None:
            continue
        if not isinstance(supplied, list):
            _fail("citation_registry_invalid")

        supplied_by_paper: dict[str, Mapping[str, Any]] = {}
        for item in supplied:
            if not isinstance(item, Mapping):
                _fail("citation_registry_invalid")
            paper_id = item.get("paper_id")
            if not isinstance(paper_id, str) or paper_id not in canonical:
                _fail("citation_registry_unknown_paper")
            if paper_id in supplied_by_paper:
                _fail("citation_registry_invalid")
            supplied_by_paper[paper_id] = item

        try:
            expected_subset = CitationRegistry.from_paper_summaries(
                {
                    paper_id: summaries[paper_id]
                    for paper_id in supplied_by_paper
                }
            )
        except Exception:
            _fail("citation_registry_invalid")

        expected_by_paper = {
            entry.paper_id: entry
            for entry in expected_subset.entries
        }
        if set(expected_by_paper) != set(supplied_by_paper):
            _fail("citation_registry_invalid")

        for paper_id, item in supplied_by_paper.items():
            expected = expected_by_paper[paper_id]
            if (
                item.get("grounding_key") != expected.grounding_key
                or item.get("render_number") != expected.render_number
            ):
                _fail("citation_registry_mismatch")
            observed.add(paper_id)
    return observed


def build_workspace_citation_records(
    export: WorkspaceExport,
) -> tuple[CitationExportRecord, ...]:
    """Validate one workspace and derive one collision-safe record per paper."""
    validate_workspace_export(export)
    payload = workspace_export_to_dict(export)
    paper_registry = payload.get("paper_registry")
    manifest = payload.get("corpus_manifest")
    if not isinstance(paper_registry, list) or not isinstance(manifest, Mapping):
        _fail("workspace_metadata_invalid")
    manifest_papers = manifest.get("papers")
    if not isinstance(manifest_papers, list):
        _fail("workspace_metadata_invalid")

    summaries: dict[str, Mapping[str, Any]] = {}
    for paper in paper_registry:
        if not isinstance(paper, Mapping):
            _fail("paper_registry_invalid")
        paper_id = _required_text(paper.get("paper_id"), "paper_registry_invalid")
        if paper_id in summaries:
            _fail("duplicate_paper_id")
        summaries[paper_id] = paper
    try:
        registry = CitationRegistry.from_paper_summaries(summaries)
    except Exception:
        _fail("citation_registry_invalid")
    canonical = {entry.paper_id: entry for entry in registry.entries}
    observed = _observed_registry_papers(export, canonical, summaries)

    metadata: dict[str, Mapping[str, Any]] = {}
    key_inputs: list[tuple[str, tuple[str, ...], int | str | None, str | None]] = []
    for paper in manifest_papers:
        if not isinstance(paper, Mapping):
            _fail("manifest_paper_invalid")
        paper_id = _required_text(paper.get("paper_id"), "manifest_paper_invalid")
        if paper_id in metadata:
            _fail("duplicate_paper_id")
        title = _optional_text(paper.get("title"), "manifest_paper_invalid")
        paper_authors = _authors(paper.get("authors"))
        paper_year = _year(paper.get("year"))
        metadata[paper_id] = paper
        key_inputs.append((paper_id, paper_authors, paper_year, title))
    if set(metadata) != set(canonical):
        _fail("manifest_registry_mismatch")
    bibtex_keys = _key_bases(key_inputs)

    records: list[CitationExportRecord] = []
    for entry in registry.entries:
        paper = metadata[entry.paper_id]
        title = _optional_text(paper.get("title"), "manifest_paper_invalid")
        paper_authors = _authors(paper.get("authors"))
        paper_year = _year(paper.get("year"))
        values = {
            "title": title,
            "authors": paper_authors,
            "year": paper_year,
            "source": _optional_text(paper.get("source"), "manifest_paper_invalid"),
            "acquisition_url": _optional_text(
                paper.get("acquisition_url"),
                "manifest_paper_invalid",
            ),
        }
        diagnostics = tuple(
            diagnostic for field_name, diagnostic in _DIAGNOSTIC_FIELDS if not values[field_name]
        )
        records.append(
            CitationExportRecord(
                paper_id=entry.paper_id,
                grounding_key=entry.grounding_key,
                render_number=entry.render_number,
                bibtex_key=bibtex_keys[entry.paper_id],
                title=title,
                authors=paper_authors,
                year=paper_year,
                source=values["source"],
                source_version=_optional_text(
                    paper.get("source_version"),
                    "manifest_paper_invalid",
                ),
                acquisition_url=values["acquisition_url"],
                license_when_known=_optional_text(
                    paper.get("license_when_known"),
                    "manifest_paper_invalid",
                ),
                rights_status=_optional_text(
                    paper.get("rights_status"),
                    "manifest_paper_invalid",
                ),
                registry_status=("registered" if entry.paper_id in observed else "not_observed"),
                metadata_diagnostics=diagnostics,
            )
        )
    return tuple(records)


def render_workspace_citations(export: WorkspaceExport) -> str:
    """Render bounded inspectable citation identities as deterministic plain text."""
    records = build_workspace_citation_records(export)
    lines = [
        "StructLitRAG Citation Registry",
        f"Citation format version: {CITATION_EXPORT_FORMAT_VERSION}",
        (
            "Canonical source: validated JSON WorkspaceExport; citation and BibTeX "
            "outputs are deterministic derived views."
        ),
        (
            "Limit: registry membership and render numbers do not establish claim "
            "support, confidence, publication validity, or entailment."
        ),
        "",
    ]
    for record in records:
        diagnostics = (
            "; ".join(record.metadata_diagnostics)
            if record.metadata_diagnostics
            else "Complete for bounded fields"
        )
        lines.extend(
            [
                f"[{record.render_number}]",
                f"Paper ID: {_display(record.paper_id)}",
                f"Grounding key: {_display(record.grounding_key)}",
                f"Render number: {record.render_number}",
                f"BibTeX key: {_display(record.bibtex_key)}",
                f"Title: {_display(record.title)}",
                (
                    "Authors: "
                    + (
                        "; ".join(_display(author) for author in record.authors)
                        if record.authors
                        else "Unavailable"
                    )
                ),
                f"Year: {_display(record.year)}",
                f"Source: {_display(record.source)}",
                f"Source version: {_display(record.source_version)}",
                f"Acquisition URL: {_display(record.acquisition_url)}",
                f"License when known: {_display(record.license_when_known)}",
                f"Rights status: {_display(record.rights_status)}",
                f"Registry observation: {_REGISTRY_STATUS_LABELS[record.registry_status]}",
                f"Metadata diagnostics: {diagnostics}",
                "",
            ]
        )
    text = unicodedata.normalize("NFC", "\n".join(lines))
    return "\n".join(line.rstrip(" ") for line in text.splitlines()).rstrip("\n") + "\n"


def _bibtex_escape(value: str) -> str:
    text = unicodedata.normalize("NFC", value).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\n", " ").replace("\t", " ")
    return "".join(_BIBTEX_ESCAPES.get(character, character) for character in text)


def _bibtex_authors(authors: tuple[str, ...]) -> str:
    return " and ".join(f"{{{_bibtex_escape(author)}}}" for author in authors)


def _bibtex_note(record: CitationExportRecord) -> str:
    parts = [f"Canonical paper ID: {record.paper_id}"]
    if record.source is not None:
        parts.append(f"source: {record.source}")
    if record.source_version is not None:
        parts.append(f"source version: {record.source_version}")
    return "; ".join(parts)


def render_workspace_bibtex(export: WorkspaceExport) -> str:
    """Render one honest deterministic ``@misc`` entry per canonical paper."""
    entries: list[str] = []
    for record in build_workspace_citation_records(export):
        fields: list[tuple[str, str]] = []
        if record.authors:
            fields.append(("author", _bibtex_authors(record.authors)))
        if record.title is not None:
            fields.append(("title", _bibtex_escape(record.title)))
        if record.year is not None:
            fields.append(("year", _bibtex_escape(str(record.year))))
        if record.acquisition_url is not None:
            fields.append(("url", _bibtex_escape(record.acquisition_url)))
        fields.append(("note", _bibtex_escape(_bibtex_note(record))))

        lines = [f"@misc{{{record.bibtex_key},"]
        for index, (field_name, value) in enumerate(fields):
            suffix = "," if index < len(fields) - 1 else ""
            lines.append(f"  {field_name} = {{{value}}}{suffix}")
        lines.append("}")
        entries.append("\n".join(lines))
    return unicodedata.normalize("NFC", "\n\n".join(entries).rstrip("\n") + "\n")


def workspace_bibtex_bytes(export: WorkspaceExport) -> bytes:
    """Return exact NFC UTF-8 BibTeX bytes with one terminal LF."""
    return render_workspace_bibtex(export).encode("utf-8")


def render_workspace_citations_from_json(
    data: bytes | bytearray | memoryview,
) -> str:
    """Strict-load canonical JSON bytes before citation rendering."""
    return render_workspace_citations(load_workspace_export(data))


def render_workspace_bibtex_from_json(
    data: bytes | bytearray | memoryview,
) -> str:
    """Strict-load canonical JSON bytes before BibTeX rendering."""
    return render_workspace_bibtex(load_workspace_export(data))


__all__ = [
    "CITATION_EXPORT_FORMAT_VERSION",
    "CitationExportRecord",
    "WorkspaceCitationError",
    "build_workspace_citation_records",
    "render_workspace_bibtex",
    "render_workspace_bibtex_from_json",
    "render_workspace_citations",
    "render_workspace_citations_from_json",
    "workspace_bibtex_bytes",
]
