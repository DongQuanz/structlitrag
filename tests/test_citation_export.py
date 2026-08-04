"""Deterministic bounded citation and BibTeX export tests."""

from __future__ import annotations

import builtins
import copy
import importlib
import socket
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import pytest

from scripts.check_artifacts import scan_paths
from src.application.index_manifest import IndexBuildConfig, IndexManifest
from src.application.models import AnalysisRun, CorpusManifest, WorkspaceExport
from src.output import (
    CITATION_EXPORT_FORMAT_VERSION,
    CitationExportRecord,
    WorkspaceCitationError,
    WorkspaceExportValidationError,
    build_literature_matrix,
    build_workspace_citation_records,
    build_workspace_export,
    load_workspace_export,
    render_literature_review,
    render_workspace_bibtex,
    render_workspace_bibtex_from_json,
    render_workspace_citations,
    render_workspace_citations_from_json,
    validate_workspace_export,
    workspace_bibtex_bytes,
    workspace_export_to_dict,
)

REPOSITORY_ROOT = Path(__file__).parents[1]
GOLDEN_JSON = REPOSITORY_ROOT / "tests" / "fixtures" / "exports" / "workspace-v1.json"
GOLDEN_MARKDOWN = REPOSITORY_ROOT / "tests" / "fixtures" / "exports" / "expected_workspace.md"
GOLDEN_CITATIONS = (
    REPOSITORY_ROOT / "tests" / "fixtures" / "exports" / "expected_workspace.citations.txt"
)
GOLDEN_BIBTEX = REPOSITORY_ROOT / "tests" / "fixtures" / "exports" / "expected_workspace.bib"
ALTERNATIVE_RUN_ID = "bc5dd305e8f2-20260729T100001Z-dupe002"
PAPER_ID = "1809.04281v3"


def _golden_export() -> WorkspaceExport:
    return load_workspace_export(GOLDEN_JSON.read_bytes())


def _paper(
    paper_id: str,
    *,
    title: str | None = "Attention Study",
    authors: list[str] | None = None,
    year: int | str | None = 2020,
    source: str | None = None,
    source_version: str = "v1",
    acquisition_url: str | None = None,
    license_when_known: str | None = None,
    rights_status: str | None = None,
    digest_digit: str = "1",
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "paper_id": paper_id,
        "source_version": source_version,
        "content_sha256": digest_digit * 64,
    }
    optional = {
        "title": title,
        "authors": authors,
        "year": year,
        "source": source,
        "acquisition_url": acquisition_url,
        "license_when_known": license_when_known,
        "rights_status": rights_status,
    }
    record.update({key: value for key, value in optional.items() if value is not None})
    return record


def _minimal_export(
    papers: list[dict[str, Any]],
    *,
    reverse_papers: bool = False,
) -> WorkspaceExport:
    supplied = list(reversed(papers)) if reverse_papers else list(papers)
    corpus = CorpusManifest.create(
        name="Bounded citation fixture",
        created_at="2026-07-30T00:00:00Z",
        papers=supplied,
        parser={"implementation_version": "parser-v1", "config": {}},
        chunking={
            "implementation_version": "chunker-v1",
            "tokenizer_id": "cl100k_base",
            "chunk_size": 512,
            "overlap": 64,
        },
        chunks_digest="a" * 64,
        extensions={
            "corpus_policy_version": 1,
            "chunk_count": len(papers),
            "redistribution_policy": "metadata only",
        },
    )
    index = IndexManifest.create(
        corpus=corpus,
        config=IndexBuildConfig(
            provider="local",
            model="fixture-embedding",
            revision="fixture-v1",
            dimension=8,
            normalized=True,
            index_type="IndexFlatIP",
            metadata_schema_version=1,
        ),
        created_at="2026-07-30T00:01:00Z",
        chunk_count=len(papers),
        metadata_digest="b" * 64,
        index_sha256="c" * 64,
        metadata_sha256="d" * 64,
    )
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
        completed_runs=(),
        selected_run_ids={},
        topic=None,
    )
    return build_workspace_export(
        exported_at="2026-07-30T01:00:00Z",
        corpus_manifest=corpus,
        index_manifest=index,
        completed_analyses=(),
        outcome={"state": "not_run", "run_ids": [], "message": None},
        literature_matrix=matrix,
        paper_registry=registry,
    )


def _replace_manifest(
    export: WorkspaceExport,
    mutate: Callable[[dict[str, Any]], None],
) -> WorkspaceExport:
    manifest = export.corpus_manifest.to_dict()
    mutate(manifest)
    return replace(export, corpus_manifest=CorpusManifest.from_dict(manifest))


def _replace_alternative_registry(
    export: WorkspaceExport,
    mutate: Callable[[list[dict[str, Any]]], None],
) -> WorkspaceExport:
    runs = list(export.analysis_runs)
    index = next(i for i, run in enumerate(runs) if run.run_id == ALTERNATIVE_RUN_ID)
    record = runs[index].to_dict()
    registry = record["sprint2_result"]["citation_registry"]
    mutate(registry)
    runs[index] = AnalysisRun.from_dict(record)
    return replace(export, analysis_runs=tuple(runs))


def test_lazy_public_api_is_available_without_eager_streamlit_import() -> None:
    output = importlib.import_module("src.output")

    assert CITATION_EXPORT_FORMAT_VERSION == 1
    assert output.CitationExportRecord is CitationExportRecord
    assert output.build_workspace_citation_records is build_workspace_citation_records
    assert output.render_workspace_citations is render_workspace_citations
    assert output.render_workspace_bibtex is render_workspace_bibtex
    assert output.workspace_bibtex_bytes is workspace_bibtex_bytes


def test_renderers_accept_only_validated_workspace_exports_and_strict_json() -> None:
    export = _golden_export()
    canonical = GOLDEN_JSON.read_bytes()

    validate_workspace_export(export)
    assert render_workspace_citations_from_json(canonical) == render_workspace_citations(export)
    assert render_workspace_bibtex_from_json(canonical) == render_workspace_bibtex(export)
    with pytest.raises(WorkspaceExportValidationError) as mapping_error:
        render_workspace_bibtex(workspace_export_to_dict(export))  # type: ignore[arg-type]
    with pytest.raises(WorkspaceExportValidationError) as invalid_error:
        render_workspace_citations(
            replace(export, extensions={"export_kind": "structlitrag.workspace_export"})
        )
    with pytest.raises(WorkspaceExportValidationError) as noncanonical_error:
        render_workspace_bibtex_from_json(canonical + b"\n")

    assert mapping_error.value.code == "workspace_export_type_invalid"
    assert invalid_error.value.code == "workspace_extensions_invalid"
    assert noncanonical_error.value.code == "canonical_bytes_required"


def test_records_preserve_four_separate_identities_and_exact_metadata() -> None:
    records = build_workspace_citation_records(_golden_export())

    assert [record.paper_id for record in records] == [
        "1809.04281v3",
        "2002.00741v1",
    ]
    first = records[0]
    assert first.paper_id == "1809.04281v3"
    assert first.grounding_key == "Smith2018"
    assert first.render_number == 1
    assert first.bibtex_key == "bib-smith-2018-synthetic"
    assert (
        len({first.paper_id, first.grounding_key, str(first.render_number), first.bibtex_key}) == 4
    )
    assert first.source == "arxiv"
    assert first.source_version == "v3"
    assert first.acquisition_url == "https://arxiv.org/abs/1809.04281v3"
    assert first.license_when_known is None
    assert first.rights_status == "review-required"
    assert first.registry_status == "registered"
    assert first.metadata_diagnostics == ()


def test_rendering_does_not_mutate_the_workspace() -> None:
    export = _golden_export()
    before = copy.deepcopy(workspace_export_to_dict(export))

    build_workspace_citation_records(export)
    render_workspace_citations(export)
    render_workspace_bibtex(export)

    assert workspace_export_to_dict(export) == before


def test_citation_rendering_is_bounded_and_metadata_honest() -> None:
    rendered = render_workspace_citations(_golden_export())

    assert rendered.startswith("StructLitRAG Citation Registry\n")
    assert rendered.count("\nPaper ID: ") == 2
    assert "[1]\nPaper ID: 1809.04281v3" in rendered
    assert "Grounding key: Smith2018" in rendered
    assert "BibTeX key: bib-smith-2018-synthetic" in rendered
    assert "Source: arxiv" in rendered
    assert "License when known: Unavailable" in rendered
    assert "Metadata diagnostics: source unavailable; acquisition URL unavailable" in rendered
    assert (
        "do not establish claim support, confidence, publication validity, or entailment"
        in rendered
    )


def test_bibtex_uses_only_misc_and_truthful_fixed_fields() -> None:
    rendered = render_workspace_bibtex(_golden_export())

    assert rendered.count("@misc{") == 2
    assert "@article" not in rendered
    assert "@inproceedings" not in rendered
    assert "source: arxiv" in rendered
    assert "Canonical paper ID: 1809.04281v3" in rendered
    for invented in (
        "doi =",
        "journal =",
        "booktitle =",
        "pages =",
        "publisher =",
        "volume =",
        "number =",
        "month =",
    ):
        assert invented not in rendered.casefold()
    for unsupported_claim in ("IEEE", "APA", "MLA", "peer reviewed", "final publication"):
        assert unsupported_claim not in rendered


def test_fixed_bibtex_field_order_and_optional_omission() -> None:
    rendered = render_workspace_bibtex(_golden_export())
    first, second = rendered.rstrip("\n").split("\n\n")

    assert [line.strip().split(" ", 1)[0] for line in first.splitlines()[1:-1]] == [
        "author",
        "title",
        "year",
        "url",
        "note",
    ]
    assert [line.strip().split(" ", 1)[0] for line in second.splitlines()[1:-1]] == [
        "author",
        "title",
        "year",
        "note",
    ]
    assert "url =" not in second
    assert "doi =" not in second


@pytest.mark.parametrize(
    ("paper", "expected_key"),
    [
        (
            _paper("paper-1", title=None, authors=None, year=None),
            "bib-anon-nd-untitled",
        ),
        (
            _paper("paper-1", title="!!!", authors=["张 伟"], year=2021),
            "bib-anon-2021-untitled",
        ),
        (
            _paper("paper-1", title="Graph-based RAG", authors=["José Núñez"], year=2022),
            "bib-nunez-2022-graph",
        ),
        (
            _paper("paper-1", title="A Study", authors=["Smith, Jane"], year="2020-03"),
            "bib-smith-2020-a",
        ),
    ],
)
def test_bibtex_key_fallback_and_normalization_policy(
    paper: dict[str, Any],
    expected_key: str,
) -> None:
    records = build_workspace_citation_records(_minimal_export([paper]))

    assert records[0].bibtex_key == expected_key


def test_duplicate_normalized_key_bases_use_canonical_paper_id_suffixes() -> None:
    papers = [
        _paper(
            paper_id,
            title="Same Title",
            authors=["Jane Smith"],
            year=2020,
            digest_digit=digit,
        )
        for paper_id, digit in (("paper-c", "3"), ("paper-a", "1"), ("paper-b", "2"))
    ]

    first = build_workspace_citation_records(_minimal_export(papers))
    second = build_workspace_citation_records(_minimal_export(papers, reverse_papers=True))
    expected = {
        "paper-a": "bib-smith-2020-same-1",
        "paper-b": "bib-smith-2020-same-2",
        "paper-c": "bib-smith-2020-same-3",
    }

    assert {record.paper_id: record.bibtex_key for record in first} == expected
    assert {record.paper_id: record.bibtex_key for record in second} == expected
    assert len({record.bibtex_key for record in first}) == len(papers)


def test_missing_metadata_is_omitted_and_diagnosed_without_placeholder_facts() -> None:
    export = _minimal_export(
        [_paper("paper-1", title=None, authors=None, year=None, source_version="v1")]
    )
    record = build_workspace_citation_records(export)[0]
    citations = render_workspace_citations(export)
    bibtex = render_workspace_bibtex(export)

    assert record.metadata_diagnostics == (
        "title unavailable",
        "authors unavailable",
        "year unavailable",
        "source unavailable",
        "acquisition URL unavailable",
    )
    assert record.registry_status == "not_observed"
    assert "Registry observation: NOT OBSERVED IN ANALYSIS" in citations
    assert "author =" not in bibtex
    assert "title =" not in bibtex
    assert "year =" not in bibtex
    assert "url =" not in bibtex
    assert "Unknown Author" not in bibtex
    assert "Unknown Venue" not in bibtex


def test_empty_present_title_fails_closed() -> None:
    with pytest.raises(ValueError) as caught:
        _minimal_export([_paper("paper-1", title="   ", authors=["A. Smith"])])

    assert "non-empty string" in str(caught.value)
    assert "   " not in str(caught.value)


def test_conflicting_accepted_registry_identity_fails_closed() -> None:
    export = _replace_alternative_registry(
        _golden_export(),
        lambda registry: registry[0].update({"grounding_key": "Other2018"}),
    )
    validate_workspace_export(export)

    with pytest.raises(WorkspaceCitationError) as caught:
        render_workspace_bibtex(export)

    assert caught.value.code == "citation_registry_mismatch"
    assert "Other2018" not in str(caught.value)


def test_dimension_local_subset_registry_uses_workspace_numbering_at_export() -> None:
    def retain_second_paper_only(registry: list[dict[str, Any]]) -> None:
        second = copy.deepcopy(registry[1])
        second["render_number"] = 1
        registry[:] = [second]

    export = _replace_alternative_registry(
        _golden_export(),
        retain_second_paper_only,
    )
    validate_workspace_export(export)

    records = build_workspace_citation_records(export)

    assert [record.render_number for record in records] == [1, 2]
    assert records[1].paper_id == "2002.00741v1"
    assert records[1].registry_status == "registered"
    assert "## References" in render_literature_review(export)


def test_unknown_and_duplicate_registry_identities_fail_closed_through_t02() -> None:
    unknown = _replace_alternative_registry(
        _golden_export(),
        lambda registry: registry[0].update({"paper_id": "unknown-paper"}),
    )
    duplicate = _replace_alternative_registry(
        _golden_export(),
        lambda registry: registry.append(copy.deepcopy(registry[0])),
    )

    for export in (unknown, duplicate):
        with pytest.raises(WorkspaceExportValidationError) as caught:
            render_workspace_citations(export)
        assert caught.value.code == "citation_registry_invalid"
        assert "unknown-paper" not in str(caught.value)


def test_bibtex_escaping_covers_special_characters_unicode_and_line_endings() -> None:
    special = (
        'Braces {A} \\ methods 50% & x_y #tag $cost ~tilde ^caret, "quote"\r\nnext\tCafé <tag>'
    )
    export = _minimal_export(
        [
            _paper(
                "paper-1",
                title=special,
                authors=['Doe, J. {A}\\%&_#$~^" <tag>'],
                year=2024,
            )
        ]
    )
    rendered = render_workspace_bibtex(export)

    for escaped in (
        r"\{A\}",
        r"\textbackslash{}",
        r"\%",
        r"\&",
        r"\_",
        r"\#",
        r"\$",
        r"\textasciitilde{}",
        r"\textasciicircum{}",
        r"\textquotedbl{}",
        r"\textless{}tag\textgreater{}",
    ):
        assert escaped in rendered
    assert "^caret," not in rendered
    assert "Café" in rendered
    assert "\r" not in rendered
    assert "\t" not in rendered
    assert not any(line.endswith(" ") for line in rendered.splitlines())


def test_bibtex_injection_shape_cannot_create_an_entry() -> None:
    title = '"},\n@article{injected,\n title={bad}\n}'
    rendered = render_workspace_bibtex(
        _minimal_export([_paper("paper-1", title=title, authors=["A. Smith"])])
    )

    assert rendered.count("@misc{") == 1
    assert not any(line.startswith("@article") for line in rendered.splitlines())
    assert r"\{" in rendered
    assert r"\}" in rendered


def test_plain_citation_rendering_neutralizes_lines_tabs_and_html_shapes() -> None:
    title = "First\r\nSecond\t<script>&"
    rendered = render_workspace_citations(
        _minimal_export([_paper("paper-1", title=title, authors=["A. Smith"])])
    )

    assert "First ⏎ Second ⇥ &lt;script&gt;&amp;" in rendered
    assert "\r" not in rendered
    assert "<script>" not in rendered


def test_nfc_equivalent_metadata_and_mapping_order_produce_identical_bytes() -> None:
    decomposed = _minimal_export(
        [
            _paper(
                "paper-1",
                title="Cafe\u0301 Study",
                authors=["Jose\u0301 Nu\u0301n\u0303ez"],
            )
        ]
    )
    composed = _minimal_export(
        [_paper("paper-1", title="Café Study", authors=["José Núñez"])],
        reverse_papers=True,
    )

    assert workspace_bibtex_bytes(decomposed) == workspace_bibtex_bytes(composed)
    assert render_workspace_citations(decomposed) == render_workspace_citations(composed)


def test_bytes_are_deterministic_utf8_lf_only_and_have_one_terminal_newline() -> None:
    export = _golden_export()
    first = workspace_bibtex_bytes(export)
    second = workspace_bibtex_bytes(export)

    assert first == second
    assert first == render_workspace_bibtex(export).encode("utf-8")
    assert not first.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in first
    assert first.endswith(b"\n")
    assert not first.endswith(b"\n\n")
    assert all(not line.endswith(b" ") for line in first.splitlines())
    first.decode("utf-8", errors="strict")


@pytest.mark.parametrize(
    "value",
    [
        "/home/example/private/report.bib",
        r"C:\Users\Example\private\report.bib",
        r"\\server\private\report.bib",
        "../data/private.bib",
        "file:///tmp/private.bib",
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
def test_t02_security_rejects_prohibited_rendered_metadata_before_output(
    value: str,
) -> None:
    unsafe = _replace_manifest(
        _golden_export(),
        lambda manifest: manifest["papers"][0].update({"source": value}),
    )

    with pytest.raises(WorkspaceExportValidationError) as caught:
        render_workspace_bibtex(unsafe)

    assert caught.value.code == "prohibited_content"
    assert value not in str(caught.value)
    assert "private" not in str(caught.value).casefold()


@pytest.mark.parametrize(
    "location",
    [
        "title",
        "author",
        "source",
        "acquisition_url",
        "license_when_known",
        "rights_status",
        "manifest_extension",
        "citation_identity",
    ],
)
def test_security_is_fail_closed_across_actually_rendered_fields(location: str) -> None:
    prohibited = "sk-ant-fieldCredential123456"
    export = _golden_export()
    if location == "citation_identity":
        unsafe = _replace_alternative_registry(
            export,
            lambda registry: registry[0].update({"grounding_key": prohibited}),
        )
    else:

        def mutate(manifest: dict[str, Any]) -> None:
            if location == "author":
                manifest["papers"][0]["authors"] = [prohibited]
            elif location == "manifest_extension":
                manifest["extensions"]["safe_note"] = prohibited
            else:
                manifest["papers"][0][location] = prohibited

        unsafe = _replace_manifest(export, mutate)

    with pytest.raises((WorkspaceExportValidationError, WorkspaceCitationError)) as caught:
        render_workspace_citations(unsafe)

    assert prohibited not in str(caught.value)
    assert "fieldCredential" not in str(caught.value)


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
    export = _golden_export()
    runs = list(export.analysis_runs)
    record = runs[0].to_dict()
    record["extensions"][key] = "private serialized data"
    runs[0] = AnalysisRun.from_dict(record)
    unsafe = replace(export, analysis_runs=tuple(runs))

    with pytest.raises(WorkspaceExportValidationError) as caught:
        render_workspace_bibtex(unsafe)

    assert caught.value.code == "prohibited_content"
    assert "private serialized data" not in str(caught.value)


def test_positive_security_values_remain_exact_and_readable() -> None:
    citations = render_workspace_citations(_golden_export())
    bibtex = render_workspace_bibtex(_golden_export())

    assert "arxiv" in citations
    assert "review-required" in citations
    assert "A. Smith" in citations
    assert "https://arxiv.org/abs/1809.04281v3" in citations
    assert "A. Smith" in bibtex
    assert "1809.04281v3" in bibtex


def test_object_rendering_performs_no_filesystem_loader_or_network_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    export = _golden_export()

    monkeypatch.setattr(
        "src.output.citation_export.load_workspace_export",
        lambda _: (_ for _ in ()).throw(AssertionError("loader call")),
    )
    monkeypatch.setattr(
        builtins,
        "open",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("filesystem call")),
    )
    monkeypatch.setattr(
        socket,
        "socket",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("network call")),
    )

    assert render_workspace_citations(export).startswith("StructLitRAG Citation Registry")
    assert render_workspace_bibtex(export).startswith("@misc{")


def test_output_layer_has_no_app_runtime_provider_network_or_source_dependency() -> None:
    source = (REPOSITORY_ROOT / "src" / "output" / "citation_export.py").read_text(encoding="utf-8")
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
        "faiss",
    ):
        assert not any(line.startswith(forbidden) for line in imports)


def test_golden_outputs_are_exact_derived_and_artifact_policy_safe() -> None:
    export = _golden_export()
    citations = render_workspace_citations(export).encode("utf-8")
    bibtex = workspace_bibtex_bytes(export)

    assert citations == GOLDEN_CITATIONS.read_text(encoding="utf-8").encode("utf-8")
    assert bibtex == GOLDEN_BIBTEX.read_text(encoding="utf-8").encode("utf-8")
    assert (
        render_workspace_citations_from_json(GOLDEN_JSON.read_bytes()).encode("utf-8") == citations
    )
    assert render_workspace_bibtex_from_json(GOLDEN_JSON.read_bytes()).encode("utf-8") == bibtex
    result = scan_paths([GOLDEN_JSON, GOLDEN_MARKDOWN, GOLDEN_CITATIONS, GOLDEN_BIBTEX])
    assert result.files_scanned == 4
    assert result.findings == ()


def test_bibtex_contains_exactly_one_entry_for_each_canonical_paper() -> None:
    export = _golden_export()
    paper_ids = [
        paper["paper_id"] for paper in workspace_export_to_dict(export)["corpus_manifest"]["papers"]
    ]
    records = build_workspace_citation_records(export)
    bibtex = render_workspace_bibtex(export)

    assert [record.paper_id for record in records] == sorted(paper_ids)
    assert len({record.bibtex_key for record in records}) == len(paper_ids)
    assert bibtex.count("@misc{") == len(paper_ids)
    for paper_id in paper_ids:
        assert bibtex.count(f"Canonical paper ID: {paper_id}") == 1
