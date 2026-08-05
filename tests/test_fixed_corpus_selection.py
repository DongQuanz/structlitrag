"""Offline fixed-corpus selection, subset identity, and exclusion tests."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from src.application import (
    ANALYSIS_RUN_SCHEMA_VERSION,
    CORPUS_MANIFEST_SCHEMA_VERSION,
    WORKSPACE_SCHEMA_VERSION,
    AnalysisRun,
    DerivedCorpusConflictError,
    FixedCorpusIntegrityError,
    FixedCorpusSelectionError,
    FixedLocalReviewSourceAdapter,
    GenerateReviewRequest,
    GenerateReviewResult,
    ReviewAnalysisPolicy,
    ReviewIndexPolicy,
    ReviewModelIdentity,
    ReviewPromptHashes,
    ReviewSourceMode,
    SelectedPaperIdentity,
    build_corpus_manifest,
    derive_selected_subcorpus,
    load_fixed_corpus_catalog,
    persist_corpus_manifest,
    persist_selected_subcorpus,
    prepare_selected_subcorpus,
    select_fixed_corpus_papers,
)
from src.application.index_manifest import IndexBuildConfig, IndexManifest
from src.application.index_service import IndexHandle, IndexLifecycleState, IndexLifecycleStatus
from src.application.review_generation import PreparedReviewSource, ReviewGenerationService
from src.output import (
    render_literature_review,
    render_workspace_bibtex,
    render_workspace_citations,
    render_workspace_markdown,
    workspace_export_to_dict,
)

SOFTWARE_COMMIT = "5b2d6e4d2ac599037e59ab355c3842a502aba148"
CLIENT_POLICY_ID = "c" * 64
PROMPT_HASHES = ReviewPromptHashes("d" * 64, "e" * 64, "f" * 64)
MODEL = ReviewModelIdentity("offline-fixture-model", "fixture-v1")
TOPIC = "deterministic fixed corpus selection"

PAPER_METADATA = {
    "paper-alpha": {
        "source_version": "v1",
        "title": "Alpha Evidence Study",
        "authors": ["A. Alpha"],
        "year": 2020,
        "content_sha256": "1" * 64,
    },
    "paper-beta": {
        "source_version": "v2",
        "title": "Beta Evidence Study",
        "authors": ["B. Beta"],
        "year": 2021,
        "content_sha256": "2" * 64,
    },
    "paper-gamma": {
        "source_version": "v1",
        "title": "Gamma Excluded Study",
        "authors": ["G. Gamma"],
        "year": 2022,
        "content_sha256": "3" * 64,
    },
}


def _symlink_or_skip(
    link: Path,
    target: Path,
    *,
    target_is_directory: bool = False,
) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as error:
        if os.name == "nt" and getattr(error, "winerror", None) == 1314:
            pytest.skip("Windows symlink creation privilege is unavailable")
        raise


@dataclass(frozen=True)
class _SourceFixture:
    manifest_path: Path
    chunks_path: Path
    manifest: Any
    chunks: list[dict[str, Any]]


def _paper_record(paper_id: str) -> dict[str, Any]:
    metadata = PAPER_METADATA[paper_id]
    return {
        "paper_id": paper_id,
        "source": "synthetic-fixture",
        "source_version": metadata["source_version"],
        "title": metadata["title"],
        "authors": list(metadata["authors"]),
        "year": metadata["year"],
        "acquisition_url": f"https://example.invalid/papers/{paper_id}",
        "license_when_known": "fixture-only",
        "rights_status": "synthetic-test-fixture",
        "pdf_sha256_when_local": None,
        "content_sha256": metadata["content_sha256"],
    }


def _chunk(paper_id: str) -> dict[str, Any]:
    metadata = PAPER_METADATA[paper_id]
    return {
        "chunk_id": f"{paper_id}:0001",
        "paper_id": paper_id,
        "title": metadata["title"],
        "authors": list(metadata["authors"]),
        "year": metadata["year"],
        "chunk_index": 0,
        "total_chunks": 1,
        "text": f"Validated local evidence for {paper_id}.",
        "token_count": 6,
        "char_offset": 0,
    }


def _source_fixture(tmp_path: Path) -> _SourceFixture:
    source_root = tmp_path / "original-corpus"
    source_root.mkdir(parents=True)
    chunks = [_chunk(paper_id) for paper_id in ("paper-gamma", "paper-alpha", "paper-beta")]
    manifest = build_corpus_manifest(
        name="Three-paper fixed corpus",
        created_at="2026-08-01T08:00:00Z",
        papers=[
            _paper_record(paper_id) for paper_id in ("paper-gamma", "paper-alpha", "paper-beta")
        ],
        parser={
            "implementation_version": "fixture-parser-v1",
            "config": {"layout": "academic-two-column"},
        },
        chunking={
            "implementation_version": "fixture-chunker-v1",
            "tokenizer_id": "fixture-tokenizer-v1",
            "chunk_size": 128,
            "overlap": 16,
        },
        chunks=chunks,
        redistribution_policy="synthetic-test-fixture-only",
    )
    manifest_path = source_root / "manifest.json"
    chunks_path = source_root / "chunks.json"
    persist_corpus_manifest(manifest, manifest_path, chunks=chunks)
    chunks_path.write_text(
        json.dumps(chunks, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return _SourceFixture(manifest_path, chunks_path, manifest, chunks)


def _identity(paper_id: str, *, source_version: str | None = None) -> SelectedPaperIdentity:
    return SelectedPaperIdentity.create(
        paper_id=paper_id,
        source_version=source_version or str(PAPER_METADATA[paper_id]["source_version"]),
    )


def _selection(
    source: _SourceFixture,
    paper_ids: tuple[str, ...] = ("paper-alpha", "paper-beta"),
):
    catalog = load_fixed_corpus_catalog(source.manifest_path, source.chunks_path)
    return select_fixed_corpus_papers(catalog, tuple(_identity(paper_id) for paper_id in paper_ids))


def _file_snapshot(root: Path) -> dict[str, tuple[str, int]]:
    return {
        str(path.relative_to(root)): (
            hashlib.sha256(path.read_bytes()).hexdigest(),
            path.stat().st_size,
        )
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _tree_snapshot(root: Path) -> dict[str, tuple[str, str | None, int | None]]:
    snapshot: dict[str, tuple[str, str | None, int | None]] = {}
    for path in sorted(root.rglob("*")):
        relative = str(path.relative_to(root))
        if path.is_dir():
            snapshot[relative] = ("directory", None, None)
        elif path.is_file():
            value = path.read_bytes()
            snapshot[relative] = ("file", hashlib.sha256(value).hexdigest(), len(value))
        else:
            snapshot[relative] = ("other", None, None)
    return snapshot


def _index_policy(*, model: str = "offline-index-fixture") -> ReviewIndexPolicy:
    return ReviewIndexPolicy.create(
        provider="deterministic-offline-fixture",
        model=model,
        revision="fixture-v1",
        dimension=4,
        normalized=True,
        index_type="IndexFlatIP",
        metadata_schema_version=1,
    )


def _analysis_policy() -> ReviewAnalysisPolicy:
    return ReviewAnalysisPolicy.create(
        software_commit=SOFTWARE_COMMIT,
        top_k=2,
        search_k=3,
        retrieval_policy_version="dimension-retrieval-v1",
        extraction_policy_version="fixture-extraction-v1",
        synthesis_policy_version="fixture-synthesis-v1",
        client_policy_id=CLIENT_POLICY_ID,
        haiku_model=MODEL,
        sonnet_model=MODEL,
        prompt_hashes=PROMPT_HASHES,
    )


def _request(
    papers: tuple[SelectedPaperIdentity, ...],
    *,
    source_mode: ReviewSourceMode | str = ReviewSourceMode.FIXED_LOCAL,
    index_policy: ReviewIndexPolicy | None = None,
) -> GenerateReviewRequest:
    return GenerateReviewRequest.create(
        source_mode=source_mode,
        topic=TOPIC,
        selected_papers=papers,
        dimensions=("Method",),
        index_policy=index_policy or _index_policy(),
        analysis_policy=_analysis_policy(),
    )


def test_catalog_requires_validated_complete_source_and_is_canonical_portable(
    tmp_path: Path,
) -> None:
    source = _source_fixture(tmp_path)
    catalog = load_fixed_corpus_catalog(source.manifest_path, source.chunks_path)
    payload = catalog.to_dict()
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)

    assert [paper.paper_id for paper in catalog.papers] == [
        "paper-alpha",
        "paper-beta",
        "paper-gamma",
    ]
    assert all(paper.identity.source_version == paper.source_version for paper in catalog.papers)
    assert set(payload) == {"schema_version", "catalog_id", "source_corpus_id", "papers"}
    assert set(payload["papers"][0]) == {
        "paper_id",
        "source_version",
        "title",
        "authors",
        "year",
        "source",
        "acquisition_url",
        "license_when_known",
        "rights_status",
    }
    assert str(tmp_path) not in serialized
    for forbidden in ("chunk_id", "content_sha256", "pdf_sha256_when_local", "full_text"):
        assert forbidden not in serialized


@pytest.mark.parametrize(
    "corruption",
    ["changed_text", "orphan", "missing_paper_chunks", "malformed", "missing"],
)
def test_catalog_fails_closed_for_incomplete_stale_or_malformed_source_chunks(
    tmp_path: Path,
    corruption: str,
) -> None:
    source = _source_fixture(tmp_path)
    if corruption == "missing":
        source.chunks_path.unlink()
    elif corruption == "malformed":
        source.chunks_path.write_text("{\n", encoding="utf-8")
    else:
        chunks = copy.deepcopy(source.chunks)
        if corruption == "changed_text":
            chunks[0]["text"] = "stale changed content"
        elif corruption == "orphan":
            chunks[0]["paper_id"] = "paper-unknown"
        else:
            chunks = [chunk for chunk in chunks if chunk["paper_id"] != "paper-beta"]
        source.chunks_path.write_text(json.dumps(chunks), encoding="utf-8")

    with pytest.raises(FixedCorpusIntegrityError):
        load_fixed_corpus_catalog(source.manifest_path, source.chunks_path)


def test_catalog_rejects_duplicate_chunk_json_keys(tmp_path: Path) -> None:
    source = _source_fixture(tmp_path)
    source.chunks_path.write_text(
        '[{"chunk_id":"one","chunk_id":"two"}]',
        encoding="utf-8",
    )
    with pytest.raises(FixedCorpusIntegrityError, match="duplicate JSON object key"):
        load_fixed_corpus_catalog(source.manifest_path, source.chunks_path)


def test_selection_rejects_empty_single_duplicate_unknown_mismatch_and_catalog_overflow(
    tmp_path: Path,
) -> None:
    source = _source_fixture(tmp_path)
    catalog = load_fixed_corpus_catalog(source.manifest_path, source.chunks_path)
    alpha = _identity("paper-alpha")
    beta = _identity("paper-beta")

    for invalid in ((), (alpha,), (alpha, alpha)):
        with pytest.raises(FixedCorpusSelectionError):
            select_fixed_corpus_papers(catalog, invalid)
    with pytest.raises(FixedCorpusSelectionError, match="unknown"):
        select_fixed_corpus_papers(
            catalog,
            (alpha, SelectedPaperIdentity.create(paper_id="paper-unknown", source_version="v1")),
        )
    with pytest.raises(FixedCorpusSelectionError, match="source version mismatch"):
        select_fixed_corpus_papers(
            catalog,
            (alpha, SelectedPaperIdentity.create(paper_id="paper-beta", source_version="v9")),
        )
    with pytest.raises(FixedCorpusSelectionError, match="catalog size"):
        select_fixed_corpus_papers(
            catalog,
            (
                alpha,
                beta,
                _identity("paper-gamma"),
                SelectedPaperIdentity.create(paper_id="fourth", source_version="v1"),
            ),
        )


def test_selection_order_is_nonnormative_and_selection_identity_is_stable(tmp_path: Path) -> None:
    source = _source_fixture(tmp_path)
    catalog = load_fixed_corpus_catalog(source.manifest_path, source.chunks_path)
    alpha = _identity("paper-alpha")
    beta = _identity("paper-beta")
    first = select_fixed_corpus_papers(catalog, (alpha, beta))
    reordered = select_fixed_corpus_papers(catalog, (beta, alpha))

    assert first == reordered
    assert first.selected_papers == (alpha, beta)
    assert first.selection_id == reordered.selection_id


def test_derivation_is_deterministic_exact_and_changes_with_selection(tmp_path: Path) -> None:
    source = _source_fixture(tmp_path)
    alpha_beta = _selection(source)
    alpha_gamma = _selection(source, ("paper-alpha", "paper-gamma"))

    first = derive_selected_subcorpus(source.manifest, source.chunks, alpha_beta)
    reordered = derive_selected_subcorpus(
        source.manifest, list(reversed(source.chunks)), alpha_beta
    )
    changed = derive_selected_subcorpus(source.manifest, source.chunks, alpha_gamma)

    assert first.manifest.corpus_id == reordered.manifest.corpus_id
    assert first.manifest_bytes() == reordered.manifest_bytes()
    assert first.chunks_bytes() == reordered.chunks_bytes()
    assert first.manifest.corpus_id != changed.manifest.corpus_id
    assert [paper["paper_id"] for paper in first.manifest.papers] == [
        "paper-alpha",
        "paper-beta",
    ]
    assert [chunk["paper_id"] for chunk in first.chunks] == ["paper-alpha", "paper-beta"]
    assert first.manifest.parser == source.manifest.parser
    assert first.manifest.chunking == source.manifest.chunking
    assert first.manifest.created_at == source.manifest.created_at
    assert (
        first.manifest.extensions["redistribution_policy"]
        == (source.manifest.extensions["redistribution_policy"])
    )
    assert first.manifest.extensions["selected_subcorpus"] == {
        "schema_version": 1,
        "parent_corpus_id": source.manifest.corpus_id,
        "selection_id": alpha_beta.selection_id,
        "selected_papers": [paper.to_dict() for paper in alpha_beta.selected_papers],
    }


def test_derivation_never_mutates_caller_manifest_or_chunks_on_success_or_failure(
    tmp_path: Path,
) -> None:
    source = _source_fixture(tmp_path)
    manifest_before = source.manifest.to_dict()
    chunks = copy.deepcopy(source.chunks)
    chunks_before = copy.deepcopy(chunks)
    selection = _selection(source)

    derive_selected_subcorpus(source.manifest, chunks, selection)
    assert source.manifest.to_dict() == manifest_before
    assert chunks == chunks_before

    chunks[0]["text"] = "invalid stale content"
    failed_before = copy.deepcopy(chunks)
    with pytest.raises(FixedCorpusIntegrityError):
        derive_selected_subcorpus(source.manifest, chunks, selection)
    assert source.manifest.to_dict() == manifest_before
    assert chunks == failed_before


def test_persistence_is_deterministic_reusable_and_preserves_original_files_and_index(
    tmp_path: Path,
) -> None:
    source = _source_fixture(tmp_path)
    original_index = source.manifest_path.parent / "original-index"
    original_index.mkdir()
    (original_index / "active.json").write_text('{"original":true}\n', encoding="utf-8")
    original_before = _file_snapshot(source.manifest_path.parent)
    derived_root = tmp_path / "derived-selections"

    first = prepare_selected_subcorpus(
        manifest_path=source.manifest_path,
        chunks_path=source.chunks_path,
        selected_papers=(_identity("paper-beta"), _identity("paper-alpha")),
        workspace_root=derived_root,
    )
    first_bytes = (
        (first.workspace_dir / "manifest.json").read_bytes(),
        first.chunks_path.read_bytes(),
    )
    second = prepare_selected_subcorpus(
        manifest_path=source.manifest_path,
        chunks_path=source.chunks_path,
        selected_papers=(_identity("paper-alpha"), _identity("paper-beta")),
        workspace_root=derived_root,
    )

    assert first.reused is False
    assert second.reused is True
    assert first.workspace_dir == second.workspace_dir
    assert first.workspace_dir.name == first.manifest.corpus_id
    assert first.index_root == derived_root / "indexes" / first.manifest.corpus_id
    assert not first.index_root.exists()
    assert first_bytes == (
        (second.workspace_dir / "manifest.json").read_bytes(),
        second.chunks_path.read_bytes(),
    )
    assert not any((derived_root / "staging").iterdir())
    assert _file_snapshot(source.manifest_path.parent) == original_before


def test_failed_selection_precedes_persistence_and_preserves_original_bytes(tmp_path: Path) -> None:
    source = _source_fixture(tmp_path)
    before = _file_snapshot(source.manifest_path.parent)
    derived_root = tmp_path / "must-not-exist"

    with pytest.raises(FixedCorpusSelectionError, match="at least two"):
        prepare_selected_subcorpus(
            manifest_path=source.manifest_path,
            chunks_path=source.chunks_path,
            selected_papers=(_identity("paper-alpha"),),
            workspace_root=derived_root,
        )

    assert not derived_root.exists()
    assert _file_snapshot(source.manifest_path.parent) == before


def test_conflicting_or_malformed_occupied_identity_path_fails_without_repair(
    tmp_path: Path,
) -> None:
    source = _source_fixture(tmp_path)
    selected = derive_selected_subcorpus(source.manifest, source.chunks, _selection(source))
    derived_root = tmp_path / "derived"
    occupied = derived_root / "corpora" / selected.manifest.corpus_id
    occupied.mkdir(parents=True)
    (occupied / "manifest.json").write_text("{malformed", encoding="utf-8")
    before = _file_snapshot(occupied)

    with pytest.raises(DerivedCorpusConflictError):
        persist_selected_subcorpus(selected, derived_root)

    assert _file_snapshot(occupied) == before
    assert not any((derived_root / "staging").iterdir())


def test_symlinked_derived_workspace_fails_closed(tmp_path: Path) -> None:
    source = _source_fixture(tmp_path)
    selected = derive_selected_subcorpus(source.manifest, source.chunks, _selection(source))
    target = tmp_path / "real-target"
    target.mkdir()
    linked = tmp_path / "linked-root"
    _symlink_or_skip(linked, target, target_is_directory=True)

    with pytest.raises(FixedCorpusIntegrityError, match="workspace root"):
        persist_selected_subcorpus(selected, linked)
    assert list(target.iterdir()) == []


def test_original_corpus_directory_cannot_be_used_as_derived_workspace(tmp_path: Path) -> None:
    source = _source_fixture(tmp_path)
    before = _file_snapshot(source.manifest_path.parent)
    with pytest.raises(FixedCorpusIntegrityError, match="original corpus artifact"):
        prepare_selected_subcorpus(
            manifest_path=source.manifest_path,
            chunks_path=source.chunks_path,
            selected_papers=(_identity("paper-alpha"), _identity("paper-beta")),
            workspace_root=source.manifest_path.parent,
        )
    assert _file_snapshot(source.manifest_path.parent) == before


@pytest.mark.parametrize(
    "relative_workspace",
    (
        Path("derived-selections"),
        Path("private/runtime/derived-selections"),
    ),
    ids=("immediate-descendant", "deeper-descendant"),
)
def test_workspace_nested_below_original_corpus_fails_before_any_creation_or_mutation(
    tmp_path: Path,
    relative_workspace: Path,
) -> None:
    source = _source_fixture(tmp_path)
    source_root = source.manifest_path.parent
    workspace_root = source_root / relative_workspace
    manifest_bytes = source.manifest_path.read_bytes()
    chunks_bytes = source.chunks_path.read_bytes()
    files_before = _file_snapshot(source_root)
    tree_before = _tree_snapshot(source_root)

    with pytest.raises(FixedCorpusIntegrityError, match="must not be .*inside"):
        prepare_selected_subcorpus(
            manifest_path=source.manifest_path,
            chunks_path=source.chunks_path,
            selected_papers=(_identity("paper-alpha"), _identity("paper-beta")),
            workspace_root=workspace_root,
        )

    assert not workspace_root.exists()
    assert not (source_root / relative_workspace.parts[0]).exists()
    for runtime_directory in ("corpora", "staging", "indexes"):
        assert not tuple(source_root.rglob(runtime_directory))
    assert source.manifest_path.read_bytes() == manifest_bytes
    assert source.chunks_path.read_bytes() == chunks_bytes
    assert _file_snapshot(source_root) == files_before
    assert _tree_snapshot(source_root) == tree_before


@pytest.mark.parametrize("artifact_parent", ("manifest", "chunks"))
def test_workspace_nested_under_either_distinct_source_parent_fails_closed(
    tmp_path: Path,
    artifact_parent: str,
) -> None:
    source = _source_fixture(tmp_path)
    chunks_root = tmp_path / "chunk-artifacts"
    chunks_root.mkdir()
    separate_chunks_path = chunks_root / "chunks.json"
    source.chunks_path.replace(separate_chunks_path)
    source = _SourceFixture(
        source.manifest_path,
        separate_chunks_path,
        source.manifest,
        source.chunks,
    )
    source_parents = (source.manifest_path.parent, source.chunks_path.parent)
    target_parent = source_parents[0 if artifact_parent == "manifest" else 1]
    workspace_root = target_parent / "private/runtime/derived-selections"
    trees_before = {parent: _tree_snapshot(parent) for parent in source_parents}

    with pytest.raises(FixedCorpusIntegrityError, match="must not be .*inside"):
        prepare_selected_subcorpus(
            manifest_path=source.manifest_path,
            chunks_path=source.chunks_path,
            selected_papers=(_identity("paper-alpha"), _identity("paper-beta")),
            workspace_root=workspace_root,
        )

    assert source.manifest_path.parent != source.chunks_path.parent
    assert not workspace_root.exists()
    assert not (target_parent / "private").exists()
    assert {parent: _tree_snapshot(parent) for parent in source_parents} == trees_before


def test_resolved_workspace_path_cannot_disguise_original_corpus_descendant(
    tmp_path: Path,
) -> None:
    source = _source_fixture(tmp_path)
    source_root = source.manifest_path.parent
    source_alias = tmp_path / "original-corpus-alias"
    _symlink_or_skip(source_alias, source_root, target_is_directory=True)
    tree_before = _tree_snapshot(source_root)

    with pytest.raises(FixedCorpusIntegrityError, match="must not be .*inside"):
        prepare_selected_subcorpus(
            manifest_path=source.manifest_path,
            chunks_path=source.chunks_path,
            selected_papers=(_identity("paper-alpha"), _identity("paper-beta")),
            workspace_root=source_alias / "derived-selections",
        )

    assert not (source_root / "derived-selections").exists()
    assert _tree_snapshot(source_root) == tree_before


def test_workspace_sibling_to_original_corpus_remains_valid(tmp_path: Path) -> None:
    source = _source_fixture(tmp_path)
    source_root = source.manifest_path.parent
    workspace_root = tmp_path / "derived-selections"
    source_before = _tree_snapshot(source_root)

    prepared = prepare_selected_subcorpus(
        manifest_path=source.manifest_path,
        chunks_path=source.chunks_path,
        selected_papers=(_identity("paper-alpha"), _identity("paper-beta")),
        workspace_root=workspace_root,
    )

    assert workspace_root.parent == source_root.parent
    assert not workspace_root.resolve().is_relative_to(source_root.resolve())
    assert prepared.workspace_dir.is_dir()
    assert prepared.workspace_dir.is_relative_to(workspace_root)
    assert _tree_snapshot(source_root) == source_before


def test_nonportable_source_configuration_cannot_enter_derived_manifest(tmp_path: Path) -> None:
    source = _source_fixture(tmp_path)
    unsafe_manifest = build_corpus_manifest(
        name="Source with runtime-only parser configuration",
        created_at=source.manifest.created_at,
        papers=list(source.manifest.papers),
        parser={
            "implementation_version": "fixture-parser-v1",
            "config": {"layout_model": str(tmp_path / "private-parser-model")},
        },
        chunking=source.manifest.chunking,
        chunks=source.chunks,
        redistribution_policy=str(source.manifest.extensions["redistribution_policy"]),
    )
    persist_corpus_manifest(unsafe_manifest, source.manifest_path, chunks=source.chunks)
    catalog = load_fixed_corpus_catalog(source.manifest_path, source.chunks_path)
    derived_root = tmp_path / "derived-must-not-exist"

    with pytest.raises(FixedCorpusIntegrityError, match="absolute local path"):
        prepare_selected_subcorpus(
            manifest_path=source.manifest_path,
            chunks_path=source.chunks_path,
            selected_papers=tuple(paper.identity for paper in catalog.papers[:2]),
            workspace_root=derived_root,
        )

    assert not derived_root.exists()


def test_fixed_local_adapter_returns_exact_prepared_boundary_and_rejects_drift(
    tmp_path: Path,
) -> None:
    source = _source_fixture(tmp_path)
    selected = (_identity("paper-alpha"), _identity("paper-beta"))
    adapter = FixedLocalReviewSourceAdapter(
        manifest_path=source.manifest_path,
        chunks_path=source.chunks_path,
        selected_papers=tuple(reversed(selected)),
        derived_workspace_root=tmp_path / "derived",
    )
    prepared = adapter.prepare(_request(selected))

    assert isinstance(prepared, PreparedReviewSource)
    assert prepared.source_mode is ReviewSourceMode.FIXED_LOCAL
    assert prepared.selected_papers == selected
    assert {chunk["paper_id"] for chunk in prepared.chunks} == {"paper-alpha", "paper-beta"}
    assert prepared.corpus_manifest.corpus_id == prepared.index_root.name
    assert prepared.chunks_path.name == "chunks.json"
    with pytest.raises(FixedCorpusSelectionError, match="source mode"):
        adapter.prepare(_request(selected, source_mode="arxiv"))
    with pytest.raises(FixedCorpusSelectionError, match="exact paper selection"):
        adapter.prepare(_request((_identity("paper-alpha"), _identity("paper-gamma"))))


def test_import_construction_catalog_and_request_validation_are_operationally_inert(
    tmp_path: Path,
) -> None:
    script = f"""
import sys
from pathlib import Path
from src.application import (FixedLocalReviewSourceAdapter, GenerateReviewRequest,
    ReviewAnalysisPolicy, ReviewIndexPolicy, ReviewModelIdentity, ReviewPromptHashes,
    SelectedPaperIdentity)
from src.application.review_generation import ReviewGenerationService
papers = tuple(SelectedPaperIdentity.create(paper_id=value, source_version='v1')
    for value in ('one', 'two'))
adapter = FixedLocalReviewSourceAdapter(manifest_path=Path('absent-manifest.json'),
    chunks_path=Path('absent-chunks.json'), selected_papers=papers,
    derived_workspace_root=Path({str(tmp_path / "not-created")!r}))
model = ReviewModelIdentity('fixture', 'v1')
policy = ReviewAnalysisPolicy.create(software_commit='5b2d6e4', top_k=1, search_k=1,
    retrieval_policy_version='r', extraction_policy_version='e', synthesis_policy_version='s',
    client_policy_id='c'*64, haiku_model=model, sonnet_model=model,
    prompt_hashes=ReviewPromptHashes('d'*64, 'e'*64, 'f'*64))
index = ReviewIndexPolicy.create(provider='p', model='m', revision='r', dimension=1,
    normalized=True, index_type='IndexFlatIP', metadata_schema_version=1)
request = GenerateReviewRequest.create(source_mode='fixed_local', topic='topic',
    selected_papers=papers, dimensions=('Method',), index_policy=index, analysis_policy=policy)
assert GenerateReviewRequest.from_json(request.to_json()) == request
assert adapter.selected_papers == papers
assert not Path({str(tmp_path / "not-created")!r}).exists()
for forbidden in ('faiss', 'sentence_transformers', 'src.ingestion.pdf_downloader',
                  'src.ingestion.pdf_parser', 'src.application.index_service',
                  'src.application.orchestrator'):
    assert forbidden not in sys.modules, forbidden
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


class _ForbiddenArxivAdapter:
    def prepare(self, request: GenerateReviewRequest) -> PreparedReviewSource:
        raise AssertionError(f"arXiv adapter must remain unused: {request.request_id}")


class _IndexLifecycleDouble:
    def __init__(self) -> None:
        self.handles: dict[str, IndexHandle] = {}
        self.received: list[tuple[Any, list[dict[str, Any]], Path]] = []
        self.build_count = 0

    def __call__(self, **kwargs: Any) -> IndexHandle:
        corpus = kwargs["corpus_manifest"]
        chunks = copy.deepcopy(kwargs["chunks"])
        config = kwargs["config"]
        root = Path(kwargs["index_root"])
        self.received.append((corpus, chunks, root))
        manifest = IndexManifest.create(
            corpus=corpus,
            config=config,
            created_at=corpus.created_at,
            chunk_count=len(chunks),
            metadata_digest="4" * 64,
            index_sha256="5" * 64,
            metadata_sha256="6" * 64,
        )
        handle = self.handles.get(manifest.index_id)
        if handle is not None:
            return handle
        self.build_count += 1
        handle = IndexHandle(
            manifest=manifest,
            status=IndexLifecycleStatus(
                state=IndexLifecycleState.COMPATIBLE,
                safe_action="reuse",
                reason="offline_fixture_compatible",
            ),
            generation=f"fixture-{manifest.index_id[:16]}",
            metadata=tuple(
                {"chunk_id": chunk["chunk_id"], "paper_id": chunk["paper_id"]} for chunk in chunks
            ),
            faiss_index=object(),
        )
        self.handles[manifest.index_id] = handle
        return handle


class _AnalysisDouble:
    def __init__(self) -> None:
        self.visible_chunks: list[list[dict[str, Any]]] = []
        self.calls: list[str] = []

    def __call__(self, request: Any, workspace: Any, _client: Any, **_kwargs: Any) -> AnalysisRun:
        chunks = json.loads(Path(workspace.chunks_path).read_text(encoding="utf-8"))
        self.visible_chunks.append(copy.deepcopy(chunks))
        self.calls.append(request.dimension)
        summaries: dict[str, Any] = {}
        snapshot: list[dict[str, Any]] = []
        registry: list[dict[str, Any]] = []
        citations: list[str] = []
        for rank, chunk in enumerate(chunks, start=1):
            paper_id = chunk["paper_id"]
            surname = str(chunk["authors"][0]).split()[-1]
            grounding_key = f"{surname}{chunk['year']}"
            chunk_id = chunk["chunk_id"]
            retrieval_ref = f"retrieval:{rank:04d}:{chunk_id}"
            citations.append(f"[{grounding_key}]")
            summaries[paper_id] = {
                "summary": f"Authoritative selected-only summary for {paper_id}.",
                "title": chunk["title"],
                "authors": ", ".join(chunk["authors"]),
                "year": chunk["year"],
                "extraction_status": "success",
                "generation_mode": "claude_haiku",
                "model": "offline-fixture-model",
                "fallback_reason": None,
                "error_type": None,
                "evidence_status": "usable",
                "paper_id": paper_id,
                "provenance_status": "available",
                "grounding_key": grounding_key,
                "source_chunk_ids": [chunk_id],
                "retrieval_refs": [retrieval_ref],
            }
            snapshot.append(
                {
                    "retrieval_ref": retrieval_ref,
                    "chunk_id": chunk_id,
                    "paper_id": paper_id,
                    "score": 1.0 - rank / 10,
                    "text_ref": f"chunk:{chunk_id}",
                    "char_offset": chunk["char_offset"],
                }
            )
            registry.append(
                {
                    "paper_id": paper_id,
                    "grounding_key": grounding_key,
                    "render_number": rank,
                }
            )
        result = {
            "topic": request.topic,
            "dimension": request.dimension,
            "top_k": request.top_k,
            "n_papers": len(chunks),
            "paper_summaries": summaries,
            "synthesis": "Selected local papers provide deterministic evidence "
            + " ".join(citations)
            + ".",
            "status": "success",
            "generation_mode": "claude_sonnet",
            "contract_compliant": True,
            "fallback_reason": None,
            "warnings": [],
            "citations_validated": True,
            "validation_failures": [],
            "observed_word_count": 30,
            "observed_sentence_count": 1,
            "observed_citations": citations,
            "unknown_citations": [],
            "citation_validation_details": {
                "sentences": [],
                "missing_terminal_citation_indexes": [],
            },
            "model_stages": {
                "extraction": {"status": "success", "papers_total": len(chunks)},
                "synthesis": {"status": "success", "api_completed": False},
            },
            "retrieval_snapshot": snapshot,
            "citation_registry": registry,
        }
        logical_key = AnalysisRun.compute_logical_run_key(
            request_id=request.request_id,
            software_commit=workspace.software_commit,
            haiku_model=workspace.haiku_model,
            sonnet_model=workspace.sonnet_model,
            prompt_hashes=workspace.prompt_hashes,
            client_policy_id=workspace.client_policy_id,
        )
        run = AnalysisRun.from_sprint2_result(
            result,
            corpus_id=request.corpus_id,
            index_id=request.index_id,
            software_commit=workspace.software_commit,
            started_at="2026-08-01T10:00:00Z",
            completed_at="2026-08-01T10:00:00Z",
            haiku_model=workspace.haiku_model,
            sonnet_model=workspace.sonnet_model,
            prompt_hashes=workspace.prompt_hashes,
            client_policy_id=workspace.client_policy_id,
            retrieval_policy_version=request.retrieval_policy_version,
            extraction_policy_version=request.extraction_policy_version,
            synthesis_policy_version=request.synthesis_policy_version,
            search_k=request.search_k,
            retrieval_snapshot=snapshot,
            run_id=f"{logical_key[:12]}-20260801T100000Z-fixture1",
        )
        workspace.persist(run)
        return run


def _service(
    source: _SourceFixture,
    selected: tuple[SelectedPaperIdentity, ...],
    derived_root: Path,
    indexes: _IndexLifecycleDouble,
    analyses: _AnalysisDouble,
    retained: list[AnalysisRun],
) -> ReviewGenerationService:
    fixed = FixedLocalReviewSourceAdapter(
        manifest_path=source.manifest_path,
        chunks_path=source.chunks_path,
        selected_papers=selected,
        derived_workspace_root=derived_root,
        existing_analysis_runs=retained,
        persist_analysis_run=retained.append,
    )
    return ReviewGenerationService(
        {"fixed_local": fixed, "arxiv": _ForbiddenArxivAdapter()},
        index_builder=indexes,
        analysis_executor=analyses,
    )


def test_unselected_paper_is_absent_end_to_end_and_index_identity_tracks_selection(
    tmp_path: Path,
) -> None:
    source = _source_fixture(tmp_path)
    indexes = _IndexLifecycleDouble()
    analyses = _AnalysisDouble()
    alpha_beta = (_identity("paper-alpha"), _identity("paper-beta"))
    retained_alpha_beta: list[AnalysisRun] = []
    service = _service(
        source,
        alpha_beta,
        tmp_path / "derived",
        indexes,
        analyses,
        retained_alpha_beta,
    )

    first = service.generate(_request(alpha_beta), client=object())
    repeated = service.generate(_request(tuple(reversed(alpha_beta))), client=object())

    assert isinstance(first, GenerateReviewResult)
    assert repeated.corpus_id == first.corpus_id
    assert repeated.index_id == first.index_id
    assert repeated.index_generation == first.index_generation
    assert repeated.dimension_outcomes[0].reused is True
    assert indexes.build_count == 1
    assert analyses.calls == ["Method"]
    assert all(
        {chunk["paper_id"] for chunk in received_chunks} == {"paper-alpha", "paper-beta"}
        for _manifest, received_chunks, _root in indexes.received
    )
    assert all(
        {chunk["paper_id"] for chunk in visible} == {"paper-alpha", "paper-beta"}
        for visible in analyses.visible_chunks
    )
    assert {record["paper_id"] for record in indexes.handles[first.index_id].metadata} == {
        "paper-alpha",
        "paper-beta",
    }

    payload = workspace_export_to_dict(first.workspace_export)
    assert {paper["paper_id"] for paper in first.workspace_export.corpus_manifest.papers} == {
        "paper-alpha",
        "paper-beta",
    }
    assert {paper["paper_id"] for paper in payload["paper_registry"]} == {
        "paper-alpha",
        "paper-beta",
    }
    assert {cell["paper_id"] for cell in payload["literature_matrix"]["cells"]} == {
        "paper-alpha",
        "paper-beta",
    }
    assert all(
        {record["paper_id"] for record in run.retrieval_snapshot}
        == {
            "paper-alpha",
            "paper-beta",
        }
        for run in first.analysis_runs
    )
    assert all(
        set(run.sprint2_result["paper_summaries"]) == {"paper-alpha", "paper-beta"}
        for run in first.analysis_runs
    )
    assert all(
        {record["paper_id"] for record in run.sprint2_result["citation_registry"]}
        == {"paper-alpha", "paper-beta"}
        for run in first.analysis_runs
    )
    assert render_literature_review(first.workspace_export) == first.literature_review
    for exported in (
        first.to_json(),
        json.dumps(payload, ensure_ascii=False, sort_keys=True),
        render_workspace_markdown(first.workspace_export),
        render_workspace_citations(first.workspace_export),
        render_workspace_bibtex(first.workspace_export),
        first.literature_review,
    ):
        assert "paper-gamma" not in exported
        assert "Gamma Excluded Study" not in exported
    assert first.request.selected_papers == alpha_beta
    assert GenerateReviewResult.from_json(first.to_json()) == first

    alpha_gamma = (_identity("paper-alpha"), _identity("paper-gamma"))
    changed = _service(
        source,
        alpha_gamma,
        tmp_path / "derived",
        indexes,
        analyses,
        [],
    ).generate(_request(alpha_gamma), client=object())
    assert changed.corpus_id != first.corpus_id
    assert changed.index_id != first.index_id
    assert changed.index_generation != first.index_generation
    assert indexes.build_count == 2

    config = IndexBuildConfig(
        provider=first.request.index_policy.provider,
        model=first.request.index_policy.model,
        revision=first.request.index_policy.revision,
        dimension=first.request.index_policy.dimension,
        normalized=first.request.index_policy.normalized,
        index_type=first.request.index_policy.index_type,
        metadata_schema_version=first.request.index_policy.metadata_schema_version,
    )
    full_index = IndexManifest.create(
        corpus=source.manifest,
        config=config,
        created_at=source.manifest.created_at,
        chunk_count=len(source.chunks),
        metadata_digest="7" * 64,
        index_sha256="8" * 64,
        metadata_sha256="9" * 64,
    )
    assert full_index.corpus_id == source.manifest.corpus_id
    assert full_index.index_id not in {first.index_id, changed.index_id}
    assert all(root.name == manifest.corpus_id for manifest, _chunks, root in indexes.received)


def test_file_existence_alone_cannot_establish_selected_artifact_reuse(tmp_path: Path) -> None:
    source = _source_fixture(tmp_path)
    selected = derive_selected_subcorpus(source.manifest, source.chunks, _selection(source))
    derived_root = tmp_path / "derived"
    final = derived_root / "corpora" / selected.manifest.corpus_id
    final.mkdir(parents=True)
    (final / "manifest.json").write_bytes(selected.manifest_bytes())
    (final / "chunks.json").write_text("[]\n", encoding="utf-8")

    with pytest.raises(DerivedCorpusConflictError):
        persist_selected_subcorpus(selected, derived_root)


def test_schema_versions_and_existing_unified_source_vocabulary_remain_unchanged() -> None:
    assert CORPUS_MANIFEST_SCHEMA_VERSION == 1
    assert ANALYSIS_RUN_SCHEMA_VERSION == 1
    assert WORKSPACE_SCHEMA_VERSION == 1
    assert {mode.value for mode in ReviewSourceMode} == {"fixed_local", "arxiv"}
