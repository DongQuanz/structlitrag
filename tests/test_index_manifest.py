"""Offline contract tests for normative corpus and index manifests."""

import json

import pytest

from src.application.index_manifest import (
    INDEX_MANIFEST_SCHEMA_VERSION,
    IndexBuildConfig,
    IndexManifest,
    build_corpus_manifest,
    load_corpus_manifest,
    load_index_manifest,
    persist_corpus_manifest,
    persist_index_manifest,
    validate_corpus_manifest,
)
from src.application.models import canonical_records_digest


def make_chunks() -> list[dict]:
    return [
        {
            "chunk_id": "paper-1-chunk-0",
            "paper_id": "paper-1",
            "title": "Stable title",
            "authors": ["Author One"],
            "year": 2024,
            "chunk_index": 0,
            "total_chunks": 2,
            "text": "First deterministic chunk.",
            "token_count": 4,
        },
        {
            "chunk_id": "paper-1-chunk-1",
            "paper_id": "paper-1",
            "title": "Stable title",
            "authors": ["Author One"],
            "year": 2024,
            "chunk_index": 1,
            "total_chunks": 2,
            "text": "Second deterministic chunk.",
            "token_count": 4,
        },
    ]


def make_papers(content_digest: str = "a" * 64) -> list[dict]:
    return [
        {
            "paper_id": "paper-1",
            "source": "arxiv",
            "source_version": "v1",
            "title": "Stable title",
            "authors": ["Author One"],
            "year": 2024,
            "acquisition_url": "https://arxiv.org/abs/paper-1",
            "license_when_known": None,
            "rights_status": "review-required",
            "pdf_sha256_when_local": "b" * 64,
            "content_sha256": content_digest,
        }
    ]


def make_corpus(*, content_digest: str = "a" * 64, created_at: str = "2026-01-01T00:00:00Z"):
    chunks = make_chunks()
    return build_corpus_manifest(
        name="test-corpus",
        created_at=created_at,
        papers=make_papers(content_digest),
        parser={"implementation_version": "parser-v1", "config": {"layout": "academic"}},
        chunking={
            "implementation_version": "chunker-v1",
            "tokenizer_id": "cl100k_base",
            "chunk_size": 512,
            "overlap": 64,
        },
        chunks=chunks,
        redistribution_policy="local-only",
    )


def make_config() -> IndexBuildConfig:
    return IndexBuildConfig(
        provider="sentence-transformers",
        model="all-MiniLM-L6-v2",
        revision="UNPINNED",
        dimension=384,
        normalized=True,
        index_type="IndexFlatIP",
        metadata_schema_version=1,
    )


def build_corpus_for_records(
    papers: list[dict],
    chunks: list[dict],
    *,
    name: str = "record-test-corpus",
    created_at: str = "2026-01-01T00:00:00Z",
):
    return build_corpus_manifest(
        name=name,
        created_at=created_at,
        papers=papers,
        parser={"implementation_version": "parser-v1", "config": {}},
        chunking={
            "implementation_version": "chunker-v1",
            "tokenizer_id": "cl100k_base",
            "chunk_size": 512,
            "overlap": 64,
        },
        chunks=chunks,
        redistribution_policy="local-only",
    )


def test_corpus_fingerprint_is_stable_under_record_order_and_created_at():
    chunks = make_chunks()
    first = make_corpus(created_at="2026-01-01T00:00:00Z")
    second = build_corpus_manifest(
        name="renamed display label",
        created_at="2026-02-02T00:00:00Z",
        papers=make_papers(),
        parser={"config": {"layout": "academic"}, "implementation_version": "parser-v1"},
        chunking={
            "overlap": 64,
            "chunk_size": 512,
            "tokenizer_id": "cl100k_base",
            "implementation_version": "chunker-v1",
        },
        chunks=list(reversed(chunks)),
        redistribution_policy="local-only",
    )

    assert first.corpus_id == second.corpus_id
    assert first.chunks_digest == second.chunks_digest
    assert first.chunks_digest == canonical_records_digest(chunks, "chunk_id")


def test_corpus_manifest_requires_complete_policy_records():
    papers = make_papers()
    del papers[0]["rights_status"]

    with pytest.raises(ValueError, match="policy fields"):
        build_corpus_manifest(
            name="invalid",
            created_at="2026-01-01T00:00:00Z",
            papers=papers,
            parser={"implementation_version": "parser-v1", "config": {}},
            chunking={
                "implementation_version": "chunker-v1",
                "tokenizer_id": "cl100k_base",
                "chunk_size": 512,
                "overlap": 64,
            },
            chunks=make_chunks(),
            redistribution_policy="local-only",
        )


def test_corpus_manifest_construction_rejects_missing_chunk_schema_field():
    chunks = make_chunks()
    del chunks[0]["title"]

    with pytest.raises(ValueError, match="missing required keys.*title"):
        build_corpus_manifest(
            name="invalid-chunks",
            created_at="2026-01-01T00:00:00Z",
            papers=make_papers(),
            parser={"implementation_version": "parser-v1", "config": {}},
            chunking={
                "implementation_version": "chunker-v1",
                "tokenizer_id": "cl100k_base",
                "chunk_size": 512,
                "overlap": 64,
            },
            chunks=chunks,
            redistribution_policy="local-only",
        )


def test_corpus_manifest_rejects_chunk_title_mismatch():
    manifest = make_corpus()
    chunks = make_chunks()
    chunks[0]["title"] = "Different title"

    with pytest.raises(ValueError, match=r"chunks\[0\]\.title does not match"):
        validate_corpus_manifest(manifest, chunks)


def test_corpus_manifest_rejects_chunk_authors_mismatch():
    manifest = make_corpus()
    chunks = make_chunks()
    chunks[0]["authors"] = ["Different Author"]

    with pytest.raises(ValueError, match=r"chunks\[0\]\.authors does not match"):
        validate_corpus_manifest(manifest, chunks)


def test_corpus_manifest_rejects_chunk_year_mismatch():
    manifest = make_corpus()
    chunks = make_chunks()
    chunks[0]["year"] = 2025

    with pytest.raises(ValueError, match=r"chunks\[0\]\.year does not match"):
        validate_corpus_manifest(manifest, chunks)


def test_corpus_manifest_validation_rejects_duplicate_id_with_different_versions():
    manifest = make_corpus()
    duplicate = dict(manifest.papers[0])
    duplicate["source_version"] = "v2"
    object.__setattr__(manifest, "papers", (manifest.papers[0], duplicate))

    with pytest.raises(ValueError, match="duplicate corpus paper_id 'paper-1'"):
        validate_corpus_manifest(manifest, make_chunks())


def test_corpus_manifest_construction_rejects_duplicate_id_with_different_metadata():
    first_paper = make_papers()[0]
    second_paper = dict(first_paper)
    second_paper["title"] = "Different title"
    second_paper["content_sha256"] = "c" * 64

    with pytest.raises(ValueError, match="duplicate corpus paper_id 'paper-1'"):
        build_corpus_for_records([first_paper, second_paper], make_chunks())


def test_corpus_manifest_construction_rejects_exact_duplicate_paper_records():
    first_paper = make_papers()[0]

    with pytest.raises(ValueError, match="duplicate corpus paper_id 'paper-1'"):
        build_corpus_for_records([first_paper, dict(first_paper)], make_chunks())


def test_corpus_manifest_rejects_ambiguous_paper_alias_collision():
    first_paper = make_papers()[0]
    first_paper["paper_id"] = "paper"
    second_paper = dict(first_paper)
    second_paper.update(
        {
            "paper_id": "paperv1",
            "source_version": "v2",
            "content_sha256": "c" * 64,
        }
    )
    chunks = [
        {
            **make_chunks()[0],
            "chunk_id": "paper-chunk-0",
            "paper_id": "paper",
            "total_chunks": 1,
        },
        {
            **make_chunks()[0],
            "chunk_id": "paperv1v2-chunk-0",
            "paper_id": "paperv1v2",
            "total_chunks": 1,
        },
    ]

    with pytest.raises(ValueError, match="ambiguous corpus paper alias 'paperv1'"):
        build_corpus_manifest(
            name="ambiguous-aliases",
            created_at="2026-01-01T00:00:00Z",
            papers=[first_paper, second_paper],
            parser={"implementation_version": "parser-v1", "config": {}},
            chunking={
                "implementation_version": "chunker-v1",
                "tokenizer_id": "cl100k_base",
                "chunk_size": 512,
                "overlap": 64,
            },
            chunks=chunks,
            redistribution_policy="local-only",
        )


def test_corpus_manifest_accepts_unique_versioned_paper_alias():
    chunks = make_chunks()
    for chunk in chunks:
        chunk["paper_id"] = "paper-1v1"

    manifest = build_corpus_manifest(
        name="versioned-alias",
        created_at="2026-01-01T00:00:00Z",
        papers=make_papers(),
        parser={"implementation_version": "parser-v1", "config": {}},
        chunking={
            "implementation_version": "chunker-v1",
            "tokenizer_id": "cl100k_base",
            "chunk_size": 512,
            "overlap": 64,
        },
        chunks=chunks,
        redistribution_policy="local-only",
    )

    validate_corpus_manifest(manifest, list(reversed(chunks)))


def test_valid_multi_paper_identity_is_invariant_to_record_order():
    first_paper = make_papers()[0]
    second_paper = {
        **first_paper,
        "paper_id": "paper-2",
        "source_version": "v2",
        "title": "Second stable title",
        "authors": ["Author Two"],
        "year": 2023,
        "acquisition_url": "https://arxiv.org/abs/paper-2",
        "pdf_sha256_when_local": "d" * 64,
        "content_sha256": "c" * 64,
    }
    chunks = [
        {
            **make_chunks()[0],
            "chunk_id": "paper-1v1-chunk-0",
            "paper_id": "paper-1v1",
            "total_chunks": 1,
        },
        {
            **make_chunks()[0],
            "chunk_id": "paper-2v2-chunk-0",
            "paper_id": "paper-2v2",
            "title": second_paper["title"],
            "authors": second_paper["authors"],
            "year": second_paper["year"],
            "total_chunks": 1,
        },
    ]

    first = build_corpus_for_records([first_paper, second_paper], chunks)
    second = build_corpus_for_records(
        [second_paper, first_paper],
        list(reversed(chunks)),
        name="reordered-record-test-corpus",
        created_at="2026-02-02T00:00:00Z",
    )

    assert first.corpus_id == second.corpus_id
    assert first.chunks_digest == second.chunks_digest
    validate_corpus_manifest(first, list(reversed(chunks)))
    validate_corpus_manifest(second, chunks)


def test_corpus_manifest_rejects_changed_chunks():
    manifest = make_corpus()
    chunks = make_chunks()
    chunks[0]["text"] = "Changed content."

    with pytest.raises(ValueError, match="chunks_digest"):
        validate_corpus_manifest(manifest, chunks)


def test_corpus_manifest_atomic_persistence_round_trip(tmp_path):
    manifest = make_corpus()
    chunks = make_chunks()
    path = tmp_path / "corpus.json"

    persist_corpus_manifest(manifest, path, chunks=chunks)

    assert load_corpus_manifest(path) == manifest
    assert not list(tmp_path.glob("*.tmp"))


def test_corpus_manifest_persistence_uses_canonical_lf_bytes(tmp_path):
    manifest = make_corpus()
    chunks = make_chunks()
    path = tmp_path / "corpus.json"

    persist_corpus_manifest(manifest, path, chunks=chunks)

    assert path.read_bytes() == (manifest.to_json() + "\n").encode("utf-8")
    assert b"\r\n" not in path.read_bytes()


def test_corpus_manifest_persistence_revalidates_chunks(tmp_path):
    manifest = make_corpus()
    chunks = make_chunks()
    chunks[0]["authors"] = ["Different Author"]
    path = tmp_path / "corpus.json"

    with pytest.raises(ValueError, match=r"chunks\[0\]\.authors does not match"):
        persist_corpus_manifest(manifest, path, chunks=chunks)

    assert not path.exists()


def test_index_manifest_contains_normative_compatibility_fields(tmp_path):
    corpus = make_corpus()
    config = make_config()
    manifest = IndexManifest.create(
        corpus=corpus,
        config=config,
        created_at="2026-01-01T00:00:00Z",
        chunk_count=2,
        metadata_digest="c" * 64,
        index_sha256="d" * 64,
        metadata_sha256="e" * 64,
    )
    path = tmp_path / "manifest.json"
    persist_index_manifest(manifest, path)
    loaded = load_index_manifest(path)

    assert loaded == manifest
    assert loaded.schema_version == INDEX_MANIFEST_SCHEMA_VERSION
    assert loaded.corpus_id == corpus.corpus_id
    assert loaded.chunks_digest == corpus.chunks_digest
    assert loaded.chunk_count == 2
    assert loaded.embedding == config.embedding
    assert loaded.index == config.index
    assert loaded.artifacts == {
        "index_sha256": "d" * 64,
        "metadata_sha256": "e" * 64,
    }


def test_index_manifest_rejects_identity_tampering():
    manifest = IndexManifest.create(
        corpus=make_corpus(),
        config=make_config(),
        created_at="2026-01-01T00:00:00Z",
        chunk_count=2,
        metadata_digest="c" * 64,
        index_sha256="d" * 64,
        metadata_sha256="e" * 64,
    )
    value = manifest.to_dict()
    value["embedding"]["model"] = "different-model"

    with pytest.raises(ValueError, match="normative index identity"):
        IndexManifest.from_dict(value)


def test_index_manifest_rejects_unknown_or_missing_fields():
    manifest = IndexManifest.create(
        corpus=make_corpus(),
        config=make_config(),
        created_at="2026-01-01T00:00:00Z",
        chunk_count=2,
        metadata_digest="c" * 64,
        index_sha256="d" * 64,
        metadata_sha256="e" * 64,
    )
    value = json.loads(manifest.to_json())
    del value["artifacts"]

    with pytest.raises(ValueError, match="missing fields"):
        IndexManifest.from_dict(value)


def test_index_manifest_rejects_absolute_runtime_paths():
    with pytest.raises(ValueError, match="absolute paths"):
        IndexManifest.create(
            corpus=make_corpus(),
            config=make_config(),
            created_at="2026-01-01T00:00:00Z",
            chunk_count=2,
            metadata_digest="c" * 64,
            index_sha256="d" * 64,
            metadata_sha256="e" * 64,
            extensions={"index_location": "/home/example/data/index"},
        )
