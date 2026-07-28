"""Offline lifecycle tests for manifest-validated FAISS generations."""

import json

import numpy as np
import pytest

from src.application import index_service
from src.application.index_manifest import IndexBuildConfig, build_corpus_manifest
from src.application.index_service import (
    ACTIVE_REFERENCE_FILE,
    GENERATIONS_DIRECTORY,
    METADATA_FILE,
    IndexLifecycleState,
    build_or_load_index,
    inspect_index,
)


def make_chunks() -> list[dict]:
    return [
        {
            "chunk_id": f"paper-1-chunk-{index}",
            "paper_id": "paper-1",
            "title": "Test paper",
            "authors": ["Author One"],
            "year": 2024,
            "chunk_index": index,
            "total_chunks": 2,
            "text": f"Deterministic chunk {index}.",
            "token_count": 4,
        }
        for index in range(2)
    ]


def make_corpus(content_digest: str = "a" * 64):
    return build_corpus_manifest(
        name="test-corpus",
        created_at="2026-01-01T00:00:00Z",
        papers=[
            {
                "paper_id": "paper-1",
                "source": "arxiv",
                "source_version": "v1",
                "title": "Test paper",
                "authors": ["Author One"],
                "year": 2024,
                "acquisition_url": "https://arxiv.org/abs/paper-1",
                "license_when_known": None,
                "rights_status": "review-required",
                "pdf_sha256_when_local": "b" * 64,
                "content_sha256": content_digest,
            }
        ],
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


def make_config(
    *,
    model: str = "test-model",
    dimension: int = 4,
) -> IndexBuildConfig:
    return IndexBuildConfig(
        provider="test-provider",
        model=model,
        revision="test-revision",
        dimension=dimension,
        normalized=True,
        index_type="IndexFlatIP",
        metadata_schema_version=1,
    )


def deterministic_embedder(chunks, dimension: int = 4):
    embeddings = np.zeros((len(chunks), dimension), dtype=np.float32)
    for row in range(len(chunks)):
        embeddings[row, row % dimension] = 1.0
    return embeddings


def test_missing_state_has_build_action(tmp_path):
    inspection = inspect_index(
        corpus_manifest=make_corpus(),
        chunks=make_chunks(),
        index_root=tmp_path,
        config=make_config(),
    )

    assert inspection.handle is None
    assert inspection.status.state is IndexLifecycleState.MISSING
    assert inspection.status.safe_action == "build"


def test_invalid_corpus_chunk_consistency_precedes_embedding_and_artifacts(tmp_path):
    chunks = make_chunks()
    chunks[0]["title"] = "Different title"
    embed_calls = 0

    def counting_embedder(items):
        nonlocal embed_calls
        embed_calls += 1
        return deterministic_embedder(items)

    with pytest.raises(ValueError, match=r"chunks\[0\]\.title does not match"):
        build_or_load_index(
            corpus_manifest=make_corpus(),
            chunks=chunks,
            index_root=tmp_path,
            config=make_config(),
            embedder=counting_embedder,
        )

    assert embed_calls == 0
    assert list(tmp_path.iterdir()) == []


def test_compatible_reuse_does_not_embed_again(tmp_path):
    calls = 0

    def counting_embedder(chunks):
        nonlocal calls
        calls += 1
        return deterministic_embedder(chunks)

    first = build_or_load_index(
        corpus_manifest=make_corpus(),
        chunks=make_chunks(),
        index_root=tmp_path,
        config=make_config(),
        embedder=counting_embedder,
        created_at="2026-01-01T00:00:00Z",
    )
    second = build_or_load_index(
        corpus_manifest=make_corpus(),
        chunks=make_chunks(),
        index_root=tmp_path,
        config=make_config(),
        embedder=lambda chunks: pytest.fail("compatible reuse must not embed"),
    )

    assert calls == 1
    assert second is first
    assert second.status.state is IndexLifecycleState.COMPATIBLE


def test_compatible_reuse_is_stable_when_chunk_record_order_changes(tmp_path):
    chunks = make_chunks()
    first = build_or_load_index(
        corpus_manifest=make_corpus(),
        chunks=chunks,
        index_root=tmp_path,
        config=make_config(),
        embedder=deterministic_embedder,
    )

    second = build_or_load_index(
        corpus_manifest=make_corpus(),
        chunks=list(reversed(chunks)),
        index_root=tmp_path,
        config=make_config(),
        embedder=lambda items: pytest.fail("record order must not force embedding"),
    )

    assert second is first


@pytest.mark.parametrize(
    ("corpus", "config", "expected_reason"),
    [
        (make_corpus("c" * 64), make_config(), "corpus_id_mismatch"),
        (make_corpus(), make_config(model="different-model"), "embedding_mismatch"),
        (make_corpus(), make_config(dimension=5), "embedding_mismatch"),
    ],
)
def test_corpus_model_and_dimension_mismatch_are_stale(
    tmp_path,
    corpus,
    config,
    expected_reason,
):
    build_or_load_index(
        corpus_manifest=make_corpus(),
        chunks=make_chunks(),
        index_root=tmp_path,
        config=make_config(),
        embedder=deterministic_embedder,
    )

    inspection = inspect_index(
        corpus_manifest=corpus,
        chunks=make_chunks(),
        index_root=tmp_path,
        config=config,
    )

    assert inspection.handle is None
    assert inspection.status.state is IndexLifecycleState.STALE
    assert inspection.status.safe_action == "rebuild"
    assert inspection.status.reason == expected_reason


def test_corrupt_metadata_is_not_reused(tmp_path):
    handle = build_or_load_index(
        corpus_manifest=make_corpus(),
        chunks=make_chunks(),
        index_root=tmp_path,
        config=make_config(),
        embedder=deterministic_embedder,
    )
    metadata_path = tmp_path / GENERATIONS_DIRECTORY / handle.generation / METADATA_FILE
    metadata_path.write_text("[]\n", encoding="utf-8")

    inspection = inspect_index(
        corpus_manifest=make_corpus(),
        chunks=make_chunks(),
        index_root=tmp_path,
        config=make_config(),
    )

    assert inspection.handle is None
    assert inspection.status.state is IndexLifecycleState.CORRUPT
    assert inspection.status.safe_action == "rebuild"


def test_invalid_active_reference_is_corrupt_even_if_legacy_files_exist(tmp_path):
    (tmp_path / "index.faiss").write_bytes(b"legacy")
    (tmp_path / "metadata.json").write_text("[]", encoding="utf-8")
    (tmp_path / ACTIVE_REFERENCE_FILE).write_text("{broken", encoding="utf-8")

    inspection = inspect_index(
        corpus_manifest=make_corpus(),
        chunks=make_chunks(),
        index_root=tmp_path,
        config=make_config(),
    )

    assert inspection.status.state is IndexLifecycleState.CORRUPT
    assert inspection.handle is None


def test_rebuild_switches_generation_without_mutating_active_handle(tmp_path):
    original = build_or_load_index(
        corpus_manifest=make_corpus(),
        chunks=make_chunks(),
        index_root=tmp_path,
        config=make_config(),
        embedder=deterministic_embedder,
    )
    original_index_id = original.manifest.index_id
    original_generation = original.generation

    replacement = build_or_load_index(
        corpus_manifest=make_corpus("c" * 64),
        chunks=make_chunks(),
        index_root=tmp_path,
        config=make_config(),
        embedder=deterministic_embedder,
    )

    assert replacement.generation != original_generation
    assert replacement.manifest.index_id != original_index_id
    assert original.manifest.index_id == original_index_id
    assert original.generation == original_generation
    assert original.faiss_index.ntotal == 2
    assert (tmp_path / GENERATIONS_DIRECTORY / original_generation).is_dir()
    with pytest.raises(TypeError):
        original.metadata[0]["year"] = 2025


def test_manifest_failure_never_switches_active_reference(tmp_path, monkeypatch):
    original = build_or_load_index(
        corpus_manifest=make_corpus(),
        chunks=make_chunks(),
        index_root=tmp_path,
        config=make_config(),
        embedder=deterministic_embedder,
    )
    active_path = tmp_path / ACTIVE_REFERENCE_FILE
    original_reference = active_path.read_text(encoding="utf-8")

    def fail_manifest_write(*args, **kwargs):
        raise OSError("simulated manifest persistence failure")

    monkeypatch.setattr(index_service, "persist_index_manifest", fail_manifest_write)

    with pytest.raises(OSError, match="simulated"):
        build_or_load_index(
            corpus_manifest=make_corpus("c" * 64),
            chunks=make_chunks(),
            index_root=tmp_path,
            config=make_config(),
            embedder=deterministic_embedder,
        )

    assert active_path.read_text(encoding="utf-8") == original_reference
    active = json.loads(original_reference)
    assert active["generation"] == original.generation
    assert not [
        path
        for path in (tmp_path / GENERATIONS_DIRECTORY).iterdir()
        if path.name.startswith(".build-")
    ]


def test_active_reference_failure_preserves_previous_generation(tmp_path, monkeypatch):
    original = build_or_load_index(
        corpus_manifest=make_corpus(),
        chunks=make_chunks(),
        index_root=tmp_path,
        config=make_config(),
        embedder=deterministic_embedder,
    )
    active_path = tmp_path / ACTIVE_REFERENCE_FILE
    original_reference = active_path.read_text(encoding="utf-8")

    def fail_active_write(*args, **kwargs):
        raise OSError("simulated active-reference failure")

    monkeypatch.setattr(index_service, "_atomic_json_write", fail_active_write)

    with pytest.raises(OSError, match="active-reference"):
        build_or_load_index(
            corpus_manifest=make_corpus("c" * 64),
            chunks=make_chunks(),
            index_root=tmp_path,
            config=make_config(),
            embedder=deterministic_embedder,
        )

    assert active_path.read_text(encoding="utf-8") == original_reference
    active = json.loads(original_reference)
    assert active["generation"] == original.generation


def test_handle_export_excludes_absolute_paths_and_runtime_objects(tmp_path):
    handle = build_or_load_index(
        corpus_manifest=make_corpus(),
        chunks=make_chunks(),
        index_root=tmp_path,
        config=make_config(),
        embedder=deterministic_embedder,
    )

    exported = handle.to_dict()
    serialized = json.dumps(exported)

    assert str(tmp_path) not in serialized
    assert "faiss_index" not in serialized
    assert exported["generation"] == handle.generation


def test_declared_normalization_is_verified_before_persistence(tmp_path):
    def unnormalized_embedder(chunks):
        return np.full((len(chunks), 4), 2.0, dtype=np.float32)

    with pytest.raises(ValueError, match="not L2-normalized"):
        build_or_load_index(
            corpus_manifest=make_corpus(),
            chunks=make_chunks(),
            index_root=tmp_path,
            config=make_config(),
            embedder=unnormalized_embedder,
        )

    assert not (tmp_path / ACTIVE_REFERENCE_FILE).exists()
