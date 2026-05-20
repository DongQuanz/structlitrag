"""
Unit tests for StructLitRAG Sprint 2 R1 - FAISS Indexing Module.

These tests validate the public behavior of ``src.retrieval.indexer`` without
using real Sprint 1 files, downloading sentence-transformer models, or calling
external services. The suite covers:
- loading and validating Sprint 1-style chunks,
- embedding flow with a mocked SentenceTransformer,
- FAISS IndexFlatIP construction,
- index/metadata save-load round trips,
- vector-to-metadata alignment required by the retriever,
- edge cases for invalid input and corrupted saved artifacts.
"""

import json

import faiss
import numpy as np
import pytest

from src.retrieval import indexer


def make_fake_chunks(n: int = 50) -> list[dict]:
    """Create fake Sprint 1 chunks without using external files."""
    return [
        {
            "chunk_id": f"paper_{i // 5}_chunk_{i:04d}",
            "paper_id": f"paper_{i // 5}",
            "title": f"Fake Paper {i // 5}",
            "authors": ["Alice Nguyen", "Bob Tran"],
            "year": 2025,
            "chunk_index": i % 5,
            "total_chunks": 5,
            "text": f"This is fake chunk text number {i} for testing FAISS indexing.",
            "token_count": 12,
            # Extra metadata from the real Sprint 1 chunks. The indexer should
            # preserve it in metadata.json while still removing only the text field.
            "char_offset": i * 1000,
        }
        for i in range(n)
    ]


def make_fake_embeddings(n: int = 50, dim: int = indexer.EMBEDDING_DIM) -> np.ndarray:
    """
    Create deterministic L2-normalized embeddings.

    Each row is a one-hot vector, so:
    - shape is (n, 384) by default,
    - dtype is float32,
    - norm of each vector is 1,
    - FAISS inner product search is deterministic when n <= dim.
    """
    embeddings = np.zeros((n, dim), dtype=np.float32)
    for i in range(n):
        embeddings[i, i % dim] = 1.0
    return embeddings


@pytest.fixture
def fake_chunks() -> list[dict]:
    return make_fake_chunks(50)


@pytest.fixture
def fake_embeddings() -> np.ndarray:
    return make_fake_embeddings(50)


def read_metadata(output_dir) -> list[dict]:
    metadata_path = output_dir / "metadata.json"
    return json.loads(metadata_path.read_text(encoding="utf-8"))


# -----------------------------------------------------------------------------
# load_chunks
# -----------------------------------------------------------------------------


def test_load_chunks_reads_json_file(tmp_path, fake_chunks):
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(
        json.dumps(fake_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    loaded_chunks = indexer.load_chunks(chunks_path)

    assert loaded_chunks == fake_chunks
    assert len(loaded_chunks) == 50
    assert loaded_chunks[0]["chunk_id"] == "paper_0_chunk_0000"
    assert loaded_chunks[0]["text"]


def test_load_chunks_raises_file_not_found_for_wrong_path(tmp_path):
    wrong_path = tmp_path / "missing_chunks.json"

    with pytest.raises(FileNotFoundError):
        indexer.load_chunks(wrong_path)


def test_load_chunks_raises_when_json_is_not_list(tmp_path):
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps({"not": "a list"}), encoding="utf-8")

    with pytest.raises(ValueError, match="must contain a list"):
        indexer.load_chunks(chunks_path)


def test_load_chunks_raises_when_json_is_empty_list(tmp_path):
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        indexer.load_chunks(chunks_path)


def test_load_chunks_raises_when_path_is_directory(tmp_path):
    with pytest.raises(ValueError, match="not a file"):
        indexer.load_chunks(tmp_path)


# -----------------------------------------------------------------------------
# validate_chunks
# -----------------------------------------------------------------------------


def test_validate_chunks_accepts_valid_sprint1_like_chunks(fake_chunks):
    indexer.validate_chunks(fake_chunks)


def test_validate_chunks_raises_for_non_dict_item(fake_chunks):
    bad_chunks = [dict(fake_chunks[0]), "not-a-dict"]

    with pytest.raises(ValueError, match="must be a dictionary"):
        indexer.validate_chunks(bad_chunks)


def test_validate_chunks_raises_for_missing_required_key(fake_chunks):
    bad_chunks = [dict(fake_chunks[0])]
    del bad_chunks[0]["text"]

    with pytest.raises(ValueError, match="missing required keys"):
        indexer.validate_chunks(bad_chunks)


def test_validate_chunks_raises_for_duplicate_chunk_id(fake_chunks):
    bad_chunks = [dict(fake_chunks[0]), dict(fake_chunks[1])]
    bad_chunks[1]["chunk_id"] = bad_chunks[0]["chunk_id"]

    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        indexer.validate_chunks(bad_chunks)


def test_validate_chunks_raises_for_empty_chunk_id(fake_chunks):
    bad_chunks = [dict(fake_chunks[0])]
    bad_chunks[0]["chunk_id"] = "   "

    with pytest.raises(ValueError, match="chunk_id must be a non-empty string"):
        indexer.validate_chunks(bad_chunks)


def test_validate_chunks_raises_for_empty_paper_id(fake_chunks):
    bad_chunks = [dict(fake_chunks[0])]
    bad_chunks[0]["paper_id"] = ""

    with pytest.raises(ValueError, match="paper_id must be a non-empty string"):
        indexer.validate_chunks(bad_chunks)


def test_validate_chunks_raises_for_empty_text(fake_chunks):
    bad_chunks = [dict(fake_chunks[0])]
    bad_chunks[0]["text"] = "   "

    with pytest.raises(ValueError, match="text must be a non-empty string"):
        indexer.validate_chunks(bad_chunks)


def test_validate_chunks_raises_for_invalid_token_count(fake_chunks):
    bad_chunks = [dict(fake_chunks[0])]
    bad_chunks[0]["token_count"] = 0

    with pytest.raises(ValueError, match="token_count must be a positive integer"):
        indexer.validate_chunks(bad_chunks)


# -----------------------------------------------------------------------------
# embed_chunks
# -----------------------------------------------------------------------------


def test_embed_chunks_uses_mocked_sentence_transformer_and_returns_expected_shape(
    monkeypatch,
    fake_chunks,
):
    calls = {}

    class FakeSentenceTransformer:
        def __init__(self, model_name):
            calls["model_name"] = model_name

        def encode(self, texts, **kwargs):
            calls["texts"] = texts
            calls["kwargs"] = kwargs

            # Return float64 on purpose. indexer.embed_chunks should convert it to float32.
            return make_fake_embeddings(len(texts)).astype(np.float64)

    monkeypatch.setattr(indexer, "SentenceTransformer", FakeSentenceTransformer)

    embeddings = indexer.embed_chunks(fake_chunks, batch_size=16)

    assert calls["model_name"] == indexer.MODEL_NAME
    assert calls["texts"] == [chunk["text"] for chunk in fake_chunks]
    assert calls["kwargs"]["batch_size"] == 16
    assert calls["kwargs"]["show_progress_bar"] is True
    assert calls["kwargs"]["convert_to_numpy"] is True
    assert calls["kwargs"]["normalize_embeddings"] is True

    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (50, indexer.EMBEDDING_DIM)
    assert embeddings.dtype == np.float32
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0)


def test_embed_chunks_passes_show_progress_bar_false(monkeypatch, fake_chunks):
    calls = {}

    class FakeSentenceTransformer:
        def __init__(self, model_name):
            calls["model_name"] = model_name

        def encode(self, texts, **kwargs):
            calls["kwargs"] = kwargs
            return make_fake_embeddings(len(texts))

    monkeypatch.setattr(indexer, "SentenceTransformer", FakeSentenceTransformer)

    indexer.embed_chunks(fake_chunks, show_progress_bar=False)

    assert calls["kwargs"]["show_progress_bar"] is False


def test_embed_chunks_raises_for_invalid_batch_size(fake_chunks):
    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        indexer.embed_chunks(fake_chunks, batch_size=0)


def test_embed_chunks_raises_when_model_returns_wrong_count(monkeypatch, fake_chunks):
    class FakeSentenceTransformer:
        def __init__(self, model_name):
            self.model_name = model_name

        def encode(self, texts, **kwargs):
            return make_fake_embeddings(len(texts) - 1)

    monkeypatch.setattr(indexer, "SentenceTransformer", FakeSentenceTransformer)

    with pytest.raises(ValueError, match="Embedding count mismatch"):
        indexer.embed_chunks(fake_chunks)


def test_embed_chunks_raises_when_model_returns_wrong_dimension(monkeypatch, fake_chunks):
    class FakeSentenceTransformer:
        def __init__(self, model_name):
            self.model_name = model_name

        def encode(self, texts, **kwargs):
            return make_fake_embeddings(len(texts), dim=indexer.EMBEDDING_DIM - 1)

    monkeypatch.setattr(indexer, "SentenceTransformer", FakeSentenceTransformer)

    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        indexer.embed_chunks(fake_chunks)


# -----------------------------------------------------------------------------
# build_index
# -----------------------------------------------------------------------------


def test_build_index_creates_faiss_index_flat_ip(fake_embeddings):
    faiss_index = indexer.build_index(fake_embeddings)

    assert isinstance(faiss_index, faiss.IndexFlatIP)
    assert faiss_index.ntotal == 50
    assert faiss_index.d == indexer.EMBEDDING_DIM


def test_build_index_accepts_float64_and_converts_internally():
    embeddings = make_fake_embeddings(5).astype(np.float64)

    faiss_index = indexer.build_index(embeddings)

    assert faiss_index.ntotal == 5
    assert faiss_index.d == indexer.EMBEDDING_DIM


def test_build_index_raises_for_empty_embeddings():
    embeddings = np.empty((0, indexer.EMBEDDING_DIM), dtype=np.float32)

    with pytest.raises(ValueError, match="empty embeddings"):
        indexer.build_index(embeddings)


def test_build_index_raises_for_wrong_dimension():
    embeddings = np.random.rand(5, 128).astype(np.float32)

    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        indexer.build_index(embeddings)


def test_build_index_raises_for_1d_array():
    embeddings = np.random.rand(indexer.EMBEDDING_DIM).astype(np.float32)

    with pytest.raises(ValueError, match="2D array"):
        indexer.build_index(embeddings)


# -----------------------------------------------------------------------------
# save_index and load_index
# -----------------------------------------------------------------------------


def test_save_index_creates_output_files_and_metadata_without_text(
    tmp_path,
    fake_chunks,
    fake_embeddings,
):
    faiss_index = indexer.build_index(fake_embeddings)

    output_dir = tmp_path / "index"
    indexer.save_index(faiss_index, fake_chunks, output_dir)

    assert (output_dir / "index.faiss").is_file()
    assert (output_dir / "metadata.json").is_file()
    assert not (output_dir / "index.faiss.tmp").exists()
    assert not (output_dir / "metadata.json.tmp").exists()

    metadata = read_metadata(output_dir)

    assert isinstance(metadata, list)
    assert len(metadata) == 50

    for original_chunk, metadata_item in zip(fake_chunks, metadata):
        assert "text" not in metadata_item
        assert metadata_item["chunk_id"] == original_chunk["chunk_id"]
        assert metadata_item["paper_id"] == original_chunk["paper_id"]
        assert metadata_item["title"] == original_chunk["title"]
        assert metadata_item["authors"] == original_chunk["authors"]
        assert metadata_item["year"] == original_chunk["year"]
        assert metadata_item["chunk_index"] == original_chunk["chunk_index"]
        assert metadata_item["total_chunks"] == original_chunk["total_chunks"]
        assert metadata_item["token_count"] == original_chunk["token_count"]
        assert metadata_item["char_offset"] == original_chunk["char_offset"]


def test_save_index_raises_when_index_and_chunks_count_mismatch(
    tmp_path,
    fake_chunks,
):
    embeddings = make_fake_embeddings(10)
    faiss_index = indexer.build_index(embeddings)

    with pytest.raises(ValueError, match="does not match"):
        indexer.save_index(faiss_index, fake_chunks, tmp_path / "index")


def test_load_index_round_trip_is_consistent(tmp_path, fake_chunks, fake_embeddings):
    output_dir = tmp_path / "index"

    original_index = indexer.build_index(fake_embeddings)
    indexer.save_index(original_index, fake_chunks, output_dir)

    loaded_index, loaded_metadata = indexer.load_index(output_dir)

    assert isinstance(loaded_index, faiss.IndexFlatIP)
    assert loaded_index.ntotal == original_index.ntotal
    assert loaded_index.d == original_index.d

    assert len(loaded_metadata) == len(fake_chunks)
    assert loaded_metadata[0]["chunk_id"] == fake_chunks[0]["chunk_id"]
    assert loaded_metadata[-1]["chunk_id"] == fake_chunks[-1]["chunk_id"]
    assert all("text" not in item for item in loaded_metadata)

    query_vector = fake_embeddings[7:8]
    scores, indices = loaded_index.search(query_vector, k=1)

    assert indices.shape == (1, 1)
    assert scores.shape == (1, 1)
    assert indices[0][0] == 7
    assert scores[0][0] == pytest.approx(1.0)


def test_save_and_load_preserve_vector_metadata_alignment(
    tmp_path,
    fake_chunks,
    fake_embeddings,
):
    output_dir = tmp_path / "index"

    faiss_index = indexer.build_index(fake_embeddings)
    indexer.save_index(faiss_index, fake_chunks, output_dir)

    loaded_index, loaded_metadata = indexer.load_index(output_dir)

    for expected_idx in [0, 10, 25, 49]:
        query_vector = fake_embeddings[expected_idx : expected_idx + 1]
        _, indices = loaded_index.search(query_vector, k=1)

        actual_idx = int(indices[0][0])

        assert actual_idx == expected_idx
        assert loaded_metadata[actual_idx]["chunk_id"] == fake_chunks[expected_idx]["chunk_id"]


def test_load_index_raises_when_index_file_is_missing(tmp_path):
    output_dir = tmp_path / "index"
    output_dir.mkdir()
    (output_dir / "metadata.json").write_text("[]", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="FAISS index file not found"):
        indexer.load_index(output_dir)


def test_load_index_raises_when_metadata_file_is_missing(tmp_path, fake_embeddings):
    output_dir = tmp_path / "index"
    output_dir.mkdir()
    faiss.write_index(indexer.build_index(fake_embeddings), str(output_dir / "index.faiss"))

    with pytest.raises(FileNotFoundError, match="Metadata file not found"):
        indexer.load_index(output_dir)


def test_load_index_raises_when_metadata_is_not_list(tmp_path, fake_chunks, fake_embeddings):
    output_dir = tmp_path / "index"
    faiss_index = indexer.build_index(fake_embeddings)
    indexer.save_index(faiss_index, fake_chunks, output_dir)

    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps({"not": "a list"}), encoding="utf-8")

    with pytest.raises(ValueError, match="must contain a list"):
        indexer.load_index(output_dir)


def test_load_index_raises_when_metadata_count_mismatch(
    tmp_path,
    fake_chunks,
    fake_embeddings,
):
    output_dir = tmp_path / "index"

    faiss_index = indexer.build_index(fake_embeddings)
    indexer.save_index(faiss_index, fake_chunks, output_dir)

    metadata_path = output_dir / "metadata.json"
    metadata = read_metadata(output_dir)
    metadata_path.write_text(json.dumps(metadata[:-1]), encoding="utf-8")

    with pytest.raises(ValueError, match="mismatch"):
        indexer.load_index(output_dir)
