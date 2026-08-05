"""
FAISS indexing module for StructLitRAG.

Responsibilities:
- Load validated chunks from data/chunks/chunks.json.
- Embed chunk texts using all-MiniLM-L6-v2.
- Build a FAISS IndexFlatIP index.
- Save index.faiss and metadata.json to disk.
- Load index and metadata back for retrieval modules.

Input:
    data/chunks/chunks.json

Output:
    data/index/index.faiss
    data/index/metadata.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.chunk_schema import (
    REQUIRED_CHUNK_KEYS as REQUIRED_CHUNK_KEYS,
)
from src.chunk_schema import (
    validate_chunks as validate_chunks,
)

MODEL_NAME = "all-MiniLM-L6-v2"
MODEL_PROVIDER = "sentence-transformers"
MODEL_REVISION = "UNPINNED"
EMBEDDING_DIM = 384
NORMALIZE_EMBEDDINGS = True
INDEX_TYPE = "IndexFlatIP"
METADATA_SCHEMA_VERSION = 1

DEFAULT_CHUNKS_PATH = "data/chunks/chunks.json"
DEFAULT_INDEX_DIR = "data/index"

logger = logging.getLogger(__name__)


def load_chunks(chunks_path: str | Path) -> list[dict[str, Any]]:
    """
    Load validated chunks for indexing.

    Args:
        chunks_path: Path to chunks.json.

    Returns:
        A list of chunk dictionaries.

    Raises:
        FileNotFoundError: If chunks_path does not exist.
        ValueError: If the JSON structure is invalid.
    """
    path = Path(chunks_path)

    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Chunks path is not a file: {path}")

    with path.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list):
        raise ValueError("chunks.json must contain a list of chunk dictionaries.")

    if not chunks:
        raise ValueError("chunks.json is empty. Run ingestion before building the index.")

    return chunks


def embed_chunks(
    chunks: list[dict[str, Any]],
    batch_size: int = 32,
    show_progress_bar: bool = True,
) -> np.ndarray:
    """
    Embed all chunk texts using all-MiniLM-L6-v2.

    Args:
        chunks: List of validated chunk dictionaries.
        batch_size: Batch size for sentence-transformers encoding.
        show_progress_bar: Whether to show the embedding progress bar.

    Returns:
        A float32 numpy array of shape (N, 384), L2-normalized.
    """
    validate_chunks(chunks)

    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    texts = [chunk["text"] for chunk in chunks]

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        convert_to_numpy=True,
        normalize_embeddings=NORMALIZE_EMBEDDINGS,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError(f"Embeddings must be a 2D array. Got shape: {embeddings.shape}")

    if embeddings.shape[0] != len(chunks):
        raise ValueError(
            f"Embedding count mismatch: got {embeddings.shape[0]}, expected {len(chunks)}."
        )

    if embeddings.shape[1] != EMBEDDING_DIM:
        raise ValueError(
            f"Embedding dimension mismatch: got {embeddings.shape[1]}, "
            f"expected {EMBEDDING_DIM} for {MODEL_NAME}."
        )

    return embeddings


def build_index(
    embeddings: np.ndarray,
    *,
    dimension: int = EMBEDDING_DIM,
) -> faiss.IndexFlatIP:
    """
    Build a FAISS IndexFlatIP index.

    Because embeddings are already L2-normalized, inner product is equivalent
    to cosine similarity.

    Args:
        embeddings: float32 numpy array of shape (N, dimension).
        dimension: Required vector dimension.

    Returns:
        FAISS IndexFlatIP containing all embeddings.
    """
    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError(f"Embeddings must be a 2D array. Got shape: {embeddings.shape}")

    if embeddings.shape[0] == 0:
        raise ValueError("Cannot build FAISS index from empty embeddings.")

    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
        raise ValueError("dimension must be a positive integer.")

    if embeddings.shape[1] != dimension:
        raise ValueError(
            f"Embedding dimension mismatch: got {embeddings.shape[1]}, expected {dimension}."
        )

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    if index.ntotal != embeddings.shape[0]:
        raise RuntimeError(
            f"FAISS index size mismatch: got {index.ntotal}, expected {embeddings.shape[0]}."
        )

    return index


def metadata_from_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Create metadata list aligned with FAISS vector order.

    The text field is intentionally removed to keep metadata.json lightweight.
    """
    return [{key: value for key, value in chunk.items() if key != "text"} for chunk in chunks]


def _metadata_from_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Backward-compatible private alias for the public metadata projection."""
    return metadata_from_chunks(chunks)


def save_index(
    index: faiss.IndexFlatIP,
    chunks: list[dict[str, Any]],
    output_dir: str | Path,
) -> None:
    """
    Save FAISS index and metadata to disk.

    Files created:
        output_dir/index.faiss
        output_dir/metadata.json

    Args:
        index: FAISS index.
        chunks: Original chunks used to build the index.
        output_dir: Directory where index and metadata will be saved.
    """
    validate_chunks(chunks)

    if index.ntotal != len(chunks):
        raise ValueError(
            f"Index/vector count does not match metadata count: "
            f"index.ntotal={index.ntotal}, len(chunks)={len(chunks)}."
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    index_path = out / "index.faiss"
    metadata_path = out / "metadata.json"

    temp_index_path = out / "index.faiss.tmp"
    temp_metadata_path = out / "metadata.json.tmp"

    metadata = metadata_from_chunks(chunks)

    faiss.write_index(index, str(temp_index_path))

    with temp_metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    temp_index_path.replace(index_path)
    temp_metadata_path.replace(metadata_path)

    logger.info("Saved FAISS index to %s", index_path)
    logger.info("Saved metadata to %s", metadata_path)
    print(f"[Indexer] Saved {index.ntotal} vectors -> {out}/")


def load_index(index_dir: str | Path) -> tuple[faiss.IndexFlatIP, list[dict[str, Any]]]:
    """
    Load FAISS index and metadata from disk.

    Args:
        index_dir: Directory containing index.faiss and metadata.json.

    Returns:
        A tuple of (index, metadata).

    Raises:
        FileNotFoundError: If required files are missing.
        ValueError: If index and metadata lengths do not match.
    """
    directory = Path(index_dir)
    index_path = directory / "index.faiss"
    metadata_path = directory / "metadata.json"

    if not index_path.exists():
        raise FileNotFoundError(f"FAISS index file not found: {index_path}")

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    index = faiss.read_index(str(index_path))

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if not isinstance(metadata, list):
        raise ValueError("metadata.json must contain a list of metadata dictionaries.")

    if index.ntotal != len(metadata):
        raise ValueError(
            f"Loaded index/metadata mismatch: index.ntotal={index.ntotal}, "
            f"len(metadata)={len(metadata)}."
        )

    return index, metadata


def build_and_save_index(
    chunks_path: str | Path = DEFAULT_CHUNKS_PATH,
    output_dir: str | Path = DEFAULT_INDEX_DIR,
    batch_size: int = 32,
    show_progress_bar: bool = True,
) -> None:
    """
    End-to-end helper for R1 indexing.

    This function keeps the whole R1 flow in one place:
    load chunks -> validate -> embed -> build FAISS -> save.
    """
    chunks = load_chunks(chunks_path)
    validate_chunks(chunks)

    print(f"[Indexer] Loaded {len(chunks)} chunks from {chunks_path}")

    embeddings = embed_chunks(
        chunks,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
    )

    print(f"[Indexer] Built embeddings with shape {embeddings.shape}")

    index = build_index(embeddings)
    save_index(index, chunks, output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a StructLitRAG FAISS index from validated chunks.json records"
    )

    parser.add_argument(
        "--chunks",
        default=DEFAULT_CHUNKS_PATH,
        help=f"Path to validated chunks.json. Default: {DEFAULT_CHUNKS_PATH}",
    )

    parser.add_argument(
        "--output",
        default=DEFAULT_INDEX_DIR,
        help=f"Output directory for index.faiss and metadata.json. Default: {DEFAULT_INDEX_DIR}",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding. Default: 32",
    )

    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable sentence-transformers progress bar.",
    )

    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    args = parse_args()

    build_and_save_index(
        chunks_path=args.chunks,
        output_dir=args.output,
        batch_size=args.batch_size,
        show_progress_bar=not args.no_progress,
    )


if __name__ == "__main__":
    main()
