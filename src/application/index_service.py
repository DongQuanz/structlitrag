"""Single-process, manifest-validated FAISS index lifecycle."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any

import faiss
import numpy as np

from src.retrieval import indexer

from .index_manifest import (
    IndexBuildConfig,
    IndexManifest,
    load_index_manifest,
    persist_index_manifest,
    validate_corpus_manifest,
)
from .models import CorpusManifest, JSONValue, canonical_records_digest

DEFAULT_INDEX_ROOT = Path("data/index")
ACTIVE_REFERENCE_FILE = "active.json"
GENERATIONS_DIRECTORY = "generations"
INDEX_FILE = "index.faiss"
METADATA_FILE = "metadata.json"
MANIFEST_FILE = "manifest.json"
ACTIVE_REFERENCE_SCHEMA_VERSION = 1

DEFAULT_INDEX_CONFIG = IndexBuildConfig(
    provider=indexer.MODEL_PROVIDER,
    model=indexer.MODEL_NAME,
    revision=indexer.MODEL_REVISION,
    dimension=indexer.EMBEDDING_DIM,
    normalized=indexer.NORMALIZE_EMBEDDINGS,
    index_type=indexer.INDEX_TYPE,
    metadata_schema_version=indexer.METADATA_SCHEMA_VERSION,
)

_GENERATION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class IndexLifecycleState(str, Enum):
    """Manifest-driven state of the active index generation."""

    COMPATIBLE = "compatible"
    MISSING = "missing"
    STALE = "stale"
    CORRUPT = "corrupt"


@dataclass(frozen=True)
class IndexLifecycleStatus:
    """Structured state with the only safe next action."""

    state: IndexLifecycleState
    safe_action: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {
            "state": self.state.value,
            "safe_action": self.safe_action,
            "reason": self.reason,
        }


def _freeze_json(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: Any) -> JSONValue:
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    if value is None or isinstance(value, bool | int | float | str):
        return value
    raise TypeError(f"unsupported cached value: {type(value).__name__}")


@dataclass(frozen=True)
class IndexHandle:
    """Validated runtime index plus immutable aligned metadata."""

    manifest: IndexManifest
    status: IndexLifecycleStatus
    generation: str
    metadata: tuple[Mapping[str, Any], ...]
    faiss_index: faiss.Index = field(repr=False, compare=False)

    def to_dict(self) -> dict[str, JSONValue]:
        """Return portable data without a runtime object or absolute path."""
        return {
            "manifest": self.manifest.to_dict(),
            "status": self.status.to_dict(),
            "generation": self.generation,
        }

    def metadata_record(self, position: int) -> dict[str, JSONValue]:
        """Return a detached JSON-safe metadata record."""
        value = _thaw_json(self.metadata[position])
        assert isinstance(value, dict)
        return value


@dataclass(frozen=True)
class IndexInspection:
    """Inspection result; a handle exists only for a compatible generation."""

    status: IndexLifecycleStatus
    handle: IndexHandle | None = None


_HANDLE_CACHE: dict[tuple[str, str, str], IndexHandle] = {}


def _status(
    state: IndexLifecycleState,
    reason: str,
) -> IndexLifecycleStatus:
    actions = {
        IndexLifecycleState.COMPATIBLE: "reuse",
        IndexLifecycleState.MISSING: "build",
        IndexLifecycleState.STALE: "rebuild",
        IndexLifecycleState.CORRUPT: "rebuild",
    }
    return IndexLifecycleStatus(state=state, safe_action=actions[state], reason=reason)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json_write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(value, file, ensure_ascii=False, sort_keys=True, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        temporary_path.replace(path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _read_active_reference(index_root: Path) -> tuple[str, str] | None:
    active_path = index_root / ACTIVE_REFERENCE_FILE
    if not active_path.exists():
        return None

    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate active-reference key: {key!r}")
            value[key] = item
        return value

    value = json.loads(
        active_path.read_text(encoding="utf-8"),
        object_pairs_hook=reject_duplicate_keys,
    )
    if not isinstance(value, dict):
        raise ValueError("active reference must be an object")
    required = {"schema_version", "generation", "index_id"}
    if set(value) != required:
        raise ValueError("active reference fields are invalid")
    if value["schema_version"] != ACTIVE_REFERENCE_SCHEMA_VERSION:
        raise ValueError("active reference schema is unsupported")
    generation = value["generation"]
    index_id = value["index_id"]
    if not isinstance(generation, str) or _GENERATION_RE.fullmatch(generation) is None:
        raise ValueError("active generation is invalid")
    if not isinstance(index_id, str):
        raise ValueError("active index_id is invalid")
    return generation, index_id


def _expected_metadata(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return indexer.metadata_from_chunks(chunks)


def _metadata_digest(metadata: list[dict[str, Any]]) -> str:
    return canonical_records_digest(metadata, "chunk_id")


def _manifest_mismatch(
    manifest: IndexManifest,
    corpus_manifest: CorpusManifest,
    chunks: list[dict[str, Any]],
    config: IndexBuildConfig,
) -> str | None:
    expected = {
        "corpus_id": corpus_manifest.corpus_id,
        "chunks_digest": corpus_manifest.chunks_digest,
        "chunk_count": len(chunks),
        "embedding": config.embedding,
        "index": config.index,
        "metadata_digest": _metadata_digest(_expected_metadata(chunks)),
    }
    for field_name, expected_value in expected.items():
        if getattr(manifest, field_name) != expected_value:
            return f"{field_name}_mismatch"
    return None


def _validate_generation(
    *,
    generation_path: Path,
    generation: str,
    active_index_id: str,
    corpus_manifest: CorpusManifest,
    chunks: list[dict[str, Any]],
    config: IndexBuildConfig,
) -> IndexHandle:
    manifest_path = generation_path / MANIFEST_FILE
    index_path = generation_path / INDEX_FILE
    metadata_path = generation_path / METADATA_FILE
    if not manifest_path.is_file() or not index_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("generation artifact is missing")

    manifest = load_index_manifest(manifest_path)
    if manifest.index_id != active_index_id:
        raise ValueError("active index_id does not match the generation manifest")

    mismatch = _manifest_mismatch(manifest, corpus_manifest, chunks, config)
    if mismatch is not None:
        raise IndexCompatibilityError(mismatch)

    if _sha256_file(index_path) != manifest.artifacts["index_sha256"]:
        raise ValueError("index artifact hash mismatch")
    if _sha256_file(metadata_path) != manifest.artifacts["metadata_sha256"]:
        raise ValueError("metadata artifact hash mismatch")

    loaded_index, metadata = indexer.load_index(generation_path)
    if type(loaded_index).__name__ != config.index_type:
        raise ValueError("loaded index type does not match the manifest")
    if loaded_index.d != config.dimension:
        raise ValueError("loaded index dimension does not match the manifest")
    if loaded_index.ntotal != manifest.chunk_count:
        raise ValueError("loaded index count does not match the manifest")

    expected_metadata_digest = _metadata_digest(_expected_metadata(chunks))
    if _metadata_digest(metadata) != expected_metadata_digest:
        raise ValueError("metadata content does not match the supplied chunks")
    if expected_metadata_digest != manifest.metadata_digest:
        raise ValueError("metadata digest does not match the manifest")

    compatible = _status(IndexLifecycleState.COMPATIBLE, "validated_manifest_and_artifacts")
    cache_key = (str(generation_path.parent.parent.absolute()), generation, manifest.index_id)
    cached = _HANDLE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    frozen_metadata = tuple(_freeze_json(record) for record in metadata)
    handle = IndexHandle(
        manifest=manifest,
        status=compatible,
        generation=generation,
        metadata=frozen_metadata,
        faiss_index=loaded_index,
    )
    _HANDLE_CACHE[cache_key] = handle
    return handle


class IndexCompatibilityError(ValueError):
    """A valid active manifest describes a different requested index."""


def inspect_index(
    *,
    corpus_manifest: CorpusManifest,
    chunks: list[dict[str, Any]],
    index_root: str | Path = DEFAULT_INDEX_ROOT,
    config: IndexBuildConfig = DEFAULT_INDEX_CONFIG,
) -> IndexInspection:
    """Inspect the active generation without embedding or mutating artifacts."""
    indexer.validate_chunks(chunks)
    validate_corpus_manifest(corpus_manifest, chunks)
    root = Path(index_root)

    try:
        active = _read_active_reference(root)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return IndexInspection(_status(IndexLifecycleState.CORRUPT, "invalid_active_reference"))
    if active is None:
        return IndexInspection(_status(IndexLifecycleState.MISSING, "active_reference_missing"))

    generation, active_index_id = active
    generation_path = root / GENERATIONS_DIRECTORY / generation
    try:
        handle = _validate_generation(
            generation_path=generation_path,
            generation=generation,
            active_index_id=active_index_id,
            corpus_manifest=corpus_manifest,
            chunks=chunks,
            config=config,
        )
    except IndexCompatibilityError as exc:
        return IndexInspection(_status(IndexLifecycleState.STALE, str(exc)))
    except (OSError, ValueError, TypeError, RuntimeError, json.JSONDecodeError):
        return IndexInspection(_status(IndexLifecycleState.CORRUPT, "generation_validation_failed"))
    return IndexInspection(status=handle.status, handle=handle)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _embed(
    chunks: list[dict[str, Any]],
    *,
    config: IndexBuildConfig,
    embedder: Callable[[list[dict[str, Any]]], np.ndarray] | None,
    batch_size: int,
    show_progress_bar: bool,
) -> np.ndarray:
    if embedder is None:
        if config != DEFAULT_INDEX_CONFIG:
            raise ValueError("a custom index configuration requires an explicit embedder")
        embeddings = indexer.embed_chunks(
            chunks,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )
    else:
        embeddings = embedder(chunks)
    array = np.asarray(embeddings, dtype=np.float32)
    if array.ndim != 2 or array.shape != (len(chunks), config.dimension):
        raise ValueError(
            "embedder output must have shape "
            f"({len(chunks)}, {config.dimension}), received {array.shape}"
        )
    if config.normalized and not np.allclose(
        np.linalg.norm(array, axis=1),
        1.0,
        rtol=1e-5,
        atol=1e-6,
    ):
        raise ValueError("embedder output is not L2-normalized as declared")
    return array


def _build_generation(
    *,
    corpus_manifest: CorpusManifest,
    chunks: list[dict[str, Any]],
    index_root: Path,
    config: IndexBuildConfig,
    embedder: Callable[[list[dict[str, Any]]], np.ndarray] | None,
    batch_size: int,
    show_progress_bar: bool,
    created_at: str,
) -> IndexHandle:
    if config.index_type != indexer.INDEX_TYPE:
        raise ValueError(f"unsupported index type for builder: {config.index_type}")
    generations = index_root / GENERATIONS_DIRECTORY
    generations.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=generations, prefix=".build-"))
    try:
        embeddings = _embed(
            chunks,
            config=config,
            embedder=embedder,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )
        new_index = indexer.build_index(embeddings, dimension=config.dimension)
        indexer.save_index(new_index, chunks, staging)

        loaded_index, loaded_metadata = indexer.load_index(staging)
        expected_metadata = _expected_metadata(chunks)
        if loaded_index.ntotal != len(chunks) or loaded_metadata != expected_metadata:
            raise ValueError("new index and metadata failed pre-manifest validation")
        if loaded_index.d != config.dimension:
            raise ValueError("new index dimension failed pre-manifest validation")

        index_path = staging / INDEX_FILE
        metadata_path = staging / METADATA_FILE
        manifest = IndexManifest.create(
            corpus=corpus_manifest,
            config=config,
            created_at=created_at,
            chunk_count=len(chunks),
            metadata_digest=_metadata_digest(loaded_metadata),
            index_sha256=_sha256_file(index_path),
            metadata_sha256=_sha256_file(metadata_path),
        )
        persist_index_manifest(manifest, staging / MANIFEST_FILE)

        generation = f"{manifest.index_id[:16]}-{uuid.uuid4().hex[:16]}"
        final_path = generations / generation
        staging.replace(final_path)

        handle = _validate_generation(
            generation_path=final_path,
            generation=generation,
            active_index_id=manifest.index_id,
            corpus_manifest=corpus_manifest,
            chunks=chunks,
            config=config,
        )
        _atomic_json_write(
            index_root / ACTIVE_REFERENCE_FILE,
            {
                "schema_version": ACTIVE_REFERENCE_SCHEMA_VERSION,
                "generation": generation,
                "index_id": manifest.index_id,
            },
        )
        return handle
    finally:
        if staging.exists():
            for child in staging.iterdir():
                child.unlink()
            staging.rmdir()


def build_or_load_index(
    *,
    corpus_manifest: CorpusManifest,
    chunks: list[dict[str, Any]],
    index_root: str | Path = DEFAULT_INDEX_ROOT,
    config: IndexBuildConfig = DEFAULT_INDEX_CONFIG,
    embedder: Callable[[list[dict[str, Any]]], np.ndarray] | None = None,
    batch_size: int = 32,
    show_progress_bar: bool = True,
    created_at: str | None = None,
) -> IndexHandle:
    """Reuse a compatible active index or atomically activate a new generation."""
    inspection = inspect_index(
        corpus_manifest=corpus_manifest,
        chunks=chunks,
        index_root=index_root,
        config=config,
    )
    if inspection.handle is not None:
        return inspection.handle

    return _build_generation(
        corpus_manifest=corpus_manifest,
        chunks=chunks,
        index_root=Path(index_root),
        config=config,
        embedder=embedder,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        created_at=created_at or _utc_now(),
    )
