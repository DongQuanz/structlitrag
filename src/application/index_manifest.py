"""Normative corpus and index manifest contracts.

The identity functions in :mod:`src.application.models` are the only
canonicalization implementation used here. Runtime paths and loaded objects
never participate in a persistent identity.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, ClassVar, Mapping

from src.chunk_schema import validate_chunks

from .models import (
    IDENTITY_VERSION,
    CorpusManifest,
    JSONValue,
    canonical_json,
    canonical_records_digest,
    identity_digest,
)

INDEX_MANIFEST_SCHEMA_VERSION = 1
CORPUS_POLICY_VERSION = 1

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CORPUS_PAPER_FIELDS = frozenset(
    {
        "paper_id",
        "source",
        "source_version",
        "title",
        "authors",
        "year",
        "acquisition_url",
        "license_when_known",
        "rights_status",
        "pdf_sha256_when_local",
        "content_sha256",
    }
)


def _non_empty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _plain_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hexadecimal digest")
    return value


def _utc_timestamp(value: Any, name: str) -> str:
    text = _non_empty_string(value, name)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError(f"{name} must include the UTC offset")
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _check_fields(
    value: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str] | None = None,
    name: str,
) -> None:
    missing = required - set(value)
    unknown = set(value) - required - (optional or set())
    if missing:
        raise ValueError(f"{name} is missing fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"{name} has unknown fields: {sorted(unknown)}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _load_json_object(text: str, name: str) -> dict[str, Any]:
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=lambda item: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON number is forbidden: {item}")
            ),
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid {name} JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _json_text(value: Mapping[str, Any]) -> str:
    normalized = json.loads(canonical_json(dict(value)))
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def _reject_absolute_paths(value: Any, location: str = "$") -> None:
    if isinstance(value, str):
        if (
            Path(value).is_absolute()
            or PurePosixPath(value).is_absolute()
            or PureWindowsPath(value).is_absolute()
        ):
            raise ValueError(f"absolute paths are forbidden in index manifests at {location}")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _reject_absolute_paths(item, f"{location}.{key}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _reject_absolute_paths(item, f"{location}[{index}]")


def _validate_unique_paper_ids(
    papers: list[dict[str, Any]] | tuple[dict[str, JSONValue], ...],
) -> None:
    """Reject duplicate canonical paper IDs before alias construction."""
    paper_id_to_index: dict[str, int] = {}
    for index, paper in enumerate(papers):
        if not isinstance(paper, dict):
            raise ValueError(f"papers[{index}] must be an object")
        paper_id = _non_empty_string(paper.get("paper_id"), f"papers[{index}].paper_id")
        previous_index = paper_id_to_index.get(paper_id)
        if previous_index is not None:
            raise ValueError(
                f"duplicate corpus paper_id {paper_id!r} in records {previous_index} and {index}"
            )
        paper_id_to_index[paper_id] = index


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        temporary_path.replace(path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class IndexBuildConfig:
    """Embedding and index configuration that controls compatibility."""

    provider: str
    model: str
    revision: str
    dimension: int
    normalized: bool
    index_type: str
    metadata_schema_version: int

    def __post_init__(self) -> None:
        _non_empty_string(self.provider, "provider")
        _non_empty_string(self.model, "model")
        _non_empty_string(self.revision, "revision")
        _plain_int(self.dimension, "dimension", minimum=1)
        if not isinstance(self.normalized, bool):
            raise ValueError("normalized must be a boolean")
        _non_empty_string(self.index_type, "index_type")
        _plain_int(
            self.metadata_schema_version,
            "metadata_schema_version",
            minimum=1,
        )

    @property
    def embedding(self) -> dict[str, JSONValue]:
        return {
            "provider": self.provider,
            "model": self.model,
            "revision": self.revision,
            "dimension": self.dimension,
            "normalized": self.normalized,
        }

    @property
    def index(self) -> dict[str, JSONValue]:
        return {
            "type": self.index_type,
            "metadata_schema_version": self.metadata_schema_version,
        }

    @classmethod
    def from_manifest(cls, manifest: IndexManifest) -> IndexBuildConfig:
        return cls(
            provider=str(manifest.embedding["provider"]),
            model=str(manifest.embedding["model"]),
            revision=str(manifest.embedding["revision"]),
            dimension=int(manifest.embedding["dimension"]),
            normalized=bool(manifest.embedding["normalized"]),
            index_type=str(manifest.index["type"]),
            metadata_schema_version=int(manifest.index["metadata_schema_version"]),
        )


def compute_index_id(*, corpus_id: str, config: IndexBuildConfig) -> str:
    """Return the normative index identity without inspecting or building an index."""
    _sha256(corpus_id, "corpus_id")
    if not isinstance(config, IndexBuildConfig):
        raise TypeError("config must be an IndexBuildConfig")
    return identity_digest(
        {
            "identity_type": "index",
            "identity_version": IDENTITY_VERSION,
            "corpus_id": corpus_id,
            "embedding": config.embedding,
            "index": config.index,
        }
    )


@dataclass(frozen=True)
class IndexManifest:
    """Persistent compatibility and artifact-integrity contract for one index."""

    schema_version: int
    index_id: str
    created_at: str
    corpus_id: str
    chunks_digest: str
    chunk_count: int
    metadata_digest: str
    embedding: dict[str, JSONValue]
    index: dict[str, JSONValue]
    artifacts: dict[str, JSONValue]
    extensions: dict[str, JSONValue] = field(default_factory=dict)

    SCHEMA_VERSION: ClassVar[int] = INDEX_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError(
                f"schema_version must be {self.SCHEMA_VERSION}, received {self.schema_version!r}"
            )
        object.__setattr__(self, "created_at", _utc_timestamp(self.created_at, "created_at"))
        _sha256(self.index_id, "index_id")
        _sha256(self.corpus_id, "corpus_id")
        _sha256(self.chunks_digest, "chunks_digest")
        _plain_int(self.chunk_count, "chunk_count", minimum=1)
        _sha256(self.metadata_digest, "metadata_digest")

        _check_fields(
            self.embedding,
            required={"provider", "model", "revision", "dimension", "normalized"},
            name="embedding",
        )
        _check_fields(
            self.index,
            required={"type", "metadata_schema_version"},
            name="index",
        )
        config = IndexBuildConfig(
            provider=self.embedding["provider"],
            model=self.embedding["model"],
            revision=self.embedding["revision"],
            dimension=self.embedding["dimension"],
            normalized=self.embedding["normalized"],
            index_type=self.index["type"],
            metadata_schema_version=self.index["metadata_schema_version"],
        )
        object.__setattr__(self, "embedding", config.embedding)
        object.__setattr__(self, "index", config.index)

        _check_fields(
            self.artifacts,
            required={"index_sha256", "metadata_sha256"},
            name="artifacts",
        )
        artifacts = {
            "index_sha256": _sha256(self.artifacts["index_sha256"], "artifacts.index_sha256"),
            "metadata_sha256": _sha256(
                self.artifacts["metadata_sha256"],
                "artifacts.metadata_sha256",
            ),
        }
        object.__setattr__(self, "artifacts", artifacts)

        normalized_extensions = json.loads(canonical_json(self.extensions))
        if not isinstance(normalized_extensions, dict):
            raise ValueError("extensions must be an object")
        _reject_absolute_paths(normalized_extensions, "$.extensions")
        object.__setattr__(self, "extensions", normalized_extensions)

        expected_index_id = compute_index_id(corpus_id=self.corpus_id, config=config)
        if self.index_id != expected_index_id:
            raise ValueError("index_id does not match the normative index identity")

    def identity_fields(self) -> dict[str, JSONValue]:
        return {
            "identity_type": "index",
            "identity_version": IDENTITY_VERSION,
            "corpus_id": self.corpus_id,
            "embedding": dict(self.embedding),
            "index": dict(self.index),
        }

    @classmethod
    def create(
        cls,
        *,
        corpus: CorpusManifest,
        config: IndexBuildConfig,
        created_at: str,
        chunk_count: int,
        metadata_digest: str,
        index_sha256: str,
        metadata_sha256: str,
        extensions: Mapping[str, Any] | None = None,
    ) -> IndexManifest:
        return cls(
            schema_version=cls.SCHEMA_VERSION,
            index_id=compute_index_id(corpus_id=corpus.corpus_id, config=config),
            created_at=created_at,
            corpus_id=corpus.corpus_id,
            chunks_digest=corpus.chunks_digest,
            chunk_count=chunk_count,
            metadata_digest=metadata_digest,
            embedding=config.embedding,
            index=config.index,
            artifacts={
                "index_sha256": index_sha256,
                "metadata_sha256": metadata_sha256,
            },
            extensions=dict(extensions or {}),
        )

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "index_id": self.index_id,
            "created_at": self.created_at,
            "corpus_id": self.corpus_id,
            "chunks_digest": self.chunks_digest,
            "chunk_count": self.chunk_count,
            "metadata_digest": self.metadata_digest,
            "embedding": dict(self.embedding),
            "index": dict(self.index),
            "artifacts": dict(self.artifacts),
            "extensions": dict(self.extensions),
        }

    def to_json(self) -> str:
        return _json_text(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> IndexManifest:
        required = {
            "schema_version",
            "index_id",
            "created_at",
            "corpus_id",
            "chunks_digest",
            "chunk_count",
            "metadata_digest",
            "embedding",
            "index",
            "artifacts",
        }
        _check_fields(value, required=required, optional={"extensions"}, name="IndexManifest")
        for field_name in ("embedding", "index", "artifacts", "extensions"):
            if not isinstance(value.get(field_name, {}), Mapping):
                raise ValueError(f"IndexManifest.{field_name} must be an object")
        return cls(
            schema_version=value["schema_version"],
            index_id=value["index_id"],
            created_at=value["created_at"],
            corpus_id=value["corpus_id"],
            chunks_digest=value["chunks_digest"],
            chunk_count=value["chunk_count"],
            metadata_digest=value["metadata_digest"],
            embedding=dict(value["embedding"]),
            index=dict(value["index"]),
            artifacts=dict(value["artifacts"]),
            extensions=dict(value.get("extensions", {})),
        )

    @classmethod
    def from_json(cls, text: str) -> IndexManifest:
        return cls.from_dict(_load_json_object(text, "IndexManifest"))


def validate_corpus_manifest(
    manifest: CorpusManifest,
    chunks: list[dict[str, Any]],
) -> None:
    """Validate corpus policy evidence and the exact chunk-set fingerprint."""
    if not isinstance(manifest, CorpusManifest):
        raise TypeError("manifest must be a CorpusManifest")
    if not chunks:
        raise ValueError("chunks must be a non-empty list")
    validate_chunks(chunks)
    _validate_unique_paper_ids(manifest.papers)

    extensions = manifest.extensions
    if extensions.get("corpus_policy_version") != CORPUS_POLICY_VERSION:
        raise ValueError("unsupported or missing corpus_policy_version")
    if extensions.get("chunk_count") != len(chunks):
        raise ValueError("corpus chunk_count does not match the supplied chunks")
    _non_empty_string(extensions.get("redistribution_policy"), "redistribution_policy")

    alias_to_record: dict[str, tuple[int, dict[str, JSONValue]]] = {}
    for index, paper in enumerate(manifest.papers):
        missing = _CORPUS_PAPER_FIELDS - set(paper)
        if missing:
            raise ValueError(f"papers[{index}] is missing policy fields: {sorted(missing)}")
        for field_name in (
            "paper_id",
            "source",
            "source_version",
            "title",
            "acquisition_url",
            "rights_status",
        ):
            _non_empty_string(paper[field_name], f"papers[{index}].{field_name}")
        if not isinstance(paper["authors"], list) or not paper["authors"]:
            raise ValueError(f"papers[{index}].authors must be a non-empty list")
        for author in paper["authors"]:
            _non_empty_string(author, f"papers[{index}].authors[]")
        _plain_int(paper["year"], f"papers[{index}].year", minimum=1)
        license_value = paper["license_when_known"]
        if license_value is not None:
            _non_empty_string(license_value, f"papers[{index}].license_when_known")
        local_digest = paper["pdf_sha256_when_local"]
        if local_digest is not None:
            _sha256(local_digest, f"papers[{index}].pdf_sha256_when_local")
        _sha256(paper["content_sha256"], f"papers[{index}].content_sha256")
        base_id = _non_empty_string(paper["paper_id"], f"papers[{index}].paper_id")
        source_version = _non_empty_string(
            paper["source_version"],
            f"papers[{index}].source_version",
        )
        for alias in {base_id, f"{base_id}{source_version}"}:
            existing = alias_to_record.get(alias)
            if existing is not None:
                existing_index, existing_paper = existing
                raise ValueError(
                    f"ambiguous corpus paper alias {alias!r}: "
                    f"records {existing_index} ({existing_paper['paper_id']!r}) "
                    f"and {index} ({paper['paper_id']!r})"
                )
            alias_to_record[alias] = (index, paper)

    resolved_record_indexes: set[int] = set()
    for index, chunk in enumerate(chunks):
        paper_alias = chunk["paper_id"]
        assert isinstance(paper_alias, str)
        resolved = alias_to_record.get(paper_alias)
        if resolved is None:
            raise ValueError(f"chunks[{index}] references a paper absent from the corpus")
        record_index, paper = resolved
        resolved_record_indexes.add(record_index)

        for field_name in ("title", "authors", "year"):
            chunk_value = chunk[field_name]
            paper_value = paper[field_name]
            if type(chunk_value) is not type(paper_value) or chunk_value != paper_value:
                raise ValueError(
                    f"chunks[{index}].{field_name} does not match "
                    f"corpus paper {paper['paper_id']!r}"
                )

    missing_papers = [
        paper["paper_id"]
        for record_index, paper in enumerate(manifest.papers)
        if record_index not in resolved_record_indexes
    ]
    if missing_papers:
        raise ValueError(f"corpus papers have no supplied chunks: {sorted(missing_papers)}")

    chunk_digest = canonical_records_digest(chunks, "chunk_id")
    if manifest.chunks_digest != chunk_digest:
        raise ValueError("corpus chunks_digest does not match the supplied chunks")


def build_corpus_manifest(
    *,
    name: str,
    created_at: str,
    papers: list[dict[str, Any]],
    parser: dict[str, Any],
    chunking: dict[str, Any],
    chunks: list[dict[str, Any]],
    redistribution_policy: str,
) -> CorpusManifest:
    """Construct and validate a corpus manifest from authoritative records."""
    validate_chunks(chunks)
    _validate_unique_paper_ids(papers)
    chunks_digest = canonical_records_digest(chunks, "chunk_id")
    manifest = CorpusManifest.create(
        name=name,
        created_at=created_at,
        papers=papers,
        parser=parser,
        chunking=chunking,
        chunks_digest=chunks_digest,
        extensions={
            "corpus_policy_version": CORPUS_POLICY_VERSION,
            "chunk_count": len(chunks),
            "redistribution_policy": redistribution_policy,
        },
    )
    validate_corpus_manifest(manifest, chunks)
    return manifest


def persist_corpus_manifest(
    manifest: CorpusManifest,
    path: str | Path,
    *,
    chunks: list[dict[str, Any]],
) -> None:
    """Validate the manifest with its chunks before atomic persistence."""
    validate_corpus_manifest(manifest, chunks)
    _atomic_write_text(Path(path), manifest.to_json() + "\n")


def load_corpus_manifest(path: str | Path) -> CorpusManifest:
    """Load and validate a corpus manifest."""
    manifest_path = Path(path)
    return CorpusManifest.from_json(manifest_path.read_text(encoding="utf-8"))


def persist_index_manifest(manifest: IndexManifest, path: str | Path) -> None:
    """Atomically persist an index manifest."""
    if not isinstance(manifest, IndexManifest):
        raise TypeError("manifest must be an IndexManifest")
    _atomic_write_text(Path(path), manifest.to_json())


def load_index_manifest(path: str | Path) -> IndexManifest:
    """Load and validate an index manifest."""
    manifest_path = Path(path)
    return IndexManifest.from_json(manifest_path.read_text(encoding="utf-8"))
