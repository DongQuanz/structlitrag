"""Private exact-five corpus/index preparation for review benchmark v2.

The public repository tracks only a portable readiness receipt. PDFs, extracted
text, chunks, and FAISS artifacts remain local-only under the benchmark corpus
rights policy.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import tempfile
import zipfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from src.application.index_manifest import (
    IndexBuildConfig,
    IndexManifest,
    build_corpus_manifest,
    load_corpus_manifest,
    load_index_manifest,
    persist_corpus_manifest,
    persist_index_manifest,
    validate_corpus_manifest,
)
from src.application.models import (
    CorpusManifest,
    JSONValue,
    canonical_json,
    canonical_records_digest,
    identity_digest,
)
from src.chunk_schema import validate_chunks
from src.evaluation.benchmark_cases import BenchmarkSuiteV2

READINESS_SCHEMA_VERSION = 1
PRIVATE_LAYOUT_VERSION = 1
DEFAULT_CREATED_AT = "2026-08-04T11:43:00Z"
DEFAULT_PARSER = {
    "implementation_version": "pdf-parser-v1",
    "config": {"two_column": True},
}
DEFAULT_CHUNKING = {
    "implementation_version": "chunker-v1",
    "tokenizer_id": "cl100k_base",
    "chunk_size": 512,
    "overlap": 64,
}
DEFAULT_INDEX_CONFIG = IndexBuildConfig(
    provider="sentence-transformers",
    model="all-MiniLM-L6-v2",
    revision="UNPINNED",
    dimension=384,
    normalized=True,
    index_type="IndexFlatIP",
    metadata_schema_version=1,
)
PRIVATE_REDISTRIBUTION_POLICY = (
    "local-only benchmark corpus; PDF, extracted text, chunks, and index redistribution prohibited"
)
INDEX_VALIDATION_POLICY = "indexflatip_header_and_optional_faiss_runtime"


class BenchmarkCorpusPreparationError(ValueError):
    """One stable failure at the private corpus/index preparation boundary."""


class ArtifactReader(Protocol):
    def read(self, relative_path: str) -> bytes: ...


@dataclass(frozen=True, slots=True)
class DirectoryArtifactReader:
    root: Path

    def read(self, relative_path: str) -> bytes:
        path = self.root / PurePosixPath(relative_path)
        if not path.is_file():
            raise BenchmarkCorpusPreparationError(
                f"missing private source artifact: {relative_path}"
            )
        return path.read_bytes()


@dataclass(frozen=True, slots=True)
class ZipArtifactReader:
    archive: Path
    prefix: str = ""

    def read(self, relative_path: str) -> bytes:
        normalized = PurePosixPath(relative_path).as_posix()
        prefix = self.prefix.strip("/")
        candidates = [f"{prefix}/{normalized}" if prefix else normalized]
        with zipfile.ZipFile(self.archive) as bundle:
            names = set(bundle.namelist())
            for candidate in candidates:
                if candidate in names:
                    return bundle.read(candidate)
            suffix = f"/{normalized}"
            matches = sorted(name for name in names if name.endswith(suffix))
            if len(matches) == 1:
                return bundle.read(matches[0])
        raise BenchmarkCorpusPreparationError(f"missing private source artifact: {relative_path}")


@dataclass(frozen=True, slots=True)
class FaissFlatHeader:
    magic: str
    dimension: int
    vector_count: int
    payload_offset: int
    file_size: int

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "magic": self.magic,
            "dimension": self.dimension,
            "vector_count": self.vector_count,
            "payload_offset": self.payload_offset,
            "file_size": self.file_size,
        }


@dataclass(frozen=True, slots=True)
class PreparedBenchmarkCorpus:
    corpus_manifest: CorpusManifest
    index_manifest: IndexManifest
    generation: str
    receipt: dict[str, JSONValue]
    private_root: Path


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _strict_json_bytes(raw: bytes, name: str) -> Any:
    try:
        text = raw.decode("utf-8")
        return json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BenchmarkCorpusPreparationError(f"{name} is not valid UTF-8 JSON") from exc


def parse_indexflatip_header(raw: bytes) -> FaissFlatHeader:
    """Parse the stable prefix of a FAISS IndexFlatIP artifact.

    FAISS is used for full runtime loading when installed. This parser provides
    a dependency-light validation of the exact legacy artifact used to seed the
    private benchmark index.
    """

    if len(raw) < 45:
        raise BenchmarkCorpusPreparationError("FAISS artifact is too small")
    magic_bytes = raw[:4]
    if magic_bytes != b"IxFI":
        raise BenchmarkCorpusPreparationError("FAISS artifact is not IndexFlatIP")
    dimension = struct.unpack_from("<i", raw, 4)[0]
    vector_count = struct.unpack_from("<q", raw, 8)[0]
    if dimension <= 0 or vector_count <= 0:
        raise BenchmarkCorpusPreparationError("FAISS header has invalid dimensions")
    payload_bytes = dimension * vector_count * 4
    payload_offset = len(raw) - payload_bytes
    if payload_offset != 45:
        raise BenchmarkCorpusPreparationError("FAISS IndexFlatIP payload size is inconsistent")
    return FaissFlatHeader("IxFI", dimension, vector_count, payload_offset, len(raw))


def _optional_faiss_validation(
    index_path: Path, expected_dimension: int, expected_count: int
) -> str:
    try:
        import faiss  # type: ignore[import-not-found]
    except ImportError:
        return "header_only"
    index = faiss.read_index(str(index_path))
    if int(index.d) != expected_dimension or int(index.ntotal) != expected_count:
        raise BenchmarkCorpusPreparationError("FAISS runtime load disagrees with the frozen index")
    return "faiss_runtime"


def _authority_papers(suite: BenchmarkSuiteV2) -> tuple[dict[str, Any], ...]:
    authority = suite.value["corpus_authority"]
    papers = tuple(dict(item) for item in authority["papers"])
    ordered = tuple(str(item) for item in authority["ordered_paper_ids"])
    if ordered != tuple(str(item["paper_id"]) for item in papers):
        raise BenchmarkCorpusPreparationError("frozen paper order is inconsistent")
    return papers


def _validate_pdf_bytes(
    reader: ArtifactReader, papers: Sequence[Mapping[str, Any]]
) -> dict[str, bytes]:
    result: dict[str, bytes] = {}
    for paper in papers:
        paper_id = str(paper["paper_id"])
        raw = reader.read(f"data/cache/{paper_id}.pdf")
        if len(raw) < 10 * 1024 or not raw.startswith(b"%PDF"):
            raise BenchmarkCorpusPreparationError(f"invalid PDF for {paper_id}")
        if _sha256_bytes(raw) != paper["pdf_sha256_when_local"]:
            raise BenchmarkCorpusPreparationError(f"PDF hash mismatch for {paper_id}")
        result[paper_id] = raw
    return result


def _validate_chunks(
    raw: bytes,
    papers: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, JSONValue]]]:
    value = _strict_json_bytes(raw, "chunks.json")
    if not isinstance(value, list) or not value:
        raise BenchmarkCorpusPreparationError("chunks.json must contain a non-empty list")
    chunks = [dict(item) if isinstance(item, Mapping) else item for item in value]
    try:
        validate_chunks(chunks)
    except (TypeError, ValueError) as exc:
        raise BenchmarkCorpusPreparationError(
            "chunks.json failed the accepted chunk schema"
        ) from exc

    authority = {str(paper["paper_id"]): paper for paper in papers}
    observed_ids = {str(chunk["paper_id"]) for chunk in chunks}
    if observed_ids != set(authority):
        raise BenchmarkCorpusPreparationError("chunks do not contain the exact frozen paper set")

    counts = Counter(str(chunk["paper_id"]) for chunk in chunks)
    per_paper: dict[str, dict[str, JSONValue]] = {}
    for paper in papers:
        paper_id = str(paper["paper_id"])
        paper_chunks = sorted(
            (chunk for chunk in chunks if chunk["paper_id"] == paper_id),
            key=lambda item: int(item["chunk_index"]),
        )
        expected_count = int(paper["chunk_count"])
        if counts[paper_id] != expected_count:
            raise BenchmarkCorpusPreparationError(f"chunk count mismatch for {paper_id}")
        if [int(item["chunk_index"]) for item in paper_chunks] != list(range(expected_count)):
            raise BenchmarkCorpusPreparationError(f"chunk order is not contiguous for {paper_id}")
        if any(int(item["total_chunks"]) != expected_count for item in paper_chunks):
            raise BenchmarkCorpusPreparationError(f"total_chunks mismatch for {paper_id}")
        for chunk in paper_chunks:
            for field in ("title", "authors", "year"):
                if chunk[field] != paper[field]:
                    raise BenchmarkCorpusPreparationError(
                        f"chunk metadata mismatch for {paper_id}: {field}"
                    )
        per_paper[paper_id] = {
            "chunk_count": expected_count,
            "canonical_chunk_sha256": _canonical_sha256(paper_chunks),
            "frozen_content_sha256": str(paper["content_sha256"]),
            "frozen_metadata_sha256": str(paper["metadata_sha256"]),
        }
    return chunks, per_paper


def _validate_index(
    index_raw: bytes,
    metadata_raw: bytes,
    chunks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], FaissFlatHeader]:
    metadata = _strict_json_bytes(metadata_raw, "metadata.json")
    if not isinstance(metadata, list):
        raise BenchmarkCorpusPreparationError("metadata.json must contain a list")
    expected_metadata = [
        {key: value for key, value in chunk.items() if key != "text"} for chunk in chunks
    ]
    if metadata != expected_metadata:
        raise BenchmarkCorpusPreparationError("index metadata is not aligned with exact chunks")
    header = parse_indexflatip_header(index_raw)
    if header.dimension != DEFAULT_INDEX_CONFIG.dimension:
        raise BenchmarkCorpusPreparationError("index vector dimension is incompatible")
    if header.vector_count != len(chunks):
        raise BenchmarkCorpusPreparationError("index vector count does not match chunks")
    return [dict(item) for item in metadata], header


def _manifest_papers(papers: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "paper_id": str(paper["paper_id"]),
            "source": "arxiv",
            "source_version": str(paper["source_version"]),
            "title": str(paper["title"]),
            "authors": list(paper["authors"]),
            "year": int(paper["year"]),
            "acquisition_url": str(paper["acquisition_url"]),
            "license_when_known": paper["license_when_known"],
            "rights_status": str(paper["rights_status"]),
            "pdf_sha256_when_local": str(paper["pdf_sha256_when_local"]),
            "content_sha256": str(paper["content_sha256"]),
        }
        for paper in papers
    ]


def _write_bytes_atomic(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    _write_bytes_atomic(
        path,
        (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"),
    )


def _receipt_identity(value: Mapping[str, Any]) -> str:
    identity = {
        "identity_type": "review_benchmark_corpus_readiness",
        "identity_version": 1,
        **{key: value[key] for key in sorted(value) if key != "readiness_id"},
    }
    return identity_digest(identity)


def _receipt(
    *,
    suite: BenchmarkSuiteV2,
    papers: Sequence[Mapping[str, Any]],
    pdfs: Mapping[str, bytes],
    chunks_raw: bytes,
    chunks: list[dict[str, Any]],
    per_paper: Mapping[str, Mapping[str, JSONValue]],
    metadata_raw: bytes,
    metadata: list[dict[str, Any]],
    index_raw: bytes,
    header: FaissFlatHeader,
    corpus_manifest: CorpusManifest,
    corpus_manifest_raw: bytes,
    index_manifest: IndexManifest,
    index_manifest_raw: bytes,
    generation: str,
    validation_backend: str,
    created_at: str,
) -> dict[str, JSONValue]:
    authority = suite.value["corpus_authority"]
    value: dict[str, Any] = {
        "schema_version": READINESS_SCHEMA_VERSION,
        "readiness_id": "0" * 64,
        "created_at": created_at,
        "suite_id": suite.suite_id,
        "corpus_authority_id": str(authority["authority_id"]),
        "paper_set_id": str(authority["paper_set_id"]),
        "ordered_paper_ids": [str(item["paper_id"]) for item in papers],
        "private_layout_version": PRIVATE_LAYOUT_VERSION,
        "corpus": {
            "schema_version": corpus_manifest.schema_version,
            "corpus_id": corpus_manifest.corpus_id,
            "chunks_digest": corpus_manifest.chunks_digest,
            "manifest_sha256": _sha256_bytes(corpus_manifest_raw),
            "chunk_count": len(chunks),
            "raw_chunks_sha256": _sha256_bytes(chunks_raw),
            "per_paper": {key: dict(per_paper[key]) for key in sorted(per_paper)},
        },
        "index": {
            "schema_version": index_manifest.schema_version,
            "index_id": index_manifest.index_id,
            "generation": generation,
            "manifest_sha256": _sha256_bytes(index_manifest_raw),
            "index_sha256": _sha256_bytes(index_raw),
            "metadata_sha256": _sha256_bytes(metadata_raw),
            "metadata_digest": canonical_records_digest(metadata, "chunk_id"),
            "dimension": header.dimension,
            "vector_count": header.vector_count,
            "format": header.magic,
            "validation_backend": validation_backend,
            "embedding": dict(index_manifest.embedding),
        },
        "pdfs": {
            str(paper["paper_id"]): {
                "sha256": _sha256_bytes(pdfs[str(paper["paper_id"])]),
                "size_bytes": len(pdfs[str(paper["paper_id"])]),
            }
            for paper in papers
        },
        "validation": {
            "exact_paper_order": True,
            "exact_pdf_hashes": True,
            "exact_chunk_counts": True,
            "chunk_metadata_aligned": True,
            "frozen_content_hashes_bound": True,
            "index_metadata_aligned": True,
            "index_structure_valid": True,
            "manifests_reload_valid": True,
            "execution_ready": True,
        },
        "rights": {
            "mode": "local_only",
            "pdf_redistribution": "prohibited",
            "extracted_text_redistribution": "prohibited",
            "chunks_redistribution": "prohibited",
            "index_redistribution": "prohibited",
        },
    }
    value["readiness_id"] = _receipt_identity(value)
    return json.loads(canonical_json(value))


def validate_benchmark_readiness_receipt(
    *,
    suite: BenchmarkSuiteV2,
    value: Mapping[str, Any],
) -> dict[str, JSONValue]:
    """Validate the portable, content-free readiness receipt."""

    if not isinstance(suite, BenchmarkSuiteV2):
        raise TypeError("suite must be a BenchmarkSuiteV2")
    receipt = dict(value)
    if receipt.get("schema_version") != READINESS_SCHEMA_VERSION:
        raise BenchmarkCorpusPreparationError("readiness schema is unsupported")
    if receipt.get("readiness_id") != _receipt_identity(receipt):
        raise BenchmarkCorpusPreparationError("readiness identity mismatch")
    if receipt.get("suite_id") != suite.suite_id:
        raise BenchmarkCorpusPreparationError("readiness belongs to another suite")

    authority = suite.value["corpus_authority"]
    papers = _authority_papers(suite)
    expected_order = [str(paper["paper_id"]) for paper in papers]
    if receipt.get("corpus_authority_id") != authority["authority_id"]:
        raise BenchmarkCorpusPreparationError("corpus authority identity mismatch")
    if receipt.get("paper_set_id") != authority["paper_set_id"]:
        raise BenchmarkCorpusPreparationError("paper-set identity mismatch")
    if receipt.get("ordered_paper_ids") != expected_order:
        raise BenchmarkCorpusPreparationError("readiness paper order mismatch")

    pdfs = receipt.get("pdfs")
    corpus = receipt.get("corpus")
    index = receipt.get("index")
    validation = receipt.get("validation")
    rights = receipt.get("rights")
    if not all(isinstance(item, Mapping) for item in (pdfs, corpus, index, validation, rights)):
        raise BenchmarkCorpusPreparationError("readiness sections are invalid")

    expected_pdf_ids = set(expected_order)
    if set(pdfs) != expected_pdf_ids:
        raise BenchmarkCorpusPreparationError("readiness PDF set mismatch")
    per_paper = corpus.get("per_paper")
    if not isinstance(per_paper, Mapping) or set(per_paper) != expected_pdf_ids:
        raise BenchmarkCorpusPreparationError("readiness chunk paper set mismatch")
    for paper in papers:
        paper_id = str(paper["paper_id"])
        pdf_record = pdfs[paper_id]
        chunk_record = per_paper[paper_id]
        if not isinstance(pdf_record, Mapping) or not isinstance(chunk_record, Mapping):
            raise BenchmarkCorpusPreparationError("readiness paper evidence is invalid")
        if pdf_record.get("sha256") != paper["pdf_sha256_when_local"]:
            raise BenchmarkCorpusPreparationError(f"readiness PDF hash mismatch for {paper_id}")
        if chunk_record.get("chunk_count") != paper["chunk_count"]:
            raise BenchmarkCorpusPreparationError(f"readiness chunk count mismatch for {paper_id}")
        if chunk_record.get("frozen_content_sha256") != paper["content_sha256"]:
            raise BenchmarkCorpusPreparationError(
                f"readiness content authority mismatch for {paper_id}"
            )
        if chunk_record.get("frozen_metadata_sha256") != paper["metadata_sha256"]:
            raise BenchmarkCorpusPreparationError(
                f"readiness metadata authority mismatch for {paper_id}"
            )

    if corpus.get("chunk_count") != sum(int(paper["chunk_count"]) for paper in papers):
        raise BenchmarkCorpusPreparationError("readiness total chunk count mismatch")
    if index.get("vector_count") != corpus.get("chunk_count"):
        raise BenchmarkCorpusPreparationError("readiness index vector count mismatch")
    if index.get("dimension") != DEFAULT_INDEX_CONFIG.dimension:
        raise BenchmarkCorpusPreparationError("readiness index dimension mismatch")
    if index.get("validation_backend") != INDEX_VALIDATION_POLICY:
        raise BenchmarkCorpusPreparationError("readiness index validation policy mismatch")
    if not validation or set(validation.values()) != {True}:
        raise BenchmarkCorpusPreparationError("readiness validation is incomplete")
    if rights != {
        "mode": "local_only",
        "pdf_redistribution": "prohibited",
        "extracted_text_redistribution": "prohibited",
        "chunks_redistribution": "prohibited",
        "index_redistribution": "prohibited",
    }:
        raise BenchmarkCorpusPreparationError("readiness rights policy mismatch")
    return json.loads(canonical_json(receipt))


def compare_benchmark_readiness_authority(
    *,
    suite: BenchmarkSuiteV2,
    prepared: Mapping[str, Any],
    tracked: Mapping[str, Any],
) -> dict[str, JSONValue]:
    """Compare one validated local materialization with the historical receipt.

    The tracked receipt freezes the exact paper set and PDF bytes.  Its parser
    dependency (PyMuPDF) and embedding dependency were intentionally recorded
    without exact package/model revisions, so exact chunk text and floating-
    point FAISS bytes cannot be reproduced reliably across supported runtime
    versions.  A local materialization is accepted only when both receipts pass
    their full structural validators and all differences are confined to fields
    derived from parsed text, chunk serialization, index metadata, or embedding
    bytes.  Paper identity, PDF hashes, rights, counts, dimensions, embedding
    contract, and validation claims remain immutable.
    """

    local = validate_benchmark_readiness_receipt(suite=suite, value=prepared)
    reference = validate_benchmark_readiness_receipt(suite=suite, value=tracked)

    allowed_exact_paths = {
        "corpus.chunks_digest",
        "corpus.corpus_id",
        "corpus.manifest_sha256",
        "corpus.raw_chunks_sha256",
        "index.generation",
        "index.index_id",
        "index.index_sha256",
        "index.manifest_sha256",
        "index.metadata_digest",
        "index.metadata_sha256",
        "readiness_id",
    }

    def allowed_materialization_path(path: str) -> bool:
        if path in allowed_exact_paths:
            return True
        if path.startswith("corpus.per_paper.") and path.endswith(".canonical_chunk_sha256"):
            return True
        return False

    def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
        if isinstance(value, Mapping):
            result: dict[str, Any] = {}
            for key in sorted(value):
                path = f"{prefix}.{key}" if prefix else str(key)
                result.update(flatten(value[key], path))
            return result
        return {prefix: value}

    local_flat = flatten(local)
    reference_flat = flatten(reference)
    all_paths = sorted(set(local_flat) | set(reference_flat))
    differing = tuple(
        path for path in all_paths if local_flat.get(path) != reference_flat.get(path)
    )
    forbidden = tuple(path for path in differing if not allowed_materialization_path(path))
    if forbidden:
        preview = ", ".join(forbidden[:12])
        suffix = "" if len(forbidden) <= 12 else f" (+{len(forbidden) - 12} more)"
        raise BenchmarkCorpusPreparationError(
            "prepared Task 1 source authority differs from the tracked exact-five "
            f"authority at immutable field(s): {preview}{suffix}"
        )

    content_paths = tuple(
        path
        for path in differing
        if path.startswith("corpus.") or path in {"index.metadata_digest", "index.metadata_sha256"}
    )
    index_binary_paths = tuple(
        path
        for path in differing
        if path
        in {
            "index.generation",
            "index.index_id",
            "index.index_sha256",
            "index.manifest_sha256",
        }
    )

    if not differing:
        reason = "exact_reproduction"
    elif content_paths:
        reason = "validated_local_materialization_for_unpinned_parser_and_embedding_runtime"
    else:
        reason = "validated_local_index_for_unpinned_embedding_revision"

    return {
        "schema_version": 2,
        "suite_id": local["suite_id"],
        "paper_set_id": local["paper_set_id"],
        "frozen_source_pdf_match": True,
        "frozen_paper_order_match": True,
        "local_corpus_valid": True,
        "local_index_valid": True,
        "tracked_chunk_reproduction_match": not content_paths,
        "index_binary_match": (
            local["index"]["index_sha256"] == reference["index"]["index_sha256"]
        ),
        "exact_receipt_match": not differing,
        "local_readiness_id": local["readiness_id"],
        "tracked_readiness_id": reference["readiness_id"],
        "local_corpus_id": local["corpus"]["corpus_id"],
        "tracked_corpus_id": reference["corpus"]["corpus_id"],
        "local_index_id": local["index"]["index_id"],
        "tracked_index_id": reference["index"]["index_id"],
        "permitted_materialization_drift": list(differing),
        "content_derived_drift": list(content_paths),
        "index_binary_derived_drift": list(index_binary_paths),
        "reason": reason,
    }


def prepare_benchmark_corpus(
    *,
    suite: BenchmarkSuiteV2,
    reader: ArtifactReader,
    private_root: str | Path,
    receipt_path: str | Path | None = None,
    created_at: str = DEFAULT_CREATED_AT,
) -> PreparedBenchmarkCorpus:
    """Prepare and validate the exact private five-paper corpus and index."""

    if not isinstance(suite, BenchmarkSuiteV2):
        raise TypeError("suite must be a BenchmarkSuiteV2")
    papers = _authority_papers(suite)
    pdfs = _validate_pdf_bytes(reader, papers)
    chunks_raw = reader.read("data/chunks/chunks.json")
    chunks, per_paper = _validate_chunks(chunks_raw, papers)
    index_raw = reader.read("data/index/index.faiss")
    metadata_raw = reader.read("data/index/metadata.json")
    metadata, header = _validate_index(index_raw, metadata_raw, chunks)

    corpus_manifest = build_corpus_manifest(
        name="StructLitRAG review benchmark v2 exact-five corpus",
        created_at=created_at,
        papers=_manifest_papers(papers),
        parser=dict(DEFAULT_PARSER),
        chunking=dict(DEFAULT_CHUNKING),
        chunks=chunks,
        redistribution_policy=PRIVATE_REDISTRIBUTION_POLICY,
    )
    corpus_manifest = CorpusManifest(
        schema_version=corpus_manifest.schema_version,
        corpus_id=corpus_manifest.corpus_id,
        name=corpus_manifest.name,
        created_at=corpus_manifest.created_at,
        papers=corpus_manifest.papers,
        parser=corpus_manifest.parser,
        chunking=corpus_manifest.chunking,
        chunks_digest=corpus_manifest.chunks_digest,
        extensions={
            **corpus_manifest.extensions,
            "benchmark_suite_id": suite.suite_id,
            "corpus_authority_id": str(suite.value["corpus_authority"]["authority_id"]),
            "paper_set_id": str(suite.value["corpus_authority"]["paper_set_id"]),
            "selected_paper_order": [str(item["paper_id"]) for item in papers],
            "private_layout_version": PRIVATE_LAYOUT_VERSION,
        },
    )
    validate_corpus_manifest(corpus_manifest, chunks)

    metadata_digest = canonical_records_digest(metadata, "chunk_id")
    index_manifest = IndexManifest.create(
        corpus=corpus_manifest,
        config=DEFAULT_INDEX_CONFIG,
        created_at=created_at,
        chunk_count=len(chunks),
        metadata_digest=metadata_digest,
        index_sha256=_sha256_bytes(index_raw),
        metadata_sha256=_sha256_bytes(metadata_raw),
        extensions={
            "benchmark_suite_id": suite.suite_id,
            "paper_set_id": str(suite.value["corpus_authority"]["paper_set_id"]),
            "private_layout_version": PRIVATE_LAYOUT_VERSION,
        },
    )
    generation = f"{index_manifest.index_id[:16]}-benchmark-v2"

    root = Path(private_root)
    staging = root.with_name(f".{root.name}.staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        corpus_dir = staging / "corpus"
        pdf_dir = staging / "pdf-cache"
        generation_dir = staging / "index" / "generations" / generation
        corpus_dir.mkdir(parents=True)
        pdf_dir.mkdir(parents=True)
        generation_dir.mkdir(parents=True)

        for paper_id, raw in pdfs.items():
            _write_bytes_atomic(pdf_dir / f"{paper_id}.pdf", raw)
        _write_bytes_atomic(corpus_dir / "chunks.json", chunks_raw)
        persist_corpus_manifest(corpus_manifest, corpus_dir / "manifest.json", chunks=chunks)
        _write_bytes_atomic(generation_dir / "index.faiss", index_raw)
        _write_bytes_atomic(generation_dir / "metadata.json", metadata_raw)
        persist_index_manifest(index_manifest, generation_dir / "manifest.json")
        _write_json_atomic(
            staging / "index" / "active.json",
            {
                "schema_version": 1,
                "generation": generation,
                "index_id": index_manifest.index_id,
            },
        )
        _optional_faiss_validation(
            generation_dir / "index.faiss",
            header.dimension,
            header.vector_count,
        )
        validation_backend = INDEX_VALIDATION_POLICY

        corpus_manifest_raw = (corpus_dir / "manifest.json").read_bytes()
        index_manifest_raw = (generation_dir / "manifest.json").read_bytes()
        reloaded_corpus = load_corpus_manifest(corpus_dir / "manifest.json")
        validate_corpus_manifest(reloaded_corpus, chunks)
        reloaded_index = load_index_manifest(generation_dir / "manifest.json")
        if reloaded_index.to_dict() != index_manifest.to_dict():
            raise BenchmarkCorpusPreparationError("persisted index manifest changed on reload")

        receipt = _receipt(
            suite=suite,
            papers=papers,
            pdfs=pdfs,
            chunks_raw=chunks_raw,
            chunks=chunks,
            per_paper=per_paper,
            metadata_raw=metadata_raw,
            metadata=metadata,
            index_raw=index_raw,
            header=header,
            corpus_manifest=corpus_manifest,
            corpus_manifest_raw=corpus_manifest_raw,
            index_manifest=index_manifest,
            index_manifest_raw=index_manifest_raw,
            generation=generation,
            validation_backend=validation_backend,
            created_at=created_at,
        )
        _write_json_atomic(staging / "readiness.json", receipt)
        if root.exists():
            shutil.rmtree(root)
        staging.replace(root)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    if receipt_path is not None:
        _write_json_atomic(Path(receipt_path), receipt)

    return PreparedBenchmarkCorpus(
        corpus_manifest=corpus_manifest,
        index_manifest=index_manifest,
        generation=generation,
        receipt=receipt,
        private_root=root,
    )


def validate_prepared_benchmark_corpus(
    *,
    suite: BenchmarkSuiteV2,
    private_root: str | Path,
) -> PreparedBenchmarkCorpus:
    """Reload a prepared private root and fail closed on any artifact drift."""

    if not isinstance(suite, BenchmarkSuiteV2):
        raise TypeError("suite must be a BenchmarkSuiteV2")

    root = Path(private_root)
    readiness_path = root / "readiness.json"
    try:
        receipt_value = _strict_json_bytes(readiness_path.read_bytes(), "readiness.json")
    except OSError as exc:
        raise BenchmarkCorpusPreparationError("prepared readiness artifact is unavailable") from exc
    if not isinstance(receipt_value, Mapping):
        raise BenchmarkCorpusPreparationError("readiness.json must contain an object")
    receipt = validate_benchmark_readiness_receipt(
        suite=suite,
        value=receipt_value,
    )

    authority = suite.value["corpus_authority"]
    papers = _authority_papers(suite)
    if receipt.get("corpus_authority_id") != authority["authority_id"]:
        raise BenchmarkCorpusPreparationError("corpus authority identity mismatch")
    if receipt.get("paper_set_id") != authority["paper_set_id"]:
        raise BenchmarkCorpusPreparationError("paper-set identity mismatch")
    expected_order = [str(paper["paper_id"]) for paper in papers]
    if receipt.get("ordered_paper_ids") != expected_order:
        raise BenchmarkCorpusPreparationError("prepared paper order drift")

    pdfs: dict[str, bytes] = {}
    for paper in papers:
        paper_id = str(paper["paper_id"])
        try:
            raw = (root / "pdf-cache" / f"{paper_id}.pdf").read_bytes()
        except OSError as exc:
            raise BenchmarkCorpusPreparationError(
                f"prepared PDF is unavailable for {paper_id}"
            ) from exc
        if len(raw) < 10 * 1024 or not raw.startswith(b"%PDF"):
            raise BenchmarkCorpusPreparationError(f"prepared PDF is invalid for {paper_id}")
        if _sha256_bytes(raw) != paper["pdf_sha256_when_local"]:
            raise BenchmarkCorpusPreparationError(f"prepared PDF hash drift for {paper_id}")
        pdfs[paper_id] = raw

    corpus_dir = root / "corpus"
    try:
        chunks_raw = (corpus_dir / "chunks.json").read_bytes()
        corpus_manifest_raw = (corpus_dir / "manifest.json").read_bytes()
    except OSError as exc:
        raise BenchmarkCorpusPreparationError("prepared corpus artifacts are unavailable") from exc
    chunks, per_paper = _validate_chunks(chunks_raw, papers)
    corpus_manifest = load_corpus_manifest(corpus_dir / "manifest.json")
    validate_corpus_manifest(corpus_manifest, chunks)

    generation = str(receipt.get("index", {}).get("generation", ""))
    if not generation:
        raise BenchmarkCorpusPreparationError("prepared index generation is missing")
    generation_dir = root / "index" / "generations" / generation
    try:
        active_value = _strict_json_bytes(
            (root / "index" / "active.json").read_bytes(),
            "active.json",
        )
        index_raw = (generation_dir / "index.faiss").read_bytes()
        metadata_raw = (generation_dir / "metadata.json").read_bytes()
        index_manifest_raw = (generation_dir / "manifest.json").read_bytes()
    except OSError as exc:
        raise BenchmarkCorpusPreparationError("prepared index artifacts are unavailable") from exc
    if active_value != {
        "schema_version": 1,
        "generation": generation,
        "index_id": receipt["index"]["index_id"],
    }:
        raise BenchmarkCorpusPreparationError("active index reference drift")

    metadata, header = _validate_index(index_raw, metadata_raw, chunks)
    index_manifest = load_index_manifest(generation_dir / "manifest.json")
    if index_manifest.corpus_id != corpus_manifest.corpus_id:
        raise BenchmarkCorpusPreparationError("index is bound to another corpus")
    if index_manifest.chunks_digest != corpus_manifest.chunks_digest:
        raise BenchmarkCorpusPreparationError("index chunk identity drift")
    if index_manifest.chunk_count != len(chunks):
        raise BenchmarkCorpusPreparationError("index chunk count drift")
    if index_manifest.metadata_digest != canonical_records_digest(metadata, "chunk_id"):
        raise BenchmarkCorpusPreparationError("index metadata identity drift")
    if index_manifest.artifacts != {
        "index_sha256": _sha256_bytes(index_raw),
        "metadata_sha256": _sha256_bytes(metadata_raw),
    }:
        raise BenchmarkCorpusPreparationError("index artifact manifest drift")
    _optional_faiss_validation(
        generation_dir / "index.faiss",
        header.dimension,
        header.vector_count,
    )

    expected_receipt = _receipt(
        suite=suite,
        papers=papers,
        pdfs=pdfs,
        chunks_raw=chunks_raw,
        chunks=chunks,
        per_paper=per_paper,
        metadata_raw=metadata_raw,
        metadata=metadata,
        index_raw=index_raw,
        header=header,
        corpus_manifest=corpus_manifest,
        corpus_manifest_raw=corpus_manifest_raw,
        index_manifest=index_manifest,
        index_manifest_raw=index_manifest_raw,
        generation=generation,
        validation_backend=INDEX_VALIDATION_POLICY,
        created_at=str(receipt.get("created_at", "")),
    )
    if expected_receipt != receipt:
        raise BenchmarkCorpusPreparationError("prepared readiness evidence drift")

    return PreparedBenchmarkCorpus(
        corpus_manifest=corpus_manifest,
        index_manifest=index_manifest,
        generation=generation,
        receipt=expected_receipt,
        private_root=root,
    )


__all__ = [
    "BenchmarkCorpusPreparationError",
    "DEFAULT_CREATED_AT",
    "DEFAULT_INDEX_CONFIG",
    "INDEX_VALIDATION_POLICY",
    "DirectoryArtifactReader",
    "FaissFlatHeader",
    "PreparedBenchmarkCorpus",
    "ZipArtifactReader",
    "compare_benchmark_readiness_authority",
    "parse_indexflatip_header",
    "prepare_benchmark_corpus",
    "validate_benchmark_readiness_receipt",
    "validate_prepared_benchmark_corpus",
]
