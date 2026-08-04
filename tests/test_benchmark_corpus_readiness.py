"""Portable readiness checks for the exact-five review benchmark corpus."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from src.evaluation import BenchmarkSuiteV2
from src.evaluation.corpus_readiness import (
    BenchmarkCorpusPreparationError,
    DirectoryArtifactReader,
    ZipArtifactReader,
    parse_indexflatip_header,
    validate_benchmark_readiness_receipt,
)

ROOT = Path(__file__).resolve().parents[1]


def _suite() -> BenchmarkSuiteV2:
    return BenchmarkSuiteV2.from_paths(
        ROOT / "benchmark" / "cases_v2.json",
        ROOT / "benchmark" / "questions_v2.json",
    )


def test_tracked_readiness_receipt_matches_frozen_exact_five_authority() -> None:
    value = json.loads(
        (ROOT / "artifacts" / "evaluation" / "benchmark-v2-corpus-readiness.json").read_text(
            encoding="utf-8"
        )
    )

    validated = validate_benchmark_readiness_receipt(suite=_suite(), value=value)

    assert validated["ordered_paper_ids"] == [
        "1809.04281v3",
        "2002.00741v1",
        "2206.03003v2",
        "2209.15001v3",
        "2309.01692v1",
    ]
    assert validated["corpus"]["chunk_count"] == 179
    assert validated["index"]["dimension"] == 384
    assert validated["index"]["vector_count"] == 179
    assert validated["validation"]["execution_ready"] is True
    assert validated["rights"]["mode"] == "local_only"


def test_readiness_receipt_rejects_authority_drift() -> None:
    value = json.loads(
        (ROOT / "artifacts" / "evaluation" / "benchmark-v2-corpus-readiness.json").read_text(
            encoding="utf-8"
        )
    )
    value["paper_set_id"] = "0" * 64

    with pytest.raises(BenchmarkCorpusPreparationError, match="identity mismatch"):
        validate_benchmark_readiness_receipt(suite=_suite(), value=value)


def test_indexflatip_header_parses_exact_payload_shape() -> None:
    dimension = 3
    vector_count = 2
    header = b"IxFI" + struct.pack("<i", dimension) + struct.pack("<q", vector_count)
    raw = header + (b"\x00" * (45 - len(header))) + (b"\x00" * dimension * vector_count * 4)

    parsed = parse_indexflatip_header(raw)

    assert parsed.magic == "IxFI"
    assert parsed.dimension == dimension
    assert parsed.vector_count == vector_count
    assert parsed.payload_offset == 45
    assert parsed.file_size == len(raw)


def test_indexflatip_header_rejects_wrong_magic_and_payload() -> None:
    with pytest.raises(BenchmarkCorpusPreparationError, match="not IndexFlatIP"):
        parse_indexflatip_header(b"BAD!" + b"\x00" * 60)

    header = b"IxFI" + struct.pack("<i", 3) + struct.pack("<q", 2)
    with pytest.raises(BenchmarkCorpusPreparationError, match="payload size"):
        parse_indexflatip_header(header + b"\x00" * 50)


def test_artifact_readers_use_explicit_root_and_unique_zip_suffix(tmp_path: Path) -> None:
    directory = tmp_path / "source"
    artifact = directory / "data" / "chunks" / "chunks.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"[]")
    assert DirectoryArtifactReader(directory).read("data/chunks/chunks.json") == b"[]"

    archive = tmp_path / "source.zip"
    import zipfile

    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("repo/data/chunks/chunks.json", b"[]")
    assert ZipArtifactReader(archive).read("data/chunks/chunks.json") == b"[]"


def test_local_rebuild_accepts_only_index_byte_drift() -> None:
    from src.evaluation.corpus_readiness import compare_benchmark_readiness_authority

    tracked = json.loads(
        (ROOT / "artifacts" / "evaluation" / "benchmark-v2-corpus-readiness.json").read_text(
            encoding="utf-8"
        )
    )
    local = json.loads(json.dumps(tracked))
    local["index"]["index_sha256"] = "1" * 64
    local["index"]["index_id"] = "2" * 64
    local["index"]["generation"] = "2" * 16 + "-benchmark-v2"
    local["index"]["manifest_sha256"] = "3" * 64
    from src.evaluation.corpus_readiness import _receipt_identity

    local["readiness_id"] = _receipt_identity(local)

    result = compare_benchmark_readiness_authority(
        suite=_suite(), prepared=local, tracked=tracked
    )

    assert result["schema_version"] == 2
    assert result["frozen_source_pdf_match"] is True
    assert result["local_corpus_valid"] is True
    assert result["local_index_valid"] is True
    assert result["tracked_chunk_reproduction_match"] is True
    assert result["exact_receipt_match"] is False
    assert result["index_binary_match"] is False
    assert set(result["permitted_materialization_drift"]) == {
        "index.generation",
        "index.index_id",
        "index.index_sha256",
        "index.manifest_sha256",
        "readiness_id",
    }


def test_local_rebuild_accepts_validated_parser_and_chunk_materialization_drift() -> None:
    from src.evaluation.corpus_readiness import (
        _receipt_identity,
        compare_benchmark_readiness_authority,
    )

    tracked = json.loads(
        (ROOT / "artifacts" / "evaluation" / "benchmark-v2-corpus-readiness.json").read_text(
            encoding="utf-8"
        )
    )
    local = json.loads(json.dumps(tracked))
    local["corpus"]["chunks_digest"] = "1" * 64
    local["corpus"]["corpus_id"] = "2" * 64
    local["corpus"]["manifest_sha256"] = "3" * 64
    local["corpus"]["raw_chunks_sha256"] = "4" * 64
    for index, paper_id in enumerate(local["ordered_paper_ids"], start=5):
        local["corpus"]["per_paper"][paper_id]["canonical_chunk_sha256"] = str(index) * 64
    local["index"]["metadata_digest"] = "a" * 64
    local["index"]["metadata_sha256"] = "b" * 64
    local["index"]["index_sha256"] = "c" * 64
    local["index"]["index_id"] = "d" * 64
    local["index"]["generation"] = "d" * 16 + "-benchmark-v2"
    local["index"]["manifest_sha256"] = "e" * 64
    local["readiness_id"] = _receipt_identity(local)

    result = compare_benchmark_readiness_authority(
        suite=_suite(), prepared=local, tracked=tracked
    )

    assert result["frozen_source_pdf_match"] is True
    assert result["local_corpus_valid"] is True
    assert result["local_index_valid"] is True
    assert result["tracked_chunk_reproduction_match"] is False
    assert result["exact_receipt_match"] is False
    assert result["reason"] == (
        "validated_local_materialization_for_unpinned_parser_and_embedding_runtime"
    )
    assert "corpus.raw_chunks_sha256" in result["content_derived_drift"]
    assert "index.metadata_digest" in result["content_derived_drift"]


def test_local_rebuild_rejects_immutable_source_authority_drift() -> None:
    from src.evaluation.corpus_readiness import (
        _receipt_identity,
        compare_benchmark_readiness_authority,
    )

    tracked = json.loads(
        (ROOT / "artifacts" / "evaluation" / "benchmark-v2-corpus-readiness.json").read_text(
            encoding="utf-8"
        )
    )
    local = json.loads(json.dumps(tracked))
    local["rights"]["pdf_redistribution"] = "allowed"
    local["readiness_id"] = _receipt_identity(local)

    with pytest.raises(BenchmarkCorpusPreparationError, match="rights policy mismatch"):
        compare_benchmark_readiness_authority(
            suite=_suite(), prepared=local, tracked=tracked
        )
