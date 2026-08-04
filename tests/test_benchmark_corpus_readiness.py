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
    # Recompute the dependent readiness identity through the private helper's
    # public validator contract by reproducing the canonical identity shape.
    from src.evaluation.corpus_readiness import _receipt_identity

    local["readiness_id"] = _receipt_identity(local)

    result = compare_benchmark_readiness_authority(
        suite=_suite(), prepared=local, tracked=tracked
    )

    assert result["frozen_corpus_match"] is True
    assert result["local_index_valid"] is True
    assert result["exact_receipt_match"] is False
    assert result["index_binary_match"] is False
    assert set(result["allowed_index_drift"]) == {
        "index.generation",
        "index.index_id",
        "index.index_sha256",
        "index.manifest_sha256",
        "readiness_id",
    }


def test_local_rebuild_rejects_chunk_content_drift() -> None:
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
    local["corpus"]["raw_chunks_sha256"] = "4" * 64
    local["readiness_id"] = _receipt_identity(local)

    with pytest.raises(BenchmarkCorpusPreparationError, match="raw_chunks_sha256"):
        compare_benchmark_readiness_authority(
            suite=_suite(), prepared=local, tracked=tracked
        )
