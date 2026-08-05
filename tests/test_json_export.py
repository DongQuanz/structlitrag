"""Canonical, lossless, and fail-closed workspace JSON export tests."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.components.workspace import new_workspace_state
from app.readiness import FixedLocalInputs
from app.workspace_export import build_active_workspace_export
from scripts.check_artifacts import scan_paths
from src.application.index_manifest import IndexBuildConfig, IndexManifest
from src.application.models import AnalysisRun, CorpusManifest, canonical_records_digest
from src.dimensions import CANONICAL_DIMENSIONS
from src.output import (
    MATRIX_SCHEMA_VERSION,
    WORKSPACE_EXPORT_FIELDS,
    WORKSPACE_EXPORT_KIND,
    WORKSPACE_EXPORT_SCHEMA_VERSION,
    WorkspaceExportValidationError,
    WorkspaceExportWriteError,
    build_literature_matrix,
    build_workspace_export,
    canonical_workspace_json_bytes,
    load_workspace_export,
    validate_workspace_export,
    workspace_export_to_dict,
    write_workspace_export_atomic,
)

APPLICATION_FIXTURES = Path(__file__).parent / "fixtures" / "application"
GOLDEN = Path(__file__).parent / "fixtures" / "exports" / "workspace-v1.json"

SOFTWARE_COMMIT = "7647691a5bc5dbeded1488fba89edd15f238e8d1"
CLIENT_POLICY_ID = "c" * 64
PROMPT_HASHES = {
    "extraction": "d" * 64,
    "synthesis": "e" * 64,
    "repair": "f" * 64,
}
HAIKU_MODEL = {"id": "claude-haiku-test", "revision": "2026-01-01"}
SONNET_MODEL = {"id": "claude-sonnet-test", "revision": "2026-01-02"}
TOPIC = "deterministic attention"
EXPORTED_AT = "2026-07-29T12:00:00Z"
PAPER_IDS = ("1809.04281v3", "2002.00741v1")
SPRINT2_FIELDS = {
    "topic",
    "dimension",
    "top_k",
    "n_papers",
    "paper_summaries",
    "synthesis",
    "status",
    "generation_mode",
    "contract_compliant",
    "fallback_reason",
    "warnings",
    "citations_validated",
    "validation_failures",
    "observed_word_count",
    "observed_sentence_count",
    "observed_citations",
    "unknown_citations",
    "citation_validation_details",
    "model_stages",
}


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((APPLICATION_FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def _corpus(
    *,
    title: str = "Synthetic Attention Study",
    author: str = "A. Smith",
    source: str = "arxiv",
    reverse_papers: bool = False,
    extension_value: str = "curated synthetic corpus",
) -> CorpusManifest:
    papers = [
        {
            "paper_id": PAPER_IDS[0],
            "source": source,
            "source_version": "v3",
            "title": title,
            "authors": [author],
            "year": 2018,
            "acquisition_url": "https://arxiv.org/abs/1809.04281v3",
            "license_when_known": None,
            "rights_status": "review-required",
            "pdf_sha256_when_local": "8" * 64,
            "content_sha256": "1" * 64,
        },
        {
            "paper_id": PAPER_IDS[1],
            "source_version": "v1",
            "content_sha256": "2" * 64,
            "title": "Synthetic Temporal Study",
            "authors": ["B. Lee"],
            "year": 2020,
        },
    ]
    if reverse_papers:
        papers.reverse()
    chunks_digest = canonical_records_digest(
        [
            {"chunk_id": f"{PAPER_IDS[0]}:0001", "text_sha256": "3" * 64},
            {"chunk_id": f"{PAPER_IDS[1]}:0001", "text_sha256": "4" * 64},
        ],
        sort_key="chunk_id",
    )
    return CorpusManifest.create(
        name="StructLitRAG canonical export fixture",
        created_at="2026-07-29T08:00:00Z",
        papers=papers,
        parser={
            "implementation_version": "pdf-parser-v1",
            "config": {"two_column": True},
        },
        chunking={
            "implementation_version": "chunker-v1",
            "tokenizer_id": "cl100k_base",
            "chunk_size": 512,
            "overlap": 64,
        },
        chunks_digest=chunks_digest,
        extensions={
            "corpus_policy_version": 1,
            "redistribution_policy": extension_value,
            "chunk_count": 2,
        },
    )


def _index(corpus: CorpusManifest) -> IndexManifest:
    return IndexManifest.create(
        corpus=corpus,
        config=IndexBuildConfig(
            provider="local",
            model="sentence-transformers-test",
            revision="fixture-v1",
            dimension=384,
            normalized=True,
            index_type="IndexFlatIP",
            metadata_schema_version=1,
        ),
        created_at="2026-07-29T08:05:00Z",
        chunk_count=2,
        metadata_digest="5" * 64,
        index_sha256="6" * 64,
        metadata_sha256="7" * 64,
        extensions={"build_policy_version": "index-build-v1"},
    )


def _add_provenance(result: dict[str, Any]) -> None:
    snapshot: list[dict[str, Any]] = []
    registry: list[dict[str, Any]] = []
    for rank, paper_id in enumerate(PAPER_IDS, start=1):
        summary = result["paper_summaries"].get(paper_id)
        if not isinstance(summary, dict):
            continue
        chunk_id = f"{paper_id}:0001"
        retrieval_ref = f"retrieval:{rank:04d}:{chunk_id}"
        grounding_key = "Smith2018" if rank == 1 else "Lee2020"
        summary.update(
            {
                "paper_id": paper_id,
                "provenance_status": "available",
                "grounding_key": grounding_key,
                "source_chunk_ids": [chunk_id],
                "retrieval_refs": [retrieval_ref],
            }
        )
        snapshot.append(
            {
                "retrieval_ref": retrieval_ref,
                "chunk_id": chunk_id,
                "paper_id": paper_id,
                "score": 0.91 if rank == 1 else 0.82,
                "text_ref": f"chunk:{chunk_id}",
                "char_offset": 120 if rank == 1 else None,
            }
        )
        registry.append(
            {
                "paper_id": paper_id,
                "grounding_key": grounding_key,
                "render_number": rank,
            }
        )
    result["retrieval_snapshot"] = snapshot
    result["citation_registry"] = registry


def _run(
    *,
    corpus: CorpusManifest,
    index: IndexManifest,
    dimension: str,
    fixture: str,
    suffix: str,
    second: int,
    topic: str = TOPIC,
    repaired: bool = False,
    one_unavailable: bool = False,
) -> AnalysisRun:
    result = _fixture(fixture)
    result["topic"] = topic
    result["dimension"] = dimension
    _add_provenance(result)
    if repaired:
        result["model_stages"]["synthesis"].update(
            {
                "status": "success_after_repair",
                "attempts": 2,
                "repair_attempted": True,
                "repair_api_completed": True,
                "initial_validation_failures": ["missing_terminal_citation"],
            }
        )
    if one_unavailable:
        summary = result["paper_summaries"][PAPER_IDS[1]]
        summary["summary"] = "Insufficient evidence."
        summary["evidence_status"] = "unavailable"
    timestamp = f"2026-07-29T10:00:{second:02d}Z"
    run = AnalysisRun.from_sprint2_result(
        result,
        corpus_id=corpus.corpus_id,
        index_id=index.index_id,
        software_commit=SOFTWARE_COMMIT,
        started_at=timestamp,
        completed_at=f"2026-07-29T10:01:{second:02d}Z",
        haiku_model=HAIKU_MODEL,
        sonnet_model=SONNET_MODEL,
        prompt_hashes=PROMPT_HASHES,
        client_policy_id=CLIENT_POLICY_ID,
        retrieval_policy_version="dimension-retrieval-v1",
        extraction_policy_version="haiku-extraction-v1",
        synthesis_policy_version="sonnet-synthesis-v1",
        usage={"input_tokens": 101 + second, "output_tokens": 51, "cost_units": 0.125},
        latency_ms=3000 + second,
        extensions={
            "prompt_versions": {
                "extraction": "extraction-v1",
                "synthesis": "synthesis-v1",
                "repair": "repair-v1",
            }
        },
    )
    record = run.to_dict()
    record["run_id"] = f"{run.logical_run_key[:12]}-20260729T1000{second:02d}Z-{suffix}"
    return AnalysisRun.from_dict(record)


def _workspace(
    *,
    reverse_inputs: bool = False,
    topic: str = TOPIC,
    title: str = "Synthetic Attention Study",
    author: str = "A. Smith",
    source: str = "arxiv",
    manifest_extension: str = "curated synthetic corpus",
):
    corpus = _corpus(
        title=title,
        author=author,
        source=source,
        reverse_papers=reverse_inputs,
        extension_value=manifest_extension,
    )
    index = _index(corpus)
    problem = _run(
        corpus=corpus,
        index=index,
        dimension="Problem",
        fixture="success",
        suffix="problem1",
        second=0,
        topic=topic,
    )
    method = _run(
        corpus=corpus,
        index=index,
        dimension="Method",
        fixture="success",
        suffix="repair01",
        second=1,
        topic=topic,
        repaired=True,
    )
    duplicate_method = _run(
        corpus=corpus,
        index=index,
        dimension="Method",
        fixture="success",
        suffix="dupe002",
        second=1,
        topic=topic,
    )
    dataset = _run(
        corpus=corpus,
        index=index,
        dimension="Dataset",
        fixture="partial",
        suffix="dataset1",
        second=2,
        topic=topic,
    )
    results = _run(
        corpus=corpus,
        index=index,
        dimension="Results",
        fixture="degraded",
        suffix="result01",
        second=3,
        topic=topic,
        one_unavailable=True,
    )
    limitations = _run(
        corpus=corpus,
        index=index,
        dimension="Limitations",
        fixture="failed",
        suffix="failed01",
        second=4,
        topic=topic,
    )
    runs = [problem, method, duplicate_method, dataset, results, limitations]
    registry = [
        {
            "paper_id": paper["paper_id"],
            "title": paper.get("title"),
            "authors": paper.get("authors", []),
            "year": paper.get("year"),
        }
        for paper in corpus.papers
    ]
    selection = {
        "Problem": problem.run_id,
        "Method": method.run_id,
        "Dataset": dataset.run_id,
        "Results": results.run_id,
    }
    matrix = build_literature_matrix(
        corpus_id=corpus.corpus_id,
        paper_registry=registry,
        completed_runs=runs,
        selected_run_ids=selection,
        topic=topic,
    )
    outcome = {
        "state": "partial",
        "run_ids": [run.run_id for run in runs],
        "message": "Four selected dimensions completed; one dimension remains insufficient.",
    }
    supplied_runs = list(reversed(runs)) if reverse_inputs else runs
    supplied_selection = dict(reversed(selection.items())) if reverse_inputs else selection
    if reverse_inputs:
        matrix = build_literature_matrix(
            corpus_id=corpus.corpus_id,
            paper_registry=list(reversed(registry)),
            completed_runs=supplied_runs,
            selected_run_ids=supplied_selection,
            topic=topic,
        )
    export = build_workspace_export(
        exported_at=EXPORTED_AT,
        corpus_manifest=corpus,
        index_manifest=index,
        completed_analyses=supplied_runs,
        outcome=outcome,
        literature_matrix=matrix,
        paper_registry=list(reversed(registry)),
    )
    return export, corpus, index, runs, matrix, outcome


def _raw_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _review_workspace(corpus, index, runs, outcome) -> dict[str, Any]:
    workspace = new_workspace_state()
    workspace["corpus_id"] = corpus.corpus_id
    workspace["index_id"] = index.index_id
    workspace["index_generation"] = "export-generation"
    workspace["corpus"]["corpus_id"] = corpus.corpus_id
    workspace["corpus"]["paper_registry"] = [
        {
            "paper_id": paper["paper_id"],
            "title": paper.get("title"),
            "authors": paper.get("authors", []),
            "year": paper.get("year"),
        }
        for paper in corpus.papers
    ]
    workspace["analysis"]["runs"] = [run.to_dict() for run in runs]
    workspace["outcome"] = copy.deepcopy(outcome)
    return workspace


def _review_inputs(tmp_path: Path, corpus) -> FixedLocalInputs:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(corpus.to_json() + "\n", encoding="utf-8")
    return FixedLocalInputs(
        manifest_path=manifest_path,
        chunks_path=tmp_path / "chunks.json",
        index_root=tmp_path / "index",
    )


def _mutated_bytes(export, mutate) -> bytes:
    payload = workspace_export_to_dict(export)
    mutate(payload)
    return _raw_bytes(payload)


def test_schema_construction_and_exact_allowlist_are_complete_and_non_mutating() -> None:
    export, corpus, index, runs, matrix, outcome = _workspace()
    before = (
        corpus.to_dict(),
        index.to_dict(),
        [run.to_dict() for run in runs],
        matrix.to_dict(),
        copy.deepcopy(outcome),
    )

    payload = workspace_export_to_dict(export)

    assert WORKSPACE_EXPORT_SCHEMA_VERSION == 1
    assert payload["workspace_schema_version"] == 1
    assert payload["export_kind"] == WORKSPACE_EXPORT_KIND
    assert set(payload) == WORKSPACE_EXPORT_FIELDS
    assert payload["corpus_manifest"] == corpus.to_dict()
    assert payload["index_manifest"] == index.to_dict()
    assert payload["corpus_id"] == corpus.corpus_id
    assert payload["index_id"] == index.index_id
    assert payload["matrix_schema_version"] == MATRIX_SCHEMA_VERSION == 1
    assert payload["paper_registry"] == sorted(
        payload["paper_registry"], key=lambda paper: paper["paper_id"]
    )
    assert payload["analysis_runs"] == [
        run.to_dict() for run in sorted(runs, key=lambda run: (run.completed_at, run.run_id))
    ]
    assert payload["outcome"] == outcome
    assert payload["literature_matrix"] == matrix.to_dict()
    assert before == (
        corpus.to_dict(),
        index.to_dict(),
        [run.to_dict() for run in runs],
        matrix.to_dict(),
        outcome,
    )


def test_review_export_excludes_cross_corpus_history_and_rederives_active_outcome(
    tmp_path: Path,
) -> None:
    corpus_a = _corpus()
    corpus_b = CorpusManifest.create(
        name="StructLitRAG alternate corpus fixture",
        created_at="2026-07-29T08:10:00Z",
        papers=list(corpus_a.papers),
        parser=corpus_a.parser,
        chunking=corpus_a.chunking,
        chunks_digest="e" * 64,
        extensions=dict(corpus_a.extensions),
    )
    assert corpus_a.corpus_id != corpus_b.corpus_id
    index_a = _index(corpus_a)
    index_b = _index(corpus_b)
    run_a = _run(
        corpus=corpus_a,
        index=index_a,
        dimension="Method",
        fixture="success",
        suffix="corpus01",
        second=1,
    )
    run_b = _run(
        corpus=corpus_b,
        index=index_b,
        dimension="Method",
        fixture="success",
        suffix="corpus02",
        second=2,
    )
    registry_b = [
        {
            "paper_id": paper["paper_id"],
            "title": paper.get("title"),
            "authors": paper.get("authors", []),
            "year": paper.get("year"),
        }
        for paper in corpus_b.papers
    ]
    matrix_b = build_literature_matrix(
        corpus_id=corpus_b.corpus_id,
        paper_registry=registry_b,
        completed_runs=[run_b],
        selected_run_ids={"Method": run_b.run_id},
        topic=TOPIC,
    )
    workspace = _review_workspace(
        corpus_b,
        index_b,
        [run_a, run_b],
        {
            "state": "success",
            "run_ids": [run_a.run_id],
            "message": "Stale corpus A outcome.",
        },
    )
    historical_ids = [record["run_id"] for record in workspace["analysis"]["runs"]]

    export = build_active_workspace_export(
        workspace,
        matrix_b,
        inputs=_review_inputs(tmp_path, corpus_b),
        get_index_handle=lambda *_: SimpleNamespace(manifest=index_b),
    )

    exported_ids = {run.run_id for run in export.analysis_runs}
    assert run_a.run_id not in exported_ids
    assert exported_ids == {run_b.run_id}
    assert set(export.extensions["outcome"]["run_ids"]) == exported_ids
    assert [record["run_id"] for record in workspace["analysis"]["runs"]] == historical_ids


def test_review_export_excludes_same_corpus_stale_index_and_fails_without_active_run(
    tmp_path: Path,
) -> None:
    corpus = _corpus()
    index_x = _index(corpus)
    index_y = IndexManifest.create(
        corpus=corpus,
        config=IndexBuildConfig(
            provider="local",
            model="sentence-transformers-test-y",
            revision="fixture-v2",
            dimension=384,
            normalized=True,
            index_type="IndexFlatIP",
            metadata_schema_version=1,
        ),
        created_at="2026-07-29T09:05:00Z",
        chunk_count=2,
        metadata_digest="9" * 64,
        index_sha256="a" * 64,
        metadata_sha256="b" * 64,
        extensions={"build_policy_version": "index-build-v1"},
    )
    run_x = _run(
        corpus=corpus,
        index=index_x,
        dimension="Method",
        fixture="success",
        suffix="indexx01",
        second=1,
    )
    run_y = _run(
        corpus=corpus,
        index=index_y,
        dimension="Method",
        fixture="success",
        suffix="indexy01",
        second=2,
    )
    registry = [
        {
            "paper_id": paper["paper_id"],
            "title": paper.get("title"),
            "authors": paper.get("authors", []),
            "year": paper.get("year"),
        }
        for paper in corpus.papers
    ]
    matrix_y = build_literature_matrix(
        corpus_id=corpus.corpus_id,
        paper_registry=registry,
        completed_runs=[run_y],
        selected_run_ids={"Method": run_y.run_id},
        topic=TOPIC,
    )
    workspace = _review_workspace(
        corpus,
        index_y,
        [run_x, run_y],
        {"state": "success", "run_ids": [run_x.run_id], "message": "Stale index X."},
    )
    inputs = _review_inputs(tmp_path, corpus)

    def handle(*_):
        return SimpleNamespace(manifest=index_y)

    export = build_active_workspace_export(
        workspace, matrix_y, inputs=inputs, get_index_handle=handle
    )

    assert [run.run_id for run in export.analysis_runs] == [run_y.run_id]
    assert export.extensions["outcome"]["run_ids"] == [run_y.run_id]
    assert [record["run_id"] for record in workspace["analysis"]["runs"]] == [
        run_x.run_id,
        run_y.run_id,
    ]

    workspace["analysis"]["runs"] = [run_x.to_dict()]
    with pytest.raises(ValueError, match="exact active"):
        build_active_workspace_export(workspace, matrix_y, inputs=inputs, get_index_handle=handle)


def test_production_manifest_source_metadata_round_trips_and_writes(tmp_path: Path) -> None:
    export, corpus, _, _, _, _ = _workspace()
    payload = workspace_export_to_dict(export)
    paper = next(
        item for item in payload["corpus_manifest"]["papers"] if item["paper_id"] == PAPER_IDS[0]
    )

    assert paper == {
        "paper_id": "1809.04281v3",
        "source": "arxiv",
        "source_version": "v3",
        "title": "Synthetic Attention Study",
        "authors": ["A. Smith"],
        "year": 2018,
        "acquisition_url": "https://arxiv.org/abs/1809.04281v3",
        "license_when_known": None,
        "rights_status": "review-required",
        "pdf_sha256_when_local": "8" * 64,
        "content_sha256": "1" * 64,
    }
    registry = next(item for item in payload["paper_registry"] if item["paper_id"] == PAPER_IDS[0])
    assert registry == {
        "paper_id": "1809.04281v3",
        "title": "Synthetic Attention Study",
        "authors": ["A. Smith"],
        "year": 2018,
    }

    canonical = canonical_workspace_json_bytes(export)
    restored = load_workspace_export(canonical)
    assert restored.corpus_manifest.to_dict() == corpus.to_dict()
    assert canonical_workspace_json_bytes(restored) == canonical

    target = tmp_path / "production-workspace.json"
    write_workspace_export_atomic(export, target)
    assert target.read_bytes() == canonical
    assert load_workspace_export(target.read_bytes()) == export


def test_round_trip_is_lossless_for_every_run_and_sprint2_field() -> None:
    export, _, _, _, _, _ = _workspace()

    restored = load_workspace_export(canonical_workspace_json_bytes(export))

    assert restored == export
    assert workspace_export_to_dict(restored) == workspace_export_to_dict(export)
    assert [run.to_dict() for run in restored.analysis_runs] == [
        run.to_dict() for run in export.analysis_runs
    ]
    for original, loaded in zip(export.analysis_runs, restored.analysis_runs, strict=True):
        assert set(original.sprint2_result) >= SPRINT2_FIELDS
        assert loaded.to_dict() == original.to_dict()
        assert loaded.to_sprint2_result() == original.to_sprint2_result()
    assert restored.analysis_runs[0].retrieval_snapshot[0]["score"] == 0.91
    assert restored.analysis_runs[0].retrieval_snapshot[1]["char_offset"] is None
    assert restored.analysis_runs[0].usage["cost_units"] == 0.125
    assert restored.analysis_runs[0].latency_ms is not None


def test_all_statuses_repairs_duplicates_unavailable_and_matrix_isolation_survive() -> None:
    export, _, _, _, _, _ = _workspace()
    payload = workspace_export_to_dict(export)
    runs = export.analysis_runs

    assert {run.sprint2_result["status"] for run in runs} == {
        "success",
        "partial",
        "degraded",
        "failed",
    }
    repaired = next(
        run
        for run in runs
        if run.sprint2_result["model_stages"]["synthesis"]["status"] == "success_after_repair"
    )
    assert repaired.sprint2_result["model_stages"]["synthesis"]["repair_attempted"] is True
    method_runs = [run for run in runs if run.request.dimension == "Method"]
    assert len(method_runs) == 2
    assert method_runs[0].logical_run_key == method_runs[1].logical_run_key
    assert method_runs[0].run_id != method_runs[1].run_id
    cells = payload["literature_matrix"]["cells"]
    assert {cell["state"] for cell in cells} >= {"evidence", "unavailable", "not_run"}
    final_syntheses = {run.sprint2_result["synthesis"] for run in runs}
    assert not final_syntheses.intersection(
        {cell["summary"] for cell in cells if cell["summary"] is not None}
    )


def test_deterministic_ordering_canonical_bytes_and_no_implicit_identity_or_clock() -> None:
    first, _, _, _, _, _ = _workspace()
    second, _, _, _, _, _ = _workspace(reverse_inputs=True)

    first_bytes = canonical_workspace_json_bytes(first)
    second_bytes = canonical_workspace_json_bytes(second)

    assert first == second
    assert first_bytes == second_bytes == canonical_workspace_json_bytes(first)
    assert not first_bytes.endswith(b"\n")
    assert not first_bytes.startswith(b"\xef\xbb\xbf")
    assert first.exported_at == EXPORTED_AT
    assert b'"generated_at"' not in first_bytes
    assert b'"export_id"' not in first_bytes
    assert [run.completed_at for run in first.analysis_runs] == sorted(
        run.completed_at for run in first.analysis_runs
    )
    matrix = workspace_export_to_dict(first)["literature_matrix"]
    assert matrix["dimensions"] == list(CANONICAL_DIMENSIONS)
    assert [item["dimension"] for item in matrix["selected_run_ids"]] == [
        "Problem",
        "Method",
        "Dataset",
        "Results",
    ]
    assert [(cell["paper_id"], cell["dimension"]) for cell in matrix["cells"]] == [
        (paper["paper_id"], dimension)
        for paper in matrix["papers"]
        for dimension in CANONICAL_DIMENSIONS
    ]


@pytest.mark.parametrize(
    "data",
    [
        b'{"duplicate":1,"duplicate":2}',
        b"\xef\xbb\xbf{}",
        b'{"value":NaN}',
        b'{"value":Infinity}',
        b'{"value":-Infinity}',
        b"\xff",
        b"[]",
    ],
)
def test_loader_rejects_invalid_json_encodings_and_values(data: bytes) -> None:
    with pytest.raises(WorkspaceExportValidationError):
        load_workspace_export(data)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda value: value.update({"unknown": True}),
        lambda value: value.pop("outcome"),
        lambda value: value.__setitem__("workspace_schema_version", 2),
        lambda value: value["corpus_manifest"].__setitem__("name", 3),
        lambda value: value["analysis_runs"][0].__setitem__("run_id", "invalid"),
        lambda value: value["analysis_runs"].append(copy.deepcopy(value["analysis_runs"][0])),
        lambda value: value.__setitem__("index_id", "9" * 64),
        lambda value: value["paper_registry"][0].__setitem__("title", "Mismatch"),
        lambda value: value["literature_matrix"]["selected_run_ids"][0].__setitem__(
            "run_id", "unknown-run"
        ),
        lambda value: value["literature_matrix"]["selected_run_ids"][0].__setitem__(
            "dimension", "Method"
        ),
        lambda value: value["literature_matrix"].__setitem__("topic", "another topic"),
        lambda value: value["literature_matrix"]["cells"].__setitem__(
            slice(0, 2),
            list(reversed(value["literature_matrix"]["cells"][0:2])),
        ),
        lambda value: value["literature_matrix"]["cells"][0]["retrieval_refs"].clear(),
    ],
)
def test_loader_rejects_schema_and_cross_reference_drift(mutate) -> None:
    export, _, _, _, _, _ = _workspace()

    with pytest.raises(WorkspaceExportValidationError):
        load_workspace_export(_mutated_bytes(export, mutate))


def test_loader_rejects_foreign_corpus_runs_and_noncanonical_bytes() -> None:
    export, _, _, _, _, _ = _workspace()
    foreign_corpus = _corpus(title="Foreign corpus paper")
    foreign_index = _index(foreign_corpus)
    foreign = _run(
        corpus=foreign_corpus,
        index=foreign_index,
        dimension="Problem",
        fixture="success",
        suffix="foreign1",
        second=5,
    )
    foreign_bytes = _mutated_bytes(
        export,
        lambda value: value["analysis_runs"].__setitem__(0, foreign.to_dict()),
    )
    with pytest.raises(WorkspaceExportValidationError):
        load_workspace_export(foreign_bytes)

    canonical = canonical_workspace_json_bytes(export)
    payload = workspace_export_to_dict(export)
    noncanonical_order = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    assert noncanonical_order != canonical
    with pytest.raises(WorkspaceExportValidationError):
        load_workspace_export(noncanonical_order)
    with pytest.raises(WorkspaceExportValidationError):
        load_workspace_export(canonical + b"\n")


@pytest.mark.parametrize(
    "prohibited",
    [
        "/home/alice/private/paper.pdf",
        r"C:\Users\Alice\private\paper.pdf",
        r"\\localserver\private\paper.pdf",
        "data/cache/private.pdf",
        "exports/workspace.json",
        "file:///private/paper.pdf",
        "~/private/paper.pdf",
        "sk-ant-exampleCredential123456",
        "Bearer privateToken123456",
        "Traceback (most recent call last): hidden",
        "RuntimeError: provider detail",
        'raw_prompt={"instruction":"private"}',
        'provider_request={"model":"private"}',
        'provider_response={"result":"private"}',
        '{"messages":[{"role":"user","content":"private"}]}',
        "TextBlock(text='private')",
        "%PDF-1.7 private binary",
        "http://localhost:9000/private",
    ],
)
def test_security_rejects_prohibited_fragments_without_echoing_them(prohibited: str) -> None:
    export, _, _, _, _, _ = _workspace()
    record = export.analysis_runs[0].to_dict()
    record["sprint2_result"]["warnings"] = [prohibited]
    unsafe = AnalysisRun.from_dict(record)

    with pytest.raises(WorkspaceExportValidationError) as caught:
        build_workspace_export(
            exported_at=export.exported_at,
            corpus_manifest=export.corpus_manifest,
            index_manifest=export.extensions["index_manifest"],
            completed_analyses=[unsafe, *export.analysis_runs[1:]],
            outcome=export.extensions["outcome"],
            literature_matrix=export.extensions["literature_matrix"],
        )
    assert prohibited not in str(caught.value)


@pytest.mark.parametrize(
    ("location", "value"),
    [
        ("topic", "file:///private/topic"),
        ("title", "/home/alice/private/title"),
        ("author", r"C:\Users\Alice\Author"),
        ("source", "file:///private/source"),
        ("manifest", 'provider_response={"result":"private"}'),
        ("summary", "RuntimeError: private summary"),
        ("synthesis", "sk-ant-exampleCredential123456"),
        ("fallback", "data/cache/private"),
        ("model_stage", "TextBlock(text='private')"),
        ("outcome", "Traceback (most recent call last): private"),
    ],
)
def test_security_boundary_covers_every_allowlisted_prose_location(
    location: str,
    value: str,
) -> None:
    if location in {"topic", "title", "author", "source", "manifest"}:
        kwargs = {
            "topic": value if location == "topic" else TOPIC,
            "title": value if location == "title" else "Synthetic Attention Study",
            "author": value if location == "author" else "A. Smith",
            "source": value if location == "source" else "arxiv",
            "manifest_extension": (value if location == "manifest" else "curated synthetic corpus"),
        }
        with pytest.raises(WorkspaceExportValidationError):
            _workspace(**kwargs)
        return

    export, _, _, _, _, _ = _workspace()
    runs = list(export.analysis_runs)
    record = runs[0].to_dict()
    result = record["sprint2_result"]
    if location == "summary":
        result["paper_summaries"][PAPER_IDS[0]]["summary"] = value
    elif location == "synthesis":
        result["synthesis"] = value
    elif location == "fallback":
        result["fallback_reason"] = value
    elif location == "model_stage":
        result["model_stages"]["synthesis"]["model"] = value
    runs[0] = AnalysisRun.from_dict(record)
    outcome = copy.deepcopy(export.extensions["outcome"])
    if location == "outcome":
        outcome["message"] = value
    with pytest.raises(WorkspaceExportValidationError):
        build_workspace_export(
            exported_at=export.exported_at,
            corpus_manifest=export.corpus_manifest,
            index_manifest=export.extensions["index_manifest"],
            completed_analyses=runs,
            outcome=outcome,
            literature_matrix=export.extensions["literature_matrix"],
        )


@pytest.mark.parametrize(
    "key",
    [
        "apiKey",
        "rawErrors",
        "systemPrompt",
        "providerRequest",
        "providerResponsePayload",
        "requestBody",
        "sdkPayload",
        "toolCalls",
        "fullText",
        "sourceText",
        "chunkText",
        "pdfBytes",
        "indexData",
        "sourceLookup",
        "runtimeHandle",
    ],
)
def test_security_rejects_prohibited_additive_keys(key: str) -> None:
    export, _, _, _, _, _ = _workspace()
    record = export.analysis_runs[0].to_dict()
    record["sprint2_result"][key] = "otherwise safe value"
    unsafe = AnalysisRun.from_dict(record)

    with pytest.raises(WorkspaceExportValidationError):
        build_workspace_export(
            exported_at=export.exported_at,
            corpus_manifest=export.corpus_manifest,
            index_manifest=export.extensions["index_manifest"],
            completed_analyses=[unsafe, *export.analysis_runs[1:]],
            outcome=export.extensions["outcome"],
            literature_matrix=export.extensions["literature_matrix"],
        )


@pytest.mark.parametrize(
    "location",
    [
        "analysis_run_extension",
        "sprint2_result_extension",
        "outcome",
        "matrix_cell",
        "corpus_manifest_extension",
        "index_manifest_extension",
    ],
)
def test_source_key_is_rejected_outside_manifest_paper_coordinate(location: str) -> None:
    export, _, _, _, _, _ = _workspace()
    prohibited = "unapproved source value"

    def mutate(payload: dict[str, Any]) -> None:
        if location == "analysis_run_extension":
            payload["analysis_runs"][0]["extensions"]["source"] = prohibited
        elif location == "sprint2_result_extension":
            payload["analysis_runs"][0]["sprint2_result"]["source"] = prohibited
        elif location == "outcome":
            payload["outcome"]["source"] = prohibited
        elif location == "matrix_cell":
            payload["literature_matrix"]["cells"][0]["source"] = prohibited
        elif location == "corpus_manifest_extension":
            payload["corpus_manifest"]["extensions"]["source"] = prohibited
        else:
            payload["index_manifest"]["extensions"]["source"] = prohibited

    with pytest.raises(WorkspaceExportValidationError) as caught:
        load_workspace_export(_mutated_bytes(export, mutate))

    assert caught.value.code in {
        "analysis_run_invalid",
        "matrix_invalid",
        "outcome_invalid",
        "prohibited_content",
    }
    assert prohibited not in str(caught.value)
    assert "corpus_manifest" not in str(caught.value)


def test_provider_payload_with_source_field_remains_rejected_content_free() -> None:
    export, _, _, _, _, _ = _workspace()
    record = export.analysis_runs[0].to_dict()
    prohibited = "provider-private-source"
    record["extensions"]["providerResponsePayload"] = {
        "source": prohibited,
        "content": "otherwise safe",
    }
    unsafe = AnalysisRun.from_dict(record)

    with pytest.raises(WorkspaceExportValidationError) as caught:
        build_workspace_export(
            exported_at=export.exported_at,
            corpus_manifest=export.corpus_manifest,
            index_manifest=export.extensions["index_manifest"],
            completed_analyses=[unsafe, *export.analysis_runs[1:]],
            outcome=export.extensions["outcome"],
            literature_matrix=export.extensions["literature_matrix"],
        )

    assert caught.value.code == "prohibited_content"
    assert prohibited not in str(caught.value)


def test_security_positive_regressions_preserve_safe_academic_payloads() -> None:
    export, _, _, _, _, _ = _workspace(title="Café attention with λ-normalization")
    canonical = canonical_workspace_json_bytes(export)
    restored = load_workspace_export(canonical)
    payload = workspace_export_to_dict(restored)

    assert "Café attention with λ-normalization" in canonical.decode("utf-8")
    assert "[Smith2018]" in canonical.decode("utf-8")
    assert "claude-haiku-test" in canonical.decode("utf-8")
    assert payload["analysis_runs"][0]["retrieval_snapshot"][0]["score"] == 0.91
    assert payload["analysis_runs"][0]["retrieval_snapshot"][1]["char_offset"] is None


def test_run_and_matrix_provenance_are_traceable_without_final_synthesis_in_cells() -> None:
    export, _, _, _, _, _ = _workspace()
    payload = workspace_export_to_dict(export)
    selected = payload["literature_matrix"]["selected_run_ids"][1]
    run = next(item for item in payload["analysis_runs"] if item["run_id"] == selected["run_id"])
    evidence = run["sprint2_result"]["paper_summaries"][PAPER_IDS[0]]
    snapshot = next(
        item
        for item in run["retrieval_snapshot"]
        if item["retrieval_ref"] == evidence["retrieval_refs"][0]
    )
    cell = next(
        item
        for item in payload["literature_matrix"]["cells"]
        if item["paper_id"] == PAPER_IDS[0] and item["dimension"] == selected["dimension"]
    )

    assert run["request"]["dimension"] == "Method"
    assert snapshot["chunk_id"] == evidence["source_chunk_ids"][0]
    assert cell["run_id"] == run["run_id"]
    assert cell["retrieval_refs"] == evidence["retrieval_refs"]
    assert cell["source_chunk_ids"] == evidence["source_chunk_ids"]
    assert run["sprint2_result"]["synthesis"] not in {
        matrix_cell["summary"]
        for matrix_cell in payload["literature_matrix"]["cells"]
        if matrix_cell["summary"] is not None
    }


def test_atomic_first_write_and_valid_replacement(tmp_path: Path) -> None:
    export, _, _, _, _, _ = _workspace()
    target = tmp_path / "workspace.json"

    write_workspace_export_atomic(export, target)
    assert target.read_bytes() == canonical_workspace_json_bytes(export)
    assert load_workspace_export(target.read_bytes()) == export

    replacement = replace(export, exported_at="2026-07-29T12:30:00Z")
    write_workspace_export_atomic(replacement, target)
    assert target.read_bytes() == canonical_workspace_json_bytes(replacement)
    assert not list(tmp_path.glob(".workspace.json.*.tmp"))


@pytest.mark.parametrize("failure", ["mkstemp", "write", "fsync", "verify", "replace"])
def test_atomic_failures_preserve_target_and_clean_temporary_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    export, _, _, _, _, _ = _workspace()
    target = tmp_path / "workspace.json"
    previous = b"previous artifact bytes"
    target.write_bytes(previous)

    if failure == "mkstemp":
        monkeypatch.setattr(
            "src.output.json_export.tempfile.mkstemp",
            lambda **_: (_ for _ in ()).throw(OSError("private failure")),
        )
    elif failure == "write":
        import os

        real_fdopen = os.fdopen

        class FailingTemporaryFile:
            def __init__(self, descriptor: int) -> None:
                self.file = real_fdopen(descriptor, "wb")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return self.file.__exit__(*args)

            def write(self, _: bytes) -> None:
                raise OSError("private failure")

        monkeypatch.setattr(
            "src.output.json_export.os.fdopen",
            lambda descriptor, _: FailingTemporaryFile(descriptor),
        )
    elif failure == "fsync":
        monkeypatch.setattr(
            "src.output.json_export.os.fsync",
            lambda _: (_ for _ in ()).throw(OSError("private failure")),
        )
    elif failure == "verify":
        monkeypatch.setattr(
            "src.output.json_export.load_workspace_export",
            lambda _: (_ for _ in ()).throw(
                WorkspaceExportValidationError("injected_validation_failure")
            ),
        )
    else:
        monkeypatch.setattr(
            "src.output.json_export.os.replace",
            lambda *_: (_ for _ in ()).throw(OSError("private failure")),
        )

    with pytest.raises(WorkspaceExportWriteError) as caught:
        write_workspace_export_atomic(export, target)

    assert target.read_bytes() == previous
    assert not list(tmp_path.glob(".workspace.json.*.tmp"))
    assert "private" not in str(caught.value)
    assert str(target) not in str(caught.value)


def test_prewrite_serialization_and_validation_failures_never_touch_target(
    tmp_path: Path,
) -> None:
    export, _, _, _, _, _ = _workspace()
    target = tmp_path / "workspace.json"
    target.write_bytes(b"previous artifact bytes")
    invalid = replace(export, extensions={"export_kind": WORKSPACE_EXPORT_KIND})

    with pytest.raises(WorkspaceExportValidationError):
        write_workspace_export_atomic(invalid, target)

    assert target.read_bytes() == b"previous artifact bytes"
    assert not list(tmp_path.glob(".workspace.json.*.tmp"))


def test_prohibited_content_never_enters_temporary_or_target_file(tmp_path: Path) -> None:
    export, _, _, _, _, _ = _workspace()
    target = tmp_path / "workspace.json"
    records = list(export.analysis_runs)
    unsafe_record = records[1].to_dict()
    prohibited = "sk-ant-exampleCredential123456"
    unsafe_record["sprint2_result"]["warnings"] = [prohibited]
    records[1] = AnalysisRun.from_dict(unsafe_record)
    unsafe_export = replace(export, analysis_runs=tuple(records))

    with pytest.raises(WorkspaceExportValidationError) as caught:
        write_workspace_export_atomic(unsafe_export, target)

    assert prohibited not in str(caught.value)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_no_runtime_service_or_ui_dependencies_enter_output_layer() -> None:
    source = (Path(__file__).parents[1] / "src" / "output" / "exporter.py").read_text(
        encoding="utf-8"
    ) + (Path(__file__).parents[1] / "src" / "output" / "json_export.py").read_text(
        encoding="utf-8"
    )
    import_lines = [
        line.strip() for line in source.splitlines() if line.startswith(("import ", "from "))
    ]
    for forbidden in (
        "import streamlit",
        "from app",
        "import app",
        "index_service",
        "orchestrator",
        "source_loader",
        "anthropic",
        "requests",
        "httpx",
    ):
        assert not any(line.startswith(forbidden) for line in import_lines)


def test_golden_fixture_is_exact_canonical_loadable_and_policy_safe() -> None:
    export, _, _, _, _, _ = _workspace()
    expected = canonical_workspace_json_bytes(export)
    actual = GOLDEN.read_bytes()

    assert actual == expected
    restored = load_workspace_export(actual)
    validate_workspace_export(restored)
    assert restored == export
    assert canonical_workspace_json_bytes(restored) == actual
    scan = scan_paths([GOLDEN])
    assert scan.files_scanned == 1
    assert scan.findings == ()
