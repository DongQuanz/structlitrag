"""Focused, deterministic acceptance for the complete application contract."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import socket
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.check_artifacts import scan_paths
from src.application import EVALUATION_CLIENT_POLICY, AnalysisRequest
from src.application.index_manifest import IndexManifest
from src.application.orchestrator import (
    AnalysisWorkspace,
    CompletedRerunAuthorization,
    analyze,
    analyze_all,
)
from src.dimensions import CANONICAL_DIMENSIONS
from src.output import (
    CITATION_EXPORT_FORMAT_VERSION,
    MARKDOWN_FORMAT_VERSION,
    MATRIX_SCHEMA_VERSION,
    WORKSPACE_EXPORT_SCHEMA_VERSION,
    build_literature_matrix,
    build_workspace_citation_records,
    build_workspace_export,
    canonical_workspace_json_bytes,
    load_workspace_export,
    render_workspace_bibtex,
    render_workspace_citations,
    render_workspace_markdown,
    workspace_export_to_dict,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EXPORT_ROOT = REPOSITORY_ROOT / "tests" / "fixtures" / "exports"
GOLDEN_JSON = EXPORT_ROOT / "workspace-v1.json"
GOLDEN_MARKDOWN = EXPORT_ROOT / "expected_workspace.md"
GOLDEN_CITATIONS = EXPORT_ROOT / "expected_workspace.citations.txt"
GOLDEN_BIBTEX = EXPORT_ROOT / "expected_workspace.bib"
PUBLIC_DOCUMENTS = (
    REPOSITORY_ROOT / "README.md",
    REPOSITORY_ROOT / "docs" / "application-usage.md",
    REPOSITORY_ROOT / "docs" / "architecture.md",
    REPOSITORY_ROOT / "docs" / "artifact-policy.md",
)

CORPUS_ID = "9e0a6894ecd5b66d4f75ea213af39dac8a4d83749e3961f341d1cf016466b107"
INDEX_ID = "e71fe989cc991c41171f01e89c55248d3616f50815b2b5f1921673aa6c339555"
METHOD_RUN_ID = "bc5dd305e8f2-20260729T100001Z-repair01"
TRACE_PAPER_ID = "1809.04281v3"
TRACE_RETRIEVAL_REF = "retrieval:0001:1809.04281v3:0001"
TRACE_CHUNK_ID = "1809.04281v3:0001"
TRACE_SUMMARY = "The paper applies self-attention to sequence modeling."

SYNTHETIC_PREDECESSORS = [
    ("synthetic-stage-a", "1" * 40),
    ("synthetic-stage-b", "2" * 40),
    ("synthetic-stage-c", "3" * 40),
    ("synthetic-stage-d", "4" * 40),
    ("synthetic-stage-e", "5" * 40),
]
SYNTHETIC_CORPUS_ID = "6" * 64
SYNTHETIC_INDEX_ID = "7" * 64
SYNTHETIC_CLIENT_POLICY_ID = "8" * 64
SYNTHETIC_PROMPT_HASHES = {
    "extraction": "9" * 64,
    "repair": "a" * 64,
    "synthesis": "b" * 64,
}
EXPECTED_CONTRACT_VERSIONS = {
    "citation_export_format": 1,
    "corpus_manifest_schema": 1,
    "index_manifest_schema": 1,
    "markdown_format": 1,
    "matrix_schema": 1,
    "workspace_schema": 1,
}
EXPECTED_STATES = {
    "workspace_states": ["not_run", "success", "partial", "degraded", "failed"],
    "run_states": ["success", "partial", "degraded", "failed"],
    "outcome_states": [
        "success",
        "success_after_repair",
        "partial",
        "degraded",
        "failed",
        "insufficient_evidence",
        "unavailable_evidence",
        "not_run",
    ],
    "matrix_cell_states": ["not_run", "unavailable", "evidence", "structural_error"],
    "evidence_states": ["usable", "unavailable"],
    "extraction_states": ["success", "degraded", "not_run"],
    "provenance_states": ["available", "unavailable"],
    "generation_states": ["claude_haiku", "claude_sonnet", "local_fallback", "none"],
    "model_stage_states": [
        "success",
        "success_after_repair",
        "degraded",
        "not_run",
        "api_error",
        "validation_failed",
        "repair_api_error",
        "validation_failed_after_repair",
        "unknown",
    ],
}
EXPECTED_ARTIFACTS = {
    "canonical_json": (
        GOLDEN_JSON,
        34474,
        "e5e450445eeb59a49bbc43e268a09e3124cf4005b43ab9c3aaa68fc4ed062502",
        "canonical_workspace",
    ),
    "markdown": (
        GOLDEN_MARKDOWN,
        35041,
        "49126f93aafa7c7a360d90959eed8dda3230dec79cdd3985c1117ab9533a35b7",
        "derived_from_canonical_json_workspace",
    ),
    "citation": (
        GOLDEN_CITATIONS,
        1112,
        "b46f108f1e5e7d1e677a8f5296c56d68afadee2e3d6330fd1bb092021954fbfb",
        "derived_from_canonical_json_workspace",
    ),
    "bibtex": (
        GOLDEN_BIBTEX,
        415,
        "c0ad62ec2c19e5435609b3a885366cbbfe3a3ae0b031623195d52e192df2d2f6",
        "derived_from_canonical_json_workspace",
    ),
}


def _golden_export() -> Any:
    return load_workspace_export(GOLDEN_JSON.read_bytes())


def _request(dimension: str = "Problem") -> AnalysisRequest:
    return AnalysisRequest.create(
        corpus_id=CORPUS_ID,
        index_id=INDEX_ID,
        topic="deterministic attention",
        dimension=dimension,
        top_k=5,
        search_k=50,
        retrieval_policy_version="dimension-retrieval-v1",
        extraction_policy_version="haiku-extraction-v1",
        synthesis_policy_version="sonnet-synthesis-v1",
    )


def _workspace() -> AnalysisWorkspace:
    return AnalysisWorkspace(
        corpus_id=CORPUS_ID,
        index_id=INDEX_ID,
        index_dir="offline-index",
        chunks_path="offline-chunks.json",
        software_commit="7647691a5bc5dbeded1488fba89edd15f238e8d1",
        client_policy_id=EVALUATION_CLIENT_POLICY.policy_id,
        haiku_model={"id": "claude-haiku-test", "revision": "2026-01-01"},
        sonnet_model={"id": "claude-sonnet-test", "revision": "2026-01-02"},
        prompt_hashes={
            "extraction": "d" * 64,
            "synthesis": "e" * 64,
            "repair": "f" * 64,
        },
    )


def _chunks(dimension: str) -> list[dict[str, Any]]:
    if dimension == "Limitations":
        return []
    return [
        {
            "chunk_id": TRACE_CHUNK_ID,
            "paper_id": TRACE_PAPER_ID,
            "title": "Synthetic Attention Study",
            "authors": "A. Smith",
            "year": 2018,
            "text": f"Sanitized {dimension} evidence for the attention study.",
            "score": 0.91,
            "char_offset": 120,
        },
        {
            "chunk_id": "2002.00741v1:0001",
            "paper_id": "2002.00741v1",
            "title": "Synthetic Temporal Study",
            "authors": "B. Lee",
            "year": 2020,
            "text": f"Sanitized {dimension} evidence for the temporal study.",
            "score": 0.82,
            "char_offset": None,
        },
    ]


def _paper_summaries(
    chunks: list[dict[str, Any]],
    dimension: str,
    retrieval_snapshot: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    snapshots = {str(record["chunk_id"]): record for record in retrieval_snapshot}
    summaries: dict[str, dict[str, Any]] = {}
    for render_number, chunk in enumerate(chunks, start=1):
        paper_id = str(chunk["paper_id"])
        chunk_id = str(chunk["chunk_id"])
        degraded = dimension == "Dataset" and render_number == 1
        unavailable = dimension == "Results" and render_number == 2
        if unavailable:
            summary = "Insufficient evidence."
        elif dimension == "Method" and render_number == 1:
            summary = TRACE_SUMMARY
        else:
            summary = f"{paper_id} has bounded {dimension.lower()} evidence."
        summaries[paper_id] = {
            "paper_id": paper_id,
            "summary": summary,
            "title": chunk["title"],
            "authors": chunk["authors"],
            "year": chunk["year"],
            "extraction_status": "not_run"
            if unavailable
            else "degraded"
            if degraded
            else "success",
            "generation_mode": (
                "none" if unavailable else "local_fallback" if degraded else "claude_haiku"
            ),
            "model": None if unavailable or degraded else "claude-haiku-test",
            "fallback_reason": "extraction_failure" if degraded else None,
            "error_type": "OSError" if degraded else None,
            "evidence_status": "unavailable" if unavailable else "usable",
            "provenance_status": "available",
            "source_chunk_ids": [chunk_id],
            "retrieval_refs": [str(snapshots[chunk_id]["retrieval_ref"])],
            "grounding_key": "Smith2018" if render_number == 1 else "Lee2020",
            "citation_render_number": render_number,
        }
    return summaries


def _synthesis_outcome(
    paper_summaries: dict[str, dict[str, Any]],
    dimension: str,
) -> dict[str, Any]:
    statuses = {
        "Problem": "success",
        "Method": "success",
        "Dataset": "partial",
        "Results": "degraded",
        "Limitations": "failed",
    }
    status = statuses[dimension]
    failed = status == "failed"
    degraded = status == "degraded"
    partial = status == "partial"
    repaired = dimension == "Method"
    registry = [
        {
            "paper_id": paper_id,
            "grounding_key": summary["grounding_key"],
            "render_number": summary["citation_render_number"],
        }
        for paper_id, summary in paper_summaries.items()
    ]
    return {
        "synthesis": (
            "Insufficient context for this dimension."
            if failed
            else f"Bounded {dimension.lower()} synthesis [Smith2018] [Lee2020]."
        ),
        "status": status,
        "generation_mode": "none" if failed else "local_fallback" if degraded else "claude_sonnet",
        "contract_compliant": not failed and not degraded,
        "fallback_reason": (
            "insufficient_context" if failed else "synthesis_api_error" if degraded else None
        ),
        "warnings": (
            ["No relevant paper summaries were available for synthesis."]
            if failed
            else ["One or more paper summaries used local extraction fallback."]
            if partial
            else ["Claude synthesis was unavailable; local fallback was returned."]
            if degraded
            else []
        ),
        "citations_validated": not failed and not degraded,
        "citation_registry": registry,
        "validation_failures": ["insufficient_cross_paper_evidence"] if failed else [],
        "observed_word_count": 0 if failed else 5,
        "observed_sentence_count": 0 if failed else 1,
        "observed_citations": [] if failed else ["[Smith2018]", "[Lee2020]"],
        "unknown_citations": [],
        "citation_validation_details": {
            "sentences": [],
            "missing_terminal_citation_indexes": [],
        },
        "model_stages": {
            "extraction": {
                "status": "not_run" if failed else "degraded" if partial else "success",
                "model": "claude-haiku-test",
                "papers_total": len(paper_summaries),
                "papers_with_usable_evidence": sum(
                    summary["evidence_status"] == "usable" for summary in paper_summaries.values()
                ),
                "papers_with_unavailable_evidence": sum(
                    summary["evidence_status"] == "unavailable"
                    for summary in paper_summaries.values()
                ),
            },
            "synthesis": {
                "status": (
                    "not_run"
                    if failed
                    else "api_error"
                    if degraded
                    else "success_after_repair"
                    if repaired
                    else "success"
                ),
                "model": "claude-sonnet-test",
                "attempts": 0 if failed or degraded else 2 if repaired else 1,
                "repair_attempted": repaired,
                "api_completed": not failed and not degraded,
            },
        },
    }


def _install_offline_service_double(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], object]:
    from src.application import orchestrator

    calls: list[str] = []
    client = SimpleNamespace(
        messages=SimpleNamespace(
            create=lambda **_kwargs: pytest.fail("offline service double called a model")
        )
    )

    def fake_retrieve(**kwargs: Any) -> list[dict[str, Any]]:
        dimension = str(kwargs["dimension"])
        calls.append(f"retrieve:{dimension}")
        return _chunks(dimension)

    def fake_extract(
        chunks: list[dict[str, Any]],
        *,
        dimension: str,
        retrieval_snapshot: list[dict[str, Any]],
        **_kwargs: Any,
    ) -> dict[str, dict[str, Any]]:
        calls.append(f"extract:{dimension}")
        return _paper_summaries(chunks, dimension, retrieval_snapshot)

    def fake_synthesize(
        paper_summaries: dict[str, dict[str, Any]],
        *,
        dimension: str,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        calls.append(f"synthesize:{dimension}")
        return _synthesis_outcome(paper_summaries, dimension)

    monkeypatch.setattr(orchestrator, "retrieve", fake_retrieve)
    monkeypatch.setattr(orchestrator, "extract_per_paper", fake_extract)
    monkeypatch.setattr(orchestrator, "synthesize_dimension", fake_synthesize)
    return calls, client


def _strict_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AssertionError(f"duplicate manifest key: {key}")
        result[key] = value
    return result


def _all_keys(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [str(key) for key in value] + [
            nested_key for item in value.values() for nested_key in _all_keys(item)
        ]
    if isinstance(value, list):
        return [nested_key for item in value for nested_key in _all_keys(item)]
    return []


def _synthetic_acceptance_manifest() -> dict[str, Any]:
    gate_fields = (
        "affected_tests",
        "application_tests",
        "artifact_policy",
        "offline_test_suite",
        "acceptance_tests",
        "immutable_checksums",
        "release_validation",
        "ruff_format",
        "ruff_lint",
    )
    return {
        "acceptance_status": {
            **{
                field: {"status": "pass", "summary": "synthetic offline evidence"}
                for field in gate_fields
            },
            "known_limitations": ["synthetic offline-only validation"],
            "live_validation": "not_run",
            "manual_review": "pending",
        },
        "release_candidate": {
            "baseline_commit": "f" * 40,
            "validated_stages": [
                {"stage_id": stage, "commit": revision}
                for stage, revision in SYNTHETIC_PREDECESSORS
            ],
            "branch": "synthetic/review",
            "review_state": "pending_review",
            "manual_review_required": True,
        },
        "canonical_contracts": {
            "dimensions": list(CANONICAL_DIMENSIONS),
            **EXPECTED_STATES,
        },
        "contract_versions": dict(EXPECTED_CONTRACT_VERSIONS),
        "corpus_index_identity": {
            "corpus": {
                "chunk_count": 2,
                "chunk_size": 512,
                "chunking_implementation": "synthetic-chunker-v1",
                "chunks_digest": "c" * 64,
                "corpus_id": SYNTHETIC_CORPUS_ID,
                "corpus_policy_version": 1,
                "overlap": 64,
                "paper_count": 2,
                "parser_configuration": {"two_column": True},
                "parser_implementation": "synthetic-parser-v1",
                "redistribution_policy": "synthetic redistributable corpus",
                "tokenizer_id": "synthetic-tokenizer",
            },
            "index": {
                "build_policy_version": "synthetic-index-v1",
                "chunk_count": 2,
                "chunks_digest": "c" * 64,
                "embedding": {
                    "dimension": 8,
                    "model": "synthetic-embedding-model",
                    "normalized": True,
                    "provider": "local",
                    "revision": "fixture-index-a",
                },
                "index": {"metadata_schema_version": 1, "type": "IndexFlatIP"},
                "index_id": SYNTHETIC_INDEX_ID,
                "metadata_digest": "d" * 64,
            },
        },
        "export_artifacts": {
            kind: {
                "byte_size": size,
                "derivation": derivation,
                "sha256": digest,
            }
            for kind, (_path, size, digest, derivation) in EXPECTED_ARTIFACTS.items()
        },
        "acceptance_schema_version": 1,
        "model_prompt_policy_identity": {
            "client_policy_id": SYNTHETIC_CLIENT_POLICY_ID,
            "extraction_model": {
                "id": "synthetic-extraction-model",
                "revision": "fixture-extraction-a",
            },
            "identity_observation": "synthetic_fixture_not_observed_live",
            "policies": {
                "extraction": "synthetic-extraction-v1",
                "retrieval": "synthetic-retrieval-v1",
                "synthesis": "synthetic-synthesis-v1",
            },
            "prompt_hashes": dict(SYNTHETIC_PROMPT_HASHES),
            "prompt_versions": {
                "extraction": "synthetic-template-extraction-v1",
                "repair": "synthetic-template-repair-v1",
                "synthesis": "synthetic-template-synthesis-v1",
            },
            "synthesis_model": {
                "id": "synthetic-synthesis-model",
                "revision": "fixture-synthesis-a",
            },
        },
        "acceptance_contract_version": "1.0",
        "release_boundary": {
            "quality_evaluation_completed": False,
            "source_reference": "synthetic-reviewed-candidate",
            "deployment_completed": False,
            "release_tag_created": False,
            "manual_review_required": True,
            "status": "pending",
        },
    }


def test_five_dimension_offline_service_vertical_generates_every_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def block_network(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("offline acceptance attempted network access")

    monkeypatch.setattr(socket, "create_connection", block_network)
    monkeypatch.setattr(socket.socket, "connect", block_network)
    calls, client = _install_offline_service_double(monkeypatch)
    workspace = _workspace()

    runs = analyze_all(_request(), workspace, client)
    method = runs[1]
    duplicate_method = analyze(
        _request("Method"),
        workspace,
        client,
        completed_rerun_authorization=CompletedRerunAuthorization([method.logical_run_key]),
    )

    assert tuple(run.request.dimension for run in runs) == CANONICAL_DIMENSIONS
    assert [run.sprint2_result["status"] for run in runs] == [
        "success",
        "success",
        "partial",
        "degraded",
        "failed",
    ]
    assert runs[1].sprint2_result["model_stages"]["synthesis"]["status"] == "success_after_repair"
    assert duplicate_method.logical_run_key == method.logical_run_key
    assert duplicate_method.run_id != method.run_id
    assert workspace.analysis_runs == [*runs, duplicate_method]
    assert calls[::3] == [
        "retrieve:Problem",
        "retrieve:Method",
        "retrieve:Dataset",
        "retrieve:Results",
        "retrieve:Limitations",
        "retrieve:Method",
    ]

    golden = _golden_export()
    corpus = golden.corpus_manifest
    index = IndexManifest.from_dict(golden.extensions["index_manifest"])
    paper_registry = [
        {
            "paper_id": paper["paper_id"],
            "title": paper.get("title"),
            "authors": paper.get("authors", []),
            "year": paper.get("year"),
        }
        for paper in corpus.papers
    ]
    selected = {run.request.dimension: run.run_id for run in runs}
    selected["Method"] = duplicate_method.run_id
    matrix = build_literature_matrix(
        corpus_id=corpus.corpus_id,
        paper_registry=paper_registry,
        completed_runs=workspace.analysis_runs,
        selected_run_ids=selected,
        topic="deterministic attention",
    )
    export = build_workspace_export(
        exported_at="2026-07-30T02:00:00Z",
        corpus_manifest=corpus,
        index_manifest=index,
        completed_analyses=workspace.analysis_runs,
        outcome={
            "state": "partial",
            "run_ids": [run.run_id for run in workspace.analysis_runs],
            "message": "Five offline dimensions completed with mixed truthful states.",
        },
        literature_matrix=matrix,
        paper_registry=paper_registry,
    )

    canonical = canonical_workspace_json_bytes(export)
    restored = load_workspace_export(canonical)
    markdown = render_workspace_markdown(restored)
    citations = render_workspace_citations(restored)
    bibtex = render_workspace_bibtex(restored)
    matrix_payload = matrix.to_dict()

    assert restored == export
    assert canonical_workspace_json_bytes(restored) == canonical
    assert matrix_payload["dimensions"] == list(CANONICAL_DIMENSIONS)
    assert len(matrix_payload["cells"]) == 2 * len(CANONICAL_DIMENSIONS)
    assert {cell["state"] for cell in matrix_payload["cells"]} >= {
        "evidence",
        "unavailable",
    }
    assert any(cell["extraction_status"] == "degraded" for cell in matrix_payload["cells"])
    assert any(cell["evidence_status"] == "unavailable" for cell in matrix_payload["cells"])
    assert all(
        run.sprint2_result["synthesis"] not in {cell["summary"] for cell in matrix_payload["cells"]}
        for run in runs
    )
    assert "SUCCESS AFTER REPAIR" in markdown
    assert "**State: PARTIAL**" in markdown
    assert "**State: DEGRADED**" in markdown
    assert "EVIDENCE UNAVAILABLE" in markdown
    assert "Citation format version: 1" in citations
    assert bibtex.count("@misc{") == 2
    assert "Canonical paper ID: 1809.04281v3" in bibtex
    assert "Canonical paper ID: 2002.00741v1" in bibtex


def test_canonical_json_markdown_citation_and_bibtex_semantically_agree() -> None:
    canonical = GOLDEN_JSON.read_bytes()
    export = load_workspace_export(canonical)
    payload = workspace_export_to_dict(export)
    markdown = render_workspace_markdown(export)
    citations = render_workspace_citations(export)
    bibtex = render_workspace_bibtex(export)
    matrix = payload["literature_matrix"]

    assert canonical_workspace_json_bytes(export) == canonical
    assert markdown.encode("utf-8") == GOLDEN_MARKDOWN.read_text(encoding="utf-8").encode("utf-8")
    assert citations.encode("utf-8") == GOLDEN_CITATIONS.read_text(encoding="utf-8").encode("utf-8")
    assert bibtex.encode("utf-8") == GOLDEN_BIBTEX.read_text(encoding="utf-8").encode("utf-8")
    assert payload["workspace_schema_version"] == WORKSPACE_EXPORT_SCHEMA_VERSION == 1
    assert payload["matrix_schema_version"] == MATRIX_SCHEMA_VERSION == 1
    assert payload["corpus_id"] == CORPUS_ID
    assert payload["index_id"] == INDEX_ID
    assert [paper["paper_id"] for paper in payload["paper_registry"]] == [
        "1809.04281v3",
        "2002.00741v1",
    ]
    assert matrix["dimensions"] == list(CANONICAL_DIMENSIONS)
    selected = {record["dimension"]: record["run_id"] for record in matrix["selected_run_ids"]}
    assert selected == {
        "Problem": "be40597b4fa5-20260729T100000Z-problem1",
        "Method": METHOD_RUN_ID,
        "Dataset": "19d7ed63ba0b-20260729T100002Z-dataset1",
        "Results": "ac164fd0bd59-20260729T100003Z-result01",
    }
    for dimension in CANONICAL_DIMENSIONS:
        selected_run_id = selected.get(dimension)
        expected = selected_run_id if selected_run_id is not None else "**NOT RUN**"
        assert f"| {dimension} | {expected} |" in markdown

    runs_by_id = {run["run_id"]: run for run in payload["analysis_runs"]}
    assert [run["sprint2_result"]["status"] for run in payload["analysis_runs"]] == [
        "success",
        "success",
        "success",
        "partial",
        "degraded",
        "failed",
    ]
    for run_id in selected.values():
        result = runs_by_id[run_id]["sprint2_result"]
        assert f"- Selected run ID: {run_id}" in markdown
        assert f"**State: {result['status'].upper()}**" in markdown
        assert result["synthesis"].replace("[", "\\[").replace("]", "\\]") in markdown
        for warning in result["warnings"]:
            assert warning in markdown
        if result["fallback_reason"] is not None:
            assert result["fallback_reason"].replace("_", "\\_") in markdown

    matrix_section = markdown.split("## 7. Evidence-Derived Literature Matrix\n", 1)[1].split(
        "## 8. Evidence and Provenance Details\n", 1
    )[0]
    for cell in matrix["cells"]:
        assert cell["paper_id"] in markdown
        assert cell["dimension"] in matrix_section
        if cell["run_id"] is not None:
            assert cell["run_id"] in matrix_section
        if cell["summary"] is not None:
            assert cell["summary"] in matrix_section
        for retrieval_ref in cell["retrieval_refs"]:
            assert retrieval_ref in matrix_section
        for source_chunk_id in cell["source_chunk_ids"]:
            assert source_chunk_id in matrix_section
    for run_id in selected.values():
        assert runs_by_id[run_id]["sprint2_result"]["synthesis"] not in matrix_section

    trace_run = runs_by_id[METHOD_RUN_ID]
    trace_snapshot = next(
        record
        for record in trace_run["retrieval_snapshot"]
        if record["retrieval_ref"] == TRACE_RETRIEVAL_REF
    )
    trace_cell = next(
        cell
        for cell in matrix["cells"]
        if cell["paper_id"] == TRACE_PAPER_ID and cell["dimension"] == "Method"
    )
    assert trace_snapshot == {
        "char_offset": 120,
        "chunk_id": TRACE_CHUNK_ID,
        "paper_id": TRACE_PAPER_ID,
        "retrieval_ref": TRACE_RETRIEVAL_REF,
        "score": 0.91,
        "text_ref": f"chunk:{TRACE_CHUNK_ID}",
    }
    assert trace_cell["run_id"] == METHOD_RUN_ID
    assert trace_cell["summary"] == TRACE_SUMMARY
    assert f"- Stored character offset: {trace_snapshot['char_offset']}" in markdown
    assert "- Stored character offset: Unavailable" in markdown

    records = build_workspace_citation_records(export)
    assert [(record.paper_id, record.grounding_key, record.bibtex_key) for record in records] == [
        ("1809.04281v3", "Smith2018", "bib-smith-2018-synthetic"),
        ("2002.00741v1", "Lee2020", "bib-lee-2020-synthetic"),
    ]
    for record in records:
        assert f"Paper ID: {record.paper_id}" in citations
        assert f"Grounding key: {record.grounding_key}" in citations
        assert f"@misc{{{record.bibtex_key}," in bibtex
        assert f"Canonical paper ID: {record.paper_id}" in bibtex
    assert "claim support, confidence, publication validity, or entailment" in citations
    for invented_field in ("doi =", "journal =", "booktitle =", "pages ="):
        assert invented_field not in bibtex.casefold()


def _assert_synthetic_acceptance_contract(manifest: dict[str, Any], raw: bytes) -> None:
    assert raw == (
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    assert set(manifest) == {
        "acceptance_status",
        "release_candidate",
        "canonical_contracts",
        "contract_versions",
        "corpus_index_identity",
        "export_artifacts",
        "acceptance_schema_version",
        "model_prompt_policy_identity",
        "acceptance_contract_version",
        "release_boundary",
    }
    assert manifest["acceptance_schema_version"] == 1
    assert manifest["acceptance_contract_version"] == "1.0"
    identity = manifest["release_candidate"]
    assert set(identity) == {
        "baseline_commit",
        "validated_stages",
        "branch",
        "review_state",
        "manual_review_required",
    }
    assert identity["branch"] == "synthetic/review"
    assert identity["baseline_commit"] == "f" * 40
    validated_stages = [
        (record["stage_id"], record["commit"]) for record in identity["validated_stages"]
    ]
    assert validated_stages == SYNTHETIC_PREDECESSORS
    assert len({stage_id for stage_id, _commit in validated_stages}) == len(validated_stages)
    assert identity["review_state"] == "pending_review"
    assert identity["manual_review_required"] is True

    assert manifest["contract_versions"] == EXPECTED_CONTRACT_VERSIONS
    assert all(version == 1 for version in manifest["contract_versions"].values())
    contracts = manifest["canonical_contracts"]
    assert set(contracts) == {"dimensions", *EXPECTED_STATES}
    assert contracts["dimensions"] == list(CANONICAL_DIMENSIONS)
    for field, expected in EXPECTED_STATES.items():
        assert contracts[field] == expected

    assert set(manifest["corpus_index_identity"]) == {"corpus", "index"}
    corpus = manifest["corpus_index_identity"]["corpus"]
    index = manifest["corpus_index_identity"]["index"]
    assert corpus == {
        "chunk_count": 2,
        "chunk_size": 512,
        "chunking_implementation": "synthetic-chunker-v1",
        "chunks_digest": "c" * 64,
        "corpus_id": SYNTHETIC_CORPUS_ID,
        "corpus_policy_version": 1,
        "overlap": 64,
        "paper_count": 2,
        "parser_configuration": {"two_column": True},
        "parser_implementation": "synthetic-parser-v1",
        "redistribution_policy": "synthetic redistributable corpus",
        "tokenizer_id": "synthetic-tokenizer",
    }
    assert index == {
        "build_policy_version": "synthetic-index-v1",
        "chunk_count": 2,
        "chunks_digest": corpus["chunks_digest"],
        "embedding": {
            "dimension": 8,
            "model": "synthetic-embedding-model",
            "normalized": True,
            "provider": "local",
            "revision": "fixture-index-a",
        },
        "index": {"metadata_schema_version": 1, "type": "IndexFlatIP"},
        "index_id": SYNTHETIC_INDEX_ID,
        "metadata_digest": "d" * 64,
    }

    model_identity = manifest["model_prompt_policy_identity"]
    assert set(model_identity) == {
        "client_policy_id",
        "extraction_model",
        "identity_observation",
        "policies",
        "prompt_hashes",
        "prompt_versions",
        "synthesis_model",
    }
    assert model_identity["identity_observation"] == ("synthetic_fixture_not_observed_live")
    assert model_identity["extraction_model"] == {
        "id": "synthetic-extraction-model",
        "revision": "fixture-extraction-a",
    }
    assert model_identity["synthesis_model"] == {
        "id": "synthetic-synthesis-model",
        "revision": "fixture-synthesis-a",
    }
    assert model_identity["policies"] == {
        "extraction": "synthetic-extraction-v1",
        "retrieval": "synthetic-retrieval-v1",
        "synthesis": "synthetic-synthesis-v1",
    }
    assert model_identity["prompt_hashes"] == SYNTHETIC_PROMPT_HASHES
    assert model_identity["prompt_versions"] == {
        "extraction": "synthetic-template-extraction-v1",
        "repair": "synthetic-template-repair-v1",
        "synthesis": "synthetic-template-synthesis-v1",
    }
    assert model_identity["client_policy_id"] == SYNTHETIC_CLIENT_POLICY_ID

    assert set(manifest["export_artifacts"]) == set(EXPECTED_ARTIFACTS)
    for kind, (path, size, digest, derivation) in EXPECTED_ARTIFACTS.items():
        artifact = manifest["export_artifacts"][kind]
        data = (
            path.read_text(encoding="utf-8").encode("utf-8")
            if path.suffix in {".md", ".txt", ".bib"}
            else path.read_bytes()
        )
        assert artifact == {
            "byte_size": size,
            "derivation": derivation,
            "sha256": digest,
        }
        assert len(data) == size
        assert hashlib.sha256(data).hexdigest() == digest

    acceptance = manifest["acceptance_status"]
    gate_fields = {
        "affected_tests",
        "application_tests",
        "artifact_policy",
        "offline_test_suite",
        "acceptance_tests",
        "immutable_checksums",
        "release_validation",
        "ruff_format",
        "ruff_lint",
    }
    assert set(acceptance) == {
        *gate_fields,
        "known_limitations",
        "live_validation",
        "manual_review",
    }
    assert all(
        acceptance[field]["status"] == "pass" and set(acceptance[field]) == {"status", "summary"}
        for field in gate_fields
    )
    assert acceptance["live_validation"] == "not_run"
    assert acceptance["manual_review"] == "pending"
    boundary = manifest["release_boundary"]
    assert boundary == {
        "quality_evaluation_completed": False,
        "source_reference": "synthetic-reviewed-candidate",
        "deployment_completed": False,
        "release_tag_created": False,
        "manual_review_required": True,
        "status": "pending",
    }
    forbidden_keys = {
        "api_key",
        "cache_path",
        "credentials",
        "error",
        "error_message",
        "index_path",
        "manifest_path",
        "messages",
        "output_path",
        "password",
        "payload",
        "pdf_path",
        "prompt",
        "prompt_text",
        "raw_error",
        "request_payload",
        "response_payload",
        "secret",
        "source_text",
        "traceback",
    }
    assert forbidden_keys.isdisjoint(_all_keys(manifest))
    text = raw.decode("utf-8")
    assert (
        re.search(
            r"\b(?:sk-ant-|sk-(?:proj-)?|AKIA|gh[pousr]_)[A-Za-z0-9_-]{8,}\b",
            text,
        )
        is None
    )
    assert (
        re.search(
            r"(?:[$€£¥]\s*\d|\b(?:USD|EUR|GBP|JPY|CNY)\s*\d|"
            r"\b\d+(?:[.,]\d+)?\s*(?:USD|EUR|GBP|JPY|CNY)\b)",
            text,
            flags=re.IGNORECASE,
        )
        is None
    )
    assert re.search(r"(?:/home/|/Users/|[A-Z]:\\\\Users\\\\)", text) is None
    assert (
        re.search(
            r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
            text,
            flags=re.IGNORECASE,
        )
        is None
    )
    assert (
        re.search(
            r"\b(?:raw_prompt|prompt_text|provider_payload|request_payload|"
            r"response_payload)\b\s*[:=]",
            text,
            flags=re.IGNORECASE,
        )
        is None
    )
    assert (
        re.search(
            r"\b(?:api[_-]?key|credential|password|access[_-]?token)\b\s*[:=]\s*\S+",
            text,
            flags=re.IGNORECASE,
        )
        is None
    )
    assert re.search(r"['\"]messages['\"]\s*:", text) is None
    assert all(
        re.fullmatch(r"[0-9a-f]{64}", value) for value in model_identity["prompt_hashes"].values()
    )
    assert set(model_identity["prompt_hashes"]) == {"extraction", "repair", "synthesis"}
    assert "Traceback (most recent call last):" not in text


def test_synthetic_acceptance_contract_is_exact_deterministic_and_sanitized(
    tmp_path: Path,
) -> None:
    expected = _synthetic_acceptance_manifest()
    raw = (json.dumps(expected, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode(
        "utf-8"
    )
    manifest = json.loads(raw, object_pairs_hook=_strict_json_pairs)

    assert manifest == expected
    _assert_synthetic_acceptance_contract(manifest, raw)

    artifact = tmp_path / "synthetic-acceptance.json"
    artifact.write_bytes(raw)
    assert scan_paths([artifact]).findings == ()


def test_synthetic_acceptance_contract_rejects_duplicate_and_unknown_fields() -> None:
    with pytest.raises(AssertionError, match="duplicate manifest key"):
        json.loads('{"field": 1, "field": 2}', object_pairs_hook=_strict_json_pairs)

    manifest = _synthetic_acceptance_manifest()
    manifest["unexpected"] = "synthetic"
    raw = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    with pytest.raises(AssertionError):
        _assert_synthetic_acceptance_contract(manifest, raw)


@pytest.mark.parametrize(
    "unsafe_limitation",
    [
        "/home/example/private",
        "api_key=not-allowed",
        "raw_prompt=not-allowed",
        "provider_payload=not-allowed",
        "Traceback (most recent call last):",
    ],
)
def test_synthetic_acceptance_contract_rejects_private_runtime_content(
    unsafe_limitation: str,
) -> None:
    manifest = _synthetic_acceptance_manifest()
    manifest["acceptance_status"]["known_limitations"].append(unsafe_limitation)
    raw = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")

    with pytest.raises(AssertionError):
        _assert_synthetic_acceptance_contract(manifest, raw)


def test_public_documentation_privacy_contract() -> None:
    # Legacy internal planning markers that must never appear in public documentation.
    forbidden_patterns = {
        "provider credential identifier": re.compile(r"\bANTHROPIC_API_KEY\b"),
        "credential assignment": re.compile(
            r"^\s*[A-Za-z0-9_-]*(?:api[_-]?key|credential)[A-Za-z0-9_-]*"
            r"\s*[:=]\s*\S+",
            flags=re.IGNORECASE | re.MULTILINE,
        ),
        "token-shaped secret": re.compile(
            r"\b(?:sk-ant-|sk-(?:proj-)?|AKIA|gh[pousr]_)[A-Za-z0-9_-]{8,}\b"
        ),
        "monetary amount": re.compile(
            r"(?:[$€£¥]\s*\d|\b(?:USD|EUR|GBP|JPY|CNY)\s*\d|"
            r"\b\d+(?:[.,]\d+)?\s*(?:USD|EUR|GBP|JPY|CNY)\b)",
            flags=re.IGNORECASE,
        ),
        "internal task identity": re.compile(r"(?:S3-R|T05|ready_for_review)", re.IGNORECASE),
        "owner workflow": re.compile(
            r"(?:owner\s+approval|owner\s+accepts|Sprint\s+4\s+remains\s+blocked)",
            re.IGNORECASE,
        ),
        "sprint planning state": re.compile(r"\bSprint\s+[34]\b", re.IGNORECASE),
        "absolute user-home path": re.compile(
            r"(?:/home/[^/\s]+|/Users/[^/\s]+|[A-Z]:\\Users\\[^\\\s]+)",
            re.IGNORECASE,
        ),
        "email address": re.compile(
            r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
            re.IGNORECASE,
        ),
        "raw prompt or provider payload": re.compile(
            r"(?:\b(?:raw_prompt|prompt_text|provider_payload|request_payload|"
            r"response_payload)\b\s*[:=]|['\"]messages['\"]\s*:|TextBlock\s*\()",
            re.IGNORECASE,
        ),
        "raw traceback": re.compile(r"Traceback \(most recent call last\):"),
        "money-oriented word": re.compile(
            r"\b(?:spend|spending|paid|budget|credit)\b",
            re.IGNORECASE,
        ),
    }

    for document in PUBLIC_DOCUMENTS:
        text = document.read_text(encoding="utf-8")
        for label, pattern in forbidden_patterns.items():
            assert pattern.search(text) is None, f"{document.name}: {label}"

    readme = (REPOSITORY_ROOT / "README.md").read_text(encoding="utf-8")
    normalized_readme = re.sub(r"\s+", " ", readme)
    assert (
        "Dimension-Aware Retrieval-Augmented Generation for Traceable Academic "
        "Literature Synthesis" in normalized_readme
    )
    required_readme_phrases = (
        "StructLitRAG",
        "Problem",
        "Method",
        "Dataset",
        "Results",
        "Limitations",
        "Literature Matrix",
        "Evidence and Provenance",
        "canonical JSON",
        "derived Markdown",
        "bounded citation rendering",
        "truthful `@misc` BibTeX",
    )
    for phrase in required_readme_phrases:
        assert phrase.casefold() in readme.casefold(), f"README.md: missing {phrase!r}"

    required_readme_links = (
        "[Application usage](docs/application-usage.md)",
        "[Architecture](docs/architecture.md)",
        "[Artifact and security policy](docs/artifact-policy.md)",
    )
    required_readme_commands = (
        "python -m app.gradio_app",
        "pytest -q",
        "ruff check .",
        "ruff format --check .",
        "python scripts/check_artifacts.py",
    )
    for expected in (*required_readme_links, *required_readme_commands):
        assert expected in readme, f"README.md: missing {expected!r}"

    forbidden_readme_patterns = {
        "obsolete Streamlit entry point": re.compile(r"streamlit\s+run\s+app\.py(?:\s|$)"),
        "obsolete top-level pipeline command": re.compile(
            r"python\s+(?:ingest|query)\.py(?:\s|$)",
            re.IGNORECASE,
        ),
        "nonexistent application page": re.compile(
            r"(?:Export\s+page|Search\s*&\s*Ingest)",
            re.IGNORECASE,
        ),
        "unsupported publication claim": re.compile(
            r"(?:publication[-\s]ready|journal[-\s]ready|camera[-\s]ready|"
            r"final\s+Related\s+Work|IEEE\s+export|APA\s+format)",
            re.IGNORECASE,
        ),
        "unsupported benchmark claim": re.compile(
            r"(?:BERTScore|F1\s*(?:>=|≥)|benchmark\s+(?:target|score|result))",
            re.IGNORECASE,
        ),
        "credential placeholder or persistence": re.compile(
            r"(?:your[_-][A-Za-z0-9_-]*(?:key|token)|<[^>\n]*(?:key|token)[^>\n]*>|"
            r"\.env\b|\.bashrc\b|\.zshrc\b|shell\s+profile)",
            re.IGNORECASE,
        ),
        "internal model, prompt, or policy identity": re.compile(
            r"(?:claude-(?:haiku|sonnet)-test|sentence-transformers-test|"
            r"dimension-retrieval-v1|haiku-extraction-v1|sonnet-synthesis-v1|"
            r"client[-_ ]policy|prompt\s+hash|\b[0-9a-f]{40,64}\b)",
            re.IGNORECASE,
        ),
        "internal branch or test total": re.compile(
            r"(?:\bfeature/[A-Za-z0-9._/-]+\b|\b\d+\s+(?:tests?\s+passed|passed\s+tests?)\b)",
            re.IGNORECASE,
        ),
        "unsupported deployment claim": re.compile(
            r"(?:Hugging\s*Face|deployment\s+(?:guide|instructions|URL)|"
            r"deploy(?:ed)?\s+(?:to|at)|production[-\s]ready)",
            re.IGNORECASE,
        ),
    }
    for label, pattern in forbidden_readme_patterns.items():
        assert pattern.search(readme) is None, f"README.md: {label}"


def test_architecture_boundary_and_entry_point_remain_truthful() -> None:
    entry_point = REPOSITORY_ROOT / "app" / "gradio_app.py"
    module = ast.parse(entry_point.read_text(encoding="utf-8"))
    imported_modules = {
        alias.name.split(".", 1)[0]
        for node in ast.walk(module)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        (node.module or "").split(".", 1)[0]
        for node in ast.walk(module)
        if isinstance(node, ast.ImportFrom)
    }

    assert entry_point.is_file()
    assert {"anthropic", "faiss", "streamlit", "subprocess"}.isdisjoint(imported_modules)
    assert "python -m app.gradio_app" in (REPOSITORY_ROOT / "README.md").read_text(encoding="utf-8")
    for source_file in (REPOSITORY_ROOT / "src").rglob("*.py"):
        source_module = ast.parse(source_file.read_text(encoding="utf-8"))
        assert all(
            not (
                isinstance(node, ast.ImportFrom)
                and node.module is not None
                and (node.module == "app" or node.module.startswith("app."))
            )
            and not (
                isinstance(node, ast.Import)
                and any(
                    alias.name == "app" or alias.name.startswith("app.") for alias in node.names
                )
            )
            for node in ast.walk(source_module)
        )
    assert MARKDOWN_FORMAT_VERSION == 1
    assert CITATION_EXPORT_FORMAT_VERSION == 1
