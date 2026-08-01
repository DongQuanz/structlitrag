"""Offline tests for sanitized records, atomic retention, resume, and dry-run guards."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import pytest

from src.application.models import AnalysisRun
from src.evaluation.dry_run import build_synthetic_dry_run_manifest
from src.evaluation.manifest import EvaluationManifest
from src.evaluation.records import DimensionEvidenceRecord, UsageRecord
from src.evaluation.retention import (
    ArtifactInventory,
    RetentionStore,
    load_dry_run_result,
    run_dry_run,
    validate_resume_compatibility,
)

COMMIT = "d0c5ad3e99c7f4d5bb82190f41df48a1f5d319ef"


def manifest() -> EvaluationManifest:
    return build_synthetic_dry_run_manifest(software_commit=COMMIT)


def synthesis(
    *,
    status: str = "success",
    contract_compliant: bool = True,
    validation_failures: list[str] | None = None,
    citation_status: str = "validated",
    repair_eligible: bool = False,
    repair_attempted: bool = False,
    repair_completion: str | None = None,
    repair_outcome: str | None = None,
    repair_failures: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "generation_mode": "retained_model_output",
        "fallback_reason": None if status == "success" else "synthesis_contract_rejected",
        "contract_compliant": contract_compliant,
        "validation_failures": validation_failures or [],
        "word_count": 180,
        "sentence_count": 8,
        "citation_validation": {
            "status": citation_status,
            "cited_paper_ids": ["synthetic-paper-001", "synthetic-paper-002"],
            "missing_sentence_indexes": [] if citation_status == "validated" else [2],
            "unknown_keys": [],
            "malformed_count": 0,
        },
        "repair": {
            "eligible": repair_eligible,
            "attempted": repair_attempted,
            "provider_completion_state": repair_completion,
            "validation_outcome": repair_outcome,
            "validation_failures": repair_failures or [],
        },
    }


def record_values(*, synthesis_value: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "request_id": "6" * 64,
        "logical_run_key": "7" * 64,
        "run_id": "retained-run-001",
        "corpus_id": manifest().corpus["corpus_id"],
        "index_id": manifest().index["index_id"],
        "topic": manifest().evaluation_case["topic"],
        "dimension": "Problem",
        "retrieval_status": "success",
        "retrieval_snapshot": [
            {
                "retrieval_ref": "retrieval:001",
                "paper_id": "synthetic-paper-001",
                "chunk_id": "synthetic-paper-001:0001",
                "rank": 1,
            },
            {
                "retrieval_ref": "retrieval:002",
                "paper_id": "synthetic-paper-002",
                "chunk_id": "synthetic-paper-002:0001",
                "rank": 2,
            },
        ],
        "retrieved_paper_count": 2,
        "usable_paper_count": 2,
        "extraction": [
            {
                "paper_id": paper_id,
                "status": "success",
                "source_chunk_ids": [f"{paper_id}:0001"],
                "retrieval_refs": [f"retrieval:00{index}"],
                "fallback_reason": None,
                "warnings": [],
            }
            for index, paper_id in enumerate(
                ("synthetic-paper-001", "synthetic-paper-002"), start=1
            )
        ],
        "extraction_fallback_reasons": [],
        "warnings": [],
        "synthesis": synthesis_value or synthesis(),
        "provider_diagnostics": [],
        "final_outcome": "success",
        "retrospective_classification": "successful_normal_synthesis",
        "usage": UsageRecord.measured(
            status="observed",
            logical_provider_calls=3,
            transport_attempts=3,
            successful_attempts=3,
            failed_attempts=0,
            input_tokens=800,
            output_tokens=200,
            elapsed_ms=900,
            monetary_cost="0.01",
            currency="USD",
        ).to_dict(),
        "artifact_references": [
            {
                "role": "analysis_run",
                "logical_reference": "analysis_run_problem.json",
                "size_bytes": 128,
                "sha256": "8" * 64,
            }
        ],
    }


def make_record(**changes: Any) -> DimensionEvidenceRecord:
    values = record_values()
    values.update(changes)
    return DimensionEvidenceRecord.create(manifest=manifest(), **values)


def analysis_run(*, software_commit: str = COMMIT) -> AnalysisRun:
    current = manifest()
    return AnalysisRun.from_sprint2_result(
        {
            "topic": current.evaluation_case["topic"],
            "dimension": "Problem",
            "top_k": 5,
            "n_papers": 2,
            "paper_summaries": {},
            "status": "success",
            "synthesis": "Portable run payload remains referenced, not copied into evidence.",
        },
        corpus_id=str(current.corpus["corpus_id"]),
        index_id=str(current.index["index_id"]),
        software_commit=software_commit,
        started_at="2026-01-01T00:00:00Z",
        completed_at="2026-01-01T00:00:01Z",
        haiku_model=current.models["extraction"],
        sonnet_model=current.models["synthesis"],
        prompt_hashes=current.prompt_hashes,
        client_policy_id=str(current.client_policy["policy_id"]),
        retrieval_policy_version=current.policy_versions["retrieval"],
        extraction_policy_version=current.policy_versions["extraction"],
        synthesis_policy_version=current.policy_versions["synthesis"],
        retrieval_snapshot=[],
    )


def test_complete_sanitized_success_record_round_trips() -> None:
    record = make_record()
    restored = DimensionEvidenceRecord.from_json(record.canonical_bytes())

    assert restored == record
    assert restored.retrospective_classification == "successful_normal_synthesis"
    assert restored.synthesis["citation_validation"]["status"] == "validated"
    assert restored.usage.total_tokens == 1000


def test_analysis_run_binding_reuses_and_validates_accepted_run_identities() -> None:
    values = record_values()
    run = analysis_run()
    record = DimensionEvidenceRecord.from_analysis_run(
        manifest=manifest(),
        run=run,
        usage=UsageRecord.from_dict(values["usage"]),
        retrieval_status=values["retrieval_status"],
        retrieval_snapshot=values["retrieval_snapshot"],
        retrieved_paper_count=values["retrieved_paper_count"],
        usable_paper_count=values["usable_paper_count"],
        extraction=values["extraction"],
        extraction_fallback_reasons=values["extraction_fallback_reasons"],
        warnings=values["warnings"],
        synthesis=values["synthesis"],
        provider_diagnostics=values["provider_diagnostics"],
        final_outcome=values["final_outcome"],
        artifact_references=values["artifact_references"],
    )
    assert record.request_id == run.request.request_id
    assert record.logical_run_key == run.logical_run_key
    assert record.run_id == run.run_id

    with pytest.raises(ValueError, match="software commit does not match manifest"):
        DimensionEvidenceRecord.from_analysis_run(
            manifest=manifest(),
            run=analysis_run(software_commit="a" * 40),
            usage=UsageRecord.from_dict(values["usage"]),
            retrieval_status=values["retrieval_status"],
            retrieval_snapshot=values["retrieval_snapshot"],
            retrieved_paper_count=values["retrieved_paper_count"],
            usable_paper_count=values["usable_paper_count"],
            extraction=values["extraction"],
            extraction_fallback_reasons=[],
            warnings=[],
            synthesis=values["synthesis"],
            provider_diagnostics=[],
            final_outcome="success",
            artifact_references=values["artifact_references"],
        )


def test_successful_repair_has_a_distinct_retrospective_classification() -> None:
    repaired = make_record(
        synthesis=synthesis(
            repair_eligible=True,
            repair_attempted=True,
            repair_completion="succeeded",
            repair_outcome="passed",
        ),
        retrospective_classification="successful_synthesis_after_repair",
    )
    assert repaired.retrospective_classification == "successful_synthesis_after_repair"


def test_degraded_validation_and_repair_diagnostics_survive_round_trip() -> None:
    value = synthesis(
        status="degraded",
        contract_compliant=False,
        validation_failures=["word_count_below_minimum"],
        repair_eligible=True,
        repair_attempted=True,
        repair_completion="succeeded",
        repair_outcome="failed",
        repair_failures=["sentence_count_violation"],
    )
    record = make_record(
        synthesis=value,
        final_outcome="degraded",
        retrospective_classification="repair_failure",
    )
    restored = DimensionEvidenceRecord.from_json(record.canonical_bytes())

    assert restored.retrospective_classification == "repair_failure"
    assert restored.synthesis["repair"]["attempted"] is True
    assert restored.synthesis["repair"]["validation_failures"] == ["sentence_count_violation"]
    assert restored.synthesis["word_count"] == 180
    assert restored.synthesis["sentence_count"] == 8


def test_citation_failure_and_provider_failure_are_distinguishable() -> None:
    citation_record = make_record(
        synthesis=synthesis(
            status="degraded",
            contract_compliant=False,
            validation_failures=["missing_terminal_citation"],
            citation_status="invalid",
        ),
        final_outcome="degraded",
        retrospective_classification="citation_contract_failure",
    )
    assert citation_record.retrospective_classification == "citation_contract_failure"
    assert citation_record.synthesis["citation_validation"]["missing_sentence_indexes"] == [2]

    provider_record = make_record(
        provider_diagnostics=[
            {
                "category": "timeout",
                "stage": "synthesis",
                "attempt_number": 1,
                "latency_ms": 60000,
                "retryable": True,
                "completion_state": "failed",
            }
        ],
        final_outcome="degraded",
        retrospective_classification="provider_failure",
    )
    assert provider_record.provider_diagnostics == (
        {
            "category": "timeout",
            "stage": "synthesis",
            "attempt_number": 1,
            "latency_ms": 60000,
            "retryable": True,
            "completion_state": "failed",
        },
    )


def test_insufficient_evidence_and_extraction_degradation_are_distinguishable() -> None:
    values = record_values()
    values["retrieval_snapshot"] = values["retrieval_snapshot"][:1]
    values["retrieved_paper_count"] = 1
    values["usable_paper_count"] = 1
    values["extraction"] = values["extraction"][:1]
    values["final_outcome"] = "degraded"
    values["retrospective_classification"] = "insufficient_evidence"
    insufficient = DimensionEvidenceRecord.create(manifest=manifest(), **values)
    assert insufficient.retrospective_classification == "insufficient_evidence"

    extraction = record_values()
    extraction["extraction"][0]["status"] = "degraded"
    extraction["extraction"][0]["fallback_reason"] = "extraction_failure"
    extraction["extraction_fallback_reasons"] = ["extraction_failure"]
    extraction["final_outcome"] = "partial"
    extraction["retrospective_classification"] = "extraction_degradation"
    degraded = DimensionEvidenceRecord.create(manifest=manifest(), **extraction)
    assert degraded.retrospective_classification == "extraction_degradation"


@pytest.mark.parametrize(
    ("location", "field", "value"),
    [
        ("top", "exception", "private runtime detail"),
        ("top", "provider_request", {"body": "raw"}),
        ("provider", "traceback", "private traceback"),
        ("synthesis", "prompt", "raw prompt text"),
    ],
)
def test_raw_runtime_provider_prompt_and_exception_fields_are_rejected(
    location: str,
    field: str,
    value: object,
) -> None:
    record = make_record().to_dict()
    if location == "top":
        record[field] = value
    elif location == "provider":
        record["provider_diagnostics"] = [
            {
                "category": "timeout",
                "stage": "synthesis",
                "attempt_number": 1,
                "latency_ms": 1,
                "retryable": True,
                "completion_state": "failed",
                field: value,
            }
        ]
    else:
        record["synthesis"][field] = value
    with pytest.raises(ValueError):
        DimensionEvidenceRecord.from_dict(record)


def test_absolute_paths_and_manifest_identity_mismatches_are_rejected() -> None:
    with pytest.raises(ValueError, match="paths are forbidden"):
        make_record(warnings=["/home/private/evidence.json"])
    with pytest.raises(ValueError, match="record corpus_id does not match manifest"):
        make_record(corpus_id="f" * 64)
    with pytest.raises(ValueError, match="record index_id does not match manifest"):
        make_record(index_id="e" * 64)

    other = manifest().with_normative_changes(software_commit="a" * 40)
    with pytest.raises(ValueError, match="record manifest_id"):
        make_record().validate_manifest(other)


def test_atomic_write_reload_and_exact_idempotent_rewrite(tmp_path: Path) -> None:
    store = RetentionStore(tmp_path)
    current = manifest()
    path = store.write_manifest(current)
    before_stat = path.stat()
    before_bytes = path.read_bytes()
    repeated = store.write_manifest(current)

    assert repeated == path
    assert path.read_bytes() == before_bytes
    assert path.stat().st_mtime_ns == before_stat.st_mtime_ns


def test_same_file_identity_with_different_content_fails_closed(tmp_path: Path) -> None:
    store = RetentionStore(tmp_path)
    store.write_manifest(manifest())
    changed = manifest().with_normative_changes(software_commit="a" * 40)
    with pytest.raises(FileExistsError, match="different content"):
        store.write_manifest(changed)


def test_failed_atomic_replace_leaves_no_partial_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RetentionStore(tmp_path)

    def fail_replace(_source: object, _target: object) -> None:
        raise OSError("synthetic atomic replacement failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="synthetic atomic replacement failure"):
        store.write_manifest(manifest())
    assert not (tmp_path / "evaluation_manifest.json").exists()
    assert not list(tmp_path.glob(".*.tmp"))


def test_path_traversal_and_symlink_targets_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="explicit absolute path"):
        RetentionStore("relative-evidence")
    store = RetentionStore(tmp_path)
    with pytest.raises(ValueError, match="portable basename"):
        store.write_bytes("../escape.json", b"{}")

    target = tmp_path / "outside.json"
    target.write_bytes(b"outside")
    (tmp_path / "linked.json").symlink_to(target)
    with pytest.raises(ValueError, match="must not be symlinks"):
        store.write_bytes("linked.json", b"{}")


def inventory_for(store: RetentionStore, current: EvaluationManifest) -> ArtifactInventory:
    artifact = store.write_bytes("analysis_run.json", b'{"safe":true}')
    entries = [
        {
            "role": role,
            "reference": artifact.name if role == "analysis_run" else f"{role}:synthetic",
            "storage": "retained" if role == "analysis_run" else "logical",
            "size_bytes": artifact.stat().st_size if role == "analysis_run" else 0,
            "sha256": (
                hashlib.sha256(artifact.read_bytes()).hexdigest()
                if role == "analysis_run"
                else "0" * 64
            ),
        }
        for role in current.expected_artifact_roles
    ]
    inventory = ArtifactInventory.create(manifest=current, entries=entries, closed=True)
    store.write_inventory(inventory)
    return inventory


def test_inventory_detects_tamper_missing_and_unexpected_files(tmp_path: Path) -> None:
    store = RetentionStore(tmp_path)
    current = manifest().with_normative_changes(expected_artifact_roles=["analysis_run"])
    inventory = inventory_for(store, current)
    store.validate_inventory(inventory, manifest=current)

    (tmp_path / "analysis_run.json").write_bytes(b'{"safe":false}')
    with pytest.raises(ValueError, match="hash mismatch"):
        store.validate_inventory(inventory, manifest=current)

    (tmp_path / "analysis_run.json").unlink()
    with pytest.raises(FileNotFoundError, match="missing retained artifact"):
        store.validate_inventory(inventory, manifest=current)

    (tmp_path / "analysis_run.json").write_bytes(b'{"safe":true}')
    (tmp_path / "unexpected.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="unexpected files"):
        store.validate_inventory(inventory, manifest=current)


def test_resume_validates_exact_manifest_and_retained_hashes(tmp_path: Path) -> None:
    store = RetentionStore(tmp_path)
    current = manifest().with_normative_changes(expected_artifact_roles=["analysis_run"])
    inventory = inventory_for(store, current)
    validate_resume_compatibility(current, current, inventory=inventory, store=store)

    changed = current.with_normative_changes(software_commit="a" * 40)
    with pytest.raises(ValueError, match="resume_incompatible:software_commit"):
        validate_resume_compatibility(current, changed, inventory=inventory, store=store)


def test_inventory_and_manifest_role_disagreement_fails_closed(tmp_path: Path) -> None:
    store = RetentionStore(tmp_path)
    current = manifest().with_normative_changes(expected_artifact_roles=["analysis_run"])
    inventory = inventory_for(store, current)
    different = current.with_normative_changes(expected_artifact_roles=["dimension_evidence"])
    with pytest.raises(ValueError, match="manifest_id does not match"):
        store.validate_inventory(inventory, manifest=different)


def test_records_from_two_manifests_cannot_be_mixed() -> None:
    record = make_record()
    changed = manifest().with_normative_changes(dimensions=["Problem", "Method"])
    with pytest.raises(ValueError, match="record manifest_id"):
        record.validate_manifest(changed)


def test_dry_run_is_deterministic_reloads_inventory_and_rejects_normative_change(
    tmp_path: Path,
) -> None:
    current = manifest()
    first = run_dry_run(manifest=current, output_root=tmp_path)
    first_bytes = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    second = run_dry_run(manifest=current, output_root=tmp_path)
    second_bytes = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    assert first == second
    assert first_bytes == second_bytes
    assert first["provider_usage"]["status"] == "not_executed"
    assert first["normative_mismatch_rejected"] is True
    assert set(first_bytes) == {
        "dry_run_manifest.json",
        "dry_run_inventory.json",
        "dry_run_result.json",
    }
    load_dry_run_result(first_bytes["dry_run_result.json"])


def test_dry_run_never_calls_operational_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.application import client_policy, index_service
    from src.indexing import chunker
    from src.ingestion import arxiv_search, pdf_downloader, pdf_parser
    from src.retrieval import indexer

    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("dry run invoked an operational boundary")

    for module, name in (
        (arxiv_search, "search_papers"),
        (pdf_downloader, "download_pdfs"),
        (pdf_parser, "parse_pdf"),
        (chunker, "chunk_text"),
        (indexer, "embed_chunks"),
        (indexer, "build_index"),
        (index_service, "build_or_load_index"),
        (client_policy, "build_anthropic_client"),
        (client_policy, "call_messages"),
    ):
        monkeypatch.setattr(module, name, forbidden)

    result = run_dry_run(manifest=manifest(), output_root=tmp_path)
    assert all(value is False for value in result["operations"].values())


def test_default_streamlit_sources_do_not_import_or_display_evaluation_retention() -> None:
    app_root = Path(__file__).parents[1] / "app"
    source = "\n".join(
        path.read_text(encoding="utf-8") for path in sorted(app_root.glob("*.py"))
    ).casefold()
    assert "src.evaluation" not in source
    assert "evaluation_manifest" not in source
    assert "retained evaluation evidence" not in source
    assert "dry_run_inventory" not in source
