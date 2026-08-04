"""Offline tests for sanitized records, atomic retention, resume, and dry-run guards."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import pytest

from src.application.models import IDENTITY_VERSION, AnalysisRun, identity_digest
from src.evaluation.dry_run import build_synthetic_dry_run_manifest
from src.evaluation.manifest import EvaluationManifest
from src.evaluation.records import (
    DIMENSION_EVIDENCE_SCHEMA_VERSION,
    DimensionEvidenceRecord,
    UsageRecord,
    classify_dimension,
)
from src.evaluation.retention import (
    ARTIFACT_INVENTORY_SCHEMA_VERSION,
    ArtifactInventory,
    RetentionStore,
    load_dry_run_result,
    run_dry_run,
    validate_resume_compatibility,
)

COMMIT = "d0c5ad3e99c7f4d5bb82190f41df48a1f5d319ef"


def _symlink_or_skip(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except OSError as error:
        if os.name == "nt" and getattr(error, "winerror", None) == 1314:
            pytest.skip("Windows symlink creation privilege is unavailable")
        raise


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
    cited_paper_ids: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "generation_mode": "none" if status == "failed" else "retained_model_output",
        "fallback_reason": None if status == "success" else "synthesis_contract_rejected",
        "contract_compliant": contract_compliant,
        "validation_failures": validation_failures or [],
        "word_count": 180,
        "sentence_count": 8,
        "citation_validation": {
            "status": citation_status,
            "cited_paper_ids": (
                ["synthetic-paper-001", "synthetic-paper-002"]
                if cited_paper_ids is None
                else cited_paper_ids
            ),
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
        "request_id": None,
        "logical_run_key": None,
        "run_id": None,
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
        "artifact_references": [],
    }


def make_record(**changes: Any) -> DimensionEvidenceRecord:
    values = record_values()
    values.update(changes)
    return create_record(values)


def create_record(values: dict[str, Any]) -> DimensionEvidenceRecord:
    record, _ = record_and_run(values)
    return record


def record_and_run(values: dict[str, Any]) -> tuple[DimensionEvidenceRecord, AnalysisRun]:
    run = analysis_run(values=values)
    record = DimensionEvidenceRecord.create(
        manifest=manifest(),
        run=run,
        analysis_run_reference="analysis_run_problem.json",
        **values,
    )
    return record, run


def _raw_provider_diagnostics(
    values: dict[str, Any], current: EvaluationManifest
) -> list[dict[str, Any]]:
    category_map = {
        "authentication": "authentication",
        "authorization": "authorization",
        "permission": "authorization",
        "rate_limit": "rate_limit",
        "timeout": "timeout",
        "overload": "provider_server",
        "server": "provider_server",
        "transport": "transport",
        "invalid_response": "provider_response",
        "request": "provider_request",
        "unknown": "provider_unknown",
    }
    diagnostics: list[dict[str, Any]] = []
    for item in values["provider_diagnostics"]:
        error = None
        if item["completion_state"] == "failed":
            error = {
                "stage": item["stage"],
                "category": category_map[item["category"]],
                "code": (
                    "provider_overloaded"
                    if item["category"] == "overload"
                    else f"retained_{item['category']}"
                ),
                "retry_safe": item["retryable"],
                "terminal": True,
                "retry_exhausted": None,
                "user_action": "Review the retained diagnostic.",
                "provider_status_code": None,
                "provider_request_id": None,
            }
        diagnostics.append(
            {
                "stage": item["stage"],
                "client_policy_id": current.client_policy["policy_id"],
                "latency_ms": item["latency_ms"],
                "transport_attempts": 1,
                "transport_retries": 0,
                "usage": {},
                **({"error": error} if error is not None else {}),
            }
        )
    return diagnostics


def analysis_run(
    *,
    values: dict[str, Any] | None = None,
    software_commit: str = COMMIT,
    status: str | None = None,
    current: EvaluationManifest | None = None,
) -> AnalysisRun:
    current = current or manifest()
    values = record_values() if values is None else values
    dimension = str(values.get("dimension", "Problem"))
    retrieval_snapshot = [
        {
            "retrieval_ref": item["retrieval_ref"],
            "chunk_id": item["chunk_id"],
            "paper_id": item["paper_id"],
            "score": 1.0 - index / 100,
            "text_ref": f"chunk:{item['chunk_id']}",
            "char_offset": None,
        }
        for index, item in enumerate(values["retrieval_snapshot"], start=1)
    ]
    summaries: dict[str, dict[str, Any]] = {}
    for item in values["extraction"]:
        extraction_status = item["status"]
        evidence_status = (
            "usable" if extraction_status in {"success", "degraded"} else "unavailable"
        )
        summaries[item["paper_id"]] = {
            "paper_id": item["paper_id"],
            "summary": "Sanitized retained evidence." if evidence_status == "usable" else "N/A",
            "title": f"Title for {item['paper_id']}",
            "authors": "Fixture Author",
            "year": 2026,
            "extraction_status": (
                "not_run" if extraction_status == "unavailable" else extraction_status
            ),
            "generation_mode": "claude_haiku",
            "model": current.models["extraction"]["id"],
            "fallback_reason": item["fallback_reason"],
            "error_type": None,
            "evidence_status": evidence_status,
            "provenance_status": "available",
            "source_chunk_ids": list(item["source_chunk_ids"]),
            "retrieval_refs": list(item["retrieval_refs"]),
            "provider_diagnostic": None,
            "grounding_key": f"Cite{len(summaries) + 1}",
            "citation_render_number": len(summaries) + 1,
        }
    synthesis_value = values["synthesis"]
    citation = synthesis_value["citation_validation"]
    registry = [
        {
            "paper_id": paper_id,
            "grounding_key": summary["grounding_key"],
            "render_number": summary["citation_render_number"],
        }
        for paper_id, summary in summaries.items()
    ]
    for paper_id in synthesis_value["citation_validation"]["cited_paper_ids"]:
        if all(item["paper_id"] != paper_id for item in registry):
            registry.append(
                {
                    "paper_id": paper_id,
                    "grounding_key": f"Cite{len(registry) + 1}",
                    "render_number": len(registry) + 1,
                }
            )
    keys_by_paper = {item["paper_id"]: item["grounding_key"] for item in registry}
    repair = synthesis_value["repair"]
    if repair["attempted"]:
        if repair["provider_completion_state"] == "failed":
            stage_status = "repair_api_error"
        elif repair["validation_outcome"] == "passed":
            stage_status = "success_after_repair"
        else:
            stage_status = "validation_failed_after_repair"
    elif synthesis_value["generation_mode"] == "none" or any(
        failure in {"insufficient_evidence", "insufficient_cross_paper_evidence"}
        for failure in synthesis_value["validation_failures"]
    ):
        stage_status = "not_run"
    elif synthesis_value["contract_compliant"]:
        stage_status = "success"
    else:
        stage_status = "validation_failed"
    result_status = values["final_outcome"] if status is None else status
    result = {
        "topic": current.evaluation_case["topic"],
        "dimension": dimension,
        "top_k": 5,
        "n_papers": len(summaries),
        "paper_summaries": summaries,
        "status": result_status,
        "synthesis": "Portable synthesis remains in the authoritative run artifact.",
        "generation_mode": synthesis_value["generation_mode"],
        "contract_compliant": synthesis_value["contract_compliant"],
        "fallback_reason": synthesis_value["fallback_reason"],
        "warnings": [],
        "citations_validated": citation["status"] == "validated",
        "citation_registry": registry,
        "validation_failures": list(synthesis_value["validation_failures"]),
        "observed_word_count": synthesis_value["word_count"],
        "observed_sentence_count": synthesis_value["sentence_count"],
        "observed_citations": [
            f"[{keys_by_paper[paper_id]}]"
            for paper_id in citation["cited_paper_ids"]
            if paper_id in keys_by_paper
        ],
        "unknown_citations": [f"[{key}]" for key in citation["unknown_keys"]],
        "citation_validation_details": {
            "sentences": [],
            "missing_terminal_citation_indexes": list(citation["missing_sentence_indexes"]),
        },
        "model_stages": {
            "extraction": {"status": "success", "model": current.models["extraction"]["id"]},
            "synthesis": {
                "status": stage_status,
                "model": current.models["synthesis"]["id"],
                "api_completed": synthesis_value["generation_mode"] != "none",
                "attempts": 2 if repair["attempted"] else 1,
                "repair_attempted": repair["attempted"],
                "initial_validation_failures": [],
                "repair_validation_failures": list(repair["validation_failures"]),
                "initial_missing_terminal_citation_indexes": [],
                "repair_missing_terminal_citation_indexes": [],
                **(
                    {"repair_api_completed": repair["provider_completion_state"] == "succeeded"}
                    if repair["attempted"]
                    else {}
                ),
            },
        },
        "provider_diagnostics": _raw_provider_diagnostics(values, current),
        "retrieval_status": values["retrieval_status"],
        "retrieval_snapshot": retrieval_snapshot,
    }
    return AnalysisRun.from_sprint2_result(
        result,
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
        retrieval_snapshot=retrieval_snapshot,
    )


def record_from_run(run: AnalysisRun, values: dict[str, Any]) -> DimensionEvidenceRecord:
    return DimensionEvidenceRecord.from_analysis_run(
        manifest=manifest(),
        run=run,
        analysis_run_reference=f"analysis_run_{run.request.dimension.casefold()}.json",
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


def failed_retrieval_values() -> dict[str, Any]:
    values = record_values(
        synthesis_value=synthesis(
            status="failed",
            contract_compliant=False,
            validation_failures=["retrieval_failure"],
            citation_status="not_applicable",
            cited_paper_ids=[],
        )
    )
    values.update(
        retrieval_status="failed",
        retrieval_snapshot=[],
        retrieved_paper_count=0,
        usable_paper_count=0,
        extraction=[],
        final_outcome="failed",
        retrospective_classification="retrieval_failure",
    )
    return values


def test_complete_sanitized_success_record_round_trips() -> None:
    record = make_record()
    restored = DimensionEvidenceRecord.from_json(record.canonical_bytes())

    assert restored == record
    assert restored.retrospective_classification == "successful_normal_synthesis"
    assert restored.synthesis["citation_validation"]["status"] == "validated"
    assert restored.usage.total_tokens == 1000


def test_run_binding_and_inventory_multiplicity_use_explicit_new_schema_versions() -> None:
    assert DIMENSION_EVIDENCE_SCHEMA_VERSION == 3
    assert ARTIFACT_INVENTORY_SCHEMA_VERSION == 2

    old_record = make_record().to_dict()
    old_record["schema_version"] = 2
    with pytest.raises(ValueError, match="evidence schema_version must be 3"):
        DimensionEvidenceRecord.from_dict(old_record)


def test_corrected_record_retention_requires_and_revalidates_its_manifest(
    tmp_path: Path,
) -> None:
    current = manifest()
    record, run = record_and_run(record_values())
    store = RetentionStore(tmp_path)
    store.write_analysis_run(run, file_name=record.analysis_run_reference)
    path = store.write_dimension_record(record, manifest=current)
    assert DimensionEvidenceRecord.from_json(path.read_bytes()) == record

    changed = current.with_normative_changes(software_commit="a" * 40)
    with pytest.raises(ValueError, match="record manifest_id"):
        store.write_dimension_record(record, manifest=changed, file_name="other.json")


def test_analysis_run_binding_reuses_and_validates_accepted_run_identities() -> None:
    values = record_values()
    run = analysis_run()
    record = DimensionEvidenceRecord.from_analysis_run(
        manifest=manifest(),
        run=run,
        analysis_run_reference="analysis_run_problem.json",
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
            analysis_run_reference="analysis_run_problem.json",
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


def test_empty_authoritative_run_rejects_independent_two_paper_success_projection() -> None:
    current = manifest()
    empty_run = AnalysisRun.from_sprint2_result(
        {
            "topic": current.evaluation_case["topic"],
            "dimension": "Problem",
            "top_k": 5,
            "n_papers": 0,
            "paper_summaries": {},
            "status": "success",
            "synthesis": "No structured evidence retained.",
        },
        corpus_id=str(current.corpus["corpus_id"]),
        index_id=str(current.index["index_id"]),
        software_commit=COMMIT,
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
    with pytest.raises(ValueError, match="authoritative run"):
        record_from_run(empty_run, record_values())


def test_caller_retrieval_extraction_and_synthesis_must_match_authoritative_run() -> None:
    original = record_values()
    run = analysis_run(values=original)

    retrieval = record_values()
    retrieval["retrieval_snapshot"][0]["retrieval_ref"] = "retrieval:changed"
    with pytest.raises(ValueError, match="retrieval_snapshot does not match authoritative"):
        record_from_run(run, retrieval)

    extraction = record_values()
    extraction["extraction"][0].update(
        status="degraded",
        fallback_reason="extraction_failure",
    )
    extraction["extraction_fallback_reasons"] = ["extraction_failure"]
    with pytest.raises(ValueError, match="extraction does not match authoritative"):
        record_from_run(run, extraction)

    synthesis_projection = record_values()
    synthesis_projection["synthesis"]["word_count"] += 1
    with pytest.raises(ValueError, match="synthesis does not match authoritative"):
        record_from_run(run, synthesis_projection)


@pytest.mark.parametrize(
    ("field_name", "arbitrary"),
    [
        ("request_id", "a" * 64),
        ("logical_run_key", "b" * 64),
        ("run_id", "arbitrary-but-well-formed-run-id"),
    ],
)
def test_arbitrary_run_identity_values_are_rejected(
    field_name: str,
    arbitrary: str,
) -> None:
    values = record_values()
    run = analysis_run(values=values)
    values[field_name] = arbitrary
    with pytest.raises(ValueError, match=f"{field_name} does not match authoritative"):
        DimensionEvidenceRecord.create(
            manifest=manifest(),
            run=run,
            analysis_run_reference="analysis_run_problem.json",
            **values,
        )


def test_record_rejects_a_different_structurally_valid_run_artifact() -> None:
    values = record_values()
    record, first = record_and_run(values)
    second = analysis_run(values=values)
    assert second.run_id != first.run_id
    with pytest.raises(ValueError, match="artifact hash does not match"):
        record.validate_analysis_run(
            second,
            manifest=manifest(),
            reference=record.analysis_run_reference,
        )


def test_valid_authoritative_run_and_evidence_pair_retain_and_round_trip(
    tmp_path: Path,
) -> None:
    current = manifest()
    record, run = record_and_run(record_values())
    store = RetentionStore(tmp_path)
    run_path = store.write_analysis_run(run, file_name=record.analysis_run_reference)
    record_path = store.write_dimension_record(record, manifest=current)

    assert run_path.read_bytes() == run.to_json().encode("utf-8")
    assert DimensionEvidenceRecord.from_json(record_path.read_bytes()) == record
    record.validate_analysis_run(
        AnalysisRun.from_json(run_path.read_text()),
        manifest=current,
        reference=run_path.name,
    )


def test_changed_authoritative_run_artifact_hash_is_rejected(tmp_path: Path) -> None:
    current = manifest()
    record, run = record_and_run(record_values())
    store = RetentionStore(tmp_path)
    run_path = store.write_analysis_run(run, file_name=record.analysis_run_reference)
    run_path.write_bytes(run_path.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="canonical AnalysisRun JSON bytes"):
        store.write_dimension_record(record, manifest=current)


def test_failed_retrieval_cannot_retain_an_apparently_successful_classification() -> None:
    values = record_values()
    values.update(
        retrieval_status="failed",
        final_outcome="failed",
        retrospective_classification="successful_normal_synthesis",
    )
    with pytest.raises(ValueError, match="failed retrieval evidence is contradictory"):
        create_record(values)


def test_consistent_failed_retrieval_round_trips_as_retrieval_failure() -> None:
    record = create_record(failed_retrieval_values())
    restored = DimensionEvidenceRecord.from_json(record.canonical_bytes())
    assert restored == record
    assert restored.retrospective_classification == "retrieval_failure"


def test_analysis_run_outcome_is_authoritative() -> None:
    values = record_values()
    values["final_outcome"] = "failed"
    with pytest.raises(ValueError, match="final outcome does not match authoritative run status"):
        record_from_run(analysis_run(status="success"), values)


def test_successful_extraction_call_may_return_explicit_unavailable_evidence() -> None:
    values = record_values(
        synthesis_value=synthesis(
            status="degraded",
            contract_compliant=False,
            validation_failures=["insufficient_evidence"],
            cited_paper_ids=["synthetic-paper-001"],
        )
    )
    values["usable_paper_count"] = 1
    values["extraction"][1]["status"] = "unavailable"
    values["final_outcome"] = "degraded"
    values["retrospective_classification"] = "insufficient_evidence"

    run = analysis_run(values=values, status="degraded")
    run_value = run.to_dict()
    unavailable = run_value["sprint2_result"]["paper_summaries"]["synthetic-paper-002"]
    unavailable["summary"] = "N/A"
    unavailable["evidence_status"] = "unavailable"
    unavailable["extraction_status"] = "success"
    run = AnalysisRun.from_dict(run_value)

    record = record_from_run(run, values)

    assert record.usable_paper_count == 1
    assert record.extraction[1]["status"] == "unavailable"
    assert record.retrospective_classification == "insufficient_evidence"


@pytest.mark.parametrize("status", ["success", "degraded", "partial", "failed"])
def test_all_authoritative_analysis_run_outcomes_are_retained_when_consistent(status: str) -> None:
    if status == "success":
        values = record_values()
    elif status == "degraded":
        values = record_values()
        values.update(
            final_outcome="degraded",
            retrospective_classification="provider_failure",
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
        )
    elif status == "partial":
        values = record_values()
        values["extraction"][0].update(
            status="degraded",
            fallback_reason="extraction_failure",
        )
        values.update(
            final_outcome="partial",
            retrospective_classification="extraction_degradation",
            extraction_fallback_reasons=["extraction_failure"],
        )
    else:
        values = failed_retrieval_values()
    record = record_from_run(analysis_run(values=values, status=status), values)
    assert record.final_outcome == status


@pytest.mark.parametrize("final_outcome", ["degraded", "partial"])
def test_non_success_outcome_cannot_use_a_successful_classification(final_outcome: str) -> None:
    values = record_values()
    values.update(
        final_outcome=final_outcome,
        retrospective_classification="successful_normal_synthesis",
    )
    with pytest.raises(ValueError, match="unsupported non-success outcome evidence"):
        create_record(values)


def test_authoritative_failed_provider_execution_cannot_classify_as_success() -> None:
    values = record_values()
    values["provider_diagnostics"] = [
        {
            "category": "timeout",
            "stage": "synthesis",
            "attempt_number": 1,
            "latency_ms": 60000,
            "retryable": True,
            "completion_state": "failed",
        }
    ]
    with pytest.raises(ValueError, match="successful outcome contradicts provider failure"):
        create_record(values)


def test_superseded_provider_failure_does_not_block_success() -> None:
    values = record_values()
    values["provider_diagnostics"] = [
        {
            "category": "timeout",
            "stage": "synthesis",
            "attempt_number": 1,
            "latency_ms": 60000,
            "retryable": True,
            "completion_state": "failed",
        },
        {
            "category": "timeout",
            "stage": "synthesis",
            "attempt_number": 2,
            "latency_ms": 100,
            "retryable": False,
            "completion_state": "succeeded",
        },
    ]
    assert (
        classify_dimension(
            retrieval_status=values["retrieval_status"],
            final_outcome=values["final_outcome"],
            usable_paper_count=values["usable_paper_count"],
            extraction=values["extraction"],
            synthesis=values["synthesis"],
            provider_diagnostics=values["provider_diagnostics"],
        )
        == "successful_normal_synthesis"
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
    values = record_values(synthesis_value=synthesis(cited_paper_ids=["synthetic-paper-001"]))
    values["retrieval_snapshot"] = values["retrieval_snapshot"][:1]
    values["retrieved_paper_count"] = 1
    values["usable_paper_count"] = 1
    values["extraction"] = values["extraction"][:1]
    values["final_outcome"] = "degraded"
    values["retrospective_classification"] = "insufficient_evidence"
    insufficient = create_record(values)
    assert insufficient.retrospective_classification == "insufficient_evidence"

    extraction = record_values()
    extraction["extraction"][0]["status"] = "degraded"
    extraction["extraction"][0]["fallback_reason"] = "extraction_failure"
    extraction["extraction_fallback_reasons"] = ["extraction_failure"]
    extraction["final_outcome"] = "partial"
    extraction["retrospective_classification"] = "extraction_degradation"
    degraded = create_record(extraction)
    assert degraded.retrospective_classification == "extraction_degradation"


def test_unrelated_extraction_papers_are_rejected() -> None:
    values = record_values()
    values["extraction"] = [
        {
            "paper_id": f"unrelated-paper-{suffix}",
            "status": "success",
            "source_chunk_ids": [f"unrelated-paper-{suffix}:0001"],
            "retrieval_refs": [f"nonexistent-ref-{suffix}"],
            "fallback_reason": None,
            "warnings": [],
        }
        for suffix in ("A", "B")
    ]
    with pytest.raises(ValueError, match="evidence provenance does not match retrieved"):
        create_record(values)


def test_unselected_retrieval_papers_and_duplicate_extractions_are_rejected() -> None:
    unselected = record_values()
    unselected["retrieval_snapshot"][0].update(
        paper_id="unselected-paper",
        chunk_id="unselected-paper:0001",
    )
    unselected["extraction"][0].update(
        paper_id="unselected-paper",
        source_chunk_ids=["unselected-paper:0001"],
    )
    with pytest.raises(ValueError, match="retrieval snapshot paper is not selected"):
        create_record(unselected)

    duplicate = make_record().to_dict()
    duplicate["extraction"][1] = dict(duplicate["extraction"][0])
    with pytest.raises(ValueError, match="duplicate extraction paper records"):
        DimensionEvidenceRecord.from_dict(duplicate)


def test_unknown_and_cross_paper_extraction_references_are_rejected() -> None:
    unknown = record_values()
    unknown["extraction"][0]["retrieval_refs"] = ["retrieval:missing"]
    with pytest.raises(ValueError, match="evidence provenance does not match retrieved"):
        create_record(unknown)

    crossed = record_values()
    crossed["extraction"][0]["retrieval_refs"] = ["retrieval:002"]
    with pytest.raises(ValueError, match="evidence provenance does not match retrieved"):
        create_record(crossed)


def test_unretrieved_source_chunks_and_empty_usable_bindings_are_rejected() -> None:
    chunk = record_values()
    chunk["extraction"][0]["source_chunk_ids"] = ["synthetic-paper-001:missing"]
    with pytest.raises(ValueError, match="evidence provenance does not match retrieved"):
        create_record(chunk)

    for status in ("success", "degraded"):
        empty = record_values()
        empty["extraction"][0].update(
            status=status,
            source_chunk_ids=[],
            retrieval_refs=[],
        )
        with pytest.raises(ValueError, match="available provenance must pair"):
            create_record(empty)


def test_usable_paper_count_is_derived_from_extraction_statuses() -> None:
    mismatch = record_values()
    mismatch["extraction"][1]["status"] = "unavailable"
    with pytest.raises(ValueError, match="usable_paper_count does not match authoritative"):
        create_record(mismatch)

    usable = record_values()
    usable["extraction"][1].update(
        status="degraded",
        fallback_reason="extraction_degradation",
    )
    usable.update(
        final_outcome="partial",
        retrospective_classification="extraction_degradation",
        extraction_fallback_reasons=["extraction_degradation"],
    )
    assert create_record(usable).usable_paper_count == 2

    unusable = record_values(
        synthesis_value=synthesis(
            status="degraded",
            contract_compliant=False,
            validation_failures=["insufficient_evidence"],
            citation_status="not_applicable",
            cited_paper_ids=[],
        )
    )
    unusable["extraction"][0]["status"] = "unavailable"
    unusable["extraction"][1]["status"] = "failed"
    unusable.update(
        usable_paper_count=0,
        final_outcome="degraded",
        retrospective_classification="insufficient_evidence",
    )
    assert create_record(unusable).usable_paper_count == 0


def test_valid_mixed_extraction_set_round_trips_deterministically() -> None:
    values = record_values(synthesis_value=synthesis(cited_paper_ids=["synthetic-paper-001"]))
    values["extraction"][1]["status"] = "unavailable"
    values.update(
        usable_paper_count=1,
        final_outcome="partial",
        retrospective_classification="insufficient_evidence",
    )
    record = create_record(values)
    assert DimensionEvidenceRecord.from_json(record.canonical_bytes()) == record


def test_citations_must_reference_selected_and_usable_papers() -> None:
    unselected = record_values(synthesis_value=synthesis(cited_paper_ids=["unselected-paper"]))
    with pytest.raises(ValueError, match="citation paper is not selected by manifest"):
        create_record(unselected)

    unusable = record_values()
    unusable["extraction"][1]["status"] = "unavailable"
    unusable.update(
        usable_paper_count=1,
        final_outcome="partial",
        retrospective_classification="insufficient_evidence",
    )
    with pytest.raises(ValueError, match="validated citation paper is not usable"):
        create_record(unusable)


def test_duplicate_citations_are_rejected_and_valid_citations_round_trip() -> None:
    duplicate = record_values(
        synthesis_value=synthesis(cited_paper_ids=["synthetic-paper-001", "synthetic-paper-001"])
    )
    with pytest.raises(ValueError, match="contains duplicate values"):
        create_record(duplicate)

    valid = make_record()
    assert DimensionEvidenceRecord.from_json(valid.canonical_bytes()) == valid


def test_contradictory_serialized_record_fails_closed_before_identity_acceptance() -> None:
    value = make_record().to_dict()
    value.update(retrieval_status="failed", final_outcome="failed")
    with pytest.raises(ValueError, match="failed retrieval evidence is contradictory"):
        DimensionEvidenceRecord.from_dict(value)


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
    _symlink_or_skip(tmp_path / "linked.json", target)
    with pytest.raises(ValueError, match="must not be symlinks"):
        store.write_bytes("linked.json", b"{}")


def inventory_for(store: RetentionStore, current: EvaluationManifest) -> ArtifactInventory:
    artifact = store.write_bytes("benchmark_summary.json", b'{"safe":true}')
    entries = [
        {
            "role": role,
            "reference": artifact.name if role == "benchmark_summary" else f"{role}:synthetic",
            "storage": "retained" if role == "benchmark_summary" else "logical",
            "size_bytes": artifact.stat().st_size if role == "benchmark_summary" else 0,
            "sha256": (
                hashlib.sha256(artifact.read_bytes()).hexdigest()
                if role == "benchmark_summary"
                else "0" * 64
            ),
        }
        for role in current.expected_artifact_roles
    ]
    inventory = ArtifactInventory.create(manifest=current, entries=entries, closed=True)
    store.write_inventory(inventory)
    return inventory


def benchmark_manifest(
    *,
    dimensions: list[str] | None = None,
) -> EvaluationManifest:
    return manifest().with_normative_changes(
        execution_mode="benchmark",
        dimensions=dimensions or list(manifest().dimensions),
        models={
            "extraction": {"id": "claude-haiku-3-5", "revision": "20241022"},
            "synthesis": {"id": "claude-sonnet-3-5", "revision": "20241022"},
            "repair": {"id": "claude-sonnet-3-5", "revision": "20241022"},
        },
        expected_artifact_roles=["analysis_run", "dimension_evidence"],
    )


def benchmark_pair(
    current: EvaluationManifest,
    dimension: str,
) -> tuple[DimensionEvidenceRecord, AnalysisRun]:
    values = record_values()
    values.update(
        corpus_id=current.corpus["corpus_id"],
        index_id=current.index["index_id"],
        topic=current.evaluation_case["topic"],
        dimension=dimension,
    )
    run = analysis_run(values=values, current=current)
    reference = f"analysis_run_{dimension.casefold()}.json"
    record = DimensionEvidenceRecord.create(
        manifest=current,
        run=run,
        analysis_run_reference=reference,
        **values,
    )
    return record, run


def inventory_entry(role: str, path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    return {
        "role": role,
        "reference": path.name,
        "storage": "retained",
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def benchmark_graph(
    tmp_path: Path,
    *,
    dimensions: list[str] | None = None,
) -> tuple[
    EvaluationManifest,
    RetentionStore,
    ArtifactInventory,
    dict[str, tuple[DimensionEvidenceRecord, AnalysisRun]],
]:
    current = benchmark_manifest(dimensions=dimensions)
    store = RetentionStore(tmp_path)
    pairs: dict[str, tuple[DimensionEvidenceRecord, AnalysisRun]] = {}
    entries: list[dict[str, Any]] = []
    for dimension in current.dimensions:
        record, run = benchmark_pair(current, dimension)
        run_path = store.write_analysis_run(run, file_name=record.analysis_run_reference)
        record_path = store.write_dimension_record(record, manifest=current)
        entries.extend(
            [
                inventory_entry("analysis_run", run_path),
                inventory_entry("dimension_evidence", record_path),
            ]
        )
        pairs[dimension] = (record, run)
    inventory = ArtifactInventory.create(manifest=current, entries=entries, closed=True)
    store.write_inventory(inventory)
    store.validate_inventory(inventory, manifest=current)
    return current, store, inventory, pairs


def reidentify_record(value: dict[str, Any]) -> DimensionEvidenceRecord:
    value = dict(value)
    value["record_id"] = "0" * 64
    candidate = DimensionEvidenceRecord.from_dict(value, verify_record_id=False)
    normalized = candidate.to_dict()
    normalized["record_id"] = identity_digest(
        {
            "identity_type": "dimension_evaluation_evidence",
            "identity_version": IDENTITY_VERSION,
            **{key: item for key, item in normalized.items() if key != "record_id"},
        }
    )
    return DimensionEvidenceRecord.from_dict(normalized)


def test_inventory_detects_tamper_missing_and_unexpected_files(tmp_path: Path) -> None:
    store = RetentionStore(tmp_path)
    current = manifest().with_normative_changes(expected_artifact_roles=["benchmark_summary"])
    inventory = inventory_for(store, current)
    store.validate_inventory(inventory, manifest=current)

    (tmp_path / "benchmark_summary.json").write_bytes(b'{"safe":false}')
    with pytest.raises(ValueError, match="hash mismatch"):
        store.validate_inventory(inventory, manifest=current)

    (tmp_path / "benchmark_summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="missing retained artifact"):
        store.validate_inventory(inventory, manifest=current)

    (tmp_path / "benchmark_summary.json").write_bytes(b'{"safe":true}')
    (tmp_path / "unexpected.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="unexpected files"):
        store.validate_inventory(inventory, manifest=current)


def test_resume_validates_exact_manifest_and_retained_hashes(tmp_path: Path) -> None:
    store = RetentionStore(tmp_path)
    current = manifest().with_normative_changes(expected_artifact_roles=["benchmark_summary"])
    inventory = inventory_for(store, current)
    validate_resume_compatibility(current, current, inventory=inventory, store=store)

    changed = current.with_normative_changes(software_commit="a" * 40)
    with pytest.raises(ValueError, match="resume_incompatible:software_commit"):
        validate_resume_compatibility(current, changed, inventory=inventory, store=store)


def test_inventory_and_manifest_role_disagreement_fails_closed(tmp_path: Path) -> None:
    store = RetentionStore(tmp_path)
    current = manifest().with_normative_changes(expected_artifact_roles=["benchmark_summary"])
    inventory = inventory_for(store, current)
    different = current.with_normative_changes(expected_artifact_roles=["dimension_evidence"])
    with pytest.raises(ValueError, match="manifest_id does not match"):
        store.validate_inventory(inventory, manifest=different)


def test_records_from_two_manifests_cannot_be_mixed() -> None:
    record = make_record()
    changed = manifest().with_normative_changes(dimensions=["Problem", "Method"])
    with pytest.raises(ValueError, match="record manifest_id"):
        record.validate_manifest(changed)


def test_inventory_allows_semantic_role_multiplicity_with_unique_references() -> None:
    current = benchmark_manifest(dimensions=["Problem", "Method"])
    entries = [
        {
            "role": role,
            "reference": f"{role}_{index}.json",
            "storage": "retained",
            "size_bytes": 1,
            "sha256": "0" * 64,
        }
        for role in ("analysis_run", "dimension_evidence")
        for index in range(2)
    ]
    inventory = ArtifactInventory.create(manifest=current, entries=entries)
    reverse = ArtifactInventory.create(manifest=current, entries=list(reversed(entries)))
    assert [item["role"] for item in inventory.entries].count("analysis_run") == 2
    assert [item["role"] for item in inventory.entries].count("dimension_evidence") == 2
    assert reverse.inventory_id == inventory.inventory_id
    assert reverse.canonical_bytes() == inventory.canonical_bytes()


@pytest.mark.parametrize("field_name", ["request_id", "logical_run_key", "run_id"])
def test_retention_rejects_reidentified_record_with_arbitrary_run_identity(
    tmp_path: Path,
    field_name: str,
) -> None:
    current = benchmark_manifest(dimensions=["Problem"])
    store = RetentionStore(tmp_path)
    record, run = benchmark_pair(current, "Problem")
    store.write_analysis_run(run, file_name=record.analysis_run_reference)
    value = record.to_dict()
    value[field_name] = "f" * 64 if field_name != "run_id" else "arbitrary-run-id"
    malformed = reidentify_record(value)

    with pytest.raises(
        ValueError,
        match=f"retained {field_name} does not match authoritative analysis run",
    ):
        store.write_dimension_record(malformed, manifest=current)


def test_inventory_duplicate_references_remain_forbidden() -> None:
    current = benchmark_manifest(dimensions=["Problem"])
    entries = [
        {
            "role": role,
            "reference": "same.json",
            "storage": "retained",
            "size_bytes": 1,
            "sha256": "0" * 64,
        }
        for role in ("analysis_run", "dimension_evidence")
    ]
    with pytest.raises(ValueError, match="duplicate inventory references"):
        ArtifactInventory.create(manifest=current, entries=entries)


def test_all_five_dimension_records_and_runs_validate_in_one_closed_inventory(
    tmp_path: Path,
) -> None:
    current, store, inventory, pairs = benchmark_graph(tmp_path)

    assert set(pairs) == {"Problem", "Method", "Dataset", "Results", "Limitations"}
    assert len([item for item in inventory.entries if item["role"] == "analysis_run"]) == 5
    assert len([item for item in inventory.entries if item["role"] == "dimension_evidence"]) == 5
    store.validate_inventory(inventory, manifest=current)
    validate_resume_compatibility(current, current, inventory=inventory, store=store)


def test_duplicate_and_missing_dimension_coverage_fail_closed(tmp_path: Path) -> None:
    current, store, inventory, pairs = benchmark_graph(tmp_path)
    problem_record, _ = pairs["Problem"]
    duplicate_path = store.write_bytes(
        "dimension_problem_duplicate.json",
        problem_record.canonical_bytes(),
    )
    duplicate_entries = [*inventory.entries, inventory_entry("dimension_evidence", duplicate_path)]
    duplicate = ArtifactInventory.create(manifest=current, entries=duplicate_entries)
    with pytest.raises(ValueError, match="duplicate dimension evidence record"):
        store.validate_inventory(duplicate, manifest=current)

    missing_entries = [
        item
        for item in inventory.entries
        if item["reference"]
        not in {
            "analysis_run_limitations.json",
            "dimension_limitations.json",
        }
    ]
    missing = ArtifactInventory.create(manifest=current, entries=missing_entries)
    with pytest.raises(ValueError, match="dimension evidence coverage mismatch"):
        store.validate_inventory(missing, manifest=current)


def test_extra_unselected_dimension_record_is_rejected(tmp_path: Path) -> None:
    current, store, inventory, pairs = benchmark_graph(tmp_path, dimensions=["Problem"])
    record, _ = pairs["Problem"]
    value = record.to_dict()
    value["dimension"] = "Method"
    extra = reidentify_record(value)
    extra_path = store.write_bytes("dimension_method.json", extra.canonical_bytes())
    changed = ArtifactInventory.create(
        manifest=current,
        entries=[*inventory.entries, inventory_entry("dimension_evidence", extra_path)],
    )
    with pytest.raises(ValueError, match="topic/dimension does not match"):
        store.validate_inventory(changed, manifest=current)


def test_record_requires_matching_run_and_orphan_run_is_rejected(tmp_path: Path) -> None:
    current, store, inventory, pairs = benchmark_graph(tmp_path, dimensions=["Problem"])
    _record, first_run = pairs["Problem"]
    second_run = analysis_run(values=record_values(), current=current)
    assert second_run.run_id != first_run.run_id
    second_path = store.write_analysis_run(second_run, file_name="analysis_run_other.json")

    without_match = ArtifactInventory.create(
        manifest=current,
        entries=[item for item in inventory.entries if item["role"] != "analysis_run"]
        + [inventory_entry("analysis_run", second_path)],
    )
    with pytest.raises(ValueError, match="no matching analysis run artifact"):
        store.validate_inventory(without_match, manifest=current)

    orphan = ArtifactInventory.create(
        manifest=current,
        entries=[*inventory.entries, inventory_entry("analysis_run", second_path)],
    )
    with pytest.raises(ValueError, match="no matching dimension evidence"):
        store.validate_inventory(orphan, manifest=current)


def test_custom_typed_lookalike_roles_are_rejected() -> None:
    current = manifest().with_normative_changes(
        expected_artifact_roles=["dimension_evidence_problem"]
    )
    with pytest.raises(ValueError, match="exact semantic role"):
        ArtifactInventory.create(
            manifest=current,
            entries=[
                {
                    "role": "dimension_evidence_problem",
                    "reference": "problem.json",
                    "storage": "retained",
                    "size_bytes": 2,
                    "sha256": "0" * 64,
                }
            ],
        )


@pytest.mark.parametrize(
    ("wrong_role", "wrong_bytes", "expected"),
    [
        ("dimension_evidence", b"{}", "DimensionEvidenceRecord is missing fields"),
        ("analysis_run", b"{}", "AnalysisRun is missing fields"),
        ("analysis_run", b'{"safe":true}\n', "AnalysisRun is missing fields"),
    ],
)
def test_typed_inventory_roles_reject_noncanonical_or_wrong_type_bytes(
    tmp_path: Path,
    wrong_role: str,
    wrong_bytes: bytes,
    expected: str,
) -> None:
    current = benchmark_manifest(dimensions=["Problem"])
    store = RetentionStore(tmp_path)
    record, run = benchmark_pair(current, "Problem")
    run_path = store.write_analysis_run(run, file_name=record.analysis_run_reference)
    record_path = store.write_bytes("dimension_problem.json", record.canonical_bytes())
    wrong_name = "wrong_dimension.json" if wrong_role == "dimension_evidence" else "wrong_run.json"
    wrong_path = store.write_bytes(wrong_name, wrong_bytes)
    entries = [
        inventory_entry("analysis_run", run_path),
        inventory_entry("dimension_evidence", record_path),
    ]
    entries = [item for item in entries if item["role"] != wrong_role]
    entries.append(inventory_entry(wrong_role, wrong_path))
    inventory = ArtifactInventory.create(manifest=current, entries=entries)
    with pytest.raises(ValueError, match=expected):
        store.validate_inventory(inventory, manifest=current)


def test_resume_revalidates_every_run_record_binding_and_hash(tmp_path: Path) -> None:
    current, store, inventory, _pairs = benchmark_graph(tmp_path)
    validate_resume_compatibility(current, current, inventory=inventory, store=store)

    evidence_path = tmp_path / "dimension_method.json"
    evidence_path.write_bytes(evidence_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="retained artifact hash mismatch"):
        validate_resume_compatibility(current, current, inventory=inventory, store=store)


def test_resume_rejects_any_changed_analysis_run_artifact(tmp_path: Path) -> None:
    current, store, inventory, _pairs = benchmark_graph(tmp_path)
    run_path = tmp_path / "analysis_run_results.json"
    run_path.write_bytes(run_path.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="retained artifact hash mismatch"):
        validate_resume_compatibility(current, current, inventory=inventory, store=store)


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
    for field in (
        "logical_provider_calls",
        "transport_attempts",
        "successful_attempts",
        "failed_attempts",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "elapsed_ms",
        "monetary_cost",
        "currency",
        "pricing_policy_id",
    ):
        assert first["provider_usage"][field] is None
    assert all(value is False for value in first["operations"].values())
    assert first["evidence_records"] == []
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


def test_default_gradio_sources_do_not_import_or_display_evaluation_retention() -> None:
    app_root = Path(__file__).parents[1] / "app"
    source = "\n".join(
        path.read_text(encoding="utf-8") for path in sorted(app_root.glob("*.py"))
    ).casefold()
    assert "src.evaluation" not in source
    assert "evaluation_manifest" not in source
    assert "retained evaluation evidence" not in source
    assert "dry_run_inventory" not in source
