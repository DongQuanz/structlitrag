from __future__ import annotations

import importlib

import pytest

from src.evaluation.human_rubric import (
    ManualAuditRecord,
    blinded_human_rubric,
    citation_support_audit,
    grounding_audit,
    numerical_preservation_audit,
)
from src.evaluation.metrics import (
    aggregate_manual_audits,
    citation_ids,
    compute_benchmark_metrics,
    malformed_citation_count,
    optional_bertscore,
)
from src.evaluation.records import UsageRecord


def _record(
    item_id: str,
    *,
    source: str,
    status: str = "completed",
    outcome: str = "success",
    papers: tuple[str, ...] = ("1809.04281v3", "2002.00741v1"),
    review: str = "## Methods\n\nSupported [1809.04281v3]\n",
    usage: UsageRecord | None = None,
    case_key: str = "focused-method",
):
    return {
        "item_id": item_id,
        "case_key": case_key,
        "source_mode": source,
        "dimension": "Method",
        "status": status,
        "outcome": outcome,
        "selected_paper_ids": list(papers),
        "expected_paper_ids": ["1809.04281v3", "2002.00741v1"],
        "literature_review": review,
        "usage": (usage or UsageRecord.not_executed()).to_dict(),
    }


def test_workflow_quality_usage_and_pair_parity_keep_explicit_denominators() -> None:
    records = [
        _record("1" * 64, source="fixed_local"),
        _record("2" * 64, source="arxiv_replay", outcome="partial"),
        _record(
            "3" * 64,
            source="fixed_local",
            status="failed",
            outcome="failed",
            papers=(),
            review="",
            case_key="another-method-case",
        ),
    ]
    result = compute_benchmark_metrics(records)
    assert result["scheduled_items"] == 3
    assert result["workflow"]["completed"] == 2
    assert result["workflow"]["failed"] == 1
    assert result["quality"]["paper_adherence"] == {
        "passed": 2,
        "failed": 0,
        "judged_denominator": 2,
        "unjudged": 1,
        "total": 3,
        "pass_rate": "1.000000",
    }
    assert result["quality"]["source_pair_parity"]["failed"] == 1
    assert result["quality"]["source_pair_parity"]["judged_denominator"] == 1
    assert result["usage"]["available_denominator"] == 3
    assert result["usage"]["missing_or_unavailable"] == 0


def test_selected_paper_leakage_malformed_citations_and_missing_results_are_visible() -> None:
    records = [
        _record(
            "4" * 64,
            source="fixed_local",
            papers=("1809.04281v3",),
            review="## Methods\n\nBad [not-a-canonical-citation]\n",
        ),
        _record(
            "5" * 64,
            source="arxiv_replay",
            status="not_executed",
            outcome="not_executed",
            papers=(),
            review="",
        ),
    ]
    result = compute_benchmark_metrics(records)
    assert result["quality"]["paper_adherence"]["failed"] == 1
    assert result["quality"]["paper_adherence"]["unjudged"] == 1
    assert result["quality"]["citation_well_formed"]["failed"] == 1
    assert citation_ids("[1809.04281v3] [1809.04281v3]") == ("1809.04281v3",)
    assert malformed_citation_count("[1809.04281v3] [bad]") == 1


def test_manual_audit_records_are_typed_blinded_and_round_trip_with_denominators() -> None:
    common = {
        "blinded_item_id": "blind-017",
        "mapping_authority_id": "a" * 64,
        "criterion_id": "support-criterion-v1",
        "annotator_id": "reviewer-01",
    }
    records = [
        citation_support_audit(**common, judgment="pass"),
        grounding_audit(**common, judgment="fail"),
        numerical_preservation_audit(**common, judgment="unjudged", reason_code="no_numeric_claim"),
        blinded_human_rubric(**common, judgment="pass", rubric_label="strong"),
    ]
    for record in records:
        assert ManualAuditRecord.from_json(record.canonical_bytes()) == record
    metrics = aggregate_manual_audits(records)
    assert metrics["citation_support"].judged_denominator == 1
    assert metrics["grounding"].failed == 1
    assert metrics["numerical_preservation"].unjudged == 1
    with pytest.raises(ValueError, match="path or source mapping"):
        citation_support_audit(
            **{**common, "blinded_item_id": "C:\\private\\mapping.json"},
            judgment="pass",
        )


def test_unavailable_usage_has_a_missing_denominator() -> None:
    unavailable = UsageRecord(
        schema_version=UsageRecord.SCHEMA_VERSION,
        status="unavailable",
        logical_provider_calls=1,
        transport_attempts=1,
        successful_attempts=None,
        failed_attempts=None,
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        elapsed_ms=None,
        monetary_cost=None,
        currency=None,
        pricing_policy_id=None,
    )
    result = compute_benchmark_metrics([_record("6" * 64, source="fixed_local", usage=unavailable)])
    assert result["usage"]["available_denominator"] == 0
    assert result["usage"]["missing_or_unavailable"] == 1


def test_optional_bertscore_is_import_inert_and_secondary_only(monkeypatch) -> None:
    original = importlib.import_module

    def deny(name: str, *args, **kwargs):
        if name == "bert_score":
            raise AssertionError("ordinary metrics use must not import BERTScore")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", deny)
    compute_benchmark_metrics([_record("7" * 64, source="fixed_local")])
    result = optional_bertscore(
        ["candidate"],
        ["reference"],
        scorer=lambda candidates, references, lang: ([0.5], [0.6], [0.55]),
    )
    assert result == {
        "metric": "bertscore_secondary",
        "item_count": 1,
        "precision_mean": "0.500000",
        "recall_mean": "0.600000",
        "f1_mean": "0.550000",
    }
    assert "pass" not in result
    assert "grounding" not in result
