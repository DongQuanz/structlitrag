from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.evaluation.manual_audit import (
    ManualAuditConfig,
    ManualAuditContext,
    ManualAuditError,
    build_audit_units,
    manual_audit_status,
    prepare_manual_audit,
    record_manual_decision,
    summarize_manual_audits,
)
from src.evaluation.records import UsageRecord
from src.evaluation.runner import TerminalRecord


def _context(tmp_path: Path) -> ManualAuditContext:
    config = ManualAuditConfig.from_path("benchmark/manual_audit_v1.json")
    terminal = TerminalRecord(
        item_id="1" * 64,
        case_key="focused-method",
        source_mode="fixed_local",
        dimension="Method",
        status="completed",
        outcome="success",
        selected_paper_ids=("1809.04281v3", "2002.00741v1"),
        expected_paper_ids=("1809.04281v3", "2002.00741v1"),
        literature_review=(
            "## Methods\n\n"
            "The first method achieved 95.5% accuracy [1809.04281v3]. "
            "The second used a modular pipeline [2002.00741v1].\n"
        ),
        usage=UsageRecord.not_executed(),
        diagnostic_code=None,
        result_id="2" * 64,
        evidence_record_id="3" * 64,
    )
    evidence = SimpleNamespace(
        extraction=(
            {
                "paper_id": "1809.04281v3",
                "source_chunk_ids": ["chunk-a"],
            },
            {
                "paper_id": "2002.00741v1",
                "source_chunk_ids": ["chunk-b"],
            },
        )
    )
    chunks = {
        "chunk-a": {
            "chunk_id": "chunk-a",
            "paper_id": "1809.04281v3",
            "text": "The reported accuracy was 95.5 percent.",
        },
        "chunk-b": {
            "chunk_id": "chunk-b",
            "paper_id": "2002.00741v1",
            "text": "The framework uses a modular pipeline.",
        },
    }
    return ManualAuditContext(
        repository_root=tmp_path,
        baseline_root=tmp_path / "baseline",
        private_root=tmp_path / "private",
        output_root=tmp_path / "manual",
        config=config,
        suite_id="4" * 64,
        baseline_plan_id="5" * 64,
        terminals=(terminal,),
        evidence={terminal.item_id: evidence},
        chunks=chunks,
    )


def test_audit_units_cover_citation_grounding_numeric_and_human_rubric(tmp_path: Path) -> None:
    units = build_audit_units(_context(tmp_path), seed=b"0123456789abcdef")
    kinds = [value.audit_kind for value in units]
    assert kinds.count("citation_support") == 2
    assert kinds.count("grounding") == 2
    assert kinds.count("numerical_preservation") == 1
    assert kinds.count("human_rubric") == 3
    citation = next(value for value in units if value.audit_kind == "citation_support")
    assert citation.evidence
    assert citation.blind_id.startswith("blind-")
    assert citation.case_key not in citation.public_dict()
    assert citation.source_mode not in citation.public_dict()


def test_prepare_record_status_and_summary_round_trip(tmp_path: Path) -> None:
    context = _context(tmp_path)
    prepared = prepare_manual_audit(
        context,
        annotator_id="reviewer-01",
        seed_hex="00" * 32,
    )
    assert prepared["unit_count"] == 8
    assert manual_audit_status(context.output_root)["pending_count"] == 8

    worksheet = json.loads(
        (context.output_root / "audit-worksheet.private.json").read_text(encoding="utf-8")
    )
    for unit in worksheet["units"]:
        if unit["audit_kind"] == "human_rubric":
            record_manual_decision(
                context.output_root,
                blind_id=unit["blind_id"],
                judgment="pass",
                rubric_label="adequate",
            )
        else:
            record_manual_decision(
                context.output_root,
                blind_id=unit["blind_id"],
                judgment="pass",
            )

    status = manual_audit_status(context.output_root)
    assert status["completed"] is True
    summary = summarize_manual_audits(context.output_root)
    assert summary["record_count"] == 8
    assert summary["metrics"]["citation_support"]["pass_rate"] == "1.000000"
    assert (context.output_root / "manual-audit-records.json").is_file()
    assert (context.output_root / "manual-audit-summary.csv").is_file()


def test_unjudged_and_human_rubric_contracts_are_strict(tmp_path: Path) -> None:
    context = _context(tmp_path)
    prepare_manual_audit(context, annotator_id="reviewer-01", seed_hex="11" * 32)
    worksheet = json.loads(
        (context.output_root / "audit-worksheet.private.json").read_text(encoding="utf-8")
    )
    ordinary = next(value for value in worksheet["units"] if value["audit_kind"] != "human_rubric")
    rubric = next(value for value in worksheet["units"] if value["audit_kind"] == "human_rubric")

    with pytest.raises(ManualAuditError, match="reason_code"):
        record_manual_decision(
            context.output_root,
            blind_id=ordinary["blind_id"],
            judgment="unjudged",
        )
    with pytest.raises(ManualAuditError, match="human rubric"):
        record_manual_decision(
            context.output_root,
            blind_id=rubric["blind_id"],
            judgment="pass",
        )
