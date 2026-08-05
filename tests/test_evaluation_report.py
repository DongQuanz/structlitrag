from __future__ import annotations

import json
from pathlib import Path

from src.evaluation.records import UsageRecord
from src.evaluation.reporting import (
    EvaluationInputs,
    build_evaluation_report_context,
    evaluation_report_status,
    generate_evaluation_report,
)
from src.evaluation.runner import TerminalRecord


def _terminals() -> tuple[TerminalRecord, ...]:
    dimensions = ("Problem", "Method", "Dataset", "Results", "Limitations")
    records = []
    number = 0
    for case in ("case-a", "case-b"):
        for source in ("fixed_local", "arxiv_replay"):
            for dimension in dimensions:
                number += 1
                records.append(
                    TerminalRecord(
                        item_id=f"{number:064x}",
                        case_key=case,
                        source_mode=source,
                        dimension=dimension,
                        status="completed",
                        outcome="success",
                        selected_paper_ids=("paper-a", "paper-b"),
                        expected_paper_ids=("paper-a", "paper-b"),
                        literature_review=f"## {dimension}\n\nSynthetic evaluation output.",
                        usage=UsageRecord.not_executed(),
                        diagnostic_code=None,
                        result_id=f"{number + 100:064x}",
                        evidence_record_id=None,
                    )
                )
    return tuple(records)


def _inputs() -> EvaluationInputs:
    aggregate = {
        "item_count": 10,
        "raw_precision_mean": "0.70000000",
        "raw_recall_mean": "0.71000000",
        "raw_f1_mean": "0.70500000",
        "raw_f1_min": "0.60000000",
        "raw_f1_max": "0.80000000",
        "rescaled_precision_mean": "0.10000000",
        "rescaled_recall_mean": "0.11000000",
        "rescaled_f1_mean": "0.10500000",
        "rescaled_f1_min": "0.00000000",
        "rescaled_f1_max": "0.20000000",
        "paper_citation_coverage_mean": "0.80000000",
        "paper_reference_raw_f1_macro_mean": "0.65000000",
        "paper_reference_rescaled_f1_macro_mean": "0.05000000",
        "coverage_adjusted_raw_f1_mean": "0.52000000",
        "coverage_adjusted_rescaled_f1_mean": "0.04000000",
        "omitted_paper_total": 10,
    }
    retrieval_configs = []
    retrieval_keys = (
        "baseline",
        "chunk-256",
        "chunk-768",
        "overlap-32",
        "overlap-128",
        "top-k-3",
        "top-k-10",
        "embedding-l12",
    )
    for index, key in enumerate(retrieval_keys):
        retrieval_configs.append(
            {
                "config_key": key,
                "chunk_size": 512 if key != "chunk-256" else 256,
                "overlap": 64,
                "top_k": 10 if key == "top-k-10" else 5,
                "embedding_model": "all-MiniLM-L6-v2",
                "overall": {
                    "primary_recall": str(0.7 + index * 0.05),
                    "context_recall": "0.8",
                    "graded_precision": "0.6",
                    "ndcg": str(0.65 + index * 0.04),
                    "mrr_primary": "0.75",
                    "paper_coverage": "0.8",
                    "chunk_redundancy": "0.2",
                    "retrieval_latency_ms": "12.5",
                },
                "delta_from_baseline": {},
            }
        )
    generation_configs = []
    score_configs = []
    selected = []
    for index, (role, key) in enumerate(
        (("baseline", "baseline"), ("best_retrieval", "top-k-10"), ("weak_retrieval", "chunk-256"))
    ):
        generation_configs.append(
            {
                "config_key": key,
                "item_count": 5,
                "completed_count": 5,
                "completion_rate": "1.00000000",
                "successful_outcome_rate": "0.80000000",
                "degraded_outcome_rate": "0.20000000",
                "citation_validation_rate": "1.00000000",
                "contract_compliance_rate": "1.00000000",
                "input_tokens": 1000,
                "output_tokens": 500,
                "elapsed_ms": 10000,
                "monetary_cost_usd": "0.25",
            }
        )
        score_configs.append(
            {
                "config_key": key,
                "item_count": 5,
                "raw_precision_mean": "0.70000000",
                "raw_recall_mean": "0.71000000",
                "raw_f1_mean": f"0.7{index}500000",
                "rescaled_precision_mean": "0.10000000",
                "rescaled_recall_mean": "0.11000000",
                "rescaled_f1_mean": f"0.1{index}500000",
                "paper_citation_coverage_mean": "0.80000000",
                "paper_reference_raw_f1_macro_mean": "0.65000000",
                "paper_reference_rescaled_f1_macro_mean": "0.05000000",
                "coverage_adjusted_raw_f1_mean": "0.52000000",
                "coverage_adjusted_rescaled_f1_mean": f"0.0{index + 4}000000",
                "omitted_paper_total": 5,
            }
        )
        selected.append({"role": role, "config_key": key})
    return EvaluationInputs(
        task1={
            "readiness_id": "1" * 64,
            "corpus_id": "2" * 64,
            "index_id": "3" * 64,
            "paper_count": 5,
            "chunk_count": 179,
            "embedding_model": "all-MiniLM-L6-v2",
            "embedding_revision": "UNPINNED",
            "embedding_dimension": 384,
            "index_type": "IndexFlatIP",
            "frozen_source_pdf_match": True,
            "frozen_paper_order_match": True,
            "local_corpus_valid": True,
            "local_index_valid": True,
            "tracked_chunk_reproduction_match": False,
            "exact_receipt_match": False,
        },
        baseline_records=_terminals(),
        bertscore_summary={
            "primary_scope": "focused_dimension",
            "primary": aggregate,
            "diagnostic_broad": {**aggregate, "item_count": 10},
            "focused_by_dimension": {"Problem": {**aggregate, "item_count": 2}},
            "focused_by_source_mode": {"fixed_local": {**aggregate, "item_count": 5}},
            "diagnostic_broad_by_dimension": {
                "Problem": {**aggregate, "item_count": 2}
            },
            "diagnostic_broad_by_source_mode": {
                "fixed_local": {**aggregate, "item_count": 5}
            },
            "interpretation": "Focused primary; broad diagnostic; raw and rescaled separate.",
        },
        bertscore_manifest={
            "schema_version": 2,
            "metric": "bertscore_secondary_v2",
            "item_count": 20,
            "evaluation_id": "4" * 64,
            "baseline_plan_id": "5" * 64,
            "adaptation_allowed": False,
        },
        manual_summary={
            "mapping_authority_id": "6" * 64,
            "record_count": 4,
            "metrics": {
                "citation_support": {
                    "passed": 3,
                    "failed": 1,
                    "judged_denominator": 4,
                    "unjudged": 0,
                    "total": 4,
                    "pass_rate": "0.750000",
                }
            },
        },
        retrieval_summary={"configurations": retrieval_configs},
        retrieval_manifest={
            "completed": True,
            "item_count": 80,
            "plan_id": "7" * 64,
            "paper_selection_policy": "coverage-first-then-ranked-fill-v1",
        },
        end_to_end_summary={
            "generation_completed": True,
            "item_count": 15,
            "plan_id": "8" * 64,
            "configurations": generation_configs,
        },
        end_to_end_bertscore={
            "schema_version": 2,
            "metric": "bertscore_secondary_v2",
            "item_count": 15,
            "adaptation_allowed": False,
            "configurations": score_configs,
        },
        end_to_end_selection={"selected_configurations": selected},
    )


def test_task7_generates_comparison_tables_and_report(tmp_path: Path, monkeypatch) -> None:
    from src.evaluation import reporting

    context = build_evaluation_report_context(
        repository_root=tmp_path,
        private_root=tmp_path / "task1",
        baseline_root=tmp_path / "task2",
        bertscore_root=tmp_path / "task3",
        manual_root=tmp_path / "task4",
        retrieval_root=tmp_path / "task5",
        end_to_end_root=tmp_path / "task6",
        output_root=tmp_path / "task7",
        cases_path=tmp_path / "cases.json",
        questions_path=tmp_path / "questions.json",
    )
    monkeypatch.setattr(reporting, "_read_inputs", lambda *_args, **_kwargs: _inputs())
    monkeypatch.setattr(reporting, "_current_commit", lambda _root: "9" * 40)

    result = generate_evaluation_report(context)

    assert result["completed"] is True
    assert evaluation_report_status(context.output_root)["completed"] is True
    report = (context.output_root / "evaluation-report.md").read_text(encoding="utf-8")
    assert "StructLitRAG Evaluation Report" in report
    assert "BERTScore" in report
    assert "selected comparison" in report
    payload = json.loads((context.output_root / "evaluation-report.json").read_text())
    assert payload["task_status"]["task_6"] is True
    assert len(payload["baseline"]) == 10
    assert len(payload["end_to_end_ablation"]) == 3


def test_task7_preflight_reports_each_incomplete_task(tmp_path: Path) -> None:
    from src.evaluation.reporting import evaluation_report_preflight

    context = build_evaluation_report_context(
        repository_root=tmp_path,
        private_root=tmp_path / "task1",
        baseline_root=tmp_path / "task2",
        bertscore_root=tmp_path / "task3",
        manual_root=tmp_path / "task4",
        retrieval_root=tmp_path / "task5",
        end_to_end_root=tmp_path / "task6",
        output_root=tmp_path / "task7",
        cases_path=tmp_path / "cases.json",
        questions_path=tmp_path / "questions.json",
    )

    result = evaluation_report_preflight(context)

    assert result["execution_ready"] is False
    assert set(result["tasks"]) == {
        "task_1",
        "task_2",
        "task_3",
        "task_4",
        "task_5",
        "task_6",
    }
    assert not any(result["tasks"].values())
