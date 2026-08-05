from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.evaluation.end_to_end_ablation as end_to_end_ablation
from src.application.models import canonical_json
from src.evaluation.end_to_end_ablation import (
    EndToEndAblationPlan,
    _select_configurations,
    diagnose_end_to_end_ablation,
    end_to_end_ablation_status,
    recover_end_to_end_ablation,
)
from src.evaluation.retrieval_ablation import RetrievalAblationPlan

ROOT = Path(__file__).resolve().parents[1]


def test_end_to_end_plan_is_frozen_and_selects_five_support_questions() -> None:
    plan = EndToEndAblationPlan.from_path(ROOT / "benchmark/end_to_end_ablation_v2.json")

    assert plan.protocol_version == "end-to-end-ablation-v2"
    assert plan.selected_configuration_count == 3
    assert plan.baseline_configuration == "baseline"
    assert len(plan.support_subset_question_ids) == 5
    assert plan.max_logical_calls_per_item == 7
    assert (
        plan.bertscore_config_id
        == "abcc23e394004a8a4ba0e24e5d072f41972c4877ddbe747b2deea88259b9faf6"
    )
    assert (
        plan.bertscore_reference_set_id
        == "400c3d8bc2c96e034852dc2542d70b2ec55fe671dcb37d169e324ee2db38a86f"
    )
    assert "coverage_adjusted_rescaled_f1" in plan.metrics


def test_selection_is_baseline_best_and_deliberately_weak() -> None:
    plan = EndToEndAblationPlan.from_path(ROOT / "benchmark/end_to_end_ablation_v2.json")
    retrieval_plan = RetrievalAblationPlan.from_path(ROOT / "benchmark/retrieval_ablation_v2.json")
    summaries = []
    for index, config in enumerate(retrieval_plan.configurations):
        value = 0.5 + index / 100
        summaries.append(
            {
                "config_key": config.key,
                "overall": {
                    "primary_recall": value,
                    "ndcg": value,
                    "graded_precision": value,
                    "mrr_primary": value,
                    "context_recall": value,
                },
            }
        )
    selected = _select_configurations(
        plan=plan,
        retrieval_plan=retrieval_plan,
        retrieval_summary={"configurations": summaries},
    )

    assert [item.role for item in selected] == [
        "baseline",
        "best_retrieval",
        "weak_retrieval",
    ]
    assert selected[0].configuration.key == "baseline"
    assert selected[1].configuration.key == retrieval_plan.configurations[-1].key
    assert selected[2].configuration.key == retrieval_plan.configurations[1].key

    serialized = selected[0].to_dict()
    assert serialized["retrieval_metrics"] == {
        name: "0.50000000" for name in sorted(plan.selection_metric_order)
    }
    canonical_json({"selected_configurations": [item.to_dict() for item in selected]})


def test_terminal_uses_authoritative_candidate_extractor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, tuple[str, ...]]] = []

    def fake_candidate_from_result(
        _result: object, dimension: str, expected_paper_ids: tuple[str, ...]
    ) -> tuple[str, tuple[str, ...]]:
        calls.append((dimension, expected_paper_ids))
        return "warning-free synthesis", ("paper-a",)

    monkeypatch.setattr(
        end_to_end_ablation, "candidate_from_result", fake_candidate_from_result
    )
    result = SimpleNamespace(
        dimension_outcomes=(SimpleNamespace(status=SimpleNamespace(value="success")),),
        request=SimpleNamespace(
            selected_papers=(
                SimpleNamespace(paper_id="paper-a"),
                SimpleNamespace(paper_id="paper-b"),
            )
        ),
        analysis_runs=(
            SimpleNamespace(
                sprint2_result={
                    "contract_compliant": True,
                    "citation_validation": {"status": "validated"},
                }
            ),
        ),
        result_id="e" * 64,
    )
    receipt = SimpleNamespace(
        result=result,
        usage=SimpleNamespace(
            status="completed",
            to_dict=lambda: {
                "status": "completed",
                "input_tokens": 1,
                "output_tokens": 1,
                "elapsed_ms": 1,
                "monetary_cost": "0",
            },
        ),
        diagnostic_code=None,
    )
    context = SimpleNamespace(
        plan=SimpleNamespace(plan_id="a" * 64), software_commit="b" * 40
    )
    selected = SimpleNamespace(
        role="baseline",
        configuration=SimpleNamespace(key="baseline", config_id="c" * 64),
    )
    question = {
        "question_id": "RBV2-Q001",
        "dimension": "Method",
        "reference_sha256": "d" * 64,
    }

    terminal = end_to_end_ablation._terminal_from_receipt(
        context=context, selected=selected, question=question, receipt=receipt
    )

    assert calls == [("Method", ("paper-a", "paper-b"))]
    assert terminal["candidate_sha256"] == hashlib.sha256(
        b"warning-free synthesis"
    ).hexdigest()
    assert terminal["status"] == "completed"


def test_recovery_archives_only_zero_completed_runs(tmp_path: Path) -> None:
    output = tmp_path / "task6"
    items = output / "items"
    items.mkdir(parents=True)
    terminal = {
        "schema_version": 1,
        "item_id": "a" * 64,
        "plan_id": "b" * 64,
        "software_commit": "c" * 40,
        "config_role": "baseline",
        "config_key": "baseline",
        "config_id": "d" * 64,
        "question_id": "RBV2-Q001",
        "dimension": "Problem",
        "status": "stopped_unknown_execution",
        "outcome": "unknown",
        "diagnostic_code": "reservation_without_retained_result",
        "result_id": None,
        "candidate_sha256": None,
        "reference_sha256": "e" * 64,
        "contract_compliant": False,
        "citations_validated": False,
        "usage": {},
    }
    (items / f"terminal-{'a' * 64}.json").write_text(json.dumps(terminal), encoding="utf-8")

    diagnosis = diagnose_end_to_end_ablation(output)
    assert diagnosis["recoverable_without_completed_item_replay"] is True

    with pytest.raises(PermissionError):
        recover_end_to_end_ablation(output, acknowledge_possible_charge=False)

    result = recover_end_to_end_ablation(output, acknowledge_possible_charge=True)
    assert result["recovered"] is True
    assert not output.exists()
    assert Path(str(result["archived_output_root"])).is_dir()


def test_status_requires_compatible_v2_bertscore_summary(tmp_path: Path) -> None:
    output = tmp_path / "task6"
    items = output / "items"
    items.mkdir(parents=True)
    plan_id = "b" * 64
    for index in range(15):
        terminal = {
            "plan_id": plan_id,
            "config_key": ("baseline", "best", "weak")[index // 5],
            "status": "completed",
            "outcome": "success",
            "citations_validated": True,
            "contract_compliant": True,
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "elapsed_ms": 20,
                "monetary_cost": None,
            },
        }
        (items / f"terminal-{index:02d}.json").write_text(
            json.dumps(terminal), encoding="utf-8"
        )

    score_path = output / "end-to-end-bertscore-summary.json"
    score = {
        "schema_version": 2,
        "plan_id": plan_id,
        "metric": "bertscore_secondary_v2",
        "config_id": "c" * 64,
        "reference_set_id": "d" * 64,
        "adaptation_allowed": False,
        "item_count": 15,
    }
    score_path.write_text(json.dumps(score), encoding="utf-8")

    status = end_to_end_ablation_status(output)
    assert status["generation_completed"] is True
    assert status["bertscore_completed"] is True
    assert status["bertscore_diagnostic_code"] is None

    score["schema_version"] = 1
    score_path.write_text(json.dumps(score), encoding="utf-8")
    status = end_to_end_ablation_status(output)
    assert status["bertscore_completed"] is False
    assert status["bertscore_diagnostic_code"] == "legacy_or_incompatible_bertscore_summary"
