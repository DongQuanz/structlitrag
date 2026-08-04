from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.baseline import (
    BaselineReservationPolicy,
    baseline_preflight,
    build_frozen_baseline_context,
    diagnose_baseline_output,
    load_pricing_policy,
    recover_failed_baseline_output,
    terminal_summary,
)

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "data" / "evaluation" / "benchmark-v2"


def _pricing(tmp_path: Path):
    path = tmp_path / "pricing.json"
    path.write_text(
        json.dumps(
            {
                "currency": "USD",
                "unit_tokens": 1_000_000,
                "input_rate": "3",
                "output_rate": "15",
            }
        ),
        encoding="utf-8",
    )
    return load_pricing_policy(path)


def test_pricing_and_reservation_are_deterministic(tmp_path: Path) -> None:
    pricing = _pricing(tmp_path)
    reservation = BaselineReservationPolicy().reservation(pricing)

    assert pricing.currency == "USD"
    assert reservation.logical_calls == 7
    assert reservation.transport_attempts == 7
    assert reservation.input_tokens == 150_000
    assert reservation.output_tokens == 20_000
    assert reservation.elapsed_ms == 420_000
    assert reservation.cost_usd == pricing.compute_cost(
        input_tokens=150_000,
        output_tokens=20_000,
    )


@pytest.mark.skipif(not PRIVATE.is_dir(), reason="private benchmark corpus is not available")
def test_exact_private_corpus_builds_twenty_item_baseline_plan(tmp_path: Path) -> None:
    context = build_frozen_baseline_context(
        repository_root=ROOT,
        private_root=PRIVATE,
        output_root=tmp_path / "baseline",
        pricing_policy=_pricing(tmp_path),
    )
    report = baseline_preflight(context)

    assert len(context.manifests_by_pair) == 12
    assert len(context.manifests_by_id) == 12
    assert len(context.plan.items) == 20
    assert report["private_corpus_valid"] is True
    assert report["scheduled_dimension_count"] == 20
    assert report["source_run_count"] == 12
    assert report["request_boundary_count"] == 20
    assert report["source_adapters_valid"] is True
    assert context.plan.budget.max_logical_calls == 140


def test_provider_execution_requires_explicit_authorization() -> None:
    from src.evaluation.baseline import execute_frozen_baseline

    with pytest.raises(PermissionError, match="explicit authorization"):
        execute_frozen_baseline(None, authorized=False)  # type: ignore[arg-type]


def test_pricing_rejects_rates_expressed_in_the_wrong_unit(tmp_path: Path) -> None:
    path = tmp_path / "pricing.json"
    path.write_text(
        json.dumps(
            {
                "currency": "USD",
                "unit_tokens": 1_000_000,
                "input_rate": "2000",
                "output_rate": "6000",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="wrong unit"):
        load_pricing_policy(path)


def test_failed_zero_completion_baseline_can_be_quarantined(tmp_path: Path) -> None:
    root = tmp_path / "baseline"
    root.mkdir()
    with pytest.raises(PermissionError):
        recover_failed_baseline_output(root, acknowledge_possible_charge=False)
    result = recover_failed_baseline_output(root, acknowledge_possible_charge=True)
    assert result["recovered"] is True
    assert not root.exists()
    assert Path(str(result["archived_output_root"])).is_dir()


def test_diagnose_reports_retained_result_without_terminal(tmp_path: Path) -> None:
    root = tmp_path / "baseline"
    root.mkdir()
    item_id = "a" * 64
    (root / f"runner-result-{item_id}.json").write_text("{}", encoding="utf-8")
    (root / f"runner-reservation-{item_id}.json").write_text("{}", encoding="utf-8")

    result = diagnose_baseline_output(root)

    assert result["retained_result_without_terminal_count"] == 1
    assert result["retained_result_without_terminal_ids"] == [item_id]
    assert result["reservation_without_result_count"] == 0
    assert result["recommended_action"] == "reconcile_retained_results"


def test_terminal_summary_counts_pending_items_as_not_executed() -> None:
    result = terminal_summary((), expected_item_count=20)

    assert result == {
        "schema_version": 1,
        "item_count": 0,
        "expected_item_count": 20,
        "status_counts": {"not_executed": 20},
        "completed": False,
    }
