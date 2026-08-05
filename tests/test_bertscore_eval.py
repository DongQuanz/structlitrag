from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.evaluation.bertscore_eval import (
    BertScoreConfig,
    BertScoreEvaluationError,
    bertscore_preflight,
    build_bertscore_context,
    candidate_from_result,
    execute_bertscore,
    extract_dimension_section,
    normalize_candidate,
)
from src.evaluation.records import UsageRecord
from src.evaluation.runner import TerminalRecord

HEADINGS = {
    "Problem": "Research Problems",
    "Method": "Methods",
    "Dataset": "Datasets and Evaluation Settings",
    "Results": "Reported Results",
    "Limitations": "Limitations and Research Gaps",
}


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _baseline(tmp_path: Path) -> Path:
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    cases = json.loads(Path("benchmark/cases_v2.json").read_text(encoding="utf-8"))
    papers = tuple(cases["corpus_authority"]["ordered_paper_ids"])
    count = 0
    plan_items = []
    for case in cases["cases"]:
        for source in case["source_pair"]:
            for dimension in case["dimensions"]:
                count += 1
                review = (
                    f"# Review\n\n## {HEADINGS[dimension]}\n\n"
                    "> Warning: This rendered warning must not be scored.\n\n"
                    f"A substantive {dimension.lower()} comparison [1] [Huang2018].\n\n"
                    "## References\n\n[1] Example.\n"
                )
                record = TerminalRecord(
                    item_id=_digest(f"item-{count}"),
                    case_key=case["case_key"],
                    source_mode=source["source_mode"],
                    dimension=dimension,
                    status="completed",
                    outcome="success",
                    selected_paper_ids=papers,
                    expected_paper_ids=papers,
                    literature_review=review,
                    usage=UsageRecord.not_executed(),
                    diagnostic_code=None,
                    result_id=_digest(f"result-{count}"),
                    evidence_record_id=None,
                )
                (baseline / f"runner-terminal-{record.item_id}.json").write_bytes(
                    record.canonical_bytes()
                )
                plan_items.append(
                    {
                        "case_key": case["case_key"],
                        "source_mode": source["source_mode"],
                        "dimension": dimension,
                        "item_id": record.item_id,
                    }
                )
    assert count == 20
    (baseline / "runner-plan.json").write_text(
        json.dumps(
            {
                "accepted_commit": "a" * 40,
                "execution_mode": "benchmark",
                "items": plan_items,
                "plan_id": "b" * 64,
                "suite_id": cases["suite_id"],
            }
        ),
        encoding="utf-8",
    )
    return baseline


def test_candidate_normalization_removes_citations_and_rendered_warnings() -> None:
    assert normalize_candidate("A **finding** [1] and [Huang2018].") == "A finding and."
    review = (
        "# R\n\n## Methods\n\n"
        "> Warning: Provider fallback occurred.\n\n"
        "> Validation state: citation repair.\n\n"
        "Uses relative attention [1].\n\n## References\n"
    )
    assert extract_dimension_section(review, "Method") == "Uses relative attention."


def test_authoritative_candidate_uses_observed_citation_field_and_registry() -> None:
    result = SimpleNamespace(
        dimension_outcomes=(SimpleNamespace(dimension="Method", run_id="run-1"),),
        analysis_runs=(
            SimpleNamespace(
                run_id="run-1",
                sprint2_result={
                    "synthesis": "Method evidence [KeyA] and additional evidence [KeyB].",
                    "citation_registry": [
                        {"grounding_key": "KeyA", "paper_id": "paper-a"},
                        {"grounding_key": "KeyB", "paper_id": "paper-b"},
                    ],
                    "observed_citations": ["[KeyA]", "[KeyB]"],
                },
            ),
        ),
    )

    candidate, observed = candidate_from_result(
        result, "Method", ("paper-a", "paper-b")
    )

    assert candidate == "Method evidence and additional evidence."
    assert observed == ("paper-a", "paper-b")


def test_authoritative_candidate_uses_final_fallback_synthesis_citations() -> None:
    result = SimpleNamespace(
        dimension_outcomes=(SimpleNamespace(dimension="Method", run_id="run-1"),),
        analysis_runs=(
            SimpleNamespace(
                run_id="run-1",
                sprint2_result={
                    "synthesis": "Fallback evidence [KeyA] and additional evidence [KeyB].",
                    "citation_registry": [
                        {"grounding_key": "KeyA", "paper_id": "paper-a"},
                        {"grounding_key": "KeyB", "paper_id": "paper-b"},
                    ],
                    "observed_citations": ["[Unknown2026]"],
                    "generation_mode": "local_fallback",
                    "contract_compliant": False,
                },
            ),
        ),
    )

    candidate, observed = candidate_from_result(
        result, "Method", ("paper-a", "paper-b")
    )

    assert candidate == "Fallback evidence and additional evidence."
    assert observed == ("paper-a", "paper-b")


def test_authoritative_candidate_rejects_citation_field_drift() -> None:
    result = SimpleNamespace(
        dimension_outcomes=(SimpleNamespace(dimension="Method", run_id="run-1"),),
        analysis_runs=(
            SimpleNamespace(
                run_id="run-1",
                sprint2_result={
                    "synthesis": "Method evidence [KeyA].",
                    "citation_registry": [
                        {"grounding_key": "KeyA", "paper_id": "paper-a"},
                        {"grounding_key": "KeyB", "paper_id": "paper-b"},
                    ],
                    "observed_citations": ["[KeyB]"],
                },
            ),
        ),
    )

    with pytest.raises(BertScoreEvaluationError, match="differs from synthesis"):
        candidate_from_result(result, "Method", ("paper-a", "paper-b"))


def test_stratified_multireference_bertscore_writes_content_free_artifacts(
    tmp_path: Path,
) -> None:
    baseline = _baseline(tmp_path)
    output = tmp_path / "scores"
    context = build_bertscore_context(
        repository_root=Path.cwd(),
        baseline_root=baseline,
        output_root=output,
        config_path="benchmark/bertscore_v2.json",
        cases_path="benchmark/cases_v2.json",
        questions_path="benchmark/questions_v2.json",
        references_path="benchmark/bertscore_references_v2.json",
    )

    calls: list[bool] = []

    class FakeScorer:
        def __init__(self, *, rescaled: bool) -> None:
            self.rescaled = rescaled
            self.hash = f"fake-scorer-{'rescaled' if rescaled else 'raw'}"

        def score(self, candidates, references):
            assert len(candidates) == len(references) == 140
            value = 0.10 if self.rescaled else 0.80
            return [value] * 140, [value] * 140, [value] * 140

    def factory(config: BertScoreConfig) -> FakeScorer:
        calls.append(config.rescale_with_baseline)
        return FakeScorer(rescaled=config.rescale_with_baseline)

    preflight = bertscore_preflight(context)
    assert preflight["baseline_complete"] is True
    assert preflight["focused_item_count"] == 10
    assert preflight["broad_item_count"] == 10
    assert preflight["full_reference_count"] == 40
    assert preflight["adaptation_allowed"] is False

    result = execute_bertscore(context, scorer_factory=factory)
    assert calls == [False, True]
    assert result["item_count"] == 20
    assert result["primary"]["raw_f1_mean"] == "0.80000000"
    assert result["primary"]["rescaled_f1_mean"] == "0.10000000"
    assert result["primary"]["coverage_adjusted_rescaled_f1_mean"] == "0.00000000"

    items = json.loads((output / "bertscore-items.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "bertscore-summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "bertscore-manifest.json").read_text(encoding="utf-8"))
    assert manifest["baseline_plan_id"] == "b" * 64
    assert manifest["adaptation_allowed"] is False
    assert summary["primary_scope"] == "focused_dimension"
    assert summary["primary"]["item_count"] == 10
    assert summary["diagnostic_broad"]["item_count"] == 10
    assert set(summary["focused_by_dimension"]) == set(HEADINGS)
    assert set(summary["diagnostic_broad_by_dimension"]) == set(HEADINGS)
    assert "by_dimension" not in summary
    assert "by_source_mode" not in summary
    assert len(items) == 20
    serialized = json.dumps(items)
    assert "A substantive" not in serialized
    assert "Warning" not in serialized
    assert "reference_answer" not in serialized
    assert all(len(item["candidate_sha256"]) == 64 for item in items)
    assert all("raw_f1" in item and "rescaled_f1" in item for item in items)
    assert all("f1" not in item for item in items)


def test_bertscore_config_is_frozen_and_evaluation_only() -> None:
    config = BertScoreConfig.from_path("benchmark/bertscore_v2.json")
    assert config.package_version == "0.3.13"
    assert config.model_type == "roberta-large"
    assert config.emit_raw_scores is True
    assert config.rescale_with_baseline is True
    assert config.adaptation_allowed is False
