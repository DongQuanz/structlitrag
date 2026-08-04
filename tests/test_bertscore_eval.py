from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.evaluation.bertscore_eval import (
    BertScoreConfig,
    bertscore_preflight,
    build_bertscore_context,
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


def test_candidate_normalization_removes_citations_only() -> None:
    assert normalize_candidate("A **finding** [1] and [Huang2018].") == "A finding and."
    review = "# R\n\n## Methods\n\nUses relative attention [1].\n\n## References\n"
    assert extract_dimension_section(review, "Method") == "Uses relative attention."


def test_frozen_bertscore_writes_content_free_artifacts(tmp_path: Path) -> None:
    baseline = _baseline(tmp_path)
    output = tmp_path / "scores"
    context = build_bertscore_context(
        repository_root=Path.cwd(),
        baseline_root=baseline,
        output_root=output,
        config_path="benchmark/bertscore_v1.json",
        cases_path="benchmark/cases_v2.json",
        questions_path="benchmark/questions_v2.json",
    )

    class FakeScorer:
        hash = "fake-scorer-v1"

        def score(self, candidates, references):
            assert len(candidates) == len(references) == 20
            return [0.8] * 20, [0.7] * 20, [0.75] * 20

    preflight = bertscore_preflight(context)
    assert preflight["baseline_complete"] is True
    assert preflight["baseline_plan_id"] == "b" * 64

    result = execute_bertscore(
        context,
        scorer_factory=lambda _config: FakeScorer(),
    )
    assert result["item_count"] == 20
    assert result["overall"]["f1_mean"] == "0.75000000"
    items = json.loads((output / "bertscore-items.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "bertscore-manifest.json").read_text(encoding="utf-8"))
    assert manifest["baseline_plan_id"] == "b" * 64
    assert len(items) == 20
    serialized = json.dumps(items)
    assert "A substantive" not in serialized
    assert "reference_answer" not in serialized
    assert all(len(item["candidate_sha256"]) == 64 for item in items)


def test_bertscore_config_is_frozen() -> None:
    config = BertScoreConfig.from_path("benchmark/bertscore_v1.json")
    assert config.package_version == "0.3.13"
    assert config.model_type == "roberta-large"
    assert config.rescale_with_baseline is True
