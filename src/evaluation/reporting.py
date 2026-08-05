"""Deterministic comparison tables and consolidated evaluation report.

Task 7 consumes only retained aggregate and terminal artifacts from Tasks 1-6.
It performs no PDF download, embedding, retrieval, provider, model, or scoring work.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from io import StringIO
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.evaluation.corpus_readiness import (
    PreparedBenchmarkCorpus,
    validate_prepared_benchmark_corpus,
)
from src.evaluation.runner import TerminalRecord, load_accepted_suite

DEFAULT_PRIVATE_ROOT = Path("data/evaluation/benchmark-v2")
DEFAULT_BASELINE_ROOT = Path("data/evaluation/benchmark-v2-baseline")
DEFAULT_BERTSCORE_ROOT = Path("data/evaluation/benchmark-v2-bertscore")
DEFAULT_MANUAL_ROOT = Path("data/evaluation/benchmark-v2-manual")
DEFAULT_RETRIEVAL_ROOT = Path("data/evaluation/benchmark-v2-retrieval-ablation")
DEFAULT_END_TO_END_ROOT = Path("data/evaluation/benchmark-v2-end-to-end-ablation")
DEFAULT_OUTPUT_ROOT = Path("data/evaluation/benchmark-v2-report")
DEFAULT_CASES = Path("benchmark/cases_v2.json")
DEFAULT_QUESTIONS = Path("benchmark/questions_v2.json")


class EvaluationReportError(ValueError):
    """Stable Task 7 failure."""


@dataclass(frozen=True, slots=True)
class EvaluationReportContext:
    repository_root: Path
    private_root: Path
    baseline_root: Path
    bertscore_root: Path
    manual_root: Path
    retrieval_root: Path
    end_to_end_root: Path
    output_root: Path
    cases_path: Path
    questions_path: Path


@dataclass(frozen=True, slots=True)
class EvaluationInputs:
    task1: dict[str, Any]
    baseline_records: tuple[TerminalRecord, ...]
    bertscore_summary: dict[str, Any]
    bertscore_manifest: dict[str, Any]
    manual_summary: dict[str, Any]
    retrieval_summary: dict[str, Any]
    retrieval_manifest: dict[str, Any]
    end_to_end_summary: dict[str, Any]
    end_to_end_bertscore: dict[str, Any]
    end_to_end_selection: dict[str, Any]


def build_evaluation_report_context(
    *,
    repository_root: str | Path,
    private_root: str | Path,
    baseline_root: str | Path,
    bertscore_root: str | Path,
    manual_root: str | Path,
    retrieval_root: str | Path,
    end_to_end_root: str | Path,
    output_root: str | Path,
    cases_path: str | Path,
    questions_path: str | Path,
) -> EvaluationReportContext:
    return EvaluationReportContext(
        repository_root=Path(repository_root).resolve(),
        private_root=Path(private_root).resolve(),
        baseline_root=Path(baseline_root).resolve(),
        bertscore_root=Path(bertscore_root).resolve(),
        manual_root=Path(manual_root).resolve(),
        retrieval_root=Path(retrieval_root).resolve(),
        end_to_end_root=Path(end_to_end_root).resolve(),
        output_root=Path(output_root).resolve(),
        cases_path=Path(cases_path).resolve(),
        questions_path=Path(questions_path).resolve(),
    )


def _strict_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvaluationReportError(f"invalid Task 7 input artifact: {path.name}") from exc
    if not isinstance(value, dict):
        raise EvaluationReportError(f"Task 7 input must be an object: {path.name}")
    return value


def _current_commit(root: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD^{commit}"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise EvaluationReportError("Task 7 requires a valid Git checkout") from exc


def _decimal(value: Any, *, default: str = "0") -> Decimal:
    if value is None:
        return Decimal(default)
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise EvaluationReportError(f"invalid decimal value in Task 7 input: {value!r}") from exc
    if not number.is_finite():
        raise EvaluationReportError("non-finite decimal in Task 7 input")
    return number


def _decimal_text(value: Decimal, places: int | None = None) -> str:
    if places is not None:
        return format(value, f".{places}f")
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _task1_view(prepared: PreparedBenchmarkCorpus) -> dict[str, Any]:
    comparison_path = prepared.private_root / "authority-comparison.json"
    comparison = _strict_object(comparison_path) if comparison_path.is_file() else {}
    return {
        "readiness_id": prepared.receipt["readiness_id"],
        "corpus_id": prepared.corpus_manifest.corpus_id,
        "index_id": prepared.index_manifest.index_id,
        "paper_count": len(prepared.corpus_manifest.papers),
        "chunk_count": prepared.index_manifest.chunk_count,
        "embedding_model": prepared.index_manifest.embedding["model"],
        "embedding_revision": prepared.index_manifest.embedding["revision"],
        "embedding_dimension": prepared.index_manifest.embedding["dimension"],
        "index_type": prepared.index_manifest.index["type"],
        "frozen_source_pdf_match": comparison.get("frozen_source_pdf_match"),
        "frozen_paper_order_match": comparison.get("frozen_paper_order_match"),
        "local_corpus_valid": comparison.get("local_corpus_valid", True),
        "local_index_valid": comparison.get("local_index_valid", True),
        "tracked_chunk_reproduction_match": comparison.get("tracked_chunk_reproduction_match"),
        "exact_receipt_match": comparison.get("exact_receipt_match"),
    }


def _baseline_records(root: Path) -> tuple[TerminalRecord, ...]:
    records = tuple(
        TerminalRecord.from_json(path.read_bytes())
        for path in sorted(root.glob("runner-terminal-*.json"))
    )
    return records


def _read_inputs(
    context: EvaluationReportContext,
    *,
    prepared_override: PreparedBenchmarkCorpus | None = None,
) -> EvaluationInputs:
    suite = load_accepted_suite(context.cases_path, context.questions_path)
    prepared = prepared_override or validate_prepared_benchmark_corpus(
        suite=suite,
        private_root=context.private_root,
    )
    return EvaluationInputs(
        task1=_task1_view(prepared),
        baseline_records=_baseline_records(context.baseline_root),
        bertscore_summary=_strict_object(context.bertscore_root / "bertscore-summary.json"),
        bertscore_manifest=_strict_object(context.bertscore_root / "bertscore-manifest.json"),
        manual_summary=_strict_object(context.manual_root / "manual-audit-summary.json"),
        retrieval_summary=_strict_object(
            context.retrieval_root / "retrieval-ablation-summary.json"
        ),
        retrieval_manifest=_strict_object(
            context.retrieval_root / "retrieval-ablation-manifest.json"
        ),
        end_to_end_summary=_strict_object(context.end_to_end_root / "end-to-end-summary.json"),
        end_to_end_bertscore=_strict_object(
            context.end_to_end_root / "end-to-end-bertscore-summary.json"
        ),
        end_to_end_selection=_strict_object(context.end_to_end_root / "end-to-end-selection.json"),
    )


def _bertscore_v2_complete(
    summary: Mapping[str, Any], manifest: Mapping[str, Any]
) -> bool:
    primary = summary.get("primary")
    diagnostic = summary.get("diagnostic_broad")
    return bool(
        manifest.get("schema_version") == 2
        and manifest.get("metric") == "bertscore_secondary_v2"
        and manifest.get("item_count") == 20
        and manifest.get("adaptation_allowed") is False
        and isinstance(primary, Mapping)
        and primary.get("item_count") == 10
        and isinstance(diagnostic, Mapping)
        and diagnostic.get("item_count") == 10
        and summary.get("primary_scope") == "focused_dimension"
    )


def _end_to_end_scores_v2_complete(summary: Mapping[str, Any]) -> bool:
    return bool(
        summary.get("schema_version") == 2
        and summary.get("metric") == "bertscore_secondary_v2"
        and summary.get("item_count") == 15
        and summary.get("adaptation_allowed") is False
        and len(summary.get("configurations", [])) == 3
    )


def _status_from_inputs(inputs: EvaluationInputs) -> dict[str, Any]:
    task2_complete = len(inputs.baseline_records) == 20 and all(
        record.status == "completed" for record in inputs.baseline_records
    )
    task3_complete = _bertscore_v2_complete(
        inputs.bertscore_summary, inputs.bertscore_manifest
    )
    manual_metrics = inputs.manual_summary.get("metrics")
    task4_complete = (
        isinstance(manual_metrics, Mapping) and inputs.manual_summary.get("record_count", 0) >= 1
    )
    task5_complete = (
        inputs.retrieval_manifest.get("completed") is True
        and inputs.retrieval_manifest.get("item_count") == 80
        and inputs.retrieval_manifest.get("paper_selection_policy")
        == "coverage-first-then-ranked-fill-v1"
        and len(inputs.retrieval_summary.get("configurations", [])) == 8
    )
    task6_complete = (
        inputs.end_to_end_summary.get("generation_completed") is True
        and inputs.end_to_end_summary.get("item_count") == 15
        and _end_to_end_scores_v2_complete(inputs.end_to_end_bertscore)
    )
    tasks = {
        "task_1": bool(
            inputs.task1.get("paper_count") == 5
            and inputs.task1.get("chunk_count") == 179
            and inputs.task1.get("local_corpus_valid") is True
            and inputs.task1.get("local_index_valid") is True
        ),
        "task_2": task2_complete,
        "task_3": task3_complete,
        "task_4": task4_complete,
        "task_5": task5_complete,
        "task_6": task6_complete,
    }
    return {
        "schema_version": 1,
        "tasks": tasks,
        "execution_ready": all(tasks.values()),
    }


def evaluation_report_preflight(
    context: EvaluationReportContext,
    *,
    prepared_override: PreparedBenchmarkCorpus | None = None,
) -> dict[str, Any]:
    tasks: dict[str, bool] = {}
    diagnostics: dict[str, str | None] = {}

    try:
        suite = load_accepted_suite(context.cases_path, context.questions_path)
        prepared = prepared_override or validate_prepared_benchmark_corpus(
            suite=suite,
            private_root=context.private_root,
        )
        task1 = _task1_view(prepared)
        tasks["task_1"] = bool(
            task1.get("paper_count") == 5
            and task1.get("chunk_count") == 179
            and task1.get("local_corpus_valid") is True
            and task1.get("local_index_valid") is True
        )
        diagnostics["task_1"] = None if tasks["task_1"] else "Task 1 authority is incomplete"
    except (EvaluationReportError, OSError, ValueError) as exc:
        tasks["task_1"] = False
        diagnostics["task_1"] = str(exc)

    try:
        baseline = _baseline_records(context.baseline_root)
        tasks["task_2"] = len(baseline) == 20 and all(
            record.status == "completed" for record in baseline
        )
        diagnostics["task_2"] = (
            None
            if tasks["task_2"]
            else f"Task 2 has {len(baseline)} terminal item(s) and is not complete"
        )
    except (OSError, ValueError) as exc:
        tasks["task_2"] = False
        diagnostics["task_2"] = str(exc)

    try:
        summary = _strict_object(context.bertscore_root / "bertscore-summary.json")
        manifest = _strict_object(context.bertscore_root / "bertscore-manifest.json")
        tasks["task_3"] = _bertscore_v2_complete(summary, manifest)
        diagnostics["task_3"] = None if tasks["task_3"] else "Task 3 is incomplete"
    except (EvaluationReportError, OSError, ValueError) as exc:
        tasks["task_3"] = False
        diagnostics["task_3"] = str(exc)

    try:
        manual = _strict_object(context.manual_root / "manual-audit-summary.json")
        tasks["task_4"] = (
            isinstance(manual.get("metrics"), Mapping) and manual.get("record_count", 0) >= 1
        )
        diagnostics["task_4"] = None if tasks["task_4"] else "Task 4 is incomplete"
    except (EvaluationReportError, OSError, ValueError) as exc:
        tasks["task_4"] = False
        diagnostics["task_4"] = str(exc)

    try:
        retrieval = _strict_object(context.retrieval_root / "retrieval-ablation-summary.json")
        retrieval_manifest = _strict_object(
            context.retrieval_root / "retrieval-ablation-manifest.json"
        )
        tasks["task_5"] = (
            retrieval_manifest.get("completed") is True
            and retrieval_manifest.get("item_count") == 80
            and retrieval_manifest.get("paper_selection_policy")
            == "coverage-first-then-ranked-fill-v1"
            and len(retrieval.get("configurations", [])) == 8
        )
        diagnostics["task_5"] = None if tasks["task_5"] else "Task 5 is incomplete"
    except (EvaluationReportError, OSError, ValueError) as exc:
        tasks["task_5"] = False
        diagnostics["task_5"] = str(exc)

    try:
        end_to_end = _strict_object(context.end_to_end_root / "end-to-end-summary.json")
        end_scores = _strict_object(context.end_to_end_root / "end-to-end-bertscore-summary.json")
        tasks["task_6"] = (
            end_to_end.get("generation_completed") is True
            and end_to_end.get("item_count") == 15
            and _end_to_end_scores_v2_complete(end_scores)
        )
        diagnostics["task_6"] = None if tasks["task_6"] else "Task 6 is incomplete"
    except (EvaluationReportError, OSError, ValueError) as exc:
        tasks["task_6"] = False
        diagnostics["task_6"] = str(exc)

    return {
        "schema_version": 1,
        "tasks": tasks,
        "diagnostics": diagnostics,
        "execution_ready": all(tasks.values()),
        "output_root": str(context.output_root),
    }


def _baseline_rows(records: Sequence[TerminalRecord]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[TerminalRecord]] = defaultdict(list)
    for record in records:
        groups[(record.source_mode, record.dimension)].append(record)
    rows: list[dict[str, Any]] = []
    for (source_mode, dimension), values in sorted(groups.items()):
        completed = [record for record in values if record.status == "completed"]
        rows.append(
            {
                "source_mode": source_mode,
                "dimension": dimension,
                "item_count": len(values),
                "completed_count": len(completed),
                "success_count": sum(record.outcome == "success" for record in completed),
                "partial_count": sum(record.outcome == "partial" for record in completed),
                "degraded_count": sum(record.outcome == "degraded" for record in completed),
                "failed_count": sum(record.outcome == "failed" for record in completed),
                "logical_provider_calls": sum(
                    int(record.usage.logical_provider_calls or 0) for record in completed
                ),
                "input_tokens": sum(int(record.usage.input_tokens or 0) for record in completed),
                "output_tokens": sum(int(record.usage.output_tokens or 0) for record in completed),
                "elapsed_ms": sum(int(record.usage.elapsed_ms or 0) for record in completed),
                "monetary_cost_usd": _decimal_text(
                    sum(
                        (_decimal(record.usage.monetary_cost) for record in completed),
                        Decimal("0"),
                    )
                ),
            }
        )
    return rows


def _bertscore_rows(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    groups: list[tuple[str, str, Any]] = [
        ("primary", "focused_dimension", summary.get("primary")),
        ("diagnostic", "all_five", summary.get("diagnostic_broad")),
    ]
    groups.extend(
        ("focused_dimension", key, item)
        for key, item in sorted((summary.get("focused_by_dimension") or {}).items())
    )
    groups.extend(
        ("focused_source_mode", key, item)
        for key, item in sorted((summary.get("focused_by_source_mode") or {}).items())
    )
    groups.extend(
        ("diagnostic_broad_dimension", key, item)
        for key, item in sorted((summary.get("diagnostic_broad_by_dimension") or {}).items())
    )
    groups.extend(
        ("diagnostic_broad_source_mode", key, item)
        for key, item in sorted((summary.get("diagnostic_broad_by_source_mode") or {}).items())
    )
    for group, label, value in groups:
        if not isinstance(value, Mapping):
            continue
        rows.append(
            {
                "group": group,
                "label": label,
                "item_count": value.get("item_count"),
                "raw_precision_mean": value.get("raw_precision_mean"),
                "raw_recall_mean": value.get("raw_recall_mean"),
                "raw_f1_mean": value.get("raw_f1_mean"),
                "rescaled_precision_mean": value.get("rescaled_precision_mean"),
                "rescaled_recall_mean": value.get("rescaled_recall_mean"),
                "rescaled_f1_mean": value.get("rescaled_f1_mean"),
                "paper_citation_coverage_mean": value.get("paper_citation_coverage_mean"),
                "coverage_adjusted_rescaled_f1_mean": value.get(
                    "coverage_adjusted_rescaled_f1_mean"
                ),
                "omitted_paper_total": value.get("omitted_paper_total"),
            }
        )
    return rows


def _manual_rows(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    metrics = summary.get("metrics")
    if not isinstance(metrics, Mapping):
        return []
    rows = []
    for audit_kind, value in sorted(metrics.items()):
        if not isinstance(value, Mapping):
            continue
        rows.append(
            {
                "audit_kind": audit_kind,
                "passed": value.get("passed"),
                "failed": value.get("failed"),
                "judged_denominator": value.get("judged_denominator"),
                "unjudged": value.get("unjudged"),
                "total": value.get("total"),
                "pass_rate": value.get("pass_rate"),
            }
        )
    return rows


def _retrieval_rows(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for value in summary.get("configurations", []):
        if not isinstance(value, Mapping):
            continue
        overall = value.get("overall") if isinstance(value.get("overall"), Mapping) else {}
        delta = (
            value.get("delta_from_baseline")
            if isinstance(value.get("delta_from_baseline"), Mapping)
            else {}
        )
        configuration = (
            value.get("configuration") if isinstance(value.get("configuration"), Mapping) else value
        )
        embedding = (
            configuration.get("embedding")
            if isinstance(configuration.get("embedding"), Mapping)
            else {}
        )
        row = {
            "config_key": value.get("config_key"),
            "chunk_size": configuration.get("chunk_size"),
            "overlap": configuration.get("overlap"),
            "top_k": configuration.get("top_k"),
            "embedding_model": embedding.get("model") or value.get("embedding_model"),
        }
        for name in (
            "primary_recall",
            "context_recall",
            "graded_precision",
            "ndcg",
            "mrr_primary",
            "paper_coverage",
            "chunk_redundancy",
            "retrieval_latency_ms",
        ):
            row[name] = overall.get(name)
            row[f"delta_{name}"] = delta.get(name)
        rows.append(row)
    return rows


def _end_to_end_rows(inputs: EvaluationInputs) -> list[dict[str, Any]]:
    role_by_key: dict[str, str] = {}
    for item in inputs.end_to_end_selection.get("selected_configurations", []):
        if isinstance(item, Mapping):
            role_by_key[str(item.get("config_key"))] = str(item.get("role"))
    score_by_key = {
        str(item.get("config_key")): item
        for item in inputs.end_to_end_bertscore.get("configurations", [])
        if isinstance(item, Mapping)
    }
    rows = []
    for value in inputs.end_to_end_summary.get("configurations", []):
        if not isinstance(value, Mapping):
            continue
        key = str(value.get("config_key"))
        scores = score_by_key.get(key, {})
        rows.append(
            {
                "role": role_by_key.get(key, "selected"),
                "config_key": key,
                "item_count": value.get("item_count"),
                "completion_rate": value.get("completion_rate"),
                "successful_outcome_rate": value.get("successful_outcome_rate"),
                "degraded_outcome_rate": value.get("degraded_outcome_rate"),
                "citation_validation_rate": value.get("citation_validation_rate"),
                "contract_compliance_rate": value.get("contract_compliance_rate"),
                "input_tokens": value.get("input_tokens"),
                "output_tokens": value.get("output_tokens"),
                "elapsed_ms": value.get("elapsed_ms"),
                "monetary_cost_usd": value.get("monetary_cost_usd"),
                "bertscore_raw_f1_mean": scores.get("raw_f1_mean"),
                "bertscore_rescaled_f1_mean": scores.get("rescaled_f1_mean"),
                "paper_citation_coverage_mean": scores.get("paper_citation_coverage_mean"),
                "coverage_adjusted_rescaled_f1_mean": scores.get(
                    "coverage_adjusted_rescaled_f1_mean"
                ),
                "omitted_paper_total": scores.get("omitted_paper_total"),
            }
        )
    return rows


def _csv_text(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return ""
    fields = list(rows[0])
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row.get(field) for field in fields})
    return stream.getvalue()


def _markdown_table(rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> str:
    if not rows:
        return "_No rows available._\n"

    def cell(value: Any) -> str:
        return str("" if value is None else value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(cell(row.get(field)) for field in fields) + " |")
    return "\n".join(lines) + "\n"


def _best_retrieval(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    if not rows:
        return None
    metrics = ("primary_recall", "ndcg", "graded_precision", "mrr_primary")
    return max(
        rows,
        key=lambda row: tuple(_decimal(row.get(name)) for name in metrics),
    )


def _highest_end_to_end_f1(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    scored = [
        row for row in rows if row.get("coverage_adjusted_rescaled_f1_mean") is not None
    ]
    return (
        max(scored, key=lambda row: _decimal(row["coverage_adjusted_rescaled_f1_mean"]))
        if scored
        else None
    )


def _report_markdown(
    *,
    commit: str,
    inputs: EvaluationInputs,
    baseline_rows: Sequence[Mapping[str, Any]],
    bertscore_rows: Sequence[Mapping[str, Any]],
    manual_rows: Sequence[Mapping[str, Any]],
    retrieval_rows: Sequence[Mapping[str, Any]],
    end_to_end_rows: Sequence[Mapping[str, Any]],
) -> str:
    primary_bertscore = next((row for row in bertscore_rows if row["group"] == "primary"), None)
    best_retrieval = _best_retrieval(retrieval_rows)
    best_end_to_end = _highest_end_to_end_f1(end_to_end_rows)
    total_cost = sum(
        (_decimal(row.get("monetary_cost_usd")) for row in baseline_rows), Decimal("0")
    )
    task1 = inputs.task1
    lines = [
        "# StructLitRAG Evaluation Report",
        "",
        f"**Report software commit:** `{commit}`  ",
        f"**Task 1 readiness ID:** `{task1['readiness_id']}`  ",
        f"**Task 1 corpus ID:** `{task1['corpus_id']}`  ",
        f"**Task 1 index ID:** `{task1['index_id']}`",
        "",
        "## 1. Evaluation scope",
        "",
        "This report consolidates the frozen five-paper corpus validation, the 20-item "
        "provider-backed baseline, BERTScore, blinded manual audits, the 80-item "
        "retrieval-only ablation, and the 15-item selected end-to-end ablation.",
        "",
        "The metrics are complementary. BERTScore is a secondary semantic-similarity "
        "measure; manual audits remain the authority for citation support, grounding, "
        "numerical preservation, and qualitative usefulness.",
        "",
        "## 2. Exact-five corpus and index",
        "",
        f"The validated local materialization contains **{task1['paper_count']} papers**, "
        f"**{task1['chunk_count']} chunks**, and a **{task1['embedding_dimension']}**-"
        f"dimensional `{task1['index_type']}` index using `{task1['embedding_model']}`.",
        "",
        "Exact historical parser or FAISS byte reproduction is reported separately from "
        "local validity because the original parser and embedding revisions were not fully pinned.",
        "",
        "## 3. Frozen baseline",
        "",
        f"All **{len(inputs.baseline_records)}** scheduled baseline items completed. "
        f"The retained conservative provider cost is **USD {_decimal_text(total_cost)}**.",
        "",
        "## 4. BERTScore",
        "",
    ]
    if primary_bertscore is not None:
        lines.append(
            "The primary result uses only the 10 focused-dimension items. Mean raw F1, "
            "baseline-rescaled F1, citation coverage, and coverage-adjusted rescaled F1 were "
            f"**{primary_bertscore['raw_f1_mean']}**, "
            f"**{primary_bertscore['rescaled_f1_mean']}**, "
            f"**{primary_bertscore['paper_citation_coverage_mean']}**, and "
            f"**{primary_bertscore['coverage_adjusted_rescaled_f1_mean']}**, respectively. "
            "The broad all-five case is reported separately as a diagnostic."
        )
    lines.extend(
        [
            "",
            "Raw and baseline-rescaled scores are not interchangeable. Two frozen reference "
            "variants with max-F1 reduce wording sensitivity, but they are not independent "
            "annotator references. The coverage-adjusted score explicitly "
            "penalizes expected papers absent from validated observed citations. These metrics "
            "still do not independently establish factual correctness.",
            "",
            "## 5. Manual audits",
            "",
        ]
    )
    for row in manual_rows:
        lines.append(
            f"- **{row['audit_kind']}**: {row['passed']} passed, {row['failed']} failed, "
            f"{row['unjudged']} unjudged; judged pass rate `{row['pass_rate']}`."
        )
    lines.extend(["", "## 6. Retrieval-only ablation", ""])
    if best_retrieval is not None:
        lines.append(
            "Under the frozen paper-level relevance ordering, the strongest observed "
            f"configuration was **`{best_retrieval['config_key']}`**, with primary recall "
            f"`{best_retrieval['primary_recall']}`, nDCG `{best_retrieval['ndcg']}`, and "
            f"graded precision `{best_retrieval['graded_precision']}`."
        )
    lines.extend(
        [
            "",
            "This ablation evaluates retrieval at paper level. It does not establish "
            "independent chunk-level relevance.",
            "",
            "## 7. Selected end-to-end ablation",
            "",
        ]
    )
    if best_end_to_end is not None:
        lines.append(
            "Among the three selected end-to-end configurations, the highest observed "
            "coverage-adjusted baseline-rescaled BERTScore was "
            f"**`{best_end_to_end['config_key']}`** "
            f"(`{best_end_to_end['coverage_adjusted_rescaled_f1_mean']}`)."
        )
    lines.extend(
        [
            "",
            "Selection was constrained to the product baseline, the strongest Task 5 "
            "retrieval configuration, and one deliberately weak retrieval configuration. "
            "The result is therefore a selected comparison rather than an exhaustive model search.",
            "",
            "## 8. Limitations and interpretation",
            "",
            "- The corpus contains five exact arXiv paper versions and supports controlled "
            "comparison, not broad-domain generalization.",
            "- Historical parser and index byte identities can differ across valid local "
            "runtimes because their original revisions were not completely pinned.",
            "- BERTScore may reward semantic overlap without detecting unsupported claims; "
            "the citation-coverage penalty only detects omitted expected papers.",
            "- The five-paper benchmark is regression-evaluation-only and is not suitable for "
            "prompt, model, or policy adaptation.",
            "- Manual audit results are limited to the frozen sampled units and "
            "annotator decisions.",
            "- Retrieval-only ablation uses paper-level relevance labels.",
            "- End-to-end ablation covers three selected configurations and five dimensions.",
            "",
            "## 9. Reproducibility artifacts",
            "",
            "The accompanying CSV files contain the full aggregate comparison tables. The "
            "JSON report and manifest bind this report to the retained Task 1-6 artifacts and "
            "their SHA-256 hashes.",
            "",
        ]
    )
    return "\n".join(lines)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_text(
        path,
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )


def generate_evaluation_report(
    context: EvaluationReportContext,
    *,
    prepared_override: PreparedBenchmarkCorpus | None = None,
) -> dict[str, Any]:
    inputs = _read_inputs(context, prepared_override=prepared_override)
    status = _status_from_inputs(inputs)
    if status["execution_ready"] is not True:
        incomplete = [key for key, value in status["tasks"].items() if value is not True]
        raise EvaluationReportError(
            "Task 7 requires completed Tasks 1-6; incomplete: " + ", ".join(incomplete)
        )

    baseline_rows = _baseline_rows(inputs.baseline_records)
    bertscore_rows = _bertscore_rows(inputs.bertscore_summary)
    manual_rows = _manual_rows(inputs.manual_summary)
    retrieval_rows = _retrieval_rows(inputs.retrieval_summary)
    end_to_end_rows = _end_to_end_rows(inputs)
    commit = _current_commit(context.repository_root)

    task_rows = [
        {"task": key.replace("_", " ").title(), "completed": value}
        for key, value in status["tasks"].items()
    ]
    table_specs = {
        "pipeline-status.csv": task_rows,
        "baseline-comparison.csv": baseline_rows,
        "bertscore-comparison.csv": bertscore_rows,
        "manual-audit-comparison.csv": manual_rows,
        "retrieval-ablation-comparison.csv": retrieval_rows,
        "end-to-end-ablation-comparison.csv": end_to_end_rows,
    }
    context.output_root.mkdir(parents=True, exist_ok=True)
    for name, rows in table_specs.items():
        _atomic_text(context.output_root / name, _csv_text(rows))

    tables_markdown = "\n".join(
        [
            "# StructLitRAG Evaluation Comparison Tables",
            "",
            "## Pipeline status",
            "",
            _markdown_table(task_rows, ("task", "completed")),
            "## Frozen baseline",
            "",
            _markdown_table(
                baseline_rows,
                (
                    "source_mode",
                    "dimension",
                    "completed_count",
                    "success_count",
                    "partial_count",
                    "degraded_count",
                    "input_tokens",
                    "output_tokens",
                    "monetary_cost_usd",
                ),
            ),
            "## BERTScore",
            "",
            _markdown_table(
                bertscore_rows,
                (
                    "group",
                    "label",
                    "item_count",
                    "raw_f1_mean",
                    "rescaled_f1_mean",
                    "paper_citation_coverage_mean",
                    "coverage_adjusted_rescaled_f1_mean",
                    "omitted_paper_total",
                ),
            ),
            "## Manual audits",
            "",
            _markdown_table(
                manual_rows,
                ("audit_kind", "passed", "failed", "unjudged", "total", "pass_rate"),
            ),
            "## Retrieval-only ablation",
            "",
            _markdown_table(
                retrieval_rows,
                (
                    "config_key",
                    "primary_recall",
                    "context_recall",
                    "graded_precision",
                    "ndcg",
                    "mrr_primary",
                    "chunk_redundancy",
                    "retrieval_latency_ms",
                ),
            ),
            "## Selected end-to-end ablation",
            "",
            _markdown_table(
                end_to_end_rows,
                (
                    "role",
                    "config_key",
                    "successful_outcome_rate",
                    "citation_validation_rate",
                    "contract_compliance_rate",
                    "monetary_cost_usd",
                    "bertscore_raw_f1_mean",
                    "bertscore_rescaled_f1_mean",
                    "paper_citation_coverage_mean",
                    "coverage_adjusted_rescaled_f1_mean",
                    "omitted_paper_total",
                ),
            ),
        ]
    )
    _atomic_text(context.output_root / "comparison-tables.md", tables_markdown)

    report_markdown = _report_markdown(
        commit=commit,
        inputs=inputs,
        baseline_rows=baseline_rows,
        bertscore_rows=bertscore_rows,
        manual_rows=manual_rows,
        retrieval_rows=retrieval_rows,
        end_to_end_rows=end_to_end_rows,
    )
    _atomic_text(context.output_root / "evaluation-report.md", report_markdown)

    payload = {
        "schema_version": 1,
        "software_commit": commit,
        "task_status": status["tasks"],
        "task_1": inputs.task1,
        "baseline": baseline_rows,
        "bertscore": {
            "rows": bertscore_rows,
            "interpretation": inputs.bertscore_summary.get("interpretation"),
        },
        "manual_audits": manual_rows,
        "retrieval_ablation": retrieval_rows,
        "end_to_end_ablation": end_to_end_rows,
        "limitations": [
            "five-paper frozen corpus",
            "historically unpinned parser and embedding runtime",
            "BERTScore raw and rescaled variants are reported separately",
            "the five-paper benchmark is regression-evaluation-only",
            "manual audits cover frozen sampled units",
            "paper-level retrieval relevance",
            "three selected end-to-end configurations",
        ],
    }
    _atomic_json(context.output_root / "evaluation-report.json", payload)

    artifact_names = sorted(
        [*table_specs, "comparison-tables.md", "evaluation-report.md", "evaluation-report.json"]
    )
    manifest_without_id = {
        "schema_version": 1,
        "software_commit": commit,
        "task_1_readiness_id": inputs.task1["readiness_id"],
        "baseline_plan_id": inputs.bertscore_manifest.get("baseline_plan_id"),
        "bertscore_evaluation_id": inputs.bertscore_manifest.get("evaluation_id"),
        "manual_mapping_authority_id": inputs.manual_summary.get("mapping_authority_id"),
        "retrieval_plan_id": inputs.retrieval_manifest.get("plan_id"),
        "end_to_end_plan_id": inputs.end_to_end_summary.get("plan_id"),
        "artifacts": [
            {
                "name": name,
                "sha256": _sha256(context.output_root / name),
            }
            for name in artifact_names
        ],
    }
    report_id = hashlib.sha256(
        json.dumps(
            manifest_without_id,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    manifest = {**manifest_without_id, "report_id": report_id}
    _atomic_json(context.output_root / "evaluation-report-manifest.json", manifest)

    return {
        "schema_version": 1,
        "completed": True,
        "report_id": report_id,
        "output_root": str(context.output_root),
        "artifact_count": len(artifact_names) + 1,
        "software_commit": commit,
    }


def evaluation_report_status(output_root: str | Path) -> dict[str, Any]:
    root = Path(output_root)
    required = (
        "pipeline-status.csv",
        "baseline-comparison.csv",
        "bertscore-comparison.csv",
        "manual-audit-comparison.csv",
        "retrieval-ablation-comparison.csv",
        "end-to-end-ablation-comparison.csv",
        "comparison-tables.md",
        "evaluation-report.md",
        "evaluation-report.json",
        "evaluation-report-manifest.json",
    )
    present = {name: (root / name).is_file() for name in required}
    result: dict[str, Any] = {
        "schema_version": 1,
        "output_root": str(root),
        "artifacts": present,
        "completed": all(present.values()),
    }
    if result["completed"]:
        manifest = _strict_object(root / "evaluation-report-manifest.json")
        result["report_id"] = manifest.get("report_id")
        result["software_commit"] = manifest.get("software_commit")
    return result


__all__ = [
    "DEFAULT_BASELINE_ROOT",
    "DEFAULT_BERTSCORE_ROOT",
    "DEFAULT_CASES",
    "DEFAULT_END_TO_END_ROOT",
    "DEFAULT_MANUAL_ROOT",
    "DEFAULT_OUTPUT_ROOT",
    "DEFAULT_PRIVATE_ROOT",
    "DEFAULT_QUESTIONS",
    "DEFAULT_RETRIEVAL_ROOT",
    "EvaluationInputs",
    "EvaluationReportContext",
    "EvaluationReportError",
    "build_evaluation_report_context",
    "evaluation_report_preflight",
    "evaluation_report_status",
    "generate_evaluation_report",
]
