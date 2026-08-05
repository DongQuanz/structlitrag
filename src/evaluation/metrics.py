"""Deterministic benchmark metrics with explicit judged denominators."""

from __future__ import annotations

import importlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Callable, Mapping, Sequence

from src.evaluation.human_rubric import ManualAuditRecord
from src.evaluation.manifest import JSONValue, canonical_evaluation_bytes, ensure_portable_json

_CITATION_RE = re.compile(r"\[(\d{4}\.\d{4,5}v\d+)\]")
_BRACKET_RE = re.compile(r"\[([^\]\n]{1,160})\]")
_TERMINAL_STATUSES = frozenset(
    {
        "completed",
        "failed",
        "usage_unavailable",
        "budget_stopped",
        "not_executed",
        "stopped_unknown_execution",
    }
)
_SECTION_HEADINGS = {
    "Problem": "Research Problems",
    "Method": "Methods",
    "Dataset": "Datasets and Evaluation Settings",
    "Results": "Reported Results",
    "Limitations": "Limitations and Research Gaps",
}


def _rate(numerator: int, denominator: int) -> str | None:
    if denominator == 0:
        return None
    return format(Decimal(numerator) / Decimal(denominator), ".6f")


@dataclass(frozen=True, slots=True)
class JudgedMetric:
    """A metric that never hides missing or unjudged items in its denominator."""

    passed: int
    failed: int
    unjudged: int

    def __post_init__(self) -> None:
        for name in ("passed", "failed", "unjudged"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

    @property
    def judged_denominator(self) -> int:
        return self.passed + self.failed

    @property
    def total(self) -> int:
        return self.judged_denominator + self.unjudged

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "passed": self.passed,
            "failed": self.failed,
            "judged_denominator": self.judged_denominator,
            "unjudged": self.unjudged,
            "total": self.total,
            "pass_rate": _rate(self.passed, self.judged_denominator),
        }


def aggregate_manual_audits(
    records: Sequence[ManualAuditRecord],
) -> dict[str, JudgedMetric]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        if not isinstance(record, ManualAuditRecord):
            raise TypeError("manual audit metrics require typed ManualAuditRecord values")
        bucket = counts[record.audit_kind]
        if record.judgment == "pass":
            bucket["passed"] += 1
        elif record.judgment == "fail":
            bucket["failed"] += 1
        else:
            bucket["unjudged"] += 1
    return {
        kind: JudgedMetric(
            passed=count["passed"], failed=count["failed"], unjudged=count["unjudged"]
        )
        for kind, count in sorted(counts.items())
    }


def citation_ids(text: str) -> tuple[str, ...]:
    """Return canonical versioned arXiv citations in first-seen order."""
    if not isinstance(text, str):
        raise TypeError("citation text must be a string")
    return tuple(dict.fromkeys(_CITATION_RE.findall(text)))


def malformed_citation_count(text: str) -> int:
    """Count bracketed citation-shaped values that are not canonical IDs."""
    canonical = set(_CITATION_RE.findall(text))
    return sum(match.group(1) not in canonical for match in _BRACKET_RE.finditer(text))


def _required_record(record: Mapping[str, Any]) -> None:
    required = {
        "item_id",
        "case_key",
        "source_mode",
        "dimension",
        "status",
        "outcome",
        "selected_paper_ids",
        "expected_paper_ids",
        "literature_review",
        "usage",
    }
    if set(record) != required:
        raise ValueError("terminal metric record fields are invalid")
    if record["status"] not in _TERMINAL_STATUSES:
        raise ValueError("terminal metric record has an unsupported status")


def _quality_metric(values: Sequence[bool | None]) -> JudgedMetric:
    return JudgedMetric(
        passed=sum(value is True for value in values),
        failed=sum(value is False for value in values),
        unjudged=sum(value is None for value in values),
    )


def compute_benchmark_metrics(
    terminal_records: Sequence[Mapping[str, Any]],
    *,
    manual_audits: Sequence[ManualAuditRecord] = (),
) -> dict[str, JSONValue]:
    """Aggregate workflow, quality, citation, usage, cost, and pair-parity metrics."""
    records = [dict(record) for record in terminal_records]
    for record in records:
        _required_record(record)
    item_ids = [str(record["item_id"]) for record in records]
    if len(item_ids) != len(set(item_ids)):
        raise ValueError("duplicate terminal metric item")

    statuses = Counter(str(record["status"]) for record in records)
    outcomes = Counter(str(record["outcome"]) for record in records)
    paper_adherence: list[bool | None] = []
    section_complete: list[bool | None] = []
    citation_well_formed: list[bool | None] = []
    citation_total = 0
    usage_totals = Counter()
    cost = Decimal("0")
    usage_missing = 0
    pairs: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = defaultdict(dict)

    for record in records:
        status = str(record["status"])
        completed = status == "completed"
        expected = tuple(str(value) for value in record["expected_paper_ids"])
        selected = tuple(str(value) for value in record["selected_paper_ids"])
        paper_adherence.append(selected == expected if completed else None)
        review = str(record["literature_review"] or "")
        dimension = str(record["dimension"])
        expected_heading = _SECTION_HEADINGS.get(dimension)
        section_complete.append(
            (expected_heading is not None and f"## {expected_heading}" in review)
            if completed
            else None
        )
        if completed:
            malformed = malformed_citation_count(review)
            citation_well_formed.append(malformed == 0)
            citation_total += len(citation_ids(review))
        else:
            citation_well_formed.append(None)
        usage = record["usage"]
        if not isinstance(usage, Mapping) or usage.get("status") in {"unavailable", None}:
            usage_missing += 1
        elif usage.get("status") != "not_executed":
            for key in (
                "logical_provider_calls",
                "transport_attempts",
                "input_tokens",
                "output_tokens",
            ):
                usage_totals[key] += int(usage.get(key, 0))
            monetary = usage.get("monetary_cost")
            if monetary is not None:
                cost += Decimal(str(monetary))
        pairs[(str(record["case_key"]), str(record["dimension"]))][str(record["source_mode"])] = (
            record
        )

    parity_values: list[bool | None] = []
    for pair in pairs.values():
        fixed = pair.get("fixed_local")
        replay = pair.get("arxiv_replay")
        if fixed is None or replay is None:
            parity_values.append(None)
            continue
        if fixed["status"] != "completed" or replay["status"] != "completed":
            parity_values.append(None)
            continue
        parity_values.append(
            tuple(fixed["selected_paper_ids"]) == tuple(replay["selected_paper_ids"])
            and fixed["outcome"] == replay["outcome"]
        )

    quality = {
        "paper_adherence": paper_adherence,
        "section_completeness": section_complete,
        "citation_well_formed": citation_well_formed,
        "source_pair_parity": parity_values,
    }
    manual = aggregate_manual_audits(manual_audits)
    result: dict[str, JSONValue] = {
        "schema_version": 1,
        "scheduled_items": len(records),
        "workflow": {key: statuses[key] for key in sorted(_TERMINAL_STATUSES)},
        "dimension_completion": _quality_metric(
            [record["status"] == "completed" for record in records]
        ).to_dict(),
        "outcomes": {
            key: {
                "count": outcomes[key],
                "terminal_denominator": len(records),
                "rate": _rate(outcomes[key], len(records)),
            }
            for key in sorted(outcomes)
        },
        "quality": {key: _quality_metric(value).to_dict() for key, value in quality.items()},
        "citations": {
            "canonical_citation_count": citation_total,
            "completed_item_denominator": statuses["completed"],
        },
        "usage": {
            **{key: usage_totals[key] for key in sorted(usage_totals)},
            "monetary_cost_usd": format(cost, "f"),
            "available_denominator": len(records) - usage_missing,
            "missing_or_unavailable": usage_missing,
            "total": len(records),
        },
        "manual_quality": {key: value.to_dict() for key, value in manual.items()},
    }
    ensure_portable_json(result, "benchmark metrics")
    return result


def benchmark_metrics_bytes(
    terminal_records: Sequence[Mapping[str, Any]],
    *,
    manual_audits: Sequence[ManualAuditRecord] = (),
) -> bytes:
    return canonical_evaluation_bytes(
        compute_benchmark_metrics(terminal_records, manual_audits=manual_audits)
    )


def optional_bertscore(
    candidates: Sequence[str],
    references: Sequence[str],
    *,
    scorer: Callable[..., Any] | None = None,
) -> dict[str, JSONValue]:
    """Run an explicitly requested secondary score; ordinary imports remain inert.

    The return value is descriptive only and intentionally has no threshold,
    verdict, grounding label, or benchmark pass/fail field.
    """
    if len(candidates) != len(references) or not candidates:
        raise ValueError("BERTScore requires equal non-empty candidate/reference sets")
    boundary = scorer
    if boundary is None:
        module = importlib.import_module("bert_score")
        boundary = module.score
    precision, recall, f1 = boundary(list(candidates), list(references), lang="en")
    result: dict[str, JSONValue] = {
        "metric": "bertscore_secondary",
        "item_count": len(candidates),
        "precision_mean": format(Decimal(str(sum(precision) / len(precision))), ".6f"),
        "recall_mean": format(Decimal(str(sum(recall) / len(recall))), ".6f"),
        "f1_mean": format(Decimal(str(sum(f1) / len(f1))), ".6f"),
    }
    ensure_portable_json(result, "optional BERTScore")
    return result


__all__ = [
    "JudgedMetric",
    "aggregate_manual_audits",
    "benchmark_metrics_bytes",
    "citation_ids",
    "compute_benchmark_metrics",
    "malformed_citation_count",
    "optional_bertscore",
]
