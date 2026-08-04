"""Strict, resumable, source-neutral review benchmark runner.

All operational boundaries are injected.  Importing this module performs no
network, provider, model, download, embedding, index, filesystem, or UI work.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, ClassVar, Mapping, Protocol, Sequence

from src.application.models import GenerateReviewRequest, GenerateReviewResult
from src.evaluation.benchmark_cases import BenchmarkSuiteV2
from src.evaluation.manifest import (
    EvaluationManifest,
    JSONValue,
    canonical_evaluation_bytes,
    ensure_portable_json,
    identity_digest,
    load_strict_json_object,
    require_commit,
    require_plain_int,
    require_sha256,
)
from src.evaluation.records import (
    DimensionEvidenceRecord,
    UsageRecord,
    _authoritative_projection,
)
from src.evaluation.retention import RetentionStore, validate_resume_compatibility

ACCEPTED_T02_COMMIT = "810bff88d59c44eec2c3471988964f005322834e"
ACCEPTED_SUITE_ID = "9f003d616556c23b2aab295f5c6247e91f7128506ea57f8e4b539a0d73c98eeb"
ACCEPTED_PROTOCOL_ID = "e80fe5fffb679f2f8cbd73da1d241dc135056e6dba63af5974a9a961fa849d2e"
ACCEPTED_QUESTION_SET_ID = "23850d778387b11bc5ee18b19c04ff0a201eb3cb917d12688193a0408ee01465"
ACCEPTED_PAPER_SET_ID = "2c6413fc968be539206f8be2983e75cf8158bb710677a7348cd0eada180bc550"
SOURCE_TO_REQUEST = {"fixed_local": "fixed_local", "arxiv_replay": "arxiv"}
SOURCE_TO_MANIFEST = {"fixed_local": "fixed_local", "arxiv_replay": "topic_selected"}
TERMINAL_STATUSES = frozenset(
    {
        "completed",
        "failed",
        "usage_unavailable",
        "budget_stopped",
        "not_executed",
        "stopped_unknown_execution",
    }
)
ATOMIC_BOUNDARIES = frozenset({"after_plan", "after_reservation", "after_result", "after_terminal"})
_PRIVATE_PAYLOAD_RE = re.compile(
    r"(?i)(?:api[_-]?key\s*[:=]|password\s*[:=]|secret\s*[:=]|"
    r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}|traceback \(most recent call last\))"
)


def _safe_exception_message(exc: Exception) -> str:
    """Retain only the exception class; provider detail may contain private payloads."""

    return type(exc).__name__


def _decimal(value: Any, name: str, *, minimum: Decimal = Decimal("0")) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a decimal string")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{name} must be a decimal string") from None
    if not parsed.is_finite() or parsed < minimum:
        raise ValueError(f"{name} is outside the allowed range")
    return parsed


def _decimal_text(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def load_accepted_suite(cases_path: str | Path, questions_path: str | Path) -> BenchmarkSuiteV2:
    """Strict-load only the exact owner-accepted frozen T01 authority."""
    suite = BenchmarkSuiteV2.from_paths(cases_path, questions_path)
    protocol = suite.value["protocol"]
    corpus = suite.value["corpus_authority"]
    if suite.suite_id != ACCEPTED_SUITE_ID:
        raise ValueError("benchmark suite differs from accepted T01")
    if protocol["protocol_id"] != ACCEPTED_PROTOCOL_ID:
        raise ValueError("benchmark protocol differs from accepted T01")
    if suite.question_set.question_set_id != ACCEPTED_QUESTION_SET_ID:
        raise ValueError("benchmark question set differs from accepted T01")
    if corpus["paper_set_id"] != ACCEPTED_PAPER_SET_ID:
        raise ValueError("benchmark paper set differs from accepted T01")
    return suite


@dataclass(frozen=True, slots=True)
class BudgetLimits:
    max_logical_calls: int
    max_transport_attempts: int
    max_input_tokens: int
    max_output_tokens: int
    max_elapsed_ms: int
    max_cost_usd: str

    def __post_init__(self) -> None:
        for name in (
            "max_logical_calls",
            "max_transport_attempts",
            "max_input_tokens",
            "max_output_tokens",
            "max_elapsed_ms",
        ):
            require_plain_int(getattr(self, name), name)
        if self.max_transport_attempts < self.max_logical_calls:
            raise ValueError("budget attempts must cover budget logical calls")
        object.__setattr__(
            self, "max_cost_usd", _decimal_text(_decimal(self.max_cost_usd, "max_cost_usd"))
        )

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "max_logical_calls": self.max_logical_calls,
            "max_transport_attempts": self.max_transport_attempts,
            "max_input_tokens": self.max_input_tokens,
            "max_output_tokens": self.max_output_tokens,
            "max_elapsed_ms": self.max_elapsed_ms,
            "max_cost_usd": self.max_cost_usd,
        }


@dataclass(frozen=True, slots=True)
class Reservation:
    logical_calls: int
    transport_attempts: int
    input_tokens: int
    output_tokens: int
    elapsed_ms: int
    cost_usd: str

    def __post_init__(self) -> None:
        for name in (
            "logical_calls",
            "transport_attempts",
            "input_tokens",
            "output_tokens",
            "elapsed_ms",
        ):
            require_plain_int(getattr(self, name), name)
        if self.transport_attempts < self.logical_calls:
            raise ValueError("reserved attempts must cover reserved logical calls")
        object.__setattr__(self, "cost_usd", _decimal_text(_decimal(self.cost_usd, "cost_usd")))

    @classmethod
    def zero(cls) -> Reservation:
        return cls(0, 0, 0, 0, 0, "0")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "logical_calls": self.logical_calls,
            "transport_attempts": self.transport_attempts,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "elapsed_ms": self.elapsed_ms,
            "cost_usd": self.cost_usd,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Reservation:
        fields = {
            "logical_calls",
            "transport_attempts",
            "input_tokens",
            "output_tokens",
            "elapsed_ms",
            "cost_usd",
        }
        if set(value) != fields:
            raise ValueError("reservation fields are invalid")
        return cls(**{key: value[key] for key in fields})


@dataclass(frozen=True, slots=True)
class ScheduledDimension:
    item_id: str
    case_id: str
    case_key: str
    source_mode: str
    request_source_mode: str
    dimension: str
    topic: str
    expected_paper_ids: tuple[str, ...]
    manifest_id: str

    def __post_init__(self) -> None:
        require_sha256(self.item_id, "item_id")
        require_sha256(self.case_id, "case_id")
        require_sha256(self.manifest_id, "manifest_id")
        if self.source_mode not in SOURCE_TO_REQUEST:
            raise ValueError("scheduled source mode is invalid")
        if self.request_source_mode != SOURCE_TO_REQUEST[self.source_mode]:
            raise ValueError("scheduled request source mapping is invalid")
        if not self.expected_paper_ids:
            raise ValueError("scheduled paper set must not be empty")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "item_id": self.item_id,
            "case_id": self.case_id,
            "case_key": self.case_key,
            "source_mode": self.source_mode,
            "request_source_mode": self.request_source_mode,
            "dimension": self.dimension,
            "topic": self.topic,
            "expected_paper_ids": list(self.expected_paper_ids),
            "manifest_id": self.manifest_id,
        }


@dataclass(frozen=True, slots=True)
class RunnerPlan:
    schema_version: int
    plan_id: str
    suite_id: str
    protocol_id: str
    accepted_commit: str
    execution_mode: str
    pricing_policy_id: str | None
    budget: BudgetLimits
    items: tuple[ScheduledDimension, ...]

    SCHEMA_VERSION: ClassVar[int] = 1

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError("unsupported runner plan schema")
        require_sha256(self.suite_id, "suite_id")
        require_sha256(self.protocol_id, "protocol_id")
        require_commit(self.accepted_commit)
        if self.execution_mode not in {"dry_run", "benchmark"}:
            raise ValueError("runner execution mode is invalid")
        if self.pricing_policy_id is not None:
            require_sha256(self.pricing_policy_id, "pricing_policy_id")
        if self.execution_mode == "benchmark" and self.pricing_policy_id is None:
            raise ValueError("benchmark runner plans require a frozen pricing policy")
        if len(self.items) != 20 or len({item.item_id for item in self.items}) != 20:
            raise ValueError("accepted runner plan requires exactly 20 dimension items")
        if self.plan_id != identity_digest(self.identity_fields()):
            raise ValueError("runner plan identity mismatch")
        ensure_portable_json(self.to_dict(), "RunnerPlan")

    def identity_fields(self) -> dict[str, JSONValue]:
        return {
            "identity_type": "review_benchmark_runner_plan",
            "identity_version": 1,
            "schema_version": self.schema_version,
            "suite_id": self.suite_id,
            "protocol_id": self.protocol_id,
            "accepted_commit": self.accepted_commit,
            "execution_mode": self.execution_mode,
            "pricing_policy_id": self.pricing_policy_id,
            "budget": self.budget.to_dict(),
            "items": [item.to_dict() for item in self.items],
        }

    @classmethod
    def create(
        cls,
        *,
        suite: BenchmarkSuiteV2,
        manifests: Mapping[tuple[str, str], EvaluationManifest],
        execution_mode: str,
        budget: BudgetLimits,
        evaluated_commit: str = ACCEPTED_T02_COMMIT,
    ) -> RunnerPlan:
        if suite.suite_id != ACCEPTED_SUITE_ID:
            raise ValueError("runner requires the accepted frozen suite")
        require_commit(evaluated_commit, "evaluated_commit")
        protocol_budget = suite.value["protocol"]["budget"]
        if (
            budget.max_logical_calls > protocol_budget["max_logical_provider_calls"]
            or budget.max_transport_attempts > protocol_budget["max_transport_attempts"]
        ):
            raise ValueError("runner budget exceeds the accepted protocol upper bound")
        expected_keys: set[tuple[str, str]] = set()
        items: list[ScheduledDimension] = []
        pricing_ids: set[str | None] = set()
        for case in suite.value["cases"]:
            for source in case["source_pair"]:
                source_mode = str(source["source_mode"])
                key = (str(case["case_key"]), source_mode)
                expected_keys.add(key)
                manifest = manifests.get(key)
                if manifest is None:
                    raise ValueError("missing evaluation manifest for scheduled source case")
                _validate_manifest_binding(
                    manifest,
                    case,
                    source_mode,
                    execution_mode,
                    evaluated_commit,
                )
                pricing_ids.add(manifest.pricing_policy_id)
                for dimension in case["dimensions"]:
                    identity: dict[str, JSONValue] = {
                        "identity_type": "review_benchmark_dimension_item",
                        "identity_version": 1,
                        "suite_id": suite.suite_id,
                        "case_id": str(case["case_id"]),
                        "source_mode": source_mode,
                        "dimension": str(dimension),
                        "manifest_id": manifest.manifest_id,
                    }
                    items.append(
                        ScheduledDimension(
                            item_id=identity_digest(identity),
                            case_id=str(case["case_id"]),
                            case_key=str(case["case_key"]),
                            source_mode=source_mode,
                            request_source_mode=SOURCE_TO_REQUEST[source_mode],
                            dimension=str(dimension),
                            topic=str(case["topic"]),
                            expected_paper_ids=tuple(
                                str(value) for value in case["ordered_paper_ids"]
                            ),
                            manifest_id=manifest.manifest_id,
                        )
                    )
        if set(manifests) != expected_keys:
            raise ValueError("manifest mapping contains unscheduled source cases")
        if len(pricing_ids) != 1:
            raise ValueError("pricing policy drift across scheduled manifests")
        values: dict[str, Any] = {
            "schema_version": cls.SCHEMA_VERSION,
            "suite_id": suite.suite_id,
            "protocol_id": str(suite.value["protocol"]["protocol_id"]),
            "accepted_commit": evaluated_commit,
            "execution_mode": execution_mode,
            "pricing_policy_id": next(iter(pricing_ids)),
            "budget": budget,
            "items": tuple(items),
        }
        identity = {
            "identity_type": "review_benchmark_runner_plan",
            "identity_version": 1,
            "schema_version": values["schema_version"],
            "suite_id": values["suite_id"],
            "protocol_id": values["protocol_id"],
            "accepted_commit": values["accepted_commit"],
            "execution_mode": values["execution_mode"],
            "pricing_policy_id": values["pricing_policy_id"],
            "budget": budget.to_dict(),
            "items": [item.to_dict() for item in items],
        }
        return cls(plan_id=identity_digest(identity), **values)

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "plan_id": self.plan_id,
            "suite_id": self.suite_id,
            "protocol_id": self.protocol_id,
            "accepted_commit": self.accepted_commit,
            "execution_mode": self.execution_mode,
            "pricing_policy_id": self.pricing_policy_id,
            "budget": self.budget.to_dict(),
            "items": [item.to_dict() for item in self.items],
        }

    def canonical_bytes(self) -> bytes:
        return canonical_evaluation_bytes(self.to_dict())


def _validate_manifest_binding(
    manifest: EvaluationManifest,
    case: Mapping[str, Any],
    source_mode: str,
    execution_mode: str,
    evaluated_commit: str,
) -> None:
    if not isinstance(manifest, EvaluationManifest):
        raise TypeError("runner manifests must be EvaluationManifest values")
    if manifest.software_commit != evaluated_commit:
        raise ValueError("manifest software commit differs from the evaluated commit")
    if manifest.execution_mode != execution_mode:
        raise ValueError("manifest execution mode differs from runner plan")
    if manifest.source_mode != SOURCE_TO_MANIFEST[source_mode]:
        raise ValueError("manifest source binding differs from frozen source pair")
    if manifest.evaluation_case["label"] != case["case_key"]:
        raise ValueError("manifest case label differs from frozen case")
    if manifest.evaluation_case["topic"] != case["topic"]:
        raise ValueError("manifest topic differs from frozen case")
    if manifest.dimensions != tuple(case["dimensions"]):
        raise ValueError("manifest dimensions differ from frozen case")
    manifest_papers = tuple(str(value["paper_id"]) for value in manifest.selected_papers)
    if manifest_papers != tuple(case["ordered_paper_ids"]):
        raise ValueError("manifest selected papers differ from frozen case")


@dataclass(frozen=True, slots=True)
class OfflineReviewFixture:
    """Deterministic dry-run result that proves orchestration without operations."""

    fixture_id: str
    request_id: str
    source_mode: str
    dimension: str
    selected_paper_ids: tuple[str, ...]
    outcome: str
    literature_review: str

    def __post_init__(self) -> None:
        require_sha256(self.fixture_id, "fixture_id")
        require_sha256(self.request_id, "request_id")
        if self.source_mode not in SOURCE_TO_REQUEST.values():
            raise ValueError("offline fixture source is invalid")
        if _PRIVATE_PAYLOAD_RE.search(self.literature_review):
            raise ValueError("offline fixture contains prohibited private or raw payload text")
        ensure_portable_json(self.to_dict(), "OfflineReviewFixture")

    @classmethod
    def create(
        cls,
        *,
        request: GenerateReviewRequest,
        outcome: str,
        literature_review: str,
    ) -> OfflineReviewFixture:
        values: dict[str, JSONValue] = {
            "request_id": request.request_id,
            "source_mode": request.source_mode.value,
            "dimension": request.dimensions[0],
            "selected_paper_ids": [paper.paper_id for paper in request.selected_papers],
            "outcome": outcome,
            "literature_review": literature_review,
        }
        identity = {
            "identity_type": "offline_review_fixture",
            "identity_version": 1,
            **values,
        }
        return cls(
            fixture_id=identity_digest(identity),
            request_id=request.request_id,
            source_mode=request.source_mode.value,
            dimension=request.dimensions[0],
            selected_paper_ids=tuple(paper.paper_id for paper in request.selected_papers),
            outcome=outcome,
            literature_review=literature_review,
        )

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "fixture_id": self.fixture_id,
            "request_id": self.request_id,
            "source_mode": self.source_mode,
            "dimension": self.dimension,
            "selected_paper_ids": list(self.selected_paper_ids),
            "outcome": self.outcome,
            "literature_review": self.literature_review,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> OfflineReviewFixture:
        fields = {
            "fixture_id",
            "request_id",
            "source_mode",
            "dimension",
            "selected_paper_ids",
            "outcome",
            "literature_review",
        }
        if set(value) != fields:
            raise ValueError("offline fixture fields are invalid")
        return cls(
            fixture_id=value["fixture_id"],
            request_id=value["request_id"],
            source_mode=value["source_mode"],
            dimension=value["dimension"],
            selected_paper_ids=tuple(value["selected_paper_ids"]),
            outcome=value["outcome"],
            literature_review=value["literature_review"],
        )


@dataclass(frozen=True, slots=True)
class ExecutionReceipt:
    result: GenerateReviewResult | None
    fixture: OfflineReviewFixture | None
    usage: UsageRecord
    diagnostic_code: str | None = None

    def __post_init__(self) -> None:
        if (self.result is None) == (self.fixture is None):
            raise ValueError("execution receipt requires exactly one result or offline fixture")
        if self.result is not None and not isinstance(self.result, GenerateReviewResult):
            raise TypeError("execution receipt result must be a GenerateReviewResult")
        if self.fixture is not None and not isinstance(self.fixture, OfflineReviewFixture):
            raise TypeError("execution receipt fixture must be an OfflineReviewFixture")
        if not isinstance(self.usage, UsageRecord):
            raise TypeError("execution receipt requires a UsageRecord")
        if self.diagnostic_code is not None:
            _diagnostic_code(self.diagnostic_code, "diagnostic_code")

    def to_dict(self) -> dict[str, JSONValue]:
        # Evaluation JSON intentionally forbids native floating-point values. A
        # GenerateReviewResult legitimately contains retrieval similarity scores,
        # so retain its already validated application JSON as an opaque UTF-8
        # string rather than re-encoding those floats through the evaluation
        # canonicalizer.
        return {
            "result": self.result.to_json() if self.result is not None else None,
            "fixture": self.fixture.to_dict() if self.fixture is not None else None,
            "usage": self.usage.to_dict(),
            "diagnostic_code": self.diagnostic_code,
        }

    def canonical_bytes(self) -> bytes:
        return canonical_evaluation_bytes(self.to_dict())

    @classmethod
    def from_json(cls, data: bytes | str) -> ExecutionReceipt:
        value = load_strict_json_object(data)
        if set(value) not in (
            {"result", "fixture", "usage"},
            {"result", "fixture", "usage", "diagnostic_code"},
        ):
            raise ValueError("execution receipt fields are invalid")
        if not isinstance(value["usage"], Mapping):
            raise ValueError("execution receipt usage must be an object")
        result = value["result"]
        fixture = value["fixture"]
        if result is not None and not isinstance(result, str | Mapping):
            raise ValueError("execution receipt result must be application JSON or an object")
        if fixture is not None and not isinstance(fixture, Mapping):
            raise ValueError("execution receipt fixture must be an object")
        if isinstance(result, str):
            restored_result = GenerateReviewResult.from_json(result)
        elif isinstance(result, Mapping):
            # Backward compatibility for receipts retained before the float-safe
            # application-JSON envelope was introduced.
            restored_result = GenerateReviewResult.from_dict(result)
        else:
            restored_result = None
        return cls(
            result=restored_result,
            fixture=OfflineReviewFixture.from_dict(fixture) if fixture is not None else None,
            usage=UsageRecord.from_dict(value["usage"]),
            diagnostic_code=value.get("diagnostic_code"),
        )


class ExecutionBoundary(Protocol):
    def execute(self, request: GenerateReviewRequest) -> ExecutionReceipt: ...


@dataclass(slots=True)
class ReviewGenerationServiceBoundary:
    """The only operational adapter: delegate both sources to the unified service."""

    service: Any
    usage_provider: Callable[[GenerateReviewResult], UsageRecord]
    generate_kwargs: Mapping[str, Any] | None = None

    def execute(self, request: GenerateReviewRequest) -> ExecutionReceipt:
        result = self.service.generate(request, **dict(self.generate_kwargs or {}))
        return ExecutionReceipt(
            result=result,
            fixture=None,
            usage=self.usage_provider(result),
            diagnostic_code=None,
        )


@dataclass(frozen=True, slots=True)
class TerminalRecord:
    item_id: str
    case_key: str
    source_mode: str
    dimension: str
    status: str
    outcome: str
    selected_paper_ids: tuple[str, ...]
    expected_paper_ids: tuple[str, ...]
    literature_review: str
    usage: UsageRecord
    diagnostic_code: str | None
    result_id: str | None
    evidence_record_id: str | None

    def __post_init__(self) -> None:
        require_sha256(self.item_id, "item_id")
        if self.status not in TERMINAL_STATUSES:
            raise ValueError("unsupported terminal status")
        if self.status == "completed" and self.result_id is None:
            raise ValueError("completed terminal requires a result identity")
        if self.status != "completed" and self.diagnostic_code is None:
            raise ValueError("non-completed terminal requires a diagnostic code")
        ensure_portable_json(self.to_dict(), "TerminalRecord")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "item_id": self.item_id,
            "case_key": self.case_key,
            "source_mode": self.source_mode,
            "dimension": self.dimension,
            "status": self.status,
            "outcome": self.outcome,
            "selected_paper_ids": list(self.selected_paper_ids),
            "expected_paper_ids": list(self.expected_paper_ids),
            "literature_review": self.literature_review,
            "usage": self.usage.to_dict(),
            "diagnostic_code": self.diagnostic_code,
            "result_id": self.result_id,
            "evidence_record_id": self.evidence_record_id,
        }

    def metric_dict(self) -> dict[str, JSONValue]:
        return {
            "item_id": self.item_id,
            "case_key": self.case_key,
            "source_mode": self.source_mode,
            "dimension": self.dimension,
            "status": self.status,
            "outcome": self.outcome,
            "selected_paper_ids": list(self.selected_paper_ids),
            "expected_paper_ids": list(self.expected_paper_ids),
            "literature_review": self.literature_review,
            "usage": self.usage.to_dict(),
        }

    def canonical_bytes(self) -> bytes:
        return canonical_evaluation_bytes(self.to_dict())

    @classmethod
    def from_json(cls, data: bytes | str) -> TerminalRecord:
        value = load_strict_json_object(data)
        expected = {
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
            "diagnostic_code",
            "result_id",
            "evidence_record_id",
        }
        if set(value) != expected or not isinstance(value["usage"], Mapping):
            raise ValueError("terminal record fields are invalid")
        return cls(
            item_id=value["item_id"],
            case_key=value["case_key"],
            source_mode=value["source_mode"],
            dimension=value["dimension"],
            status=value["status"],
            outcome=value["outcome"],
            selected_paper_ids=tuple(value["selected_paper_ids"]),
            expected_paper_ids=tuple(value["expected_paper_ids"]),
            literature_review=value["literature_review"],
            usage=UsageRecord.from_dict(value["usage"]),
            diagnostic_code=value["diagnostic_code"],
            result_id=value["result_id"],
            evidence_record_id=value["evidence_record_id"],
        )


class RunnerInterrupted(RuntimeError):
    """Testable interruption injected immediately after an atomic boundary."""


def _usage_within_reservation(usage: UsageRecord, reservation: Reservation) -> bool:
    if usage.status == "not_executed":
        return reservation == Reservation.zero()
    if usage.status == "unavailable":
        return False
    assert usage.logical_provider_calls is not None
    assert usage.transport_attempts is not None
    assert usage.input_tokens is not None
    assert usage.output_tokens is not None
    assert usage.elapsed_ms is not None
    cost = _decimal(usage.monetary_cost, "usage.monetary_cost")
    return (
        usage.logical_provider_calls <= reservation.logical_calls
        and usage.transport_attempts <= reservation.transport_attempts
        and usage.input_tokens <= reservation.input_tokens
        and usage.output_tokens <= reservation.output_tokens
        and usage.elapsed_ms <= reservation.elapsed_ms
        and cost <= _decimal(reservation.cost_usd, "reservation.cost_usd")
    )


class BenchmarkRunner:
    """Append-only runner with conservative reconciliation after interruptions."""

    def __init__(
        self,
        *,
        output_root: str | Path,
        plan: RunnerPlan,
        manifests: Mapping[str, EvaluationManifest],
    ) -> None:
        self.store = RetentionStore(output_root)
        self.plan = plan
        self.manifests = dict(manifests)
        if set(self.manifests) != {item.manifest_id for item in plan.items}:
            raise ValueError("runner manifest registry differs from the plan")
        for manifest_id, manifest in self.manifests.items():
            if manifest.manifest_id != manifest_id:
                raise ValueError("runner manifest registry identity mismatch")

    @staticmethod
    def _name(kind: str, item_id: str) -> str:
        return f"runner-{kind}-{item_id}.json"

    def _interrupt(self, requested: str | None, boundary: str) -> None:
        if requested == boundary:
            raise RunnerInterrupted(boundary)

    def _load_terminal(self, item: ScheduledDimension) -> TerminalRecord | None:
        path = self.store.root / self._name("terminal", item.item_id)
        return TerminalRecord.from_json(path.read_bytes()) if path.is_file() else None

    def _write_terminal(self, record: TerminalRecord) -> None:
        self.store.write_bytes(self._name("terminal", record.item_id), record.canonical_bytes())

    def _budget_used(self) -> Reservation:
        totals = [0, 0, 0, 0, 0]
        cost = Decimal("0")
        for path in self.store.root.glob("runner-reservation-*.json"):
            value = load_strict_json_object(path.read_bytes())
            reservation = Reservation.from_dict(value["reservation"])
            totals = [
                totals[0] + reservation.logical_calls,
                totals[1] + reservation.transport_attempts,
                totals[2] + reservation.input_tokens,
                totals[3] + reservation.output_tokens,
                totals[4] + reservation.elapsed_ms,
            ]
            cost += _decimal(reservation.cost_usd, "reservation.cost_usd")
        return Reservation(*totals, _decimal_text(cost))

    def _can_reserve(self, requested: Reservation) -> bool:
        used = self._budget_used()
        limits = self.plan.budget
        return (
            requested.logical_calls <= 7
            and requested.transport_attempts <= 7
            and used.logical_calls + requested.logical_calls <= limits.max_logical_calls
            and used.transport_attempts + requested.transport_attempts
            <= limits.max_transport_attempts
            and used.input_tokens + requested.input_tokens <= limits.max_input_tokens
            and used.output_tokens + requested.output_tokens <= limits.max_output_tokens
            and used.elapsed_ms + requested.elapsed_ms <= limits.max_elapsed_ms
            and _decimal(used.cost_usd, "used.cost_usd")
            + _decimal(requested.cost_usd, "requested.cost_usd")
            <= _decimal(limits.max_cost_usd, "budget.max_cost_usd")
        )

    def _stop_record(self, item: ScheduledDimension, *, status: str, code: str) -> TerminalRecord:
        return TerminalRecord(
            item_id=item.item_id,
            case_key=item.case_key,
            source_mode=item.source_mode,
            dimension=item.dimension,
            status=status,
            outcome="not_executed",
            selected_paper_ids=(),
            expected_paper_ids=item.expected_paper_ids,
            literature_review="",
            usage=UsageRecord.not_executed(),
            diagnostic_code=code,
            result_id=None,
            evidence_record_id=None,
        )

    def _validate_request(
        self,
        item: ScheduledDimension,
        manifest: EvaluationManifest,
        request: GenerateReviewRequest,
    ) -> None:
        if request.source_mode.value != item.request_source_mode:
            raise ValueError("request source differs from scheduled source")
        if request.topic != item.topic or request.dimensions != (item.dimension,):
            raise ValueError("request scope differs from scheduled dimension")
        request_papers = tuple(paper.paper_id for paper in request.selected_papers)
        if request_papers != item.expected_paper_ids:
            raise ValueError("request selected-paper leakage or omission detected")
        if request.analysis_policy.software_commit != self.plan.accepted_commit:
            raise ValueError("request software commit differs from the evaluated commit")
        if request.analysis_policy.client_policy_id != manifest.client_policy["policy_id"]:
            raise ValueError("request client policy differs from evaluation manifest")

    def _terminal_from_receipt(
        self,
        item: ScheduledDimension,
        manifest: EvaluationManifest,
        receipt: ExecutionReceipt,
        reservation: Reservation,
    ) -> TerminalRecord:
        if receipt.fixture is not None:
            fixture = receipt.fixture
            if self.plan.execution_mode != "dry_run":
                raise ValueError("offline fixtures are restricted to dry_run plans")
            if receipt.usage.status == "unavailable":
                return TerminalRecord(
                    item_id=item.item_id,
                    case_key=item.case_key,
                    source_mode=item.source_mode,
                    dimension=item.dimension,
                    status="usage_unavailable",
                    outcome="failed",
                    selected_paper_ids=fixture.selected_paper_ids,
                    expected_paper_ids=item.expected_paper_ids,
                    literature_review="",
                    usage=receipt.usage,
                    diagnostic_code="usage_unavailable",
                    result_id=fixture.fixture_id,
                    evidence_record_id=None,
                )
            if receipt.usage.status != "not_executed" or reservation != Reservation.zero():
                raise ValueError("offline fixtures require zero reservation and not_executed usage")
            if (
                fixture.source_mode != item.request_source_mode
                or fixture.dimension != item.dimension
                or fixture.selected_paper_ids != item.expected_paper_ids
            ):
                raise ValueError("offline fixture differs from the scheduled item")
            return TerminalRecord(
                item_id=item.item_id,
                case_key=item.case_key,
                source_mode=item.source_mode,
                dimension=item.dimension,
                status="completed",
                outcome=fixture.outcome,
                selected_paper_ids=fixture.selected_paper_ids,
                expected_paper_ids=item.expected_paper_ids,
                literature_review=fixture.literature_review,
                usage=receipt.usage,
                diagnostic_code=None,
                result_id=fixture.fixture_id,
                evidence_record_id=None,
            )
        result = receipt.result
        assert result is not None
        if result.request.dimensions != (item.dimension,):
            raise ValueError("retained result dimension differs from schedule")
        if result.request.source_mode.value != item.request_source_mode:
            raise ValueError("retained result source differs from schedule")
        selected = tuple(paper.paper_id for paper in result.request.selected_papers)
        if selected != item.expected_paper_ids:
            raise ValueError("retained result selected-paper leakage detected")
        if result.corpus_id != manifest.corpus["corpus_id"]:
            raise ValueError("retained result corpus differs from manifest")
        if result.index_id != manifest.index["index_id"]:
            raise ValueError("retained result index differs from manifest")
        outcome = result.dimension_outcomes[0]
        if receipt.usage.status == "not_executed":
            if self.plan.execution_mode == "benchmark" and receipt.diagnostic_code is None:
                raise ValueError("benchmark execution cannot claim not_executed usage")
            return TerminalRecord(
                item_id=item.item_id,
                case_key=item.case_key,
                source_mode=item.source_mode,
                dimension=item.dimension,
                status="failed",
                outcome=outcome.status.value,
                selected_paper_ids=selected,
                expected_paper_ids=item.expected_paper_ids,
                literature_review="",
                usage=receipt.usage,
                diagnostic_code=receipt.diagnostic_code or "provider_not_executed",
                result_id=result.result_id,
                evidence_record_id=None,
            )
        if receipt.usage.status == "unavailable" or not _usage_within_reservation(
            receipt.usage, reservation
        ):
            return TerminalRecord(
                item_id=item.item_id,
                case_key=item.case_key,
                source_mode=item.source_mode,
                dimension=item.dimension,
                status="usage_unavailable",
                outcome=outcome.status.value,
                selected_paper_ids=selected,
                expected_paper_ids=item.expected_paper_ids,
                literature_review="",
                usage=receipt.usage,
                diagnostic_code=(
                    receipt.diagnostic_code or "usage_missing_or_exceeds_reservation"
                ),
                result_id=result.result_id,
                evidence_record_id=None,
            )
        evidence_id: str | None = None
        if outcome.run_id is not None:
            run = result.analysis_runs[0]
            run_name = self._name("analysis", item.item_id)
            self.store.write_analysis_run(run, file_name=run_name)
            projection = _authoritative_projection(run)
            evidence = DimensionEvidenceRecord.from_analysis_run(
                manifest=manifest,
                run=run,
                analysis_run_reference=run_name,
                usage=receipt.usage,
                artifact_references=(),
                **projection,
            )
            self.store.write_dimension_record(
                evidence,
                manifest=manifest,
                file_name=self._name("evidence", item.item_id),
            )
            evidence_id = evidence.record_id
        return TerminalRecord(
            item_id=item.item_id,
            case_key=item.case_key,
            source_mode=item.source_mode,
            dimension=item.dimension,
            status="completed",
            outcome=outcome.status.value,
            selected_paper_ids=selected,
            expected_paper_ids=item.expected_paper_ids,
            literature_review=result.literature_review,
            usage=receipt.usage,
            diagnostic_code=None,
            result_id=result.result_id,
            evidence_record_id=evidence_id,
        )

    def _close_inventory(self, terminals: Sequence[TerminalRecord]) -> dict[str, JSONValue]:
        if len(terminals) != len(self.plan.items):
            raise ValueError("inventory cannot close before every item is terminal")
        entries: list[dict[str, JSONValue]] = []
        for path in sorted(self.store.root.glob("runner-*.json"), key=lambda value: value.name):
            if path.name == "runner-inventory.json":
                continue
            data = path.read_bytes()
            entries.append({"reference": path.name, "sha256": hashlib.sha256(data).hexdigest()})
        value: dict[str, JSONValue] = {
            "schema_version": 1,
            "inventory_id": "0" * 64,
            "plan_id": self.plan.plan_id,
            "terminal_item_ids": sorted(record.item_id for record in terminals),
            "entries": entries,
        }
        identity: dict[str, JSONValue] = {
            "identity_type": "review_benchmark_runner_inventory",
            "identity_version": 1,
            "schema_version": 1,
            "plan_id": self.plan.plan_id,
            "terminal_item_ids": value["terminal_item_ids"],
            "entries": entries,
        }
        value["inventory_id"] = identity_digest(identity)
        encoded = canonical_evaluation_bytes(value)
        self.store.write_bytes("runner-inventory.json", encoded)
        loaded = load_strict_json_object((self.store.root / "runner-inventory.json").read_bytes())
        if canonical_evaluation_bytes(loaded) != encoded:
            raise ValueError("runner inventory failed strict reload validation")
        if set(loaded) != {
            "schema_version",
            "inventory_id",
            "plan_id",
            "terminal_item_ids",
            "entries",
        }:
            raise ValueError("runner inventory fields are invalid")
        supplied_identity: dict[str, JSONValue] = {
            "identity_type": "review_benchmark_runner_inventory",
            "identity_version": 1,
            "schema_version": loaded["schema_version"],
            "plan_id": loaded["plan_id"],
            "terminal_item_ids": loaded["terminal_item_ids"],
            "entries": loaded["entries"],
        }
        if loaded["inventory_id"] != identity_digest(supplied_identity):
            raise ValueError("runner inventory identity mismatch")
        referenced = set()
        for entry in loaded["entries"]:
            if not isinstance(entry, Mapping) or set(entry) != {"reference", "sha256"}:
                raise ValueError("runner inventory entry is invalid")
            reference = str(entry["reference"])
            path = self.store.root / reference
            if reference in referenced or not path.is_file():
                raise ValueError("runner inventory reference is missing or duplicated")
            referenced.add(reference)
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError("runner inventory artifact hash mismatch")
        actual = {
            path.name
            for path in self.store.root.glob("runner-*.json")
            if path.name != "runner-inventory.json"
        }
        if referenced != actual:
            raise ValueError("runner inventory is not closed over retained artifacts")
        return value

    def reconcile_retained_results(self) -> tuple[TerminalRecord, ...]:
        """Finalize already-retained execution receipts without invoking a provider.

        This is intentionally narrower than :meth:`run`: it never creates a
        reservation, constructs a request, or calls an execution boundary. It
        exists for recovery after a local retention/projection defect where the
        provider-backed result receipt is already safely present but its terminal
        and evidence records were not written.
        """

        plan_path = self.store.root / "runner-plan.json"
        if not plan_path.is_file():
            return ()
        if plan_path.read_bytes() != self.plan.canonical_bytes():
            raise ValueError("incompatible resume plan")

        terminals: list[TerminalRecord] = []
        for item in self.plan.items:
            existing = self._load_terminal(item)
            if existing is not None:
                terminals.append(existing)
                if existing.status != "completed":
                    break
                continue

            result_path = self.store.root / self._name("result", item.item_id)
            if not result_path.is_file():
                break
            reservation_path = self.store.root / self._name("reservation", item.item_id)
            if not reservation_path.is_file():
                raise ValueError("retained result is missing its reservation")

            manifest = self.manifests[item.manifest_id]
            retained_manifest = self.store.root / self._name("manifest", item.item_id)
            if retained_manifest.is_file():
                prior = EvaluationManifest.from_json(retained_manifest.read_bytes())
                validate_resume_compatibility(prior, manifest)
            else:
                raise ValueError("retained result is missing its evaluation manifest")

            receipt = ExecutionReceipt.from_json(result_path.read_bytes())
            reservation_value = load_strict_json_object(reservation_path.read_bytes())
            reservation = Reservation.from_dict(reservation_value["reservation"])
            record = self._terminal_from_receipt(item, manifest, receipt, reservation)
            self._write_terminal(record)
            terminals.append(record)
            if record.status != "completed":
                break

        return tuple(terminals)

    def run(
        self,
        *,
        request_factory: Callable[[ScheduledDimension, EvaluationManifest], GenerateReviewRequest],
        reservation_factory: Callable[[ScheduledDimension], Reservation],
        executor: ExecutionBoundary,
        interrupt_after: str | None = None,
    ) -> tuple[TerminalRecord, ...]:
        if interrupt_after is not None and interrupt_after not in ATOMIC_BOUNDARIES:
            raise ValueError("unsupported interruption boundary")
        plan_path = self.store.root / "runner-plan.json"
        if plan_path.is_file():
            if plan_path.read_bytes() != self.plan.canonical_bytes():
                raise ValueError("incompatible resume plan")
        else:
            self.store.write_bytes("runner-plan.json", self.plan.canonical_bytes())
        self._interrupt(interrupt_after, "after_plan")

        terminals: list[TerminalRecord] = []
        stop_remaining = False
        for item in self.plan.items:
            existing = self._load_terminal(item)
            if existing is not None:
                terminals.append(existing)
                if existing.status in {
                    "budget_stopped",
                    "stopped_unknown_execution",
                    "usage_unavailable",
                    "failed",
                }:
                    stop_remaining = True
                continue
            if stop_remaining:
                record = self._stop_record(item, status="not_executed", code="prior_stop_boundary")
                self._write_terminal(record)
                terminals.append(record)
                continue
            manifest = self.manifests[item.manifest_id]
            retained_manifest = self.store.root / self._name("manifest", item.item_id)
            if retained_manifest.is_file():
                prior = EvaluationManifest.from_json(retained_manifest.read_bytes())
                validate_resume_compatibility(prior, manifest)
            else:
                self.store.write_manifest(manifest, file_name=self._name("manifest", item.item_id))
            reservation_path = self.store.root / self._name("reservation", item.item_id)
            result_path = self.store.root / self._name("result", item.item_id)
            if result_path.is_file():
                receipt = ExecutionReceipt.from_json(result_path.read_bytes())
                reservation_value = load_strict_json_object(reservation_path.read_bytes())
                reservation = Reservation.from_dict(reservation_value["reservation"])
                record = self._terminal_from_receipt(item, manifest, receipt, reservation)
                self._write_terminal(record)
                terminals.append(record)
                if record.status != "completed":
                    stop_remaining = True
                self._interrupt(interrupt_after, "after_terminal")
                continue
            if reservation_path.is_file():
                record = self._stop_record(
                    item,
                    status="stopped_unknown_execution",
                    code="reservation_without_retained_result",
                )
                self._write_terminal(record)
                terminals.append(record)
                stop_remaining = True
                continue
            reservation = reservation_factory(item)
            if not isinstance(reservation, Reservation):
                raise TypeError("reservation_factory must return Reservation")
            if not self._can_reserve(reservation):
                record = self._stop_record(
                    item, status="budget_stopped", code="pre_call_budget_exhausted"
                )
                self._write_terminal(record)
                terminals.append(record)
                stop_remaining = True
                continue
            reservation_record: dict[str, JSONValue] = {
                "item_id": item.item_id,
                "plan_id": self.plan.plan_id,
                "reservation": reservation.to_dict(),
            }
            self.store.write_bytes(
                self._name("reservation", item.item_id),
                canonical_evaluation_bytes(reservation_record),
            )
            self._interrupt(interrupt_after, "after_reservation")
            request = request_factory(item, manifest)
            if not isinstance(request, GenerateReviewRequest):
                raise TypeError("request_factory must return GenerateReviewRequest")
            self._validate_request(item, manifest, request)
            try:
                receipt = executor.execute(request)
            except Exception as exc:
                failure_record: dict[str, JSONValue] = {
                    "schema_version": 1,
                    "item_id": item.item_id,
                    "exception_type": type(exc).__name__,
                    "safe_message": _safe_exception_message(exc),
                }
                self.store.write_bytes(
                    self._name("failure", item.item_id),
                    canonical_evaluation_bytes(failure_record),
                )
                if reservation.logical_calls == 0:
                    failure_status = "failed"
                    failure_usage = UsageRecord.not_executed()
                    failure_code = "offline_execution_boundary_failed"
                else:
                    failure_status = "stopped_unknown_execution"
                    failure_usage = UsageRecord(
                        schema_version=UsageRecord.SCHEMA_VERSION,
                        status="unavailable",
                        logical_provider_calls=reservation.logical_calls,
                        transport_attempts=reservation.transport_attempts,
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
                    failure_code = "execution_failed_usage_unavailable"
                record = TerminalRecord(
                    item_id=item.item_id,
                    case_key=item.case_key,
                    source_mode=item.source_mode,
                    dimension=item.dimension,
                    status=failure_status,
                    outcome="failed",
                    selected_paper_ids=item.expected_paper_ids,
                    expected_paper_ids=item.expected_paper_ids,
                    literature_review="",
                    usage=failure_usage,
                    diagnostic_code=failure_code,
                    result_id=None,
                    evidence_record_id=None,
                )
                self._write_terminal(record)
                terminals.append(record)
                if failure_status == "stopped_unknown_execution":
                    stop_remaining = True
                self._interrupt(interrupt_after, "after_terminal")
                continue
            if not isinstance(receipt, ExecutionReceipt):
                raise TypeError("execution boundary must return ExecutionReceipt")
            if receipt.result is not None and receipt.result.request != request:
                raise ValueError("execution result request differs from scheduled request")
            if receipt.fixture is not None and receipt.fixture.request_id != request.request_id:
                raise ValueError("offline fixture request differs from scheduled request")
            try:
                retained_receipt = receipt.canonical_bytes()
            except Exception as exc:
                failure_record = {
                    "schema_version": 1,
                    "item_id": item.item_id,
                    "exception_type": type(exc).__name__,
                    "safe_message": _safe_exception_message(exc),
                    "failure_phase": "local_receipt_serialization",
                }
                self.store.write_bytes(
                    self._name("failure", item.item_id),
                    canonical_evaluation_bytes(failure_record),
                )
                if reservation.logical_calls == 0:
                    failure_status = "failed"
                    failure_usage = UsageRecord.not_executed()
                else:
                    failure_status = "stopped_unknown_execution"
                    failure_usage = UsageRecord.unavailable(
                        logical_provider_calls=reservation.logical_calls,
                        transport_attempts=reservation.transport_attempts,
                    )
                record = TerminalRecord(
                    item_id=item.item_id,
                    case_key=item.case_key,
                    source_mode=item.source_mode,
                    dimension=item.dimension,
                    status=failure_status,
                    outcome="failed",
                    selected_paper_ids=item.expected_paper_ids,
                    expected_paper_ids=item.expected_paper_ids,
                    literature_review="",
                    usage=failure_usage,
                    diagnostic_code="local_receipt_serialization_failed",
                    result_id=None,
                    evidence_record_id=None,
                )
                self._write_terminal(record)
                terminals.append(record)
                stop_remaining = True
                self._interrupt(interrupt_after, "after_terminal")
                continue
            self.store.write_bytes(self._name("result", item.item_id), retained_receipt)
            self._interrupt(interrupt_after, "after_result")
            record = self._terminal_from_receipt(item, manifest, receipt, reservation)
            self._write_terminal(record)
            terminals.append(record)
            if record.status != "completed":
                stop_remaining = True
            self._interrupt(interrupt_after, "after_terminal")
        self._close_inventory(terminals)
        return tuple(terminals)


__all__ = [
    "ACCEPTED_PROTOCOL_ID",
    "ACCEPTED_PAPER_SET_ID",
    "ACCEPTED_QUESTION_SET_ID",
    "ACCEPTED_SUITE_ID",
    "ACCEPTED_T02_COMMIT",
    "ATOMIC_BOUNDARIES",
    "BenchmarkRunner",
    "BudgetLimits",
    "ExecutionBoundary",
    "ExecutionReceipt",
    "OfflineReviewFixture",
    "Reservation",
    "ReviewGenerationServiceBoundary",
    "RunnerInterrupted",
    "RunnerPlan",
    "ScheduledDimension",
    "TerminalRecord",
    "load_accepted_suite",
]
