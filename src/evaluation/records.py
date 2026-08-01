"""Sanitized retained records for retrospective evaluation diagnosis."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from typing import Any, ClassVar, Mapping, Sequence

from src.application.models import IDENTITY_VERSION, AnalysisRun, JSONValue, identity_digest
from src.dimensions import CANONICAL_DIMENSIONS

from .manifest import (
    EvaluationManifest,
    canonical_evaluation_bytes,
    ensure_portable_json,
    load_strict_json_object,
    require_non_empty,
    require_plain_int,
    require_safe_role,
    require_sha256,
)

PRICING_POLICY_SCHEMA_VERSION = 1
USAGE_RECORD_SCHEMA_VERSION = 1
DIMENSION_EVIDENCE_SCHEMA_VERSION = 2

USAGE_STATUSES = frozenset({"not_executed", "observed", "conservatively_computed", "unavailable"})
FINAL_OUTCOMES = frozenset({"success", "degraded", "partial", "failed"})
PROVIDER_CATEGORIES = frozenset(
    {
        "authentication",
        "authorization",
        "permission",
        "rate_limit",
        "timeout",
        "overload",
        "server",
        "transport",
        "invalid_response",
        "request",
        "unknown",
    }
)
RETROSPECTIVE_CLASSIFICATIONS = frozenset(
    {
        "insufficient_evidence",
        "extraction_degradation",
        "synthesis_validation_failure",
        "citation_contract_failure",
        "repair_failure",
        "provider_failure",
        "retrieval_failure",
        "successful_normal_synthesis",
        "successful_synthesis_after_repair",
    }
)
_DIAGNOSTIC_CODE_RE = re.compile(r"^[a-z][a-z0-9_.:-]{0,159}$")
_DECIMAL_RE = re.compile(r"^(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")


def _exact_fields(value: Mapping[str, Any], fields: frozenset[str], name: str) -> None:
    missing = fields - set(value)
    unknown = set(value) - fields
    if missing:
        raise ValueError(f"{name} is missing fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"{name} has unknown fields: {sorted(unknown)}")


def _optional_text(value: Any, name: str, *, limit: int = 512) -> str | None:
    return None if value is None else require_non_empty(value, name, limit=limit)


def _diagnostic_code(value: Any, name: str) -> str:
    code = require_non_empty(value, name, limit=160)
    ensure_portable_json(code, name)
    if _DIAGNOSTIC_CODE_RE.fullmatch(code) is None:
        raise ValueError(f"{name} must be a stable diagnostic code")
    return code


def _optional_diagnostic_code(value: Any, name: str) -> str | None:
    return None if value is None else _diagnostic_code(value, name)


def _decimal(value: Any, name: str, *, positive: bool = False) -> Decimal:
    if not isinstance(value, str) or len(value) > 64 or _DECIMAL_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a deterministic decimal string")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} must be a decimal string") from None
    if not number.is_finite() or number < 0 or (positive and number <= 0):
        operator = "> 0" if positive else ">= 0"
        raise ValueError(f"{name} must be finite and {operator}")
    return number


def _decimal_text(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


@dataclass(frozen=True)
class PricingPolicy:
    """Frozen token rates used only for deterministic conservative cost calculation."""

    schema_version: int
    policy_id: str
    currency: str
    unit_tokens: int
    input_rate: str
    output_rate: str

    SCHEMA_VERSION: ClassVar[int] = PRICING_POLICY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError(f"pricing schema_version must be {self.SCHEMA_VERSION}")
        currency = require_non_empty(self.currency, "currency", limit=12).upper()
        if re.fullmatch(r"[A-Z]{3}", currency) is None:
            raise ValueError("currency must be a portable uppercase currency code")
        unit = require_plain_int(self.unit_tokens, "unit_tokens", minimum=1)
        input_rate = _decimal_text(_decimal(self.input_rate, "input_rate"))
        output_rate = _decimal_text(_decimal(self.output_rate, "output_rate"))
        object.__setattr__(self, "currency", currency)
        object.__setattr__(self, "unit_tokens", unit)
        object.__setattr__(self, "input_rate", input_rate)
        object.__setattr__(self, "output_rate", output_rate)
        if self.policy_id != identity_digest(self.identity_fields()):
            raise ValueError("policy_id does not match the pricing identity")

    def identity_fields(self) -> dict[str, JSONValue]:
        return {
            "identity_type": "evaluation_pricing_policy",
            "identity_version": IDENTITY_VERSION,
            "schema_version": self.schema_version,
            "currency": self.currency,
            "unit_tokens": self.unit_tokens,
            "input_rate": self.input_rate,
            "output_rate": self.output_rate,
        }

    @classmethod
    def create(
        cls,
        *,
        currency: str,
        unit_tokens: int,
        input_rate: str,
        output_rate: str,
    ) -> PricingPolicy:
        normalized = {
            "identity_type": "evaluation_pricing_policy",
            "identity_version": IDENTITY_VERSION,
            "schema_version": cls.SCHEMA_VERSION,
            "currency": require_non_empty(currency, "currency", limit=12).upper(),
            "unit_tokens": require_plain_int(unit_tokens, "unit_tokens", minimum=1),
            "input_rate": _decimal_text(_decimal(input_rate, "input_rate")),
            "output_rate": _decimal_text(_decimal(output_rate, "output_rate")),
        }
        return cls(
            schema_version=cls.SCHEMA_VERSION,
            policy_id=identity_digest(normalized),
            currency=str(normalized["currency"]),
            unit_tokens=int(normalized["unit_tokens"]),
            input_rate=str(normalized["input_rate"]),
            output_rate=str(normalized["output_rate"]),
        )

    def compute_cost(self, *, input_tokens: int, output_tokens: int) -> str:
        input_count = require_plain_int(input_tokens, "input_tokens")
        output_count = require_plain_int(output_tokens, "output_tokens")
        value = (
            Decimal(input_count) * Decimal(self.input_rate)
            + Decimal(output_count) * Decimal(self.output_rate)
        ) / Decimal(self.unit_tokens)
        conservative = value.quantize(Decimal("0.000000000001"), rounding=ROUND_CEILING)
        return _decimal_text(conservative)

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "policy_id": self.policy_id,
            "currency": self.currency,
            "unit_tokens": self.unit_tokens,
            "input_rate": self.input_rate,
            "output_rate": self.output_rate,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PricingPolicy:
        fields = frozenset(
            {"schema_version", "policy_id", "currency", "unit_tokens", "input_rate", "output_rate"}
        )
        _exact_fields(value, fields, "PricingPolicy")
        return cls(**{key: value[key] for key in fields})


@dataclass(frozen=True)
class UsageRecord:
    """Truthful provider execution, token, elapsed-time, and cost accounting."""

    schema_version: int
    status: str
    logical_provider_calls: int | None
    transport_attempts: int | None
    successful_attempts: int | None
    failed_attempts: int | None
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    elapsed_ms: int | None
    monetary_cost: str | None
    currency: str | None
    pricing_policy_id: str | None

    SCHEMA_VERSION: ClassVar[int] = USAGE_RECORD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError(f"usage schema_version must be {self.SCHEMA_VERSION}")
        if self.status not in USAGE_STATUSES:
            raise ValueError(f"unsupported usage status: {self.status!r}")
        metric_names = (
            "logical_provider_calls",
            "transport_attempts",
            "successful_attempts",
            "failed_attempts",
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "elapsed_ms",
        )
        for name in metric_names:
            value = getattr(self, name)
            if value is not None:
                require_plain_int(value, name)
        if self.status == "not_executed":
            if any(getattr(self, name) is not None for name in metric_names):
                raise ValueError("not_executed usage must use null metrics, not zero placeholders")
            if any(
                value is not None
                for value in (self.monetary_cost, self.currency, self.pricing_policy_id)
            ):
                raise ValueError("not_executed usage must not claim cost or pricing evidence")
            return
        calls = self.logical_provider_calls
        attempts = self.transport_attempts
        if calls is None or attempts is None or calls < 1 or attempts < calls:
            raise ValueError("provider work requires positive, consistent calls and attempts")
        if self.successful_attempts is not None and self.failed_attempts is not None:
            if self.successful_attempts + self.failed_attempts != attempts:
                raise ValueError("successful and failed attempts must sum to transport attempts")
        if self.status == "unavailable":
            if self.monetary_cost is not None:
                _decimal(self.monetary_cost, "monetary_cost")
            return
        required = (
            self.successful_attempts,
            self.failed_attempts,
            self.input_tokens,
            self.output_tokens,
            self.total_tokens,
            self.elapsed_ms,
            self.monetary_cost,
            self.currency,
        )
        if any(value is None for value in required):
            raise ValueError(
                "measured usage requires complete attempts, tokens, elapsed time, and cost"
            )
        assert self.input_tokens is not None
        assert self.output_tokens is not None
        assert self.total_tokens is not None
        if self.total_tokens != self.input_tokens + self.output_tokens or self.total_tokens == 0:
            raise ValueError("measured total_tokens must be positive and equal input plus output")
        assert self.monetary_cost is not None
        normalized_cost = _decimal_text(
            _decimal(self.monetary_cost, "monetary_cost", positive=True)
        )
        object.__setattr__(self, "monetary_cost", normalized_cost)
        currency = require_non_empty(self.currency, "currency", limit=12).upper()
        if re.fullmatch(r"[A-Z]{3}", currency) is None:
            raise ValueError("currency must be a portable uppercase currency code")
        object.__setattr__(self, "currency", currency)
        if self.status == "observed":
            if self.pricing_policy_id is not None:
                object.__setattr__(
                    self,
                    "pricing_policy_id",
                    require_sha256(self.pricing_policy_id, "pricing_policy_id"),
                )
        else:
            object.__setattr__(
                self,
                "pricing_policy_id",
                require_sha256(self.pricing_policy_id, "pricing_policy_id"),
            )

    @classmethod
    def not_executed(cls) -> UsageRecord:
        return cls(
            schema_version=cls.SCHEMA_VERSION,
            status="not_executed",
            logical_provider_calls=None,
            transport_attempts=None,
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

    @classmethod
    def measured(
        cls,
        *,
        status: str,
        logical_provider_calls: int,
        transport_attempts: int,
        successful_attempts: int,
        failed_attempts: int,
        input_tokens: int,
        output_tokens: int,
        elapsed_ms: int,
        monetary_cost: str | None = None,
        currency: str | None = None,
        pricing_policy: PricingPolicy | None = None,
    ) -> UsageRecord:
        if status == "conservatively_computed":
            if pricing_policy is None:
                raise ValueError("conservatively computed cost requires a frozen pricing policy")
            monetary_cost = pricing_policy.compute_cost(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
            currency = pricing_policy.currency
        return cls(
            schema_version=cls.SCHEMA_VERSION,
            status=status,
            logical_provider_calls=logical_provider_calls,
            transport_attempts=transport_attempts,
            successful_attempts=successful_attempts,
            failed_attempts=failed_attempts,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            elapsed_ms=elapsed_ms,
            monetary_cost=monetary_cost,
            currency=currency,
            pricing_policy_id=pricing_policy.policy_id if pricing_policy else None,
        )

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "logical_provider_calls": self.logical_provider_calls,
            "transport_attempts": self.transport_attempts,
            "successful_attempts": self.successful_attempts,
            "failed_attempts": self.failed_attempts,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "elapsed_ms": self.elapsed_ms,
            "monetary_cost": self.monetary_cost,
            "currency": self.currency,
            "pricing_policy_id": self.pricing_policy_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> UsageRecord:
        fields = frozenset(
            {
                "schema_version",
                "status",
                "logical_provider_calls",
                "transport_attempts",
                "successful_attempts",
                "failed_attempts",
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "elapsed_ms",
                "monetary_cost",
                "currency",
                "pricing_policy_id",
            }
        )
        _exact_fields(value, fields, "UsageRecord")
        return cls(**{key: value[key] for key in fields})


def _string_list(value: Any, name: str, *, sort: bool = True) -> list[str]:
    if not isinstance(value, list | tuple):
        raise ValueError(f"{name} must be a list")
    result = [require_non_empty(item, f"{name}[]", limit=512) for item in value]
    if len(result) != len(set(result)):
        raise ValueError(f"{name} contains duplicate values")
    return sorted(result) if sort else result


def _diagnostic_codes(value: Any, name: str) -> list[str]:
    if not isinstance(value, list | tuple):
        raise ValueError(f"{name} must be a list")
    result = [_diagnostic_code(item, f"{name}[]") for item in value]
    if len(result) != len(set(result)):
        raise ValueError(f"{name} contains duplicate values")
    return sorted(result)


def _retrieval_item(value: Any, name: str) -> dict[str, JSONValue]:
    fields = frozenset({"retrieval_ref", "paper_id", "chunk_id", "rank"})
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    _exact_fields(value, fields, name)
    return {
        "retrieval_ref": require_non_empty(value["retrieval_ref"], f"{name}.retrieval_ref"),
        "paper_id": require_non_empty(value["paper_id"], f"{name}.paper_id"),
        "chunk_id": require_non_empty(value["chunk_id"], f"{name}.chunk_id"),
        "rank": require_plain_int(value["rank"], f"{name}.rank", minimum=1),
    }


def _extraction_item(value: Any, name: str) -> dict[str, JSONValue]:
    fields = frozenset(
        {"paper_id", "status", "source_chunk_ids", "retrieval_refs", "fallback_reason", "warnings"}
    )
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    _exact_fields(value, fields, name)
    status = require_non_empty(value["status"], f"{name}.status")
    if status not in {"success", "degraded", "unavailable", "failed"}:
        raise ValueError(f"unsupported extraction status: {status!r}")
    return {
        "paper_id": require_non_empty(value["paper_id"], f"{name}.paper_id"),
        "status": status,
        "source_chunk_ids": _string_list(value["source_chunk_ids"], f"{name}.source_chunk_ids"),
        "retrieval_refs": _string_list(value["retrieval_refs"], f"{name}.retrieval_refs"),
        "fallback_reason": _optional_diagnostic_code(
            value["fallback_reason"], f"{name}.fallback_reason"
        ),
        "warnings": _diagnostic_codes(value["warnings"], f"{name}.warnings"),
    }


def _provider_diagnostic(value: Any, name: str) -> dict[str, JSONValue]:
    fields = frozenset(
        {"category", "stage", "attempt_number", "latency_ms", "retryable", "completion_state"}
    )
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    _exact_fields(value, fields, name)
    category = require_non_empty(value["category"], f"{name}.category")
    if category not in PROVIDER_CATEGORIES:
        raise ValueError(f"unsupported provider category: {category!r}")
    state = require_non_empty(value["completion_state"], f"{name}.completion_state")
    if state not in {"succeeded", "failed"}:
        raise ValueError(f"unsupported provider completion state: {state!r}")
    if not isinstance(value["retryable"], bool):
        raise ValueError(f"{name}.retryable must be a boolean")
    return {
        "category": category,
        "stage": _diagnostic_code(value["stage"], f"{name}.stage"),
        "attempt_number": require_plain_int(
            value["attempt_number"], f"{name}.attempt_number", minimum=1
        ),
        "latency_ms": require_plain_int(value["latency_ms"], f"{name}.latency_ms"),
        "retryable": value["retryable"],
        "completion_state": state,
    }


def _artifact_reference(value: Any, name: str) -> dict[str, JSONValue]:
    fields = frozenset({"role", "logical_reference", "size_bytes", "sha256"})
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    _exact_fields(value, fields, name)
    return {
        "role": require_safe_role(value["role"]),
        "logical_reference": require_non_empty(
            value["logical_reference"], f"{name}.logical_reference", limit=512
        ),
        "size_bytes": require_plain_int(value["size_bytes"], f"{name}.size_bytes"),
        "sha256": require_sha256(value["sha256"], f"{name}.sha256"),
    }


_SYNTHESIS_FIELDS = frozenset(
    {
        "status",
        "generation_mode",
        "fallback_reason",
        "contract_compliant",
        "validation_failures",
        "word_count",
        "sentence_count",
        "citation_validation",
        "repair",
    }
)


def _synthesis(value: Any) -> dict[str, JSONValue]:
    if not isinstance(value, Mapping):
        raise ValueError("synthesis must be an object")
    _exact_fields(value, _SYNTHESIS_FIELDS, "synthesis")
    if not isinstance(value["contract_compliant"], bool):
        raise ValueError("synthesis.contract_compliant must be a boolean")
    citation = value["citation_validation"]
    citation_fields = frozenset(
        {"status", "cited_paper_ids", "missing_sentence_indexes", "unknown_keys", "malformed_count"}
    )
    if not isinstance(citation, Mapping):
        raise ValueError("citation_validation must be an object")
    _exact_fields(citation, citation_fields, "citation_validation")
    citation_status = require_non_empty(citation["status"], "citation_validation.status")
    if citation_status not in {"validated", "invalid", "not_applicable"}:
        raise ValueError(f"unsupported citation validation status: {citation_status!r}")
    missing = citation["missing_sentence_indexes"]
    if not isinstance(missing, list | tuple):
        raise ValueError("citation missing_sentence_indexes must be a list")
    missing_indexes = [
        require_plain_int(item, "citation missing sentence index") for item in missing
    ]
    repair = value["repair"]
    repair_fields = frozenset(
        {
            "eligible",
            "attempted",
            "provider_completion_state",
            "validation_outcome",
            "validation_failures",
        }
    )
    if not isinstance(repair, Mapping):
        raise ValueError("repair must be an object")
    _exact_fields(repair, repair_fields, "repair")
    if not isinstance(repair["eligible"], bool) or not isinstance(repair["attempted"], bool):
        raise ValueError("repair eligible/attempted must be booleans")
    if repair["attempted"] and not repair["eligible"]:
        raise ValueError("repair cannot be attempted when it is not eligible")
    synthesis_status = require_non_empty(value["status"], "synthesis.status")
    if synthesis_status not in FINAL_OUTCOMES:
        raise ValueError(f"unsupported synthesis status: {synthesis_status!r}")
    provider_completion_state = _optional_text(
        repair["provider_completion_state"], "repair.provider_completion_state"
    )
    if provider_completion_state not in {None, "not_attempted", "succeeded", "failed"}:
        raise ValueError(f"unsupported repair provider state: {provider_completion_state!r}")
    validation_outcome = _optional_text(repair["validation_outcome"], "repair.validation_outcome")
    if validation_outcome not in {None, "not_attempted", "passed", "failed"}:
        raise ValueError(f"unsupported repair validation outcome: {validation_outcome!r}")
    if not repair["attempted"] and (
        provider_completion_state not in {None, "not_attempted"}
        or validation_outcome not in {None, "not_attempted"}
    ):
        raise ValueError("unattempted repair cannot claim provider or validation completion")
    return {
        "status": synthesis_status,
        "generation_mode": _diagnostic_code(value["generation_mode"], "synthesis.generation_mode"),
        "fallback_reason": _optional_diagnostic_code(
            value["fallback_reason"], "synthesis.fallback_reason"
        ),
        "contract_compliant": value["contract_compliant"],
        "validation_failures": _diagnostic_codes(
            value["validation_failures"], "synthesis.validation_failures"
        ),
        "word_count": require_plain_int(value["word_count"], "synthesis.word_count"),
        "sentence_count": require_plain_int(value["sentence_count"], "synthesis.sentence_count"),
        "citation_validation": {
            "status": citation_status,
            "cited_paper_ids": _string_list(
                citation["cited_paper_ids"], "citation_validation.cited_paper_ids"
            ),
            "missing_sentence_indexes": sorted(missing_indexes),
            "unknown_keys": _string_list(
                citation["unknown_keys"], "citation_validation.unknown_keys"
            ),
            "malformed_count": require_plain_int(
                citation["malformed_count"], "citation_validation.malformed_count"
            ),
        },
        "repair": {
            "eligible": repair["eligible"],
            "attempted": repair["attempted"],
            "provider_completion_state": provider_completion_state,
            "validation_outcome": validation_outcome,
            "validation_failures": _diagnostic_codes(
                repair["validation_failures"], "repair.validation_failures"
            ),
        },
    }


def extraction_is_usable(value: Mapping[str, Any]) -> bool:
    """Return the sole evaluation-record predicate for usable extraction evidence."""
    return value.get("status") in {"success", "degraded"}


def _has_authoritative_provider_failure(
    provider_diagnostics: Sequence[Mapping[str, Any]],
) -> bool:
    latest_by_stage: dict[str, tuple[int, str]] = {}
    seen_attempts: set[tuple[str, int]] = set()
    for item in provider_diagnostics:
        stage = str(item["stage"])
        attempt = int(item["attempt_number"])
        key = (stage, attempt)
        if key in seen_attempts:
            raise ValueError("duplicate provider diagnostic stage/attempt is contradictory")
        seen_attempts.add(key)
        current = latest_by_stage.get(stage)
        if current is None or attempt > current[0]:
            latest_by_stage[stage] = (attempt, str(item["completion_state"]))
    return any(state == "failed" for _, state in latest_by_stage.values())


def classify_dimension(
    *,
    retrieval_status: str,
    final_outcome: str,
    usable_paper_count: int,
    extraction: Sequence[Mapping[str, Any]],
    synthesis: Mapping[str, Any],
    provider_diagnostics: Sequence[Mapping[str, Any]],
) -> str:
    """Return one outcome-aware classification or reject unsupported contradictions."""
    if retrieval_status not in {"success", "degraded", "failed"}:
        raise ValueError(f"unsupported retrieval status: {retrieval_status!r}")
    if final_outcome not in FINAL_OUTCOMES:
        raise ValueError(f"unsupported final outcome: {final_outcome!r}")
    if retrieval_status == "failed":
        if final_outcome != "failed" or usable_paper_count != 0 or extraction:
            raise ValueError("failed retrieval evidence is contradictory")
        return "retrieval_failure"
    authoritative_provider_failure = _has_authoritative_provider_failure(provider_diagnostics)
    if final_outcome == "success" and authoritative_provider_failure:
        raise ValueError("successful outcome contradicts provider failure")
    if usable_paper_count < 2:
        return "insufficient_evidence"
    if any(item["status"] != "success" for item in extraction):
        return "extraction_degradation"
    repair = synthesis["repair"]
    citation = synthesis["citation_validation"]
    if repair["attempted"] and repair["validation_outcome"] != "passed":
        if final_outcome == "success":
            raise ValueError("successful outcome contradicts repair failure")
        return "repair_failure"
    if citation["status"] == "invalid":
        return "citation_contract_failure"
    if synthesis["validation_failures"] or not synthesis["contract_compliant"]:
        return "synthesis_validation_failure"
    if authoritative_provider_failure:
        return "provider_failure"
    if retrieval_status != "success":
        raise ValueError("unsupported degraded retrieval outcome evidence")
    if final_outcome != "success":
        raise ValueError("unsupported non-success outcome evidence")
    if not synthesis["contract_compliant"] or citation["status"] != "validated":
        raise ValueError("successful classification requires validated synthesis and citations")
    if repair["attempted"]:
        return "successful_synthesis_after_repair"
    return "successful_normal_synthesis"


_EVIDENCE_FIELDS = frozenset(
    {
        "schema_version",
        "record_id",
        "manifest_id",
        "selected_paper_ids",
        "request_id",
        "logical_run_key",
        "run_id",
        "corpus_id",
        "index_id",
        "topic",
        "dimension",
        "retrieval_status",
        "retrieval_snapshot",
        "retrieved_paper_count",
        "usable_paper_count",
        "extraction",
        "extraction_fallback_reasons",
        "warnings",
        "synthesis",
        "provider_diagnostics",
        "final_outcome",
        "retrospective_classification",
        "usage",
        "artifact_references",
    }
)


def _evidence_identity(value: Mapping[str, Any]) -> dict[str, JSONValue]:
    return {
        "identity_type": "dimension_evaluation_evidence",
        "identity_version": IDENTITY_VERSION,
        **{key: value[key] for key in sorted(_EVIDENCE_FIELDS - {"record_id"})},
    }


@dataclass(frozen=True)
class DimensionEvidenceRecord:
    """Portable per-dimension evidence sufficient for later classification."""

    schema_version: int
    record_id: str
    manifest_id: str
    selected_paper_ids: tuple[str, ...]
    request_id: str
    logical_run_key: str
    run_id: str
    corpus_id: str
    index_id: str
    topic: str
    dimension: str
    retrieval_status: str
    retrieval_snapshot: tuple[dict[str, JSONValue], ...]
    retrieved_paper_count: int
    usable_paper_count: int
    extraction: tuple[dict[str, JSONValue], ...]
    extraction_fallback_reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    synthesis: dict[str, JSONValue]
    provider_diagnostics: tuple[dict[str, JSONValue], ...]
    final_outcome: str
    retrospective_classification: str
    usage: UsageRecord
    artifact_references: tuple[dict[str, JSONValue], ...]

    SCHEMA_VERSION: ClassVar[int] = DIMENSION_EVIDENCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError(f"evidence schema_version must be {self.SCHEMA_VERSION}")
        object.__setattr__(self, "manifest_id", require_sha256(self.manifest_id, "manifest_id"))
        selected_paper_ids = tuple(_string_list(self.selected_paper_ids, "selected_paper_ids"))
        if not selected_paper_ids:
            raise ValueError("selected_paper_ids must not be empty")
        object.__setattr__(self, "request_id", require_sha256(self.request_id, "request_id"))
        object.__setattr__(
            self, "logical_run_key", require_sha256(self.logical_run_key, "logical_run_key")
        )
        object.__setattr__(self, "run_id", require_non_empty(self.run_id, "run_id"))
        object.__setattr__(self, "corpus_id", require_sha256(self.corpus_id, "corpus_id"))
        object.__setattr__(self, "index_id", require_sha256(self.index_id, "index_id"))
        object.__setattr__(self, "topic", require_non_empty(self.topic, "topic"))
        if self.dimension not in CANONICAL_DIMENSIONS:
            raise ValueError(f"unsupported canonical dimension: {self.dimension!r}")
        retrieval_status = require_non_empty(self.retrieval_status, "retrieval_status")
        if retrieval_status not in {"success", "degraded", "failed"}:
            raise ValueError(f"unsupported retrieval status: {retrieval_status!r}")
        snapshot = tuple(
            sorted(
                (
                    _retrieval_item(item, f"retrieval_snapshot[{index}]")
                    for index, item in enumerate(self.retrieval_snapshot)
                ),
                key=lambda item: (int(item["rank"]), str(item["retrieval_ref"])),
            )
        )
        retrieved = require_plain_int(self.retrieved_paper_count, "retrieved_paper_count")
        usable = require_plain_int(self.usable_paper_count, "usable_paper_count")
        snapshot_papers = {str(item["paper_id"]) for item in snapshot}
        snapshot_refs = {str(item["retrieval_ref"]) for item in snapshot}
        snapshot_ranks = {int(item["rank"]) for item in snapshot}
        if len(snapshot_refs) != len(snapshot) or len(snapshot_ranks) != len(snapshot):
            raise ValueError("retrieval snapshot references and ranks must be unique")
        if retrieved != len(snapshot_papers) or usable > retrieved:
            raise ValueError("retrieved/usable paper counts are inconsistent with the snapshot")
        if not snapshot_papers.issubset(set(selected_paper_ids)):
            raise ValueError("retrieval snapshot paper is not selected by manifest")
        if retrieval_status == "failed" and (
            self.final_outcome != "failed" or retrieved != 0 or usable != 0 or snapshot
        ):
            raise ValueError("failed retrieval evidence is contradictory")
        extraction = tuple(
            sorted(
                (
                    _extraction_item(item, f"extraction[{index}]")
                    for index, item in enumerate(self.extraction)
                ),
                key=lambda item: str(item["paper_id"]),
            )
        )
        if len({str(item["paper_id"]) for item in extraction}) != len(extraction):
            raise ValueError("duplicate extraction paper records are forbidden")
        snapshot_by_ref = {str(item["retrieval_ref"]): item for item in snapshot}
        chunks_by_paper: dict[str, set[str]] = {}
        refs_by_paper: dict[str, set[str]] = {}
        for item in snapshot:
            paper_id = str(item["paper_id"])
            chunks_by_paper.setdefault(paper_id, set()).add(str(item["chunk_id"]))
            refs_by_paper.setdefault(paper_id, set()).add(str(item["retrieval_ref"]))
        extraction_papers = {str(item["paper_id"]) for item in extraction}
        for item in extraction:
            paper_id = str(item["paper_id"])
            if paper_id not in snapshot_papers:
                raise ValueError("extraction paper is absent from retrieval snapshot")
            item_refs = [str(value) for value in item["retrieval_refs"]]
            item_chunks = [str(value) for value in item["source_chunk_ids"]]
            if extraction_is_usable(item) and (not item_refs or not item_chunks):
                raise ValueError("usable extraction requires evidence bindings")
            for retrieval_ref in item_refs:
                snapshot_item = snapshot_by_ref.get(retrieval_ref)
                if snapshot_item is None:
                    raise ValueError("unknown extraction retrieval reference")
                if snapshot_item["paper_id"] != paper_id:
                    raise ValueError("retrieval reference belongs to a different paper")
            if not set(item_refs).issubset(refs_by_paper[paper_id]):
                raise ValueError("extraction retrieval references do not match their paper")
            for chunk_id in item_chunks:
                if chunk_id not in chunks_by_paper[paper_id]:
                    raise ValueError("source chunk was not retrieved for extraction paper")
        if extraction_papers != snapshot_papers:
            raise ValueError("every retrieved paper requires one extraction record")
        actual_usable = sum(extraction_is_usable(item) for item in extraction)
        if usable != actual_usable:
            raise ValueError("usable_paper_count does not match extraction statuses")
        synthesis = _synthesis(self.synthesis)
        diagnostics = tuple(
            _provider_diagnostic(item, f"provider_diagnostics[{index}]")
            for index, item in enumerate(self.provider_diagnostics)
        )
        if self.final_outcome not in FINAL_OUTCOMES:
            raise ValueError(f"unsupported final outcome: {self.final_outcome!r}")
        cited_paper_ids = set(synthesis["citation_validation"]["cited_paper_ids"])
        selected_paper_set = set(selected_paper_ids)
        unselected_citations = cited_paper_ids - selected_paper_set
        if unselected_citations:
            raise ValueError("citation paper is not selected by manifest")
        usable_paper_ids = {
            str(item["paper_id"]) for item in extraction if extraction_is_usable(item)
        }
        if synthesis["citation_validation"]["status"] == "validated":
            if not cited_paper_ids.issubset(usable_paper_ids):
                raise ValueError("validated citation paper is not usable")
        if self.final_outcome == "success" and (
            retrieval_status != "success"
            or usable < 2
            or synthesis["status"] != "success"
            or synthesis["contract_compliant"] is not True
            or synthesis["citation_validation"]["status"] != "validated"
        ):
            raise ValueError("successful outcome must satisfy evidence and synthesis contracts")
        expected_classification = classify_dimension(
            retrieval_status=retrieval_status,
            final_outcome=self.final_outcome,
            usable_paper_count=usable,
            extraction=extraction,
            synthesis=synthesis,
            provider_diagnostics=diagnostics,
        )
        if self.retrospective_classification != expected_classification:
            raise ValueError("retrospective classification does not match retained evidence")
        references = tuple(
            sorted(
                (
                    _artifact_reference(item, f"artifact_references[{index}]")
                    for index, item in enumerate(self.artifact_references)
                ),
                key=lambda item: (str(item["role"]), str(item["logical_reference"])),
            )
        )
        role_refs = {(item["role"], item["logical_reference"]) for item in references}
        if len(role_refs) != len(references):
            raise ValueError("duplicate artifact references are forbidden")
        object.__setattr__(self, "retrieval_status", retrieval_status)
        object.__setattr__(self, "selected_paper_ids", selected_paper_ids)
        object.__setattr__(self, "retrieval_snapshot", snapshot)
        object.__setattr__(self, "retrieved_paper_count", retrieved)
        object.__setattr__(self, "usable_paper_count", usable)
        object.__setattr__(self, "extraction", extraction)
        object.__setattr__(
            self,
            "extraction_fallback_reasons",
            tuple(
                _diagnostic_codes(self.extraction_fallback_reasons, "extraction_fallback_reasons")
            ),
        )
        object.__setattr__(self, "warnings", tuple(_diagnostic_codes(self.warnings, "warnings")))
        object.__setattr__(self, "synthesis", synthesis)
        object.__setattr__(self, "provider_diagnostics", diagnostics)
        object.__setattr__(self, "artifact_references", references)
        if not isinstance(self.usage, UsageRecord):
            raise TypeError("usage must be a UsageRecord")
        expected_record_id = identity_digest(_evidence_identity(self.to_dict()))
        if self.record_id != "0" * 64 and self.record_id != expected_record_id:
            raise ValueError("record_id does not match retained evidence")
        ensure_portable_json(self.to_dict(), "DimensionEvidenceRecord")

    @classmethod
    def create(cls, *, manifest: EvaluationManifest, **values: Any) -> DimensionEvidenceRecord:
        if not isinstance(manifest, EvaluationManifest):
            raise TypeError("manifest must be an EvaluationManifest")
        if values.get("corpus_id") != manifest.corpus["corpus_id"]:
            raise ValueError("record corpus_id does not match manifest")
        if values.get("index_id") != manifest.index["index_id"]:
            raise ValueError("record index_id does not match manifest")
        if values.get("topic") != manifest.evaluation_case["topic"]:
            raise ValueError("record topic does not match manifest")
        if values.get("dimension") not in manifest.dimensions:
            raise ValueError("record dimension is not selected by manifest")
        manifest_paper_ids = tuple(
            sorted(str(paper["paper_id"]) for paper in manifest.selected_papers)
        )
        supplied_paper_ids = values.get("selected_paper_ids")
        if (
            supplied_paper_ids is not None
            and tuple(sorted(supplied_paper_ids)) != manifest_paper_ids
        ):
            raise ValueError("record selected_paper_ids do not match manifest")
        values["selected_paper_ids"] = manifest_paper_ids
        expected_classification = classify_dimension(
            retrieval_status=values.get("retrieval_status"),
            final_outcome=values.get("final_outcome"),
            usable_paper_count=values.get("usable_paper_count"),
            extraction=values.get("extraction"),
            synthesis=values.get("synthesis"),
            provider_diagnostics=values.get("provider_diagnostics"),
        )
        supplied_classification = values.get("retrospective_classification")
        values["retrospective_classification"] = expected_classification
        raw: dict[str, Any] = {
            "schema_version": cls.SCHEMA_VERSION,
            "record_id": "0" * 64,
            "manifest_id": manifest.manifest_id,
            **values,
        }
        candidate = cls.from_dict(raw, verify_record_id=False)
        if supplied_classification not in {None, expected_classification}:
            raise ValueError("supplied retrospective classification is inconsistent")
        normalized = candidate.to_dict()
        normalized["record_id"] = identity_digest(_evidence_identity(normalized))
        return cls.from_dict(normalized)

    @classmethod
    def from_analysis_run(
        cls,
        *,
        manifest: EvaluationManifest,
        run: AnalysisRun,
        usage: UsageRecord,
        retrieval_status: str,
        retrieval_snapshot: Sequence[Mapping[str, Any]],
        retrieved_paper_count: int,
        usable_paper_count: int,
        extraction: Sequence[Mapping[str, Any]],
        extraction_fallback_reasons: Sequence[str],
        warnings: Sequence[str],
        synthesis: Mapping[str, Any],
        provider_diagnostics: Sequence[Mapping[str, Any]],
        final_outcome: str,
        artifact_references: Sequence[Mapping[str, Any]],
    ) -> DimensionEvidenceRecord:
        """Bind an accepted portable AnalysisRun to a sanitized diagnostic projection."""
        if not isinstance(run, AnalysisRun):
            raise TypeError("run must be an AnalysisRun")
        if run.software_commit != manifest.software_commit:
            raise ValueError("analysis run software commit does not match manifest")
        if run.corpus_id != manifest.corpus["corpus_id"]:
            raise ValueError("analysis run corpus_id does not match manifest")
        if run.index_id != manifest.index["index_id"]:
            raise ValueError("analysis run index_id does not match manifest")
        if run.request.topic != manifest.evaluation_case["topic"]:
            raise ValueError("analysis run topic does not match manifest")
        if run.request.dimension not in manifest.dimensions:
            raise ValueError("analysis run dimension is not selected by manifest")
        request_policies = {
            "retrieval": run.request.retrieval_policy_version,
            "extraction": run.request.extraction_policy_version,
            "synthesis": run.request.synthesis_policy_version,
        }
        if request_policies != manifest.policy_versions:
            raise ValueError("analysis run policy versions do not match manifest")
        if run.haiku_model != manifest.models["extraction"]:
            raise ValueError("analysis run extraction model does not match manifest")
        if run.sonnet_model != manifest.models["synthesis"]:
            raise ValueError("analysis run synthesis model does not match manifest")
        if run.sonnet_model != manifest.models["repair"]:
            raise ValueError("analysis run repair model does not match manifest")
        if run.prompt_hashes != manifest.prompt_hashes:
            raise ValueError("analysis run prompt hashes do not match manifest")
        if run.client_policy_id != manifest.client_policy["policy_id"]:
            raise ValueError("analysis run client policy does not match manifest")
        authoritative_outcome = run.sprint2_result["status"]
        if final_outcome != authoritative_outcome:
            raise ValueError("final outcome does not match authoritative run status")
        classification = classify_dimension(
            retrieval_status=retrieval_status,
            final_outcome=final_outcome,
            usable_paper_count=usable_paper_count,
            extraction=extraction,
            synthesis=synthesis,
            provider_diagnostics=provider_diagnostics,
        )
        return cls.create(
            manifest=manifest,
            request_id=run.request.request_id,
            logical_run_key=run.logical_run_key,
            run_id=run.run_id,
            corpus_id=run.corpus_id,
            index_id=run.index_id,
            topic=run.request.topic,
            dimension=run.request.dimension,
            retrieval_status=retrieval_status,
            retrieval_snapshot=list(retrieval_snapshot),
            retrieved_paper_count=retrieved_paper_count,
            usable_paper_count=usable_paper_count,
            extraction=list(extraction),
            extraction_fallback_reasons=list(extraction_fallback_reasons),
            warnings=list(warnings),
            synthesis=dict(synthesis),
            provider_diagnostics=list(provider_diagnostics),
            final_outcome=final_outcome,
            retrospective_classification=classification,
            usage=usage.to_dict(),
            artifact_references=list(artifact_references),
        )

    def validate_manifest(self, manifest: EvaluationManifest) -> None:
        if self.manifest_id != manifest.manifest_id:
            raise ValueError("record manifest_id does not match evaluation manifest")
        if self.corpus_id != manifest.corpus["corpus_id"]:
            raise ValueError("record corpus_id does not match evaluation manifest")
        if self.index_id != manifest.index["index_id"]:
            raise ValueError("record index_id does not match evaluation manifest")
        manifest_paper_ids = tuple(
            sorted(str(paper["paper_id"]) for paper in manifest.selected_papers)
        )
        if self.selected_paper_ids != manifest_paper_ids:
            raise ValueError("record selected_paper_ids do not match evaluation manifest")
        if (
            self.topic != manifest.evaluation_case["topic"]
            or self.dimension not in manifest.dimensions
        ):
            raise ValueError("record topic/dimension does not match evaluation manifest")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "record_id": self.record_id,
            "manifest_id": self.manifest_id,
            "selected_paper_ids": list(self.selected_paper_ids),
            "request_id": self.request_id,
            "logical_run_key": self.logical_run_key,
            "run_id": self.run_id,
            "corpus_id": self.corpus_id,
            "index_id": self.index_id,
            "topic": self.topic,
            "dimension": self.dimension,
            "retrieval_status": self.retrieval_status,
            "retrieval_snapshot": [dict(item) for item in self.retrieval_snapshot],
            "retrieved_paper_count": self.retrieved_paper_count,
            "usable_paper_count": self.usable_paper_count,
            "extraction": [dict(item) for item in self.extraction],
            "extraction_fallback_reasons": list(self.extraction_fallback_reasons),
            "warnings": list(self.warnings),
            "synthesis": dict(self.synthesis),
            "provider_diagnostics": [dict(item) for item in self.provider_diagnostics],
            "final_outcome": self.final_outcome,
            "retrospective_classification": self.retrospective_classification,
            "usage": self.usage.to_dict(),
            "artifact_references": [dict(item) for item in self.artifact_references],
        }

    def canonical_bytes(self) -> bytes:
        return canonical_evaluation_bytes(self.to_dict())

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
        *,
        verify_record_id: bool = True,
    ) -> DimensionEvidenceRecord:
        _exact_fields(value, _EVIDENCE_FIELDS, "DimensionEvidenceRecord")
        for name in (
            "retrieval_snapshot",
            "selected_paper_ids",
            "extraction",
            "extraction_fallback_reasons",
            "warnings",
            "provider_diagnostics",
            "artifact_references",
        ):
            if not isinstance(value[name], list | tuple):
                raise ValueError(f"{name} must be a list")
        if not isinstance(value["synthesis"], Mapping) or not isinstance(value["usage"], Mapping):
            raise ValueError("synthesis and usage must be objects")
        if verify_record_id:
            record_id = value["record_id"]
        else:
            record_id = "0" * 64
        instance = cls(
            schema_version=value["schema_version"],
            record_id=record_id,
            manifest_id=value["manifest_id"],
            selected_paper_ids=tuple(value["selected_paper_ids"]),
            request_id=value["request_id"],
            logical_run_key=value["logical_run_key"],
            run_id=value["run_id"],
            corpus_id=value["corpus_id"],
            index_id=value["index_id"],
            topic=value["topic"],
            dimension=value["dimension"],
            retrieval_status=value["retrieval_status"],
            retrieval_snapshot=tuple(value["retrieval_snapshot"]),
            retrieved_paper_count=value["retrieved_paper_count"],
            usable_paper_count=value["usable_paper_count"],
            extraction=tuple(value["extraction"]),
            extraction_fallback_reasons=tuple(value["extraction_fallback_reasons"]),
            warnings=tuple(value["warnings"]),
            synthesis=dict(value["synthesis"]),
            provider_diagnostics=tuple(value["provider_diagnostics"]),
            final_outcome=value["final_outcome"],
            retrospective_classification=value["retrospective_classification"],
            usage=UsageRecord.from_dict(value["usage"]),
            artifact_references=tuple(value["artifact_references"]),
        )
        if verify_record_id and instance.record_id == "0" * 64:
            raise ValueError("record_id must contain the retained evidence identity")
        return instance

    @classmethod
    def from_json(cls, data: bytes | str) -> DimensionEvidenceRecord:
        value = load_strict_json_object(data)
        record = cls.from_dict(value)
        supplied = data.encode("utf-8") if isinstance(data, str) else data
        if record.canonical_bytes() != supplied:
            raise ValueError("dimension evidence must use canonical JSON bytes")
        return record


__all__ = [
    "DIMENSION_EVIDENCE_SCHEMA_VERSION",
    "FINAL_OUTCOMES",
    "PRICING_POLICY_SCHEMA_VERSION",
    "PROVIDER_CATEGORIES",
    "PricingPolicy",
    "RETROSPECTIVE_CLASSIFICATIONS",
    "USAGE_RECORD_SCHEMA_VERSION",
    "USAGE_STATUSES",
    "DimensionEvidenceRecord",
    "UsageRecord",
    "classify_dimension",
    "extraction_is_usable",
]
