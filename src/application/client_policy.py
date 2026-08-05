"""Explicit Anthropic client construction, request accounting, and safe usage capture."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Callable, Literal, Mapping

from .errors import (
    ApplicationErrorRecord,
    ClientConfigurationError,
    ErrorStage,
    ProviderCallError,
    translate_provider_error,
)
from .models import IDENTITY_VERSION, identity_digest

ClientMode = Literal["evaluation", "interactive"]
CLIENT_UNSET = object()
_PORTABLE_USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


@dataclass(frozen=True, slots=True)
class ClientPolicy:
    """Secret-free model-client configuration with normative identity."""

    mode: ClientMode
    timeout_seconds: str
    max_transport_retries: int
    repair_attempt_limit: int

    def __post_init__(self) -> None:
        if type(self.mode) is not str or self.mode not in {"evaluation", "interactive"}:
            raise ValueError("mode must be 'evaluation' or 'interactive'")
        if type(self.timeout_seconds) is not str or self.timeout_seconds != "60":
            raise ValueError("the normative client timeout is 60 seconds")
        if type(self.max_transport_retries) is not int:
            raise ValueError("max_transport_retries must be an integer")
        expected_retries = 0 if self.mode == "evaluation" else 1
        if self.max_transport_retries != expected_retries:
            raise ValueError(f"{self.mode} mode requires max_transport_retries={expected_retries}")
        if type(self.repair_attempt_limit) is not int:
            raise ValueError("repair_attempt_limit must be an integer")
        if self.repair_attempt_limit != 1:
            raise ValueError("repair_attempt_limit must be 1")

    def identity_fields(self) -> dict[str, str | int]:
        return {
            "identity_type": "client_policy",
            "identity_version": IDENTITY_VERSION,
            "timeout_seconds": self.timeout_seconds,
            "max_transport_retries": self.max_transport_retries,
            "repair_attempt_limit": self.repair_attempt_limit,
            "mode": self.mode,
        }

    @property
    def policy_id(self) -> str:
        return identity_digest(self.identity_fields())

    @property
    def timeout_value(self) -> float:
        return float(Decimal(self.timeout_seconds))

    def to_dict(self) -> dict[str, str | int]:
        return {
            "policy_id": self.policy_id,
            "mode": self.mode,
            "timeout_seconds": self.timeout_seconds,
            "max_transport_retries": self.max_transport_retries,
            "repair_attempt_limit": self.repair_attempt_limit,
        }


EVALUATION_CLIENT_POLICY = ClientPolicy(
    mode="evaluation",
    timeout_seconds="60",
    max_transport_retries=0,
    repair_attempt_limit=1,
)
INTERACTIVE_CLIENT_POLICY = ClientPolicy(
    mode="interactive",
    timeout_seconds="60",
    max_transport_retries=1,
    repair_attempt_limit=1,
)


@dataclass(frozen=True, slots=True)
class ClientContext:
    """Runtime-only resolved client or safe construction failure."""

    policy: ClientPolicy
    client: Any | None = field(repr=False, compare=False)
    error: ApplicationErrorRecord | None = None
    error_diagnostic: dict[str, Any] | None = None
    source_type: str | None = None

    def __post_init__(self) -> None:
        if (self.client is None) == (self.error is None):
            raise ValueError("ClientContext must contain exactly one of client or error")


@dataclass(frozen=True, slots=True)
class ModelCallResult:
    """Runtime response paired with portable request diagnostics."""

    response: Any = field(repr=False, compare=False)
    diagnostic: dict[str, Any]


def build_anthropic_client(
    policy: ClientPolicy,
    *,
    api_key: str | None = None,
    client_factory: Callable[..., Any] | None = None,
) -> Any:
    """Construct one policy-configured client without retaining its secret."""
    if not isinstance(policy, ClientPolicy):
        raise TypeError("policy must be a ClientPolicy")
    resolved_key = api_key if api_key is not None else os.getenv("ANTHROPIC_API_KEY")
    if not isinstance(resolved_key, str) or not resolved_key.strip():
        raise ClientConfigurationError("Anthropic API key is not configured")

    if client_factory is None:
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError("anthropic is required for model-backed analysis") from exc
        client_factory = anthropic.Anthropic

    return client_factory(
        api_key=resolved_key,
        timeout=policy.timeout_value,
        max_retries=policy.max_transport_retries,
    )


def _diagnostic(
    *,
    policy: ClientPolicy,
    stage: ErrorStage,
    latency_ms: int,
    transport_attempts: int | None,
    usage: dict[str, int],
    provider_request_id: str | None = None,
    error: ApplicationErrorRecord | None = None,
) -> dict[str, Any]:
    transport_retries = None if transport_attempts is None else max(0, transport_attempts - 1)
    value: dict[str, Any] = {
        "stage": stage,
        "client_policy_id": policy.policy_id,
        "latency_ms": latency_ms,
        "transport_attempts": transport_attempts,
        "transport_retries": transport_retries,
        "usage": dict(usage),
    }
    if provider_request_id is not None:
        value["provider_request_id"] = provider_request_id
    if error is not None:
        value["error"] = error.to_dict()
    return value


def resolve_client(
    policy: ClientPolicy,
    *,
    client: Any = CLIENT_UNSET,
    api_key: str | None = None,
    client_factory: Callable[..., Any] | None = None,
) -> ClientContext:
    """Use an injected client unchanged, or construct exactly one configured client."""
    if client is not CLIENT_UNSET:
        return ClientContext(policy=policy, client=client)

    started = time.monotonic()
    try:
        resolved = build_anthropic_client(
            policy,
            api_key=api_key,
            client_factory=client_factory,
        )
    except Exception as exc:
        record = translate_provider_error(
            exc,
            stage="client",
            transport_attempts=0,
            max_transport_retries=policy.max_transport_retries,
        )
        if record is None:
            raise
        latency_ms = max(0, round((time.monotonic() - started) * 1000))
        return ClientContext(
            policy=policy,
            client=None,
            error=record,
            error_diagnostic=_diagnostic(
                policy=policy,
                stage="client",
                latency_ms=latency_ms,
                transport_attempts=0,
                usage={},
                error=record,
            ),
            source_type=type(exc).__name__,
        )
    return ClientContext(policy=policy, client=resolved)


def client_error_context(
    policy: ClientPolicy,
    exc: Exception,
    *,
    latency_ms: int,
) -> ClientContext:
    """Build a safe runtime context for a supported construction failure."""
    record = translate_provider_error(
        exc,
        stage="client",
        transport_attempts=0,
        max_transport_retries=policy.max_transport_retries,
    )
    if record is None:
        raise exc
    return ClientContext(
        policy=policy,
        client=None,
        error=record,
        error_diagnostic=_diagnostic(
            policy=policy,
            stage="client",
            latency_ms=latency_ms,
            transport_attempts=0,
            usage={},
            error=record,
        ),
        source_type=type(exc).__name__,
    )


def _timeout_values(timeout: Any) -> list[float]:
    if type(timeout) in {int, float}:
        return [float(timeout)]

    values: list[float] = []
    configured_components = 0
    for name in ("connect", "read", "write", "pool"):
        if not hasattr(timeout, name):
            continue
        configured_components += 1
        value = getattr(timeout, name)
        if value is None:
            raise ClientConfigurationError(
                f"injected client timeout component {name} is explicitly unbounded"
            )
        if type(value) not in {int, float}:
            raise ClientConfigurationError(
                f"injected client timeout component {name} must be numeric"
            )
        values.append(float(value))
    if configured_components == 0:
        raise ClientConfigurationError("injected client timeout configuration is unsupported")
    return values


def validate_client_configuration(client: Any, policy: ClientPolicy) -> None:
    """Reject observable policy drift before a provider request."""
    messages = getattr(client, "messages", None)
    create = getattr(messages, "create", None)
    raw_create = getattr(getattr(messages, "with_raw_response", None), "create", None)
    if not callable(create) and not callable(raw_create):
        raise TypeError("client must expose messages.create")

    configured_retries = getattr(client, "max_retries", None)
    if configured_retries is not None:
        if type(configured_retries) is not int:
            raise ClientConfigurationError("injected client retry policy must be an integer")
        if configured_retries != policy.max_transport_retries:
            raise ClientConfigurationError("injected client retry policy does not match")

    configured_timeout = getattr(client, "timeout", None)
    if configured_timeout is not None:
        timeout_values = _timeout_values(configured_timeout)
        if any(value != policy.timeout_value for value in timeout_values):
            raise ClientConfigurationError("injected client timeout policy does not match")


def _portable_usage(response: Any) -> dict[str, int]:
    usage = (
        response.get("usage") if isinstance(response, Mapping) else getattr(response, "usage", None)
    )
    if usage is None:
        return {}

    captured: dict[str, int] = {}
    for field_name in _PORTABLE_USAGE_FIELDS:
        value = (
            usage.get(field_name)
            if isinstance(usage, Mapping)
            else getattr(usage, field_name, None)
        )
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            continue
        captured[field_name] = value
    return captured


def _exception_transport_attempts(exc: Exception) -> int | None:
    request = getattr(exc, "request", None)
    headers = getattr(request, "headers", None)
    if headers is None:
        return None
    value = headers.get("x-stainless-retry-count")
    try:
        retries_taken = int(value)
    except (TypeError, ValueError):
        return None
    if retries_taken < 0:
        return None
    return retries_taken + 1


def call_messages(
    client: Any,
    policy: ClientPolicy,
    *,
    stage: ErrorStage,
    **request: Any,
) -> ModelCallResult:
    """Make one semantic model request while leaving SDK transport retries bounded."""
    started = time.monotonic()
    try:
        validate_client_configuration(client, policy)
        messages = client.messages
        raw_create = getattr(getattr(messages, "with_raw_response", None), "create", None)
        if callable(raw_create):
            raw_response = raw_create(**request)
            response = raw_response.parse()
            retries_taken = getattr(raw_response, "retries_taken", None)
            transport_attempts = (
                retries_taken + 1
                if isinstance(retries_taken, int)
                and not isinstance(retries_taken, bool)
                and retries_taken >= 0
                else None
            )
            provider_request_id = getattr(raw_response, "request_id", None)
            if not isinstance(provider_request_id, str) or not provider_request_id.strip():
                provider_request_id = None
        else:
            response = messages.create(**request)
            transport_attempts = None
            provider_request_id = getattr(response, "_request_id", None)
            if not isinstance(provider_request_id, str) or not provider_request_id.strip():
                provider_request_id = None
    except Exception as exc:
        latency_ms = max(0, round((time.monotonic() - started) * 1000))
        transport_attempts = (
            0 if isinstance(exc, ClientConfigurationError) else _exception_transport_attempts(exc)
        )
        record = translate_provider_error(
            exc,
            stage=stage,
            transport_attempts=transport_attempts,
            max_transport_retries=policy.max_transport_retries,
        )
        if record is None:
            raise
        diagnostic = _diagnostic(
            policy=policy,
            stage=stage,
            latency_ms=latency_ms,
            transport_attempts=transport_attempts,
            usage={},
            provider_request_id=record.provider_request_id,
            error=record,
        )
        raise ProviderCallError(
            record,
            diagnostic,
            source_type=type(exc).__name__,
        ) from None

    latency_ms = max(0, round((time.monotonic() - started) * 1000))
    return ModelCallResult(
        response=response,
        diagnostic=_diagnostic(
            policy=policy,
            stage=stage,
            latency_ms=latency_ms,
            transport_attempts=transport_attempts,
            usage=_portable_usage(response),
            provider_request_id=provider_request_id,
        ),
    )


__all__ = [
    "CLIENT_UNSET",
    "ClientContext",
    "ClientMode",
    "ClientPolicy",
    "EVALUATION_CLIENT_POLICY",
    "INTERACTIVE_CLIENT_POLICY",
    "ModelCallResult",
    "build_anthropic_client",
    "call_messages",
    "client_error_context",
    "resolve_client",
    "validate_client_configuration",
]
