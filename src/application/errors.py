"""Stable, secret-safe application errors for model-provider boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

ErrorStage = Literal["client", "extraction", "synthesis", "repair"]
ErrorCategory = Literal[
    "authentication",
    "authorization",
    "configuration",
    "provider_request",
    "provider_response",
    "provider_server",
    "provider_unknown",
    "rate_limit",
    "timeout",
    "transport",
]


class ClientConfigurationError(RuntimeError):
    """Raised when a model client cannot satisfy the selected client policy."""


@dataclass(frozen=True, slots=True)
class ApplicationErrorRecord:
    """Portable error metadata that excludes raw exceptions and request payloads."""

    stage: ErrorStage
    category: ErrorCategory
    code: str
    retry_safe: bool
    terminal: bool
    user_action: str
    retry_exhausted: bool | None = None
    provider_status_code: int | None = None
    provider_request_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("code", "user_action"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.provider_status_code is not None and (
            isinstance(self.provider_status_code, bool)
            or not isinstance(self.provider_status_code, int)
            or self.provider_status_code < 100
            or self.provider_status_code > 599
        ):
            raise ValueError("provider_status_code must be an HTTP status code or null")
        if self.provider_request_id is not None and (
            not isinstance(self.provider_request_id, str) or not self.provider_request_id.strip()
        ):
            raise ValueError("provider_request_id must be a non-empty string or null")

    def to_dict(self) -> dict[str, str | int | bool | None]:
        """Return a JSON-safe record with a stable field set."""
        return {
            "stage": self.stage,
            "category": self.category,
            "code": self.code,
            "retry_safe": self.retry_safe,
            "terminal": self.terminal,
            "retry_exhausted": self.retry_exhausted,
            "user_action": self.user_action,
            "provider_status_code": self.provider_status_code,
            "provider_request_id": self.provider_request_id,
        }


class ProviderCallError(RuntimeError):
    """Safe runtime wrapper for a translated provider failure."""

    def __init__(
        self,
        record: ApplicationErrorRecord,
        diagnostic: dict[str, Any],
        *,
        source_type: str,
    ) -> None:
        self.record = record
        self.diagnostic = diagnostic
        self.source_type = source_type
        super().__init__(f"{record.stage}:{record.code}")


def _provider_details(exc: Exception) -> tuple[int | None, str | None]:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, bool) or not isinstance(status_code, int):
        status_code = None
    request_id = getattr(exc, "request_id", None)
    if not isinstance(request_id, str) or not request_id.strip():
        request_id = None
    return status_code, request_id


def _retry_exhausted(
    *,
    retry_safe: bool,
    transport_attempts: int | None,
    max_transport_retries: int | None,
) -> bool | None:
    if not retry_safe:
        return False
    if transport_attempts is None or max_transport_retries is None:
        return None
    return transport_attempts >= max_transport_retries + 1


def _record(
    *,
    stage: ErrorStage,
    category: ErrorCategory,
    code: str,
    retry_safe: bool,
    user_action: str,
    exc: Exception,
    transport_attempts: int | None,
    max_transport_retries: int | None,
) -> ApplicationErrorRecord:
    status_code, request_id = _provider_details(exc)
    return ApplicationErrorRecord(
        stage=stage,
        category=category,
        code=code,
        retry_safe=retry_safe,
        terminal=True,
        retry_exhausted=_retry_exhausted(
            retry_safe=retry_safe,
            transport_attempts=transport_attempts,
            max_transport_retries=max_transport_retries,
        ),
        user_action=user_action,
        provider_status_code=status_code,
        provider_request_id=request_id,
    )


def translate_provider_error(
    exc: Exception,
    *,
    stage: ErrorStage,
    transport_attempts: int | None = None,
    max_transport_retries: int | None = None,
) -> ApplicationErrorRecord | None:
    """Translate typed SDK/provider failures without inspecting exception messages."""
    if isinstance(exc, ClientConfigurationError):
        return _record(
            stage=stage,
            category="configuration",
            code="client_configuration_invalid",
            retry_safe=False,
            user_action="Configure a valid Anthropic client and API key, then retry.",
            exc=exc,
            transport_attempts=transport_attempts,
            max_transport_retries=max_transport_retries,
        )

    try:
        import anthropic
    except ImportError:
        anthropic = None  # type: ignore[assignment]

    if anthropic is not None:
        if isinstance(exc, anthropic.AuthenticationError):
            return _record(
                stage=stage,
                category="authentication",
                code="provider_authentication_failed",
                retry_safe=False,
                user_action="Check the Anthropic API key and retry.",
                exc=exc,
                transport_attempts=transport_attempts,
                max_transport_retries=max_transport_retries,
            )
        if isinstance(exc, anthropic.PermissionDeniedError):
            return _record(
                stage=stage,
                category="authorization",
                code="provider_permission_denied",
                retry_safe=False,
                user_action="Use credentials authorized for the requested model.",
                exc=exc,
                transport_attempts=transport_attempts,
                max_transport_retries=max_transport_retries,
            )
        if isinstance(exc, anthropic.RateLimitError):
            return _record(
                stage=stage,
                category="rate_limit",
                code="provider_rate_limited",
                retry_safe=True,
                user_action="Wait for provider capacity or quota, then retry.",
                exc=exc,
                transport_attempts=transport_attempts,
                max_transport_retries=max_transport_retries,
            )
        if isinstance(exc, anthropic.APITimeoutError):
            return _record(
                stage=stage,
                category="timeout",
                code="provider_timeout",
                retry_safe=True,
                user_action="Retry when the provider connection is stable.",
                exc=exc,
                transport_attempts=transport_attempts,
                max_transport_retries=max_transport_retries,
            )
        overloaded_error = getattr(anthropic, "OverloadedError", None)
        status_code, _ = _provider_details(exc)
        if (
            overloaded_error is not None
            and isinstance(exc, overloaded_error)
            or isinstance(exc, anthropic.APIStatusError)
            and status_code == 529
        ):
            return _record(
                stage=stage,
                category="provider_server",
                code="provider_overloaded",
                retry_safe=True,
                user_action="Wait for provider capacity, then retry.",
                exc=exc,
                transport_attempts=transport_attempts,
                max_transport_retries=max_transport_retries,
            )
        if isinstance(exc, anthropic.InternalServerError):
            return _record(
                stage=stage,
                category="provider_server",
                code="provider_server_error",
                retry_safe=True,
                user_action="Retry after the provider service recovers.",
                exc=exc,
                transport_attempts=transport_attempts,
                max_transport_retries=max_transport_retries,
            )
        if isinstance(exc, anthropic.APIConnectionError):
            return _record(
                stage=stage,
                category="transport",
                code="transport_unavailable",
                retry_safe=True,
                user_action="Check network connectivity and retry.",
                exc=exc,
                transport_attempts=transport_attempts,
                max_transport_retries=max_transport_retries,
            )
        if isinstance(exc, anthropic.APIResponseValidationError):
            return _record(
                stage=stage,
                category="provider_response",
                code="provider_response_invalid",
                retry_safe=False,
                user_action="Preserve the diagnostic and review SDK/provider compatibility.",
                exc=exc,
                transport_attempts=transport_attempts,
                max_transport_retries=max_transport_retries,
            )
        if isinstance(exc, anthropic.APIStatusError):
            return _record(
                stage=stage,
                category="provider_request",
                code="provider_request_rejected",
                retry_safe=False,
                user_action="Review the model request configuration before retrying.",
                exc=exc,
                transport_attempts=transport_attempts,
                max_transport_retries=max_transport_retries,
            )
        if isinstance(exc, anthropic.AnthropicError):
            return _record(
                stage=stage,
                category="provider_unknown",
                code="provider_unknown_error",
                retry_safe=False,
                user_action="Preserve the diagnostic and review the provider failure.",
                exc=exc,
                transport_attempts=transport_attempts,
                max_transport_retries=max_transport_retries,
            )

    return None


__all__ = [
    "ApplicationErrorRecord",
    "ClientConfigurationError",
    "ErrorCategory",
    "ErrorStage",
    "ProviderCallError",
    "translate_provider_error",
]
