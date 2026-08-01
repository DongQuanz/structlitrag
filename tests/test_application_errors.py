from __future__ import annotations

import json

import anthropic
import httpx
import pytest

from src.application.errors import ClientConfigurationError, translate_provider_error

SECRET = "sk-ant-" + "s" * 32
PROMPT = "private prompt payload that must never be serialized"


def _request(*, retry_count: int = 0) -> httpx.Request:
    return httpx.Request(
        "POST",
        "https://api.anthropic.test/v1/messages",
        headers={
            "authorization": f"Bearer {SECRET}",
            "x-stainless-retry-count": str(retry_count),
        },
        content=PROMPT.encode(),
    )


def _status_error(
    error_type: type[anthropic.APIStatusError],
    status_code: int,
    *,
    retry_count: int = 0,
) -> anthropic.APIStatusError:
    response = httpx.Response(
        status_code,
        request=_request(retry_count=retry_count),
        headers={"request-id": "req_safe_123"},
    )
    return error_type(
        f"provider failure containing {SECRET} and {PROMPT}",
        response=response,
        body={"error": {"message": PROMPT, "secret": SECRET}},
    )


def test_timeout_translation_preserves_retry_and_exhaustion_state() -> None:
    record = translate_provider_error(
        anthropic.APITimeoutError(_request(retry_count=1)),
        stage="synthesis",
        transport_attempts=2,
        max_transport_retries=1,
    )

    assert record is not None
    assert record.category == "timeout"
    assert record.code == "provider_timeout"
    assert record.retry_safe is True
    assert record.terminal is True
    assert record.retry_exhausted is True


def test_rate_limit_translation_is_typed_and_retry_safe() -> None:
    record = translate_provider_error(
        _status_error(anthropic.RateLimitError, 429, retry_count=1),
        stage="extraction",
        transport_attempts=2,
        max_transport_retries=1,
    )

    assert record is not None
    assert record.category == "rate_limit"
    assert record.code == "provider_rate_limited"
    assert record.retry_safe is True
    assert record.retry_exhausted is True
    assert record.provider_status_code == 429
    assert record.provider_request_id == "req_safe_123"


@pytest.mark.parametrize(
    ("error_type", "status_code", "expected_code"),
    [
        (anthropic.InternalServerError, 503, "provider_server_error"),
        (
            getattr(anthropic, "OverloadedError", anthropic.InternalServerError),
            529,
            "provider_overloaded",
        ),
    ],
)
def test_transient_provider_server_failures_remain_distinct(
    error_type: type[anthropic.APIStatusError],
    status_code: int,
    expected_code: str,
) -> None:
    record = translate_provider_error(
        _status_error(error_type, status_code),
        stage="synthesis",
        transport_attempts=1,
        max_transport_retries=0,
    )

    assert record is not None
    assert record.category == "provider_server"
    assert record.code == expected_code
    assert record.retry_safe is True


@pytest.mark.parametrize(
    ("exception", "expected_category", "expected_code"),
    [
        (
            _status_error(anthropic.AuthenticationError, 401),
            "authentication",
            "provider_authentication_failed",
        ),
        (
            ClientConfigurationError("configuration contains a secret that must not persist"),
            "configuration",
            "client_configuration_invalid",
        ),
    ],
)
def test_authentication_and_configuration_are_terminal_and_not_retry_safe(
    exception: Exception,
    expected_category: str,
    expected_code: str,
) -> None:
    record = translate_provider_error(
        exception,
        stage="client",
        transport_attempts=0,
        max_transport_retries=0,
    )

    assert record is not None
    assert record.category == expected_category
    assert record.code == expected_code
    assert record.retry_safe is False
    assert record.terminal is True
    assert record.retry_exhausted is False
    assert record.user_action


def test_unknown_sdk_failure_is_not_misclassified_as_transport() -> None:
    record = translate_provider_error(
        anthropic.AnthropicError("unknown provider failure"),
        stage="repair",
    )

    assert record is not None
    assert record.category == "provider_unknown"
    assert record.code == "provider_unknown_error"
    assert record.retry_safe is False


def test_local_programming_error_is_not_converted_to_provider_failure() -> None:
    assert translate_provider_error(ValueError("local contract bug"), stage="synthesis") is None


@pytest.mark.parametrize(
    "exception",
    [
        OSError("local operating-system failure"),
        FileNotFoundError("local file missing"),
        PermissionError("local file forbidden"),
        TimeoutError("untyped local timeout"),
    ],
)
def test_untyped_local_os_failures_are_not_converted_to_provider_transport(
    exception: OSError,
) -> None:
    assert translate_provider_error(exception, stage="synthesis") is None


def test_typed_sdk_connection_failure_remains_retry_safe_transport() -> None:
    record = translate_provider_error(
        anthropic.APIConnectionError(request=_request(retry_count=1)),
        stage="extraction",
        transport_attempts=2,
        max_transport_retries=1,
    )

    assert record is not None
    assert record.category == "transport"
    assert record.code == "transport_unavailable"
    assert record.retry_safe is True
    assert record.retry_exhausted is True


def test_error_serialization_excludes_secrets_headers_messages_and_prompts() -> None:
    exception = _status_error(anthropic.RateLimitError, 429, retry_count=1)
    record = translate_provider_error(
        exception,
        stage="synthesis",
        transport_attempts=2,
        max_transport_retries=1,
    )
    assert record is not None

    encoded = json.dumps(record.to_dict(), sort_keys=True)

    assert SECRET not in encoded
    assert PROMPT not in encoded
    assert "authorization" not in encoded.casefold()
    assert "body" not in encoded
    assert "message" not in encoded
    assert json.loads(encoded) == record.to_dict()
