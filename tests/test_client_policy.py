from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import pytest

from src.application.client_policy import (
    EVALUATION_CLIENT_POLICY,
    INTERACTIVE_CLIENT_POLICY,
    ClientContext,
    ClientPolicy,
    build_anthropic_client,
    call_messages,
    resolve_client,
)
from src.application.errors import ProviderCallError
from src.application.models import AnalysisRequest, identity_digest
from src.application.orchestrator import AnalysisWorkspace, analyze, analyze_all, run_dimension
from src.application.progress import ProgressEvent
from src.synthesis.synthesizer import extract_per_paper, synthesize_dimension

SECRET = "sk-ant-" + "x" * 32
CORPUS_ID = "a" * 64
INDEX_ID = "b" * 64

_VALID_SYNTHESIS = (
    "The summaries indicate that Attention for Vision centers its method on self-attention "
    "blocks that model patch-level representations, and it frames this mechanism as the "
    "core architectural basis for image understanding within the reported scope [Smith2020]. "
    "The Hierarchical Vision Models summary describes a method variant that organizes visual "
    "processing into layered stages, presenting hierarchy as the key design decision for "
    "balancing representation depth and efficient modeling behavior [Lee2021]. "
    "Read together, the evidence supports a focused methodological contrast between a "
    "single-stream attention-centric design and a staged hierarchical design, with both "
    "claims grounded directly in extracted paper summaries rather than external interpretation "
    "[Smith2020] [Lee2021]. "
    "This synthesis therefore stays bounded to explicit method evidence, compares only "
    "reported architectural intentions, and avoids uncited generalization or unsupported "
    "performance framing in the final paragraph-level conclusion while preserving alignment "
    "with each paper's stated mechanism, scope, and intended design rationale across the "
    "retrieved summaries [Smith2020] [Lee2021]."
)
_MALFORMED_SYNTHESIS = _VALID_SYNTHESIS.replace(
    "scope [Smith2020].",
    "scope [Smith2020] while retaining additional grounded wording.",
    1,
)
_USAGE_UNSET = object()
_CONFIG_UNSET = object()


@dataclass
class _TextBlock:
    text: str


def _message(text: str, usage: Any = _USAGE_UNSET) -> Any:
    response = SimpleNamespace(content=[_TextBlock(text)])
    if usage is not _USAGE_UNSET:
        response.usage = usage
    return response


@dataclass
class _RawSpec:
    response: Any
    retries_taken: int = 0
    request_id: str | None = None


class _RawResponse:
    def __init__(self, spec: _RawSpec) -> None:
        self._spec = spec
        self.retries_taken = spec.retries_taken
        self.request_id = spec.request_id

    def parse(self) -> Any:
        return self._spec.response


class _RawInterface:
    def __init__(self, owner: _RawMessages) -> None:
        self._owner = owner

    def create(self, **kwargs: Any) -> _RawResponse:
        self._owner.calls.append(kwargs)
        if not self._owner.queue:
            raise AssertionError("unexpected model request")
        value = self._owner.queue.pop(0)
        if isinstance(value, Exception):
            raise value
        return _RawResponse(value)


class _RawMessages:
    def __init__(self, queue: list[_RawSpec | Exception]) -> None:
        self.queue = queue
        self.calls: list[dict[str, Any]] = []
        self.with_raw_response = _RawInterface(self)

    def create(self, **_kwargs: Any) -> Any:
        raise AssertionError("raw response interface must be used")


class _RawClient:
    def __init__(
        self,
        queue: list[_RawSpec | Exception],
        *,
        policy: ClientPolicy,
    ) -> None:
        self.messages = _RawMessages(queue)
        self.max_retries = policy.max_transport_retries
        self.timeout = policy.timeout_value


class _PlainMessages:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("unexpected model request")
        return _message(self.responses.pop(0))


class _PlainClient:
    def __init__(self, responses: list[str], policy: ClientPolicy) -> None:
        self.messages = _PlainMessages(responses)
        self.max_retries = policy.max_transport_retries
        self.timeout = policy.timeout_value


class _NormativeIntegerLookalike:
    def __init__(self, value: int) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        return self.value == other


def _observable_client(
    responses: list[str],
    *,
    max_retries: Any = _CONFIG_UNSET,
    timeout: Any = _CONFIG_UNSET,
) -> Any:
    client = SimpleNamespace(messages=_PlainMessages(responses))
    if max_retries is not _CONFIG_UNSET:
        client.max_retries = max_retries
    if timeout is not _CONFIG_UNSET:
        client.timeout = timeout
    return client


def _chunks() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "paper-1:0001",
            "paper_id": "paper-1",
            "title": "Attention for Vision",
            "authors": "Smith",
            "year": 2020,
            "text": "Uses self-attention blocks for image representation.",
            "score": 0.9,
            "char_offset": 10,
        },
        {
            "chunk_id": "paper-2:0001",
            "paper_id": "paper-2",
            "title": "Hierarchical Vision Models",
            "authors": "Lee",
            "year": 2021,
            "text": "Introduces a hierarchical visual modeling variant.",
            "score": 0.8,
            "char_offset": 20,
        },
    ]


def _paper_summaries() -> dict[str, dict[str, Any]]:
    return {
        "paper-1": {
            "summary": "Uses self-attention blocks for image representation.",
            "title": "Attention for Vision",
            "authors": "Smith",
            "year": 2020,
            "extraction_status": "success",
            "generation_mode": "claude_haiku",
            "fallback_reason": None,
            "evidence_status": "usable",
        },
        "paper-2": {
            "summary": "Introduces a hierarchical visual modeling variant.",
            "title": "Hierarchical Vision Models",
            "authors": "Lee",
            "year": 2021,
            "extraction_status": "success",
            "generation_mode": "claude_haiku",
            "fallback_reason": None,
            "evidence_status": "usable",
        },
    }


def _request() -> AnalysisRequest:
    return AnalysisRequest.create(
        corpus_id=CORPUS_ID,
        index_id=INDEX_ID,
        topic="vision transformer",
        dimension="Method",
        top_k=5,
        search_k=50,
        retrieval_policy_version="retrieval-v1",
        extraction_policy_version="extraction-v1",
        synthesis_policy_version="synthesis-v1",
    )


def _workspace(policy: ClientPolicy) -> AnalysisWorkspace:
    return AnalysisWorkspace(
        corpus_id=CORPUS_ID,
        index_id=INDEX_ID,
        index_dir="unused-index",
        chunks_path="unused-chunks.json",
        software_commit="59caa07f85dede8178b36701095ba766e02878ff",
        client_policy_id=policy.policy_id,
    )


def _rate_limit_error(*, retry_count: int) -> anthropic.RateLimitError:
    request = httpx.Request(
        "POST",
        "https://api.anthropic.test/v1/messages",
        headers={
            "authorization": f"Bearer {SECRET}",
            "x-stainless-retry-count": str(retry_count),
        },
        content=b"private prompt",
    )
    response = httpx.Response(
        429,
        request=request,
        headers={"request-id": "req_rate_limit"},
    )
    return anthropic.RateLimitError(
        "rate limit with secret payload",
        response=response,
        body={"error": {"message": "private prompt", "secret": SECRET}},
    )


def _status_error(
    error_type: type[anthropic.APIStatusError],
    status_code: int,
    *,
    retry_count: int,
) -> anthropic.APIStatusError:
    request = httpx.Request(
        "POST",
        "https://api.anthropic.test/v1/messages",
        headers={"x-stainless-retry-count": str(retry_count)},
    )
    response = httpx.Response(status_code, request=request)
    return error_type(
        "safe test failure",
        response=response,
        body={"error": {"message": "not persisted"}},
    )


def test_normative_policies_have_distinct_stable_identities() -> None:
    expected_evaluation = {
        "identity_type": "client_policy",
        "identity_version": 1,
        "timeout_seconds": "60",
        "max_transport_retries": 0,
        "repair_attempt_limit": 1,
        "mode": "evaluation",
    }

    assert EVALUATION_CLIENT_POLICY.policy_id == identity_digest(expected_evaluation)
    assert EVALUATION_CLIENT_POLICY.policy_id != INTERACTIVE_CLIENT_POLICY.policy_id
    assert EVALUATION_CLIENT_POLICY.timeout_value == 60.0
    assert EVALUATION_CLIENT_POLICY.max_transport_retries == 0
    assert INTERACTIVE_CLIENT_POLICY.max_transport_retries == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "mode": "evaluation",
            "timeout_seconds": "0",
            "max_transport_retries": 0,
            "repair_attempt_limit": 1,
        },
        {
            "mode": "evaluation",
            "timeout_seconds": "60",
            "max_transport_retries": 1,
            "repair_attempt_limit": 1,
        },
        {
            "mode": "interactive",
            "timeout_seconds": "60",
            "max_transport_retries": 1,
            "repair_attempt_limit": 2,
        },
    ],
)
def test_policy_rejects_timeout_retry_or_repair_drift(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ClientPolicy(**kwargs)


@pytest.mark.parametrize(
    ("mode", "value"),
    [
        ("evaluation", False),
        ("interactive", True),
        ("evaluation", 0.0),
        ("interactive", 1.0),
        ("evaluation", Decimal("0")),
        ("interactive", Decimal("1")),
        ("evaluation", "0"),
        ("interactive", "1"),
        ("evaluation", _NormativeIntegerLookalike(0)),
        ("interactive", _NormativeIntegerLookalike(1)),
    ],
)
def test_policy_rejects_non_integer_transport_retry_lookalikes(
    mode: str,
    value: Any,
) -> None:
    with pytest.raises(ValueError, match="max_transport_retries must be an integer"):
        ClientPolicy(
            mode=mode,
            timeout_seconds="60",
            max_transport_retries=value,
            repair_attempt_limit=1,
        )


@pytest.mark.parametrize(
    "value",
    [
        False,
        True,
        1.0,
        Decimal("1"),
        "1",
        _NormativeIntegerLookalike(1),
    ],
)
def test_policy_rejects_non_integer_repair_limit_lookalikes(value: Any) -> None:
    with pytest.raises(ValueError, match="repair_attempt_limit must be an integer"):
        ClientPolicy(
            mode="evaluation",
            timeout_seconds="60",
            max_transport_retries=0,
            repair_attempt_limit=value,
        )


def test_normative_policy_identity_and_serialization_use_exact_primitive_types() -> None:
    assert (
        EVALUATION_CLIENT_POLICY.policy_id
        == "b14c7a0312b98328801a39f696d1fff2decc54ad199ba71ae6559d5bcc6540e4"
    )
    assert (
        INTERACTIVE_CLIENT_POLICY.policy_id
        == "8408c5770edd33631dc5856ca7d989ccc61629bb33157dc1f4b90b9a43455c6b"
    )

    for policy in (EVALUATION_CLIENT_POLICY, INTERACTIVE_CLIENT_POLICY):
        for value in (policy.identity_fields(), policy.to_dict()):
            assert type(value["mode"]) is str
            assert type(value["timeout_seconds"]) is str
            assert type(value["max_transport_retries"]) is int
            assert type(value["repair_attempt_limit"]) is int


@pytest.mark.parametrize(
    ("policy", "configured_retries"),
    [
        (EVALUATION_CLIENT_POLICY, False),
        (INTERACTIVE_CLIENT_POLICY, True),
        (EVALUATION_CLIENT_POLICY, 0.0),
        (INTERACTIVE_CLIENT_POLICY, 1.0),
        (EVALUATION_CLIENT_POLICY, Decimal("0")),
        (INTERACTIVE_CLIENT_POLICY, "1"),
        (EVALUATION_CLIENT_POLICY, _NormativeIntegerLookalike(0)),
    ],
)
def test_injected_client_rejects_non_integer_retry_configuration_before_request(
    policy: ClientPolicy,
    configured_retries: Any,
) -> None:
    client = _observable_client(
        [],
        max_retries=configured_retries,
        timeout=policy.timeout_value,
    )

    with pytest.raises(ProviderCallError) as exc_info:
        call_messages(
            client,
            policy,
            stage="synthesis",
            model="test-model",
            messages=[],
        )

    assert exc_info.value.record.category == "configuration"
    assert exc_info.value.record.code == "client_configuration_invalid"
    assert exc_info.value.diagnostic["transport_attempts"] == 0
    assert client.messages.calls == []


@pytest.mark.parametrize(
    "configured_timeout",
    [
        True,
        "60",
        Decimal("60"),
        object(),
        SimpleNamespace(connect=60, read=None, write=60, pool=60),
        SimpleNamespace(connect=60, read="60", write=60, pool=60),
        SimpleNamespace(connect=60, read=59.0, write=60, pool=60),
    ],
)
def test_injected_client_rejects_malformed_unbounded_or_drifted_timeout_before_request(
    configured_timeout: Any,
) -> None:
    client = _observable_client(
        [],
        max_retries=EVALUATION_CLIENT_POLICY.max_transport_retries,
        timeout=configured_timeout,
    )

    with pytest.raises(ProviderCallError) as exc_info:
        call_messages(
            client,
            EVALUATION_CLIENT_POLICY,
            stage="synthesis",
            model="test-model",
            messages=[],
        )

    assert exc_info.value.record.category == "configuration"
    assert exc_info.value.record.code == "client_configuration_invalid"
    assert exc_info.value.diagnostic["transport_attempts"] == 0
    assert client.messages.calls == []


@pytest.mark.parametrize(
    ("policy", "configured_timeout"),
    [
        (EVALUATION_CLIENT_POLICY, 60),
        (INTERACTIVE_CLIENT_POLICY, 60.0),
        (
            EVALUATION_CLIENT_POLICY,
            SimpleNamespace(connect=60, read=60.0, write=60, pool=60.0),
        ),
        (INTERACTIVE_CLIENT_POLICY, httpx.Timeout(60.0)),
    ],
)
def test_injected_client_accepts_exact_retries_and_normative_timeout(
    policy: ClientPolicy,
    configured_timeout: Any,
) -> None:
    client = _observable_client(
        ["valid response"],
        max_retries=policy.max_transport_retries,
        timeout=configured_timeout,
    )

    result = call_messages(
        client,
        policy,
        stage="synthesis",
        model="test-model",
        messages=[],
    )

    assert result.response.content[0].text == "valid response"
    assert len(client.messages.calls) == 1


def test_legacy_injected_client_without_observable_configuration_remains_compatible() -> None:
    client = _observable_client(["legacy response"])

    result = call_messages(
        client,
        EVALUATION_CLIENT_POLICY,
        stage="synthesis",
        model="test-model",
        messages=[],
    )

    assert result.response.content[0].text == "legacy response"
    assert len(client.messages.calls) == 1


def test_session_key_constructs_configured_client_without_env_read_or_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    constructed = object()

    def fail_getenv(_name: str) -> str:
        raise AssertionError("environment must not be read when a session key is supplied")

    def factory(**kwargs: Any) -> object:
        captured.update(kwargs)
        return constructed

    monkeypatch.setattr("src.application.client_policy.os.getenv", fail_getenv)

    result = build_anthropic_client(
        INTERACTIVE_CLIENT_POLICY,
        api_key=SECRET,
        client_factory=factory,
    )

    assert result is constructed
    assert captured == {
        "api_key": SECRET,
        "timeout": 60.0,
        "max_retries": 1,
    }
    assert SECRET not in repr(INTERACTIVE_CLIENT_POLICY)
    assert SECRET not in json.dumps(INTERACTIVE_CLIENT_POLICY.to_dict())


def test_environment_key_source_can_be_injected_without_reading_real_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        "src.application.client_policy.os.getenv",
        lambda name: SECRET if name == "ANTHROPIC_API_KEY" else None,
    )

    build_anthropic_client(
        EVALUATION_CLIENT_POLICY,
        client_factory=lambda **kwargs: captured.update(kwargs) or object(),
    )

    assert captured["api_key"] == SECRET
    assert captured["timeout"] == 60.0
    assert captured["max_retries"] == 0


def test_injected_client_is_not_replaced_and_does_not_read_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _PlainClient(["unused"], INTERACTIVE_CLIENT_POLICY)
    monkeypatch.setattr(
        "src.application.client_policy.os.getenv",
        lambda _name: pytest.fail("injected client must not read the environment"),
    )

    context = resolve_client(INTERACTIVE_CLIENT_POLICY, client=client)

    assert context.client is client
    assert context.error is None


def test_runtime_client_and_raw_exception_are_absent_from_safe_repr_and_error_chain() -> None:
    class SecretBearingClient(_RawClient):
        def __repr__(self) -> str:
            return SECRET

    client = SecretBearingClient(
        [_rate_limit_error(retry_count=1)],
        policy=INTERACTIVE_CLIENT_POLICY,
    )
    context = resolve_client(INTERACTIVE_CLIENT_POLICY, client=client)

    assert SECRET not in repr(context)
    with pytest.raises(ProviderCallError) as exc_info:
        call_messages(
            client,
            INTERACTIVE_CLIENT_POLICY,
            stage="synthesis",
            model="test-model",
            messages=[],
        )

    assert exc_info.value.__cause__ is None
    assert SECRET not in repr(exc_info.value)


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (
            {
                "input_tokens": 12,
                "output_tokens": 7,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 3,
            },
            {
                "input_tokens": 12,
                "output_tokens": 7,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 3,
            },
        ),
        ({"input_tokens": 0, "provider_only_field": 999}, {"input_tokens": 0}),
        (_USAGE_UNSET, {}),
    ],
)
def test_usage_capture_is_complete_partial_or_unavailable_without_fabrication(
    usage: Any,
    expected: dict[str, int],
) -> None:
    client = _RawClient(
        [_RawSpec(_message("response", usage), retries_taken=0)],
        policy=EVALUATION_CLIENT_POLICY,
    )

    result = call_messages(
        client,
        EVALUATION_CLIENT_POLICY,
        stage="synthesis",
        model="test-model",
        messages=[],
    )

    assert result.diagnostic["usage"] == expected
    assert result.diagnostic["transport_attempts"] == 1
    assert result.diagnostic["transport_retries"] == 0
    assert "cost" not in result.diagnostic
    assert "billing" not in result.diagnostic


def test_retry_exhaustion_uses_actual_sdk_attempt_count() -> None:
    client = _RawClient(
        [_rate_limit_error(retry_count=1)],
        policy=INTERACTIVE_CLIENT_POLICY,
    )

    with pytest.raises(ProviderCallError) as exc_info:
        call_messages(
            client,
            INTERACTIVE_CLIENT_POLICY,
            stage="synthesis",
            model="test-model",
            messages=[],
        )

    diagnostic = exc_info.value.diagnostic
    assert diagnostic["transport_attempts"] == 2
    assert diagnostic["transport_retries"] == 1
    assert diagnostic["usage"] == {}
    assert diagnostic["error"]["code"] == "provider_rate_limited"
    assert diagnostic["error"]["retry_exhausted"] is True
    encoded = json.dumps(diagnostic)
    assert SECRET not in encoded
    assert "private prompt" not in encoded


@pytest.mark.parametrize(
    ("exception", "expected_category", "expected_code", "expected_attempts"),
    [
        (
            anthropic.APITimeoutError(
                httpx.Request(
                    "POST",
                    "https://api.anthropic.test/v1/messages",
                    headers={"x-stainless-retry-count": "1"},
                )
            ),
            "timeout",
            "provider_timeout",
            2,
        ),
        (
            _rate_limit_error(retry_count=1),
            "rate_limit",
            "provider_rate_limited",
            2,
        ),
        (
            _status_error(
                anthropic.InternalServerError,
                503,
                retry_count=1,
            ),
            "provider_server",
            "provider_server_error",
            2,
        ),
        (
            _status_error(
                anthropic.AuthenticationError,
                401,
                retry_count=0,
            ),
            "authentication",
            "provider_authentication_failed",
            1,
        ),
    ],
)
def test_synthesis_service_boundary_returns_structured_provider_failure(
    exception: Exception,
    expected_category: str,
    expected_code: str,
    expected_attempts: int,
) -> None:
    client = _RawClient([exception], policy=INTERACTIVE_CLIENT_POLICY)

    result = synthesize_dimension(
        _paper_summaries(),
        dimension="Method",
        topic="vision transformer",
        client=client,
        client_policy=INTERACTIVE_CLIENT_POLICY,
    )

    assert result["status"] == "degraded"
    assert result["fallback_reason"] == "synthesis_api_error"
    assert len(result["provider_diagnostics"]) == 1
    diagnostic = result["provider_diagnostics"][0]
    assert diagnostic["transport_attempts"] == expected_attempts
    assert diagnostic["error"]["category"] == expected_category
    assert diagnostic["error"]["code"] == expected_code


def test_missing_configuration_is_structured_before_any_provider_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.application.client_policy.os.getenv", lambda _name: None)

    context = resolve_client(EVALUATION_CLIENT_POLICY)

    assert context.client is None
    assert context.error is not None
    assert context.error.category == "configuration"
    assert context.error.retry_safe is False
    assert context.error_diagnostic is not None
    assert context.error_diagnostic["transport_attempts"] == 0
    assert context.error_diagnostic["usage"] == {}


def test_local_programming_error_is_not_silently_degraded() -> None:
    client = _RawClient(
        [ValueError("local response adapter bug")],
        policy=EVALUATION_CLIENT_POLICY,
    )

    with pytest.raises(ValueError, match="local response adapter bug"):
        call_messages(
            client,
            EVALUATION_CLIENT_POLICY,
            stage="synthesis",
            model="test-model",
            messages=[],
        )


def test_transport_attempts_and_semantic_repair_attempts_are_separate() -> None:
    client = _RawClient(
        [
            _RawSpec(
                _message(_MALFORMED_SYNTHESIS, {"input_tokens": 40, "output_tokens": 20}),
                retries_taken=1,
            ),
            _RawSpec(
                _message(_VALID_SYNTHESIS, {"input_tokens": 45, "output_tokens": 25}),
                retries_taken=1,
            ),
        ],
        policy=INTERACTIVE_CLIENT_POLICY,
    )

    result = synthesize_dimension(
        _paper_summaries(),
        dimension="Method",
        topic="vision transformer",
        client=client,
        client_policy=INTERACTIVE_CLIENT_POLICY,
    )

    assert result["status"] == "success"
    assert result["model_stages"]["synthesis"]["attempts"] == 2
    assert result["model_stages"]["synthesis"]["repair_attempted"] is True
    assert [item["stage"] for item in result["provider_diagnostics"]] == [
        "synthesis",
        "repair",
    ]
    assert [item["transport_attempts"] for item in result["provider_diagnostics"]] == [2, 2]
    assert [item["transport_retries"] for item in result["provider_diagnostics"]] == [1, 1]
    assert len(client.messages.calls) == 2


def test_malformed_output_repair_exhaustion_never_adds_a_third_semantic_call() -> None:
    client = _RawClient(
        [
            _RawSpec(_message(_MALFORMED_SYNTHESIS), retries_taken=0),
            _RawSpec(_message(_MALFORMED_SYNTHESIS), retries_taken=0),
        ],
        policy=EVALUATION_CLIENT_POLICY,
    )

    result = synthesize_dimension(
        _paper_summaries(),
        dimension="Method",
        topic="vision transformer",
        client=client,
        client_policy=EVALUATION_CLIENT_POLICY,
    )

    assert result["status"] == "degraded"
    assert result["model_stages"]["synthesis"]["status"] == ("validation_failed_after_repair")
    assert result["model_stages"]["synthesis"]["attempts"] == 2
    assert len(result["provider_diagnostics"]) == 2
    assert len(client.messages.calls) == 2


def test_policy_based_pipeline_constructs_one_shared_client_without_real_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    factory_calls: list[dict[str, Any]] = []
    constructed: list[_PlainClient] = []

    def factory(**kwargs: Any) -> _PlainClient:
        factory_calls.append(kwargs)
        client = _PlainClient(
            [
                "Uses self-attention blocks for image representation.",
                "Introduces a hierarchical visual modeling variant.",
                "Too short.",
            ],
            INTERACTIVE_CLIENT_POLICY,
        )
        constructed.append(client)
        return client

    monkeypatch.setattr(orchestrator, "retrieve", lambda **_kwargs: _chunks())
    monkeypatch.setattr(
        "src.application.client_policy.os.getenv",
        lambda _name: pytest.fail("explicit fake session key must avoid environment access"),
    )

    result = run_dimension(
        topic="vision transformer",
        dimension="Method",
        index_dir="unused-index",
        chunks_path="unused-chunks.json",
        api_key=SECRET,
        client_factory=factory,
    )

    assert len(factory_calls) == 1
    assert factory_calls[0]["timeout"] == 60.0
    assert factory_calls[0]["max_retries"] == 1
    assert len(constructed[0].messages.calls) == 3
    assert result["client_policy_id"] == INTERACTIVE_CLIENT_POLICY.policy_id
    diagnostics = [
        summary["provider_diagnostic"] for summary in result["paper_summaries"].values()
    ] + result["provider_diagnostics"]
    assert {item["client_policy_id"] for item in diagnostics} == {
        INTERACTIVE_CLIENT_POLICY.policy_id
    }
    assert result["usage"] == {}
    assert SECRET not in json.dumps(result)


def test_analysis_run_persists_only_portable_supplied_usage_and_safe_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    client = _RawClient(
        [
            _RawSpec(
                _message(
                    "Uses self-attention blocks for image representation.",
                    {"input_tokens": 10, "output_tokens": 4},
                ),
                request_id="req_extract_1",
            ),
            _RawSpec(
                _message(
                    "Introduces a hierarchical visual modeling variant.",
                    {"input_tokens": 11, "output_tokens": 5},
                ),
                request_id="req_extract_2",
            ),
            _RawSpec(
                _message(
                    _VALID_SYNTHESIS,
                    {"input_tokens": 50, "output_tokens": 30},
                ),
                request_id="req_synthesis",
            ),
        ],
        policy=EVALUATION_CLIENT_POLICY,
    )
    events: list[Any] = []
    monkeypatch.setattr(orchestrator, "retrieve", lambda **_kwargs: _chunks())

    run = analyze(
        _request(),
        _workspace(EVALUATION_CLIENT_POLICY),
        client,
        progress_callback=events.append,
        client_policy=EVALUATION_CLIENT_POLICY,
    )

    assert run.sprint2_result["status"] == "success"
    assert run.usage == {
        "model_calls": [
            {
                "stage": "extraction",
                "paper_id": "paper-1",
                "input_tokens": 10,
                "output_tokens": 4,
            },
            {
                "stage": "extraction",
                "paper_id": "paper-2",
                "input_tokens": 11,
                "output_tokens": 5,
            },
            {
                "stage": "synthesis",
                "input_tokens": 50,
                "output_tokens": 30,
            },
        ]
    }
    extraction_event = next(
        event for event in events if event.stage == "extraction" and event.state == "completed"
    )
    synthesis_event = next(
        event for event in events if event.stage == "synthesis" and event.state == "completed"
    )
    assert len(extraction_event.diagnostics) == 2
    assert len(synthesis_event.diagnostics) == 1
    encoded = run.to_json()
    assert SECRET not in encoded
    assert "private prompt" not in encoded
    assert json.loads(encoded)["usage"] == run.usage


def test_injected_client_context_policy_mismatch_is_rejected_before_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    retrieval_calls: list[str] = []
    persistence_calls: list[str] = []
    workspace = _workspace(EVALUATION_CLIENT_POLICY)
    workspace.persist_callback = lambda run: persistence_calls.append(run.run_id)
    client = _RawClient([], policy=INTERACTIVE_CLIENT_POLICY)
    context = ClientContext(policy=INTERACTIVE_CLIENT_POLICY, client=client)
    monkeypatch.setattr(
        orchestrator,
        "retrieve",
        lambda **_kwargs: retrieval_calls.append("retrieval") or _chunks(),
    )

    with pytest.raises(ValueError, match="client context policy"):
        analyze(_request(), workspace, context)

    assert retrieval_calls == []
    assert persistence_calls == []
    assert workspace.analysis_runs == []
    assert workspace._active_logical_run_keys == set()
    assert client.messages.calls == []

    matching_client = _RawClient([], policy=EVALUATION_CLIENT_POLICY)
    matching_context = ClientContext(
        policy=EVALUATION_CLIENT_POLICY,
        client=matching_client,
    )
    with pytest.raises(ValueError, match="client context does not match client_policy"):
        analyze(
            _request(),
            workspace,
            matching_context,
            client_policy=INTERACTIVE_CLIENT_POLICY,
        )

    assert retrieval_calls == []
    assert matching_client.messages.calls == []


def test_raw_injected_client_explicit_policy_mismatch_is_rejected_before_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    retrieval_calls: list[str] = []
    workspace = _workspace(EVALUATION_CLIENT_POLICY)
    client = _RawClient([], policy=INTERACTIVE_CLIENT_POLICY)
    monkeypatch.setattr(
        orchestrator,
        "retrieve",
        lambda **_kwargs: retrieval_calls.append("retrieval") or _chunks(),
    )

    with pytest.raises(ValueError, match="workspace client_policy_id"):
        analyze(
            _request(),
            workspace,
            client,
            client_policy=INTERACTIVE_CLIENT_POLICY,
        )

    assert retrieval_calls == []
    assert workspace.analysis_runs == []
    assert workspace._active_logical_run_keys == set()
    assert client.messages.calls == []


def test_unknown_workspace_policy_is_rejected_instead_of_defaulting_to_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    retrieval_calls: list[str] = []
    workspace = _workspace(EVALUATION_CLIENT_POLICY)
    workspace.client_policy_id = "f" * 64
    client = _RawClient([], policy=EVALUATION_CLIENT_POLICY)
    monkeypatch.setattr(
        orchestrator,
        "retrieve",
        lambda **_kwargs: retrieval_calls.append("retrieval") or _chunks(),
    )

    with pytest.raises(ValueError, match="not a supported client policy"):
        analyze(_request(), workspace, client)

    assert retrieval_calls == []
    assert workspace.analysis_runs == []
    assert workspace._active_logical_run_keys == set()
    assert client.messages.calls == []


@pytest.mark.parametrize(
    "client",
    [
        _observable_client([], max_retries=False, timeout=60.0),
        _observable_client([], max_retries=0, timeout=SimpleNamespace(read=None)),
    ],
)
def test_orchestrator_rejects_observable_client_drift_before_any_side_effect(
    monkeypatch: pytest.MonkeyPatch,
    client: Any,
) -> None:
    from src.application import orchestrator

    retrieval_calls: list[str] = []
    persistence_calls: list[str] = []
    workspace = _workspace(EVALUATION_CLIENT_POLICY)
    workspace.persist_callback = lambda run: persistence_calls.append(run.run_id)
    monkeypatch.setattr(
        orchestrator,
        "retrieve",
        lambda **_kwargs: retrieval_calls.append("retrieval") or _chunks(),
    )

    with pytest.raises(ProviderCallError) as exc_info:
        analyze(_request(), workspace, client)

    assert exc_info.value.record.category == "configuration"
    assert exc_info.value.diagnostic["transport_attempts"] == 0
    assert retrieval_calls == []
    assert persistence_calls == []
    assert workspace.analysis_runs == []
    assert workspace._active_logical_run_keys == set()
    assert client.messages.calls == []


def test_orchestrator_rejects_invalid_constructed_client_before_any_side_effect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    retrieval_calls: list[str] = []
    persistence_calls: list[str] = []
    constructed = _observable_client([], max_retries=0.0, timeout=60.0)
    workspace = _workspace(EVALUATION_CLIENT_POLICY)
    workspace.persist_callback = lambda run: persistence_calls.append(run.run_id)
    monkeypatch.setattr(
        orchestrator,
        "retrieve",
        lambda **_kwargs: retrieval_calls.append("retrieval") or _chunks(),
    )

    with pytest.raises(ProviderCallError) as exc_info:
        analyze(
            _request(),
            workspace,
            client_policy=EVALUATION_CLIENT_POLICY,
            api_key=SECRET,
            client_factory=lambda **_kwargs: constructed,
        )

    assert exc_info.value.record.category == "configuration"
    assert exc_info.value.diagnostic["transport_attempts"] == 0
    assert retrieval_calls == []
    assert persistence_calls == []
    assert workspace.analysis_runs == []
    assert workspace._active_logical_run_keys == set()
    assert constructed.messages.calls == []


def test_orchestrator_rejects_missing_client_configuration_before_any_side_effect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    retrieval_calls: list[str] = []
    persistence_calls: list[str] = []
    workspace = _workspace(EVALUATION_CLIENT_POLICY)
    workspace.persist_callback = lambda run: persistence_calls.append(run.run_id)
    monkeypatch.setattr("src.application.client_policy.os.getenv", lambda _name: None)
    monkeypatch.setattr(
        orchestrator,
        "retrieve",
        lambda **_kwargs: retrieval_calls.append("retrieval") or _chunks(),
    )

    with pytest.raises(ProviderCallError) as exc_info:
        analyze(_request(), workspace)

    assert exc_info.value.record.category == "configuration"
    assert exc_info.value.diagnostic["transport_attempts"] == 0
    assert retrieval_calls == []
    assert persistence_calls == []
    assert workspace.analysis_runs == []
    assert workspace._active_logical_run_keys == set()


def test_matching_normative_policies_are_consistent_and_change_logical_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    monkeypatch.setattr(orchestrator, "retrieve", lambda **_kwargs: _chunks())
    logical_run_keys: list[str] = []

    for policy in (EVALUATION_CLIENT_POLICY, INTERACTIVE_CLIENT_POLICY):
        client = _RawClient(
            [
                _RawSpec(_message("Uses self-attention blocks for image representation.")),
                _RawSpec(_message("Introduces a hierarchical visual modeling variant.")),
                _RawSpec(_message(_VALID_SYNTHESIS)),
            ],
            policy=policy,
        )
        workspace = _workspace(policy)
        events: list[ProgressEvent] = []

        run = analyze(
            _request(),
            workspace,
            client,
            progress_callback=events.append,
        )

        assert workspace.analysis_runs == [run]
        assert run.client_policy_id == policy.policy_id
        assert run.sprint2_result["client_policy_id"] == policy.policy_id
        diagnostics = [
            summary["provider_diagnostic"]
            for summary in run.sprint2_result["paper_summaries"].values()
        ] + run.sprint2_result["provider_diagnostics"]
        assert {diagnostic["client_policy_id"] for diagnostic in diagnostics} == {policy.policy_id}
        encoded_events = json.dumps(
            [event.diagnostics for event in events],
            sort_keys=True,
        )
        assert SECRET not in encoded_events
        assert "private prompt" not in encoded_events
        assert "authorization" not in encoded_events.casefold()
        logical_run_keys.append(run.logical_run_key)

    assert len(set(logical_run_keys)) == 2


def test_analyze_all_constructs_one_shared_matching_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import orchestrator

    factory_calls: list[dict[str, Any]] = []
    clients: list[_PlainClient] = []

    def factory(**kwargs: Any) -> _PlainClient:
        factory_calls.append(kwargs)
        client = _PlainClient(
            [
                response
                for _dimension in range(5)
                for response in (
                    "Uses self-attention blocks for image representation.",
                    "Introduces a hierarchical visual modeling variant.",
                    _VALID_SYNTHESIS,
                )
            ],
            INTERACTIVE_CLIENT_POLICY,
        )
        clients.append(client)
        return client

    monkeypatch.setattr(orchestrator, "retrieve", lambda **_kwargs: _chunks())

    runs = analyze_all(
        _request(),
        _workspace(INTERACTIVE_CLIENT_POLICY),
        client_policy=INTERACTIVE_CLIENT_POLICY,
        api_key=SECRET,
        client_factory=factory,
    )

    assert len(factory_calls) == 1
    assert len(clients) == 1
    assert len(clients[0].messages.calls) == 15
    assert len(runs) == 5
    assert {run.client_policy_id for run in runs} == {INTERACTIVE_CLIENT_POLICY.policy_id}
    assert {run.sprint2_result["client_policy_id"] for run in runs} == {
        INTERACTIVE_CLIENT_POLICY.policy_id
    }
    assert len({run.logical_run_key for run in runs}) == 5
    for run in runs:
        diagnostics = [
            summary["provider_diagnostic"]
            for summary in run.sprint2_result["paper_summaries"].values()
        ] + run.sprint2_result["provider_diagnostics"]
        assert {diagnostic["client_policy_id"] for diagnostic in diagnostics} == {
            INTERACTIVE_CLIENT_POLICY.policy_id
        }


@pytest.mark.parametrize("exception_type", [FileNotFoundError, PermissionError])
def test_local_filesystem_failures_propagate_through_calls_extraction_and_synthesis(
    exception_type: type[OSError],
) -> None:
    direct_client = _RawClient(
        [exception_type("local request adapter failure")],
        policy=EVALUATION_CLIENT_POLICY,
    )
    with pytest.raises(exception_type, match="local request adapter failure"):
        call_messages(
            direct_client,
            EVALUATION_CLIENT_POLICY,
            stage="synthesis",
            model="test-model",
            messages=[],
        )

    extraction_client = _RawClient(
        [exception_type("local extraction file failure")],
        policy=EVALUATION_CLIENT_POLICY,
    )
    with pytest.raises(exception_type, match="local extraction file failure"):
        extract_per_paper(
            _chunks(),
            dimension="Method",
            client=extraction_client,
            client_policy=EVALUATION_CLIENT_POLICY,
            status_callback=None,
        )

    synthesis_client = _RawClient(
        [exception_type("local synthesis file failure")],
        policy=EVALUATION_CLIENT_POLICY,
    )
    with pytest.raises(exception_type, match="local synthesis file failure"):
        synthesize_dimension(
            _paper_summaries(),
            dimension="Method",
            topic="vision transformer",
            client=synthesis_client,
            client_policy=EVALUATION_CLIENT_POLICY,
        )


def test_progress_diagnostics_are_json_safe_and_detached_from_source_mutation() -> None:
    source = {
        "stage": "synthesis",
        "client_policy_id": EVALUATION_CLIENT_POLICY.policy_id,
        "usage": {"input_tokens": 0},
        "error": None,
    }
    event = ProgressEvent(
        sequence=1,
        stage="synthesis",
        state="completed",
        dimension="Method",
        diagnostics=(source,),
    )

    source["usage"]["input_tokens"] = 999
    source["request"] = {"authorization": SECRET, "body": "private prompt"}

    assert event.diagnostics[0]["usage"] == {"input_tokens": 0}
    encoded = json.dumps(event.diagnostics, sort_keys=True)
    assert SECRET not in encoded
    assert "private prompt" not in encoded
    assert "authorization" not in encoded.casefold()

    with pytest.raises(TypeError, match="JSON-safe"):
        ProgressEvent(
            sequence=2,
            stage="synthesis",
            state="completed",
            dimension="Method",
            diagnostics=({"raw_exception": RuntimeError("provider secret")},),
        )
