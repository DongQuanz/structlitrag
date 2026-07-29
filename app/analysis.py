"""Explicit, portable analysis preparation and lazy runtime execution.

Module import is deliberately standard-library-only apart from the lightweight fixed/local
configuration and path sanitizer. Application orchestration and provider boundaries are
imported only after an explicit prepare or confirm action.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from app.components.workspace import validate_workspace_state
from app.readiness import DEFAULT_FIXED_LOCAL_INPUTS, FixedLocalInputs
from app.result_presentation import is_safe_presentation_text
from src.dimensions import CANONICAL_DIMENSIONS

ANALYSIS_PLAN_SCHEMA_VERSION = 1
SCOPE_ONE = "one"
SCOPE_ALL = "all"
DEFAULT_TOP_K = 5
MIN_TOP_K = 1
MAX_TOP_K = 10
SEARCH_K = 50
RETRIEVAL_POLICY_VERSION = "dimension-retrieval-v1"
EXTRACTION_POLICY_VERSION = "haiku-extraction-v1"
SYNTHESIS_POLICY_VERSION = "sonnet-synthesis-v1"

_COMMIT_RE = re.compile(r"^[0-9a-f]{7,64}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PROVIDER_FAILURE_MESSAGES = {
    "client_configuration_invalid": ("Configure a valid Anthropic client and API key, then retry."),
    "provider_authentication_failed": "Check the Anthropic API key and retry.",
    "provider_permission_denied": "Use credentials authorized for the requested model.",
    "provider_rate_limited": "Wait for provider capacity or quota, then retry.",
    "provider_timeout": "Retry when the provider connection is stable.",
    "provider_overloaded": "Wait for provider capacity, then retry.",
    "provider_server_error": "Retry after the provider service recovers.",
    "transport_unavailable": "Check network connectivity and retry.",
    "provider_response_invalid": ("Preserve the diagnostic and review SDK/provider compatibility."),
    "provider_request_rejected": ("Review the model request configuration before retrying."),
    "provider_unknown_error": "Preserve the diagnostic and review the provider failure.",
}
_CLIENT_NOT_SUPPLIED = object()
_PLAN_FIELDS = frozenset(
    {
        "schema_version",
        "scope",
        "topic",
        "selected_dimension",
        "dimensions",
        "top_k",
        "search_k",
        "retrieval_policy_version",
        "extraction_policy_version",
        "synthesis_policy_version",
        "corpus_id",
        "index_id",
        "index_generation",
        "software_commit",
        "haiku_model",
        "sonnet_model",
        "prompt_hashes",
        "client_policy_id",
        "client_policy",
        "requests",
        "logical_run_keys",
        "duplicate_logical_run_keys",
        "call_bound",
        "confirmation_required",
        "plan_id",
    }
)
_REQUEST_FIELDS = frozenset(
    {
        "identity_version",
        "request_id",
        "corpus_id",
        "index_id",
        "topic",
        "dimension",
        "top_k",
        "search_k",
        "retrieval_policy_version",
        "extraction_policy_version",
        "synthesis_policy_version",
    }
)
_MODEL_FIELDS = frozenset({"id", "revision"})
_PROMPT_HASH_FIELDS = frozenset({"extraction", "synthesis", "repair"})
_CLIENT_POLICY_FIELDS = frozenset(
    {
        "policy_id",
        "mode",
        "timeout_seconds",
        "max_transport_retries",
        "repair_attempt_limit",
    }
)
_CALL_BOUND_FIELDS = frozenset(
    {
        "kind",
        "dimension_count",
        "haiku_extraction_logical_calls",
        "sonnet_synthesis_logical_calls",
        "sonnet_repair_logical_calls",
        "logical_model_calls",
        "provider_attempts",
    }
)


class _SafeAnalysisFailure(Exception):
    def __init__(self, code: str, message: str, *, lose_readiness: bool = False) -> None:
        super().__init__(code)
        self.code = code
        self.message = message
        self.lose_readiness = lose_readiness


@dataclass(frozen=True)
class AnalysisContracts:
    """Accepted identity constructors and immutable interactive-policy values."""

    create_request: Callable[..., Any]
    restore_request: Callable[[Mapping[str, Any]], Any]
    restore_run: Callable[[Mapping[str, Any]], Any]
    compute_logical_run_key: Callable[..., str]
    haiku_model: Mapping[str, str]
    sonnet_model: Mapping[str, str]
    prompt_hashes: Mapping[str, str]
    client_policy_id: str
    client_policy: Mapping[str, Any]


@dataclass(frozen=True)
class ExecutionServices:
    """Lazily imported runtime-only orchestration boundary."""

    workspace_factory: Callable[..., Any]
    authorization_factory: Callable[[tuple[str, ...]], Any]
    analyze: Callable[..., Any]
    analyze_all: Callable[..., Any]
    restore_request: Callable[[Mapping[str, Any]], Any]
    restore_run: Callable[[Mapping[str, Any]], Any]
    interactive_policy: Any
    generations_directory: str
    duplicate_error_type: type[Exception]
    provider_error_type: type[Exception]


def _default_analysis_contracts() -> AnalysisContracts:
    from src.application.client_policy import INTERACTIVE_CLIENT_POLICY
    from src.application.models import AnalysisRequest, AnalysisRun
    from src.application.orchestrator import (
        DEFAULT_HAIKU_MODEL,
        DEFAULT_PROMPT_HASHES,
        DEFAULT_SONNET_MODEL,
    )

    return AnalysisContracts(
        create_request=AnalysisRequest.create,
        restore_request=AnalysisRequest.from_dict,
        restore_run=AnalysisRun.from_dict,
        compute_logical_run_key=AnalysisRun.compute_logical_run_key,
        haiku_model=dict(DEFAULT_HAIKU_MODEL),
        sonnet_model=dict(DEFAULT_SONNET_MODEL),
        prompt_hashes=dict(DEFAULT_PROMPT_HASHES),
        client_policy_id=INTERACTIVE_CLIENT_POLICY.policy_id,
        client_policy=INTERACTIVE_CLIENT_POLICY.to_dict(),
    )


def _default_execution_services() -> ExecutionServices:
    from src.application.client_policy import INTERACTIVE_CLIENT_POLICY
    from src.application.errors import ProviderCallError
    from src.application.index_service import GENERATIONS_DIRECTORY
    from src.application.models import AnalysisRequest, AnalysisRun
    from src.application.orchestrator import (
        AnalysisWorkspace,
        CompletedRerunAuthorization,
        DuplicateAnalysisError,
        analyze,
        analyze_all,
    )

    return ExecutionServices(
        workspace_factory=AnalysisWorkspace,
        authorization_factory=CompletedRerunAuthorization,
        analyze=analyze,
        analyze_all=analyze_all,
        restore_request=AnalysisRequest.from_dict,
        restore_run=AnalysisRun.from_dict,
        interactive_policy=INTERACTIVE_CLIENT_POLICY,
        generations_directory=GENERATIONS_DIRECTORY,
        duplicate_error_type=DuplicateAnalysisError,
        provider_error_type=ProviderCallError,
    )


def resolve_software_commit() -> str:
    """Resolve the checked-out commit without retaining a repository path."""
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD^{commit}"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    commit = result.stdout.strip()
    if result.returncode != 0 or _COMMIT_RE.fullmatch(commit) is None:
        raise ValueError("software commit is unavailable")
    return commit


def conservative_call_bound(scope: str, top_k: int) -> dict[str, int | str]:
    """Return separate logical-call and provider-attempt conservative bounds."""
    if scope not in {SCOPE_ONE, SCOPE_ALL}:
        raise ValueError("analysis scope must be one or all")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not MIN_TOP_K <= top_k <= MAX_TOP_K:
        raise ValueError("top_k is outside the supported interactive range")
    dimension_count = 1 if scope == SCOPE_ONE else len(CANONICAL_DIMENSIONS)
    extraction_calls = dimension_count * top_k
    synthesis_calls = dimension_count
    repair_calls = dimension_count
    logical_calls = dimension_count * (top_k + 2)
    return {
        "kind": "conservative_upper_bound",
        "dimension_count": dimension_count,
        "haiku_extraction_logical_calls": extraction_calls,
        "sonnet_synthesis_logical_calls": synthesis_calls,
        "sonnet_repair_logical_calls": repair_calls,
        "logical_model_calls": logical_calls,
        "provider_attempts": 2 * logical_calls,
    }


def _analysis_state(workspace: dict[str, Any]) -> dict[str, Any]:
    analysis = workspace.get("analysis")
    if not isinstance(analysis, dict):
        raise TypeError("workspace analysis state is unavailable")
    return analysis


def _strings(value: Any):
    if isinstance(value, Mapping):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def _portable_state_is_safe(value: Any) -> bool:
    for text in _strings(value):
        if not is_safe_presentation_text(text):
            return False
    return True


def _validate_transition(workspace: dict[str, Any]) -> None:
    validate_workspace_state(workspace)
    if not _portable_state_is_safe(workspace):
        raise ValueError("workspace contains unsafe portable text")


def _operation(
    workspace: dict[str, Any],
    *,
    state: str,
    stage: str,
    code: str,
    message: str,
) -> None:
    workspace["operation"] = {
        "state": state,
        "stage": stage,
        "code": code,
        "message": message,
    }


def _record_failure(
    workspace: dict[str, Any],
    failure: _SafeAnalysisFailure,
    *,
    stage: str,
    clear_pending: bool = True,
) -> None:
    analysis = _analysis_state(workspace)
    if clear_pending:
        analysis["pending_plan"] = None
    analysis["active_plan"] = None
    if failure.lose_readiness:
        workspace["readiness"] = {
            "state": "not_ready",
            "reason": (
                "The runtime index handle is unavailable. "
                "Use the explicit fixed/local load and inspect action."
            ),
            "analysis_eligible": False,
        }
    _operation(
        workspace,
        state="failed",
        stage=stage,
        code=failure.code,
        message=failure.message,
    )
    _validate_transition(workspace)


def analysis_operation_failed(workspace: dict[str, Any], operation: str) -> None:
    """Record an unexpected adapter failure without retaining exception text."""
    stage = "analysis_preparation" if operation == "prepare" else "analysis_execution"
    _record_failure(
        workspace,
        _SafeAnalysisFailure(
            "analysis_failed",
            "The analysis operation failed safely. Review readiness and prepare again.",
        ),
        stage=stage,
    )


def _runtime_handle(
    workspace: dict[str, Any],
    get_index_handle: Callable[[str, str, str], Any | None],
) -> Any:
    readiness = workspace.get("readiness")
    if not isinstance(readiness, Mapping):
        raise _SafeAnalysisFailure(
            "analysis_not_ready",
            "Analysis requires a validated compatible fixed/local index.",
        )
    if readiness.get("state") != "ready" or readiness.get("analysis_eligible") is not True:
        raise _SafeAnalysisFailure(
            "analysis_not_ready",
            "Analysis requires a validated compatible fixed/local index.",
        )
    corpus_id = workspace.get("corpus_id")
    index_id = workspace.get("index_id")
    generation = workspace.get("index_generation")
    if not all(isinstance(value, str) and value for value in (corpus_id, index_id, generation)):
        raise _SafeAnalysisFailure(
            "analysis_not_ready",
            "Analysis requires complete corpus, index, and generation identities.",
            lose_readiness=True,
        )
    try:
        handle = get_index_handle(corpus_id, index_id, generation)
    except Exception:
        handle = None
    if handle is None:
        raise _SafeAnalysisFailure(
            "cached_handle_unavailable",
            "The runtime index handle is unavailable. Load and inspect explicitly.",
            lose_readiness=True,
        )
    try:
        status = handle.status
        lifecycle_state = getattr(status.state, "value", status.state)
        identities_match = (
            handle.manifest.corpus_id == corpus_id
            and handle.manifest.index_id == index_id
            and handle.generation == generation
        )
        compatible = lifecycle_state == "compatible" and status.safe_action == "reuse"
    except Exception:
        identities_match = False
        compatible = False
    if not identities_match or not compatible:
        raise _SafeAnalysisFailure(
            "cached_handle_mismatch",
            "The cached index no longer matches readiness. Load and inspect explicitly.",
            lose_readiness=True,
        )
    return handle


def _normalized_topic(topic: str) -> str:
    if not isinstance(topic, str):
        raise _SafeAnalysisFailure("invalid_input", "Enter a non-empty analysis topic.")
    normalized = unicodedata.normalize("NFC", topic).strip()
    if not normalized:
        raise _SafeAnalysisFailure("invalid_input", "Enter a non-empty analysis topic.")
    if not _portable_state_is_safe(normalized):
        raise _SafeAnalysisFailure(
            "invalid_input",
            "The topic contains unsupported local or sensitive text.",
        )
    return normalized


def _completed_runs(
    workspace: dict[str, Any],
    contracts: AnalysisContracts,
) -> tuple[Any, ...]:
    records = _analysis_state(workspace).get("runs")
    if not isinstance(records, list):
        raise TypeError("portable analysis runs must be a list")
    return tuple(contracts.restore_run(record) for record in records)


def _plan_id(plan: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(plan),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_exact_dict(value: Any, fields: frozenset[str]) -> dict[str, Any]:
    if type(value) is not dict or set(value) != fields:
        raise ValueError("prepared plan object has unsupported fields")
    return value


def _require_plan_string(value: Any) -> str:
    if type(value) is not str or not value:
        raise ValueError("prepared plan string is invalid")
    return value


def _require_plan_int(value: Any, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError("prepared plan integer is invalid")
    return value


def _require_plan_sha256(value: Any) -> str:
    text = _require_plan_string(value)
    if _SHA256_RE.fullmatch(text) is None:
        raise ValueError("prepared plan SHA-256 identity is invalid")
    return text


def _validate_pending_request(value: Any) -> dict[str, Any]:
    request = _require_exact_dict(value, _REQUEST_FIELDS)
    _require_plan_int(request["identity_version"], minimum=1)
    _require_plan_sha256(request["request_id"])
    _require_plan_sha256(request["corpus_id"])
    _require_plan_sha256(request["index_id"])
    _require_plan_string(request["topic"])
    if request["dimension"] not in CANONICAL_DIMENSIONS:
        raise ValueError("prepared request dimension is invalid")
    _require_plan_int(request["top_k"], minimum=1)
    _require_plan_int(request["search_k"], minimum=1)
    for field in (
        "retrieval_policy_version",
        "extraction_policy_version",
        "synthesis_policy_version",
    ):
        _require_plan_string(request[field])
    return request


def _validate_pending_plan_schema(value: Any) -> dict[str, Any]:
    plan = _require_exact_dict(value, _PLAN_FIELDS)
    json.dumps(plan, ensure_ascii=False, allow_nan=False, sort_keys=True)
    if not _portable_state_is_safe(plan):
        raise ValueError("prepared plan contains unsafe portable text")
    if type(plan["schema_version"]) is not int or (
        plan["schema_version"] != ANALYSIS_PLAN_SCHEMA_VERSION
    ):
        raise ValueError("prepared plan schema version is unsupported")
    if plan["scope"] not in {SCOPE_ONE, SCOPE_ALL}:
        raise ValueError("prepared plan scope is unsupported")
    _require_plan_string(plan["topic"])
    if plan["selected_dimension"] not in CANONICAL_DIMENSIONS:
        raise ValueError("prepared selected dimension is invalid")
    if type(plan["dimensions"]) is not list or not plan["dimensions"]:
        raise ValueError("prepared dimensions are invalid")
    if any(dimension not in CANONICAL_DIMENSIONS for dimension in plan["dimensions"]):
        raise ValueError("prepared dimensions are invalid")
    expected_dimensions = (
        [plan["selected_dimension"]] if plan["scope"] == SCOPE_ONE else list(CANONICAL_DIMENSIONS)
    )
    if plan["dimensions"] != expected_dimensions:
        raise ValueError("prepared dimensions do not match scope")
    _require_plan_int(plan["top_k"], minimum=MIN_TOP_K)
    if plan["top_k"] > MAX_TOP_K:
        raise ValueError("prepared top_k is unsupported")
    _require_plan_int(plan["search_k"], minimum=1)
    for field in (
        "retrieval_policy_version",
        "extraction_policy_version",
        "synthesis_policy_version",
    ):
        _require_plan_string(plan[field])
    _require_plan_sha256(plan["corpus_id"])
    _require_plan_sha256(plan["index_id"])
    _require_plan_string(plan["index_generation"])
    software_commit = _require_plan_string(plan["software_commit"])
    if _COMMIT_RE.fullmatch(software_commit) is None:
        raise ValueError("prepared software commit is invalid")

    for field in ("haiku_model", "sonnet_model"):
        model = _require_exact_dict(plan[field], _MODEL_FIELDS)
        _require_plan_string(model["id"])
        _require_plan_string(model["revision"])
    prompt_hashes = _require_exact_dict(plan["prompt_hashes"], _PROMPT_HASH_FIELDS)
    for field in _PROMPT_HASH_FIELDS:
        _require_plan_sha256(prompt_hashes[field])

    _require_plan_sha256(plan["client_policy_id"])
    client_policy = _require_exact_dict(plan["client_policy"], _CLIENT_POLICY_FIELDS)
    _require_plan_sha256(client_policy["policy_id"])
    _require_plan_string(client_policy["mode"])
    _require_plan_string(client_policy["timeout_seconds"])
    _require_plan_int(client_policy["max_transport_retries"])
    _require_plan_int(client_policy["repair_attempt_limit"])
    if client_policy["policy_id"] != plan["client_policy_id"]:
        raise ValueError("prepared client policy identities do not match")

    requests = plan["requests"]
    if type(requests) is not list or len(requests) != len(plan["dimensions"]):
        raise ValueError("prepared request list is invalid")
    validated_requests = [_validate_pending_request(request) for request in requests]
    for request, prepared_dimension in zip(
        validated_requests,
        plan["dimensions"],
        strict=True,
    ):
        if (
            request["topic"] != plan["topic"]
            or request["dimension"] != prepared_dimension
            or request["top_k"] != plan["top_k"]
            or request["search_k"] != plan["search_k"]
            or request["corpus_id"] != plan["corpus_id"]
            or request["index_id"] != plan["index_id"]
            or request["retrieval_policy_version"] != plan["retrieval_policy_version"]
            or request["extraction_policy_version"] != plan["extraction_policy_version"]
            or request["synthesis_policy_version"] != plan["synthesis_policy_version"]
        ):
            raise ValueError("prepared request does not match its plan")

    logical_keys = plan["logical_run_keys"]
    duplicate_keys = plan["duplicate_logical_run_keys"]
    if type(logical_keys) is not list or len(logical_keys) != len(requests):
        raise ValueError("prepared logical run keys are invalid")
    if type(duplicate_keys) is not list:
        raise ValueError("prepared duplicate run keys are invalid")
    for key in [*logical_keys, *duplicate_keys]:
        _require_plan_sha256(key)
    if len(set(logical_keys)) != len(logical_keys):
        raise ValueError("prepared logical run keys must be distinct")
    if len(set(duplicate_keys)) != len(duplicate_keys) or not set(duplicate_keys).issubset(
        logical_keys
    ):
        raise ValueError("prepared duplicate run keys are invalid")

    call_bound = _require_exact_dict(plan["call_bound"], _CALL_BOUND_FIELDS)
    if call_bound["kind"] != "conservative_upper_bound":
        raise ValueError("prepared call-bound kind is invalid")
    for field in _CALL_BOUND_FIELDS - {"kind"}:
        _require_plan_int(call_bound[field])
    if plan["confirmation_required"] is not True:
        raise ValueError("prepared confirmation state is invalid")
    _require_plan_sha256(plan["plan_id"])
    return plan


def _authenticate_pending_plan(value: Any) -> dict[str, Any]:
    try:
        pending = _validate_pending_plan_schema(value)
        digest_fields = {key: pending[key] for key in _PLAN_FIELDS - {"plan_id"}}
        if _plan_id(digest_fields) != pending["plan_id"]:
            raise ValueError("prepared plan digest does not match its contents")
        return pending
    except Exception:
        raise _SafeAnalysisFailure(
            "prepared_plan_stale",
            "The prepared plan changed or is malformed. Prepare the exact plan again.",
        ) from None


def _build_plan(
    workspace: dict[str, Any],
    *,
    scope: str,
    topic: str,
    dimension: str,
    top_k: int,
    contracts: AnalysisContracts,
    software_commit_resolver: Callable[[], str],
) -> dict[str, Any]:
    if scope not in {SCOPE_ONE, SCOPE_ALL}:
        raise _SafeAnalysisFailure("invalid_input", "Choose one supported analysis scope.")
    if dimension not in CANONICAL_DIMENSIONS:
        raise _SafeAnalysisFailure("invalid_input", "Choose one canonical analysis dimension.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not MIN_TOP_K <= top_k <= MAX_TOP_K:
        raise _SafeAnalysisFailure(
            "invalid_input",
            f"top_k must be between {MIN_TOP_K} and {MAX_TOP_K}.",
        )
    normalized_topic = _normalized_topic(topic)
    try:
        software_commit = software_commit_resolver()
    except Exception:
        raise _SafeAnalysisFailure(
            "software_commit_unavailable",
            "A valid software commit could not be established; analysis was not started.",
        ) from None
    if not isinstance(software_commit, str) or _COMMIT_RE.fullmatch(software_commit) is None:
        raise _SafeAnalysisFailure(
            "software_commit_unavailable",
            "A valid software commit could not be established; analysis was not started.",
        )

    dimensions = (dimension,) if scope == SCOPE_ONE else CANONICAL_DIMENSIONS
    requests = []
    logical_run_keys = []
    for planned_dimension in dimensions:
        request = contracts.create_request(
            corpus_id=workspace["corpus_id"],
            index_id=workspace["index_id"],
            topic=normalized_topic,
            dimension=planned_dimension,
            top_k=top_k,
            search_k=SEARCH_K,
            retrieval_policy_version=RETRIEVAL_POLICY_VERSION,
            extraction_policy_version=EXTRACTION_POLICY_VERSION,
            synthesis_policy_version=SYNTHESIS_POLICY_VERSION,
        )
        requests.append(request)
        logical_run_key = contracts.compute_logical_run_key(
            request_id=request.request_id,
            software_commit=software_commit,
            haiku_model=contracts.haiku_model,
            sonnet_model=contracts.sonnet_model,
            prompt_hashes=contracts.prompt_hashes,
            client_policy_id=contracts.client_policy_id,
        )
        if _SHA256_RE.fullmatch(logical_run_key) is None:
            raise _SafeAnalysisFailure(
                "analysis_failed",
                "The prepared logical run identity was invalid.",
            )
        logical_run_keys.append(logical_run_key)

    completed_keys = {run.logical_run_key for run in _completed_runs(workspace, contracts)}
    duplicate_keys = [key for key in logical_run_keys if key in completed_keys]
    plan: dict[str, Any] = {
        "schema_version": ANALYSIS_PLAN_SCHEMA_VERSION,
        "scope": scope,
        "topic": requests[0].topic,
        "selected_dimension": dimension,
        "dimensions": list(dimensions),
        "top_k": top_k,
        "search_k": SEARCH_K,
        "retrieval_policy_version": RETRIEVAL_POLICY_VERSION,
        "extraction_policy_version": EXTRACTION_POLICY_VERSION,
        "synthesis_policy_version": SYNTHESIS_POLICY_VERSION,
        "corpus_id": workspace["corpus_id"],
        "index_id": workspace["index_id"],
        "index_generation": workspace["index_generation"],
        "software_commit": software_commit,
        "haiku_model": dict(contracts.haiku_model),
        "sonnet_model": dict(contracts.sonnet_model),
        "prompt_hashes": dict(contracts.prompt_hashes),
        "client_policy_id": contracts.client_policy_id,
        "client_policy": dict(contracts.client_policy),
        "requests": [request.to_dict() for request in requests],
        "logical_run_keys": logical_run_keys,
        "duplicate_logical_run_keys": duplicate_keys,
        "call_bound": conservative_call_bound(scope, top_k),
        "confirmation_required": True,
    }
    plan["plan_id"] = _plan_id(plan)
    if not _portable_state_is_safe(plan):
        raise _SafeAnalysisFailure(
            "analysis_failed",
            "The prepared analysis plan did not pass portable-state validation.",
        )
    return plan


def prepare_analysis_plan(
    workspace: dict[str, Any],
    *,
    scope: str,
    topic: str,
    dimension: str,
    top_k: int,
    get_index_handle: Callable[[str, str, str], Any | None],
    contracts: AnalysisContracts | None = None,
    software_commit_resolver: Callable[[], str] = resolve_software_commit,
) -> dict[str, Any] | None:
    """Prepare exact requests and logical identities while making zero provider calls."""
    try:
        _runtime_handle(workspace, get_index_handle)
        plan = _build_plan(
            workspace,
            scope=scope,
            topic=topic,
            dimension=dimension,
            top_k=top_k,
            contracts=contracts or _default_analysis_contracts(),
            software_commit_resolver=software_commit_resolver,
        )
    except _SafeAnalysisFailure as failure:
        _record_failure(workspace, failure, stage="analysis_preparation")
        return None
    except Exception:
        analysis_operation_failed(workspace, "prepare")
        return None

    analysis = _analysis_state(workspace)
    analysis["pending_plan"] = plan
    analysis["active_plan"] = None
    analysis["progress"] = []
    _operation(
        workspace,
        state="idle",
        stage="analysis_preparation",
        code="analysis_prepared",
        message="The exact analysis plan is prepared and awaits explicit confirmation.",
    )
    _validate_transition(workspace)
    return plan


def pending_plan_matches_controls(
    workspace: Mapping[str, Any],
    *,
    topic: str,
    dimension: str,
    top_k: int,
) -> bool:
    """Check passive widget/readiness drift without importing analysis backends."""
    analysis = workspace.get("analysis")
    if not isinstance(analysis, Mapping):
        return False
    pending = analysis.get("pending_plan")
    readiness = workspace.get("readiness")
    if not isinstance(pending, Mapping) or not isinstance(readiness, Mapping):
        return False
    try:
        normalized_topic = unicodedata.normalize("NFC", topic).strip()
    except Exception:
        return False
    return (
        readiness.get("state") == "ready"
        and readiness.get("analysis_eligible") is True
        and pending.get("topic") == normalized_topic
        and pending.get("selected_dimension") == dimension
        and pending.get("top_k") == top_k
        and pending.get("corpus_id") == workspace.get("corpus_id")
        and pending.get("index_id") == workspace.get("index_id")
        and pending.get("index_generation") == workspace.get("index_generation")
    )


def invalidate_pending_plan(workspace: dict[str, Any]) -> None:
    """Invalidate a stale confirmation without executing or touching runtime services."""
    analysis = _analysis_state(workspace)
    analysis["pending_plan"] = None
    analysis["active_plan"] = None
    _operation(
        workspace,
        state="failed",
        stage="analysis_preparation",
        code="prepared_plan_stale",
        message="Inputs or readiness changed. Prepare the exact analysis plan again.",
    )
    _validate_transition(workspace)


def _runtime_workspace_key(plan: Mapping[str, Any]) -> tuple[str, ...]:
    haiku = plan["haiku_model"]
    sonnet = plan["sonnet_model"]
    prompts = plan["prompt_hashes"]
    return (
        str(plan["corpus_id"]),
        str(plan["index_id"]),
        str(plan["index_generation"]),
        str(plan["software_commit"]),
        str(plan["client_policy_id"]),
        str(haiku["id"]),
        str(haiku["revision"]),
        str(sonnet["id"]),
        str(sonnet["revision"]),
        str(prompts["extraction"]),
        str(prompts["synthesis"]),
        str(prompts["repair"]),
    )


def _run_matches_plan(run: Any, plan: Mapping[str, Any]) -> bool:
    return (
        run.corpus_id == plan["corpus_id"]
        and run.index_id == plan["index_id"]
        and run.software_commit == plan["software_commit"]
        and run.client_policy_id == plan["client_policy_id"]
        and dict(run.haiku_model) == plan["haiku_model"]
        and dict(run.sonnet_model) == plan["sonnet_model"]
        and dict(run.prompt_hashes) == plan["prompt_hashes"]
    )


def _runtime_workspace(
    workspace: dict[str, Any],
    plan: Mapping[str, Any],
    *,
    services: ExecutionServices,
    fixed_inputs: FixedLocalInputs,
    get_cached_workspace: Callable[[tuple[str, ...]], Any | None],
    cache_workspace: Callable[[tuple[str, ...], Any], None],
) -> Any:
    key = _runtime_workspace_key(plan)
    runtime = get_cached_workspace(key)
    portable_runs = [services.restore_run(record) for record in _analysis_state(workspace)["runs"]]
    matching_runs = [run for run in portable_runs if _run_matches_plan(run, plan)]
    if runtime is None:
        runtime = services.workspace_factory(
            corpus_id=plan["corpus_id"],
            index_id=plan["index_id"],
            index_dir=(
                fixed_inputs.index_root
                / services.generations_directory
                / str(plan["index_generation"])
            ),
            chunks_path=fixed_inputs.chunks_path,
            software_commit=plan["software_commit"],
            client_policy_id=plan["client_policy_id"],
            haiku_model=plan["haiku_model"],
            sonnet_model=plan["sonnet_model"],
            prompt_hashes=plan["prompt_hashes"],
            analysis_runs=list(matching_runs),
        )
        cache_workspace(key, runtime)
        return runtime

    runtime.analysis_runs[:] = matching_runs
    return runtime


def _progress_record(event: Any) -> dict[str, Any]:
    return {
        "sequence": event.sequence,
        "stage": event.stage,
        "state": event.state,
        "dimension": event.dimension,
        "dimension_index": event.dimension_index,
        "total_dimensions": event.total_dimensions,
        "item_count": event.item_count,
        "logical_run_key": event.logical_run_key,
    }


def _portable_runs_with_record(
    workspace: dict[str, Any],
    run: Any,
) -> list[dict[str, Any]]:
    try:
        record = run.to_dict()
        candidate_workspace = json.loads(json.dumps(workspace, ensure_ascii=False, allow_nan=False))
    except Exception:
        raise _SafeAnalysisFailure(
            "persistence_failed",
            "Completed analysis data did not pass portable-state safety validation.",
        ) from None

    candidate_analysis = _analysis_state(candidate_workspace)
    portable = list(candidate_analysis["runs"])
    positions = {record["run_id"]: index for index, record in enumerate(portable)}
    position = positions.get(record["run_id"])
    if position is None:
        portable.append(record)
    else:
        portable[position] = record
    candidate_analysis["runs"] = portable
    try:
        _validate_transition(candidate_workspace)
    except Exception:
        raise _SafeAnalysisFailure(
            "persistence_failed",
            "Completed analysis data did not pass portable-state safety validation.",
        ) from None
    return portable


def _persist_portable_run(
    workspace: dict[str, Any],
    run: Any,
    *,
    prior_callback: Callable[[Any], None] | None = None,
) -> None:
    portable = _portable_runs_with_record(workspace, run)
    if prior_callback is not None:
        prior_callback(run)
    _analysis_state(workspace)["runs"] = portable
    _validate_transition(workspace)


def _sync_portable_runs(workspace: dict[str, Any], runtime: Any) -> list[dict[str, Any]]:
    for run in runtime.analysis_runs:
        _persist_portable_run(workspace, run)
    portable = list(_analysis_state(workspace)["runs"])
    return portable


def _completed_outcome_state(runs: list[dict[str, Any]]) -> str:
    statuses = [
        run.get("sprint2_result", {}).get("status")
        for run in runs
        if isinstance(run.get("sprint2_result"), Mapping)
    ]
    if not statuses:
        return "failed"
    if all(status == "failed" for status in statuses):
        return "failed"
    if "failed" in statuses or "partial" in statuses:
        return "partial"
    if "degraded" in statuses:
        return "degraded"
    return "success"


def _execution_failure_code(exc: Exception, services: ExecutionServices) -> str:
    if isinstance(exc, services.duplicate_error_type):
        return "duplicate_run_blocked"
    if isinstance(exc, services.provider_error_type):
        record = getattr(exc, "record", None)
        code = getattr(record, "code", None)
        if code in _PROVIDER_FAILURE_MESSAGES:
            return str(code)
    return "analysis_failed"


def _execution_failure_message(code: str) -> str:
    if code == "duplicate_run_blocked":
        return "An identical run was blocked before retrieval or provider calls."
    return _PROVIDER_FAILURE_MESSAGES.get(
        code,
        "The confirmed analysis failed safely without exposing runtime details.",
    )


def execute_prepared_plan(
    workspace: dict[str, Any],
    *,
    scope: str,
    topic: str,
    dimension: str,
    top_k: int,
    get_index_handle: Callable[[str, str, str], Any | None],
    get_cached_workspace: Callable[[tuple[str, ...]], Any | None],
    cache_workspace: Callable[[tuple[str, ...], Any], None],
    contracts: AnalysisContracts | None = None,
    execution_services: ExecutionServices | None = None,
    software_commit_resolver: Callable[[], str] = resolve_software_commit,
    fixed_inputs: FixedLocalInputs = DEFAULT_FIXED_LOCAL_INPUTS,
    client: Any = _CLIENT_NOT_SUPPLIED,
) -> list[dict[str, Any]]:
    """Consume one exact confirmation and invoke only the shared prepared service."""
    analysis = _analysis_state(workspace)
    pending = analysis.get("pending_plan")

    try:
        authenticated_pending = _authenticate_pending_plan(pending)
        handle = _runtime_handle(workspace, get_index_handle)
        del handle
        active_contracts = contracts or _default_analysis_contracts()
        current_plan = _build_plan(
            workspace,
            scope=scope,
            topic=topic,
            dimension=dimension,
            top_k=top_k,
            contracts=active_contracts,
            software_commit_resolver=software_commit_resolver,
        )
        if authenticated_pending != current_plan:
            raise _SafeAnalysisFailure(
                "prepared_plan_stale",
                "Inputs or identities changed. Prepare the exact analysis plan again.",
            )
        validated_plan = current_plan
        services = execution_services or _default_execution_services()
        runtime = _runtime_workspace(
            workspace,
            validated_plan,
            services=services,
            fixed_inputs=fixed_inputs,
            get_cached_workspace=get_cached_workspace,
            cache_workspace=cache_workspace,
        )
    except _SafeAnalysisFailure as failure:
        _record_failure(workspace, failure, stage="analysis_execution")
        return []
    except Exception:
        analysis_operation_failed(workspace, "execute")
        return []

    prior_run_ids = {record["run_id"] for record in analysis["runs"]}
    analysis["pending_plan"] = None
    analysis["active_plan"] = {
        "plan_id": validated_plan["plan_id"],
        "scope": validated_plan["scope"],
        "logical_run_keys": list(validated_plan["logical_run_keys"]),
    }
    analysis["progress"] = []
    _operation(
        workspace,
        state="running",
        stage="analysis_execution",
        code="analysis_running",
        message="The explicitly confirmed analysis is running.",
    )
    _validate_transition(workspace)

    def progress_callback(event: Any) -> None:
        analysis["progress"].append(_progress_record(event))
        _validate_transition(workspace)

    duplicate_keys = tuple(validated_plan["duplicate_logical_run_keys"])
    authorization = services.authorization_factory(duplicate_keys) if duplicate_keys else None
    requests = [services.restore_request(record) for record in validated_plan["requests"]]
    execution_error: Exception | None = None
    prior_persist_callback = runtime.persist_callback

    def persist_callback(run: Any) -> None:
        _persist_portable_run(
            workspace,
            run,
            prior_callback=prior_persist_callback,
        )

    runtime.persist_callback = persist_callback
    try:
        common_kwargs = {
            "progress_callback": progress_callback,
            "client_policy": services.interactive_policy,
            "completed_rerun_authorization": authorization,
        }
        if validated_plan["scope"] == SCOPE_ONE:
            if client is _CLIENT_NOT_SUPPLIED:
                services.analyze(requests[0], runtime, **common_kwargs)
            else:
                services.analyze(requests[0], runtime, client, **common_kwargs)
        else:
            if client is _CLIENT_NOT_SUPPLIED:
                services.analyze_all(requests[0], runtime, **common_kwargs)
            else:
                services.analyze_all(requests[0], runtime, client, **common_kwargs)
    except Exception as exc:
        execution_error = exc
    finally:
        runtime.persist_callback = prior_persist_callback

    try:
        portable_runs = _sync_portable_runs(workspace, runtime)
    except _SafeAnalysisFailure as failure:
        execution_error = failure
        portable_runs = list(analysis["runs"])

    new_runs = [record for record in portable_runs if record["run_id"] not in prior_run_ids]
    new_run_ids = [record["run_id"] for record in new_runs]
    analysis["active_plan"] = None
    if execution_error is None:
        outcome_state = _completed_outcome_state(new_runs)
        workspace["outcome"] = {
            "state": outcome_state,
            "run_ids": new_run_ids,
            "message": "The confirmed analysis completed and its portable runs were preserved.",
        }
        _operation(
            workspace,
            state="idle",
            stage="analysis_execution",
            code="analysis_completed",
            message="The explicitly confirmed analysis completed.",
        )
    else:
        if new_runs:
            workspace["outcome"] = {
                "state": "partial",
                "run_ids": new_run_ids,
                "message": (
                    "Earlier dimensions completed and were preserved before a later failure."
                ),
            }
            code = "partial_all_dimension_run"
            message = "The all-dimension run stopped safely after preserving completed work."
        else:
            workspace["outcome"] = {
                "state": "failed",
                "run_ids": [],
                "message": "No new analysis run completed.",
            }
            if isinstance(execution_error, _SafeAnalysisFailure):
                code = execution_error.code
                message = execution_error.message
            else:
                code = _execution_failure_code(execution_error, services)
                message = _execution_failure_message(code)
        _operation(
            workspace,
            state="failed",
            stage="analysis_execution",
            code=code,
            message=message,
        )
    _validate_transition(workspace)
    return new_runs
