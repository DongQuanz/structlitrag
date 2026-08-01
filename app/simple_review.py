"""Portable state and runtime-only orchestration for the guided review UI.

This module is passive at import time. Heavy index, retrieval, synthesis, ingestion, and
provider modules are imported only from the explicit Generate action. The fixed catalog is
the sole passive application read and is limited to local manifest/chunk validation.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st

from src.dimensions import CANONICAL_DIMENSIONS

SIMPLE_REVIEW_SESSION_KEY = "simple_review"
SIMPLE_REVIEW_WIDGET_PREFIX = "simple_review_"
SIMPLE_REVIEW_SCHEMA_VERSION = 1
FIXED_SOURCE = "fixed_local"
ARXIV_SOURCE = "arxiv"
SOURCE_LABELS = {
    FIXED_SOURCE: "Fixed corpus",
    ARXIV_SOURCE: "arXiv",
}
DEFAULT_ARXIV_RESULT_LIMIT = 10
MAX_SELECTED_PAPERS = 10

_STATE_FIELDS = {
    "schema_version",
    "source_mode",
    "topic",
    "fixed_catalog",
    "search",
    "selected_paper_ids",
    "dimensions",
    "result_ref",
    "notice",
}
_FORBIDDEN_STATE_KEYS = {
    "api_key",
    "client",
    "chunks",
    "exception",
    "handle",
    "index_root",
    "local_path",
    "path",
    "pdf_path",
    "provider_payload",
    "raw_exception",
    "secret",
    "service",
    "traceback",
}
_NOTICE_LEVELS = {"info", "warning", "error"}
_SAFE_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_PROGRESS_LABELS = {
    "preparation": "Preparing papers",
    "indexing": "Preparing search index",
    "analysis": "Analyzing dimensions",
    "matrix": "Writing review",
    "review_rendering": "Writing review",
}


@dataclass(frozen=True)
class SimpleReviewServices:
    """Optional runtime-only boundaries used by deterministic AppTests."""

    fixed_catalog_loader: Callable[[], Any] | None = None
    search_service: Callable[[str, int], Any] | None = None
    policy_factory: Callable[[], tuple[Any, Any, Any]] | None = None
    service_factory: Callable[..., Any] | None = None


class _InactiveSourceAdapter:
    """Fail closed if the generic service ever selects the inactive source."""

    def prepare(self, _request: Any) -> Any:
        raise RuntimeError("inactive review source adapter cannot prepare papers")


@st.cache_resource(show_spinner=False)
def _runtime_registry() -> dict[tuple[str, str], Any]:
    """Keep catalogs, search authority, services, and results outside session state."""
    return {}


_TEST_SERVICES: SimpleReviewServices | None = None


def set_simple_review_services_for_testing(services: SimpleReviewServices | None) -> None:
    """Install deterministic process-local boundaries without using session state."""
    global _TEST_SERVICES
    if services is not None and not isinstance(services, SimpleReviewServices):
        raise TypeError("services must be SimpleReviewServices or null")
    _TEST_SERVICES = services


def clear_simple_review_runtime() -> None:
    """Clear only T04 runtime objects; never delete local generated artifacts."""
    _runtime_registry().clear()


def start_another_review(session_state: MutableMapping[str, Any]) -> None:
    """Clear only guided portable/widget/runtime authority without deleting artifacts."""
    from app.runtime_cache import clear_topic_search_resource_cache

    clear_simple_review_runtime()
    clear_topic_search_resource_cache()
    session_state.pop(SIMPLE_REVIEW_SESSION_KEY, None)
    for key in tuple(session_state):
        if isinstance(key, str) and key.startswith(SIMPLE_REVIEW_WIDGET_PREFIX):
            session_state.pop(key, None)


def drop_simple_review_runtime(kind: str, identity: str) -> None:
    """Forget one exact runtime object for stale-authority recovery tests."""
    if kind not in {"catalog", "search", "service", "result"}:
        raise ValueError("unsupported guided-review runtime resource kind")
    _runtime_registry().pop((kind, identity), None)


def _initial_state() -> dict[str, Any]:
    return {
        "schema_version": SIMPLE_REVIEW_SCHEMA_VERSION,
        "source_mode": FIXED_SOURCE,
        "topic": "",
        "fixed_catalog": None,
        "search": None,
        "selected_paper_ids": [],
        "dimensions": list(CANONICAL_DIMENSIONS),
        "result_ref": None,
        "notice": None,
    }


def new_simple_review_state() -> dict[str, Any]:
    """Return detached, deterministic guided-UI state."""
    return deepcopy(_initial_state())


def _walk_portable(value: Any, location: str = "$") -> None:
    if value is None or isinstance(value, bool | int):
        return
    if isinstance(value, str):
        from app.readiness import is_path_safe_text

        if not is_path_safe_text(value):
            raise ValueError(f"portable state contains an unsafe local path at {location}")
        return
    if isinstance(value, float):
        raise ValueError(f"floating-point session value is forbidden at {location}")
    if isinstance(value, list):
        for index, item in enumerate(value):
            _walk_portable(item, f"{location}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"session key at {location} must be text")
            if key.casefold() in _FORBIDDEN_STATE_KEYS:
                raise ValueError(f"runtime or sensitive key is forbidden at {location}.{key}")
            _walk_portable(item, f"{location}.{key}")
        return
    raise TypeError(f"runtime value is forbidden at {location}: {type(value).__name__}")


def validate_simple_review_state(state: Mapping[str, Any]) -> None:
    """Require the exact schema and strict JSON portability."""
    if not isinstance(state, Mapping) or set(state) != _STATE_FIELDS:
        raise ValueError("guided review state fields are invalid")
    if state.get("schema_version") != SIMPLE_REVIEW_SCHEMA_VERSION:
        raise ValueError("guided review state schema is unsupported")
    if state.get("source_mode") not in SOURCE_LABELS:
        raise ValueError("guided review source mode is invalid")
    if not isinstance(state.get("topic"), str):
        raise ValueError("guided review topic must be text")
    selected = state.get("selected_paper_ids")
    if (
        not isinstance(selected, list)
        or any(not isinstance(item, str) or not item for item in selected)
        or len(selected) != len(set(selected))
        or len(selected) > MAX_SELECTED_PAPERS
    ):
        raise ValueError("guided review paper selection is invalid")
    dimensions = state.get("dimensions")
    if (
        not isinstance(dimensions, list)
        or len(dimensions) != len(set(dimensions))
        or dimensions != [item for item in CANONICAL_DIMENSIONS if item in dimensions]
    ):
        raise ValueError("guided review dimensions are invalid")
    notice = state.get("notice")
    if notice is not None:
        from app.readiness import is_path_safe_text

        if (
            not isinstance(notice, Mapping)
            or set(notice) != {"level", "code", "message"}
            or notice.get("level") not in _NOTICE_LEVELS
            or not isinstance(notice.get("code"), str)
            or _SAFE_CODE_RE.fullmatch(notice["code"]) is None
            or not is_path_safe_text(notice.get("message"))
        ):
            raise ValueError("guided review notice must be safe and contain no absolute path")
    _walk_portable(state)
    json.dumps(dict(state), ensure_ascii=False, allow_nan=False, sort_keys=True)


def initialize_simple_review_state(
    session_state: MutableMapping[str, Any],
) -> dict[str, Any]:
    """Initialize or safely reset only the guided portable record."""
    session_state.pop("workspace", None)
    current = session_state.get(SIMPLE_REVIEW_SESSION_KEY)
    if (
        not isinstance(current, dict)
        or current.get("schema_version") != SIMPLE_REVIEW_SCHEMA_VERSION
    ):
        current = new_simple_review_state()
        session_state[SIMPLE_REVIEW_SESSION_KEY] = current
    try:
        validate_simple_review_state(current)
    except (TypeError, ValueError):
        current = new_simple_review_state()
        session_state[SIMPLE_REVIEW_SESSION_KEY] = current
    return current


def _normalized_topic(value: str) -> str:
    return unicodedata.normalize("NFC", value).strip()


def _set_notice(state: dict[str, Any], level: str, code: str, message: str) -> None:
    state["notice"] = {"level": level, "code": code, "message": message}


def _invalidate_result(state: dict[str, Any]) -> None:
    state["result_ref"] = None


def synchronize_source_and_topic(
    state: dict[str, Any],
    *,
    source_mode: str,
    topic: str,
) -> bool:
    """Apply passive control changes and revoke incompatible authority."""
    if source_mode not in SOURCE_LABELS:
        raise ValueError("source mode is unsupported")
    normalized_topic = _normalized_topic(topic)
    changed = source_mode != state["source_mode"] or normalized_topic != state["topic"]
    if not changed:
        return False
    state["source_mode"] = source_mode
    state["topic"] = normalized_topic
    state["selected_paper_ids"] = []
    state["search"] = None
    _invalidate_result(state)
    state["notice"] = None
    validate_simple_review_state(state)
    return True


def _cache_runtime(kind: str, identity: str, value: Any) -> Any:
    if kind not in {"catalog", "search", "service", "result"}:
        raise ValueError("unsupported guided-review runtime resource kind")
    if not isinstance(identity, str) or not identity:
        raise ValueError("runtime resource identity must be non-empty text")
    _runtime_registry()[(kind, identity)] = value
    return value


def _get_runtime(kind: str, identity: str | None) -> Any | None:
    if not isinstance(identity, str) or not identity:
        return None
    return _runtime_registry().get((kind, identity))


def _default_fixed_catalog_loader() -> Any:
    from app.readiness import DEFAULT_FIXED_LOCAL_INPUTS
    from src.application.fixed_corpus_selection import load_fixed_corpus_catalog

    return load_fixed_corpus_catalog(
        DEFAULT_FIXED_LOCAL_INPUTS.manifest_path,
        DEFAULT_FIXED_LOCAL_INPUTS.chunks_path,
    )


def resolve_fixed_catalog(state: dict[str, Any]) -> Any | None:
    """Resolve/cache the validated local catalog without index or model work."""
    if state["source_mode"] != FIXED_SOURCE:
        return None
    record = state.get("fixed_catalog")
    record_id = record.get("catalog_id") if isinstance(record, Mapping) else None
    cached = _get_runtime("catalog", record_id)
    if cached is not None and getattr(cached, "to_dict", lambda: None)() == dict(record):
        return cached
    loader = (
        _TEST_SERVICES.fixed_catalog_loader
        if _TEST_SERVICES is not None and _TEST_SERVICES.fixed_catalog_loader is not None
        else _default_fixed_catalog_loader
    )
    try:
        catalog = loader()
        portable = catalog.to_dict()
        catalog_id = portable["catalog_id"]
        json.dumps(portable, ensure_ascii=False, allow_nan=False, sort_keys=True)
    except Exception:
        state["fixed_catalog"] = None
        state["selected_paper_ids"] = []
        _invalidate_result(state)
        _set_notice(
            state,
            "error",
            "fixed_catalog_unavailable",
            "The fixed corpus is unavailable. Check the local corpus configuration.",
        )
        validate_simple_review_state(state)
        return None
    if record_id != catalog_id:
        state["selected_paper_ids"] = []
        _invalidate_result(state)
    state["fixed_catalog"] = portable
    notice = state.get("notice")
    if isinstance(notice, Mapping) and notice.get("code") == "fixed_catalog_unavailable":
        state["notice"] = None
    _cache_runtime("catalog", catalog_id, catalog)
    validate_simple_review_state(state)
    return catalog


def _default_search_service(topic: str, result_limit: int) -> Any:
    from src.application.discovery import LiteratureSearchRequest, search_literature

    request = LiteratureSearchRequest.create(topic=topic, result_limit=result_limit)
    return search_literature(request)


def search_arxiv_papers(state: dict[str, Any]) -> Any | None:
    """Perform exactly one explicit metadata search and retain its exact authority."""
    if state["source_mode"] != ARXIV_SOURCE:
        raise ValueError("arXiv search is unavailable for the fixed source")
    if not state["topic"]:
        _set_notice(state, "warning", "topic_required", "Enter a topic before searching.")
        return None
    service = (
        _TEST_SERVICES.search_service
        if _TEST_SERVICES is not None and _TEST_SERVICES.search_service is not None
        else _default_search_service
    )
    try:
        result = service(state["topic"], DEFAULT_ARXIV_RESULT_LIMIT)
        status = getattr(getattr(result, "status", None), "value", None)
        if status not in {"success", "partial"} or not getattr(result, "papers", ()):
            raise ValueError("search did not return usable portable papers")
        portable = result.to_dict()
        result_id = portable["result_id"]
        json.dumps(portable, ensure_ascii=False, allow_nan=False, sort_keys=True)
        from app.runtime_cache import cache_topic_resource

        cache_topic_resource("search", result_id, result)
    except Exception:
        state["search"] = None
        state["selected_paper_ids"] = []
        _invalidate_result(state)
        _set_notice(
            state,
            "error",
            "search_unavailable",
            "Search is unavailable right now. Run Search again.",
        )
        validate_simple_review_state(state)
        return None
    state["search"] = portable
    state["selected_paper_ids"] = []
    _invalidate_result(state)
    if status == "partial":
        _set_notice(
            state,
            "warning",
            "search_partial",
            "Some search records were unavailable, but the papers shown can still be used.",
        )
    else:
        state["notice"] = None
    _cache_runtime("search", result_id, result)
    validate_simple_review_state(state)
    return result


def resolve_arxiv_search(state: dict[str, Any]) -> Any | None:
    """Resolve retained object-identical authority without silently searching."""
    if state["source_mode"] != ARXIV_SOURCE:
        return None
    record = state.get("search")
    if not isinstance(record, Mapping):
        return None
    request = record.get("request")
    if not isinstance(request, Mapping) or request.get("topic") != state["topic"]:
        state["search"] = None
        state["selected_paper_ids"] = []
        _invalidate_result(state)
        _set_notice(state, "info", "stale_search", "The topic changed. Run Search again.")
        return None
    result_id = record.get("result_id")
    result = _get_runtime("search", result_id if isinstance(result_id, str) else None)
    if result is None or getattr(result, "to_dict", lambda: None)() != dict(record):
        state["search"] = None
        state["selected_paper_ids"] = []
        _invalidate_result(state)
        _set_notice(
            state,
            "info",
            "search_authority_missing",
            "The retained search is no longer available. Run Search again.",
        )
        validate_simple_review_state(state)
        return None
    return result


def presentation_papers(state: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    """Return only normalized metadata allowed in the paper selector."""
    source = (
        state.get("fixed_catalog")
        if state.get("source_mode") == FIXED_SOURCE
        else state.get("search")
    )
    records = source.get("papers") if isinstance(source, Mapping) else None
    if not isinstance(records, list):
        return ()
    from app.result_presentation import is_safe_presentation_text

    safe: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in records[:MAX_SELECTED_PAPERS]:
        if not isinstance(record, Mapping):
            continue
        paper_id = record.get("paper_id")
        title = record.get("title")
        authors = record.get("authors")
        year = record.get("year")
        if (
            not isinstance(paper_id, str)
            or paper_id in seen
            or not is_safe_presentation_text(title)
            or not isinstance(authors, list)
            or not authors
            or any(not is_safe_presentation_text(author) for author in authors)
            or isinstance(year, bool)
            or not isinstance(year, int)
        ):
            continue
        seen.add(paper_id)
        safe.append(
            {
                "paper_id": paper_id,
                "title": title,
                "authors": list(authors),
                "year": year,
            }
        )
    return tuple(safe)


def update_paper_selection(state: dict[str, Any], paper_ids: Sequence[str]) -> bool:
    """Store a bounded exact selection and passively revoke the displayed result."""
    available = {paper["paper_id"] for paper in presentation_papers(state)}
    selected = list(paper_ids)
    if (
        len(selected) != len(set(selected))
        or len(selected) > MAX_SELECTED_PAPERS
        or any(paper_id not in available for paper_id in selected)
    ):
        raise ValueError("paper selection is outside the current source authority")
    if selected == state["selected_paper_ids"]:
        return False
    state["selected_paper_ids"] = selected
    _invalidate_result(state)
    validate_simple_review_state(state)
    return True


def update_dimensions(state: dict[str, Any], dimensions: Sequence[str]) -> bool:
    """Store a canonical subset and passively revoke the displayed result."""
    supplied = tuple(dimensions)
    canonical = [dimension for dimension in CANONICAL_DIMENSIONS if dimension in supplied]
    if len(supplied) != len(set(supplied)) or tuple(canonical) != supplied:
        raise ValueError("dimensions must be a unique canonical subset in canonical order")
    if canonical == state["dimensions"]:
        return False
    state["dimensions"] = canonical
    _invalidate_result(state)
    validate_simple_review_state(state)
    return True


def source_authority_id(state: Mapping[str, Any]) -> str | None:
    record = (
        state.get("fixed_catalog")
        if state.get("source_mode") == FIXED_SOURCE
        else state.get("search")
    )
    key = "catalog_id" if state.get("source_mode") == FIXED_SOURCE else "result_id"
    value = record.get(key) if isinstance(record, Mapping) else None
    return value if isinstance(value, str) and value else None


def paper_widget_authority_key(state: Mapping[str, Any]) -> str:
    """Return a deterministic key that cannot revive selection across a topic reset."""
    payload = {
        "source_mode": state.get("source_mode"),
        "topic": state.get("topic"),
        "source_authority_id": source_authority_id(state),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:12]


def control_authority_id(state: Mapping[str, Any]) -> str:
    """Bind a displayed result reference to all user-controlled authority."""
    payload = {
        "schema_version": SIMPLE_REVIEW_SCHEMA_VERSION,
        "source_mode": state.get("source_mode"),
        "topic": state.get("topic"),
        "source_authority_id": source_authority_id(state),
        "selected_paper_ids": list(state.get("selected_paper_ids", [])),
        "dimensions": list(state.get("dimensions", [])),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def generation_unavailable_reason(state: Mapping[str, Any]) -> str | None:
    """Return concise user guidance while keeping one always-visible Generate action."""
    if not state.get("topic"):
        return "Enter a topic to continue."
    if source_authority_id(state) is None:
        return (
            "Check the local corpus configuration."
            if state.get("source_mode") == FIXED_SOURCE
            else "Run Search again."
        )
    available = {paper["paper_id"] for paper in presentation_papers(state)}
    selected = state.get("selected_paper_ids", [])
    if len(selected) < 2:
        return "Select at least two papers."
    if any(paper_id not in available for paper_id in selected):
        return "A selected paper is no longer available. Choose papers again."
    if not state.get("dimensions"):
        return "Select at least one canonical dimension."
    return None


def build_default_review_policies() -> tuple[Any, Any, Any]:
    """Build accepted typed policies locally without constructing a provider client."""
    from app.analysis import (
        DEFAULT_TOP_K,
        EXTRACTION_POLICY_VERSION,
        RETRIEVAL_POLICY_VERSION,
        SEARCH_K,
        SYNTHESIS_POLICY_VERSION,
        resolve_software_commit,
    )
    from src.application.client_policy import INTERACTIVE_CLIENT_POLICY
    from src.application.index_service import DEFAULT_INDEX_CONFIG
    from src.application.models import (
        ReviewAnalysisPolicy,
        ReviewIndexPolicy,
        ReviewModelIdentity,
        ReviewPromptHashes,
    )
    from src.application.orchestrator import (
        DEFAULT_HAIKU_MODEL,
        DEFAULT_PROMPT_HASHES,
        DEFAULT_SONNET_MODEL,
    )

    index = ReviewIndexPolicy.create(
        provider=DEFAULT_INDEX_CONFIG.provider,
        model=DEFAULT_INDEX_CONFIG.model,
        revision=DEFAULT_INDEX_CONFIG.revision,
        dimension=DEFAULT_INDEX_CONFIG.dimension,
        normalized=DEFAULT_INDEX_CONFIG.normalized,
        index_type=DEFAULT_INDEX_CONFIG.index_type,
        metadata_schema_version=DEFAULT_INDEX_CONFIG.metadata_schema_version,
    )
    analysis = ReviewAnalysisPolicy.create(
        software_commit=resolve_software_commit(),
        top_k=DEFAULT_TOP_K,
        search_k=SEARCH_K,
        retrieval_policy_version=RETRIEVAL_POLICY_VERSION,
        extraction_policy_version=EXTRACTION_POLICY_VERSION,
        synthesis_policy_version=SYNTHESIS_POLICY_VERSION,
        client_policy_id=INTERACTIVE_CLIENT_POLICY.policy_id,
        haiku_model=ReviewModelIdentity(**DEFAULT_HAIKU_MODEL),
        sonnet_model=ReviewModelIdentity(**DEFAULT_SONNET_MODEL),
        prompt_hashes=ReviewPromptHashes(**DEFAULT_PROMPT_HASHES),
    )
    return index, analysis, INTERACTIVE_CLIENT_POLICY


def _selected_identities(state: Mapping[str, Any], authority: Any) -> tuple[Any, ...]:
    from src.application.models import SelectedPaperIdentity

    registry = {paper.paper_id: paper for paper in authority.papers}
    try:
        return tuple(
            sorted(
                (
                    SelectedPaperIdentity.create(
                        paper_id=registry[paper_id].paper_id,
                        source_version=registry[paper_id].source_version,
                    )
                    for paper_id in state["selected_paper_ids"]
                ),
                key=lambda paper: (paper.paper_id, paper.source_version),
            )
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("selected paper authority is stale") from exc


def _default_service_factory(
    *,
    source_mode: str,
    authority: Any,
    selected_papers: tuple[Any, ...],
) -> Any:
    from app.readiness import DEFAULT_FIXED_LOCAL_INPUTS
    from app.topic_workflow import TOPIC_WORKSPACE_ROOT
    from src.application.arxiv_review import ArxivReviewSourceAdapter
    from src.application.fixed_corpus_selection import FixedLocalReviewSourceAdapter
    from src.application.models import ReviewSourceMode
    from src.application.review_generation import ReviewGenerationService

    inactive = _InactiveSourceAdapter()
    if source_mode == FIXED_SOURCE:
        retained_runs: list[Any] = []
        state_home = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
        active = FixedLocalReviewSourceAdapter(
            manifest_path=DEFAULT_FIXED_LOCAL_INPUTS.manifest_path,
            chunks_path=DEFAULT_FIXED_LOCAL_INPUTS.chunks_path,
            selected_papers=selected_papers,
            derived_workspace_root=state_home / "structlitrag" / "simple-review",
            existing_analysis_runs=retained_runs,
            persist_analysis_run=retained_runs.append,
        )
        adapters = {
            ReviewSourceMode.FIXED_LOCAL: active,
            ReviewSourceMode.ARXIV: inactive,
        }
    else:
        active = ArxivReviewSourceAdapter(authority, workspace_root=TOPIC_WORKSPACE_ROOT)
        adapters = {
            ReviewSourceMode.FIXED_LOCAL: inactive,
            ReviewSourceMode.ARXIV: active,
        }
    return ReviewGenerationService(adapters)


def _service_cache_id(state: Mapping[str, Any], selected_papers: Sequence[Any]) -> str:
    payload = {
        "source_mode": state["source_mode"],
        "source_authority_id": source_authority_id(state),
        "selected_papers": [paper.to_dict() for paper in selected_papers],
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _runtime_service(
    state: Mapping[str, Any],
    *,
    authority: Any,
    selected_papers: tuple[Any, ...],
) -> Any:
    service_id = _service_cache_id(state, selected_papers)
    cached = _get_runtime("service", service_id)
    if cached is not None:
        return cached
    factory = (
        _TEST_SERVICES.service_factory
        if _TEST_SERVICES is not None and _TEST_SERVICES.service_factory is not None
        else _default_service_factory
    )
    service = factory(
        source_mode=state["source_mode"],
        authority=authority,
        selected_papers=selected_papers,
    )
    return _cache_runtime("service", service_id, service)


def _bridge_workspace(state: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "topic_workflow": {
            "query": state["topic"],
            "result_limit": DEFAULT_ARXIV_RESULT_LIMIT,
            "search": deepcopy(state["search"]),
            "selected_paper_ids": list(state["selected_paper_ids"]),
        }
    }


def _safe_generation_message(exc: Exception, *, source_mode: str) -> str:
    """Translate known failures without exposing diagnostics, paths, or provider details."""
    code = getattr(exc, "code", None)
    if code in {
        "search_failed",
        "search_result_invalid",
        "search_unavailable",
        "stale_search_result",
    }:
        return "The retained search is unavailable. Run Search again."
    if code in {
        "duplicate_selected_papers",
        "fewer_than_two_selected_papers",
        "selected_paper_absent",
        "selected_paper_invalid",
        "selected_source_version_mismatch",
        "source_mode_mismatch",
    }:
        return "The paper selection is no longer valid. Choose papers again."
    if code in {
        "candidate_validation_failed",
        "chunk_failed",
        "download_failed",
        "empty_parsed_text",
        "finalized_corpus_invalid",
        "fewer_than_two_usable_papers",
        "invalid_pdf",
        "parse_failed",
        "scanned_unsupported",
        "selected_papers_incomplete",
    }:
        return "Some selected papers could not be prepared. Choose different papers and try again."
    if source_mode == FIXED_SOURCE and code == "fixed_catalog_unavailable":
        return "The fixed corpus is unavailable. Check the local corpus configuration."
    return "The literature review could not be generated. Click Generate again."


def generate_review(
    state: dict[str, Any],
    *,
    progress_callback: Callable[[Any], None] | None = None,
) -> Any:
    """Execute the sole unified generation boundary after an explicit click."""
    unavailable = generation_unavailable_reason(state)
    if unavailable is not None:
        _set_notice(state, "warning", "generation_not_ready", unavailable)
        return None
    authority = (
        resolve_fixed_catalog(state)
        if state["source_mode"] == FIXED_SOURCE
        else resolve_arxiv_search(state)
    )
    if authority is None:
        return None
    try:
        selected_papers = _selected_identities(state, authority)
        policy_factory = (
            _TEST_SERVICES.policy_factory
            if _TEST_SERVICES is not None and _TEST_SERVICES.policy_factory is not None
            else build_default_review_policies
        )
        index_policy, analysis_policy, client_policy = policy_factory()
        service = _runtime_service(
            state,
            authority=authority,
            selected_papers=selected_papers,
        )
        if state["source_mode"] == FIXED_SOURCE:
            from src.application.models import GenerateReviewRequest, ReviewSourceMode

            request = GenerateReviewRequest.create(
                source_mode=ReviewSourceMode.FIXED_LOCAL,
                topic=state["topic"],
                selected_papers=selected_papers,
                dimensions=tuple(state["dimensions"]),
                index_policy=index_policy,
                analysis_policy=analysis_policy,
            )
            result = service.generate(
                request,
                client_policy=client_policy,
                progress_callback=progress_callback,
            )
        else:
            from app.topic_workflow import generate_arxiv_review

            result = generate_arxiv_review(
                _bridge_workspace(state),
                service=service,
                index_policy=index_policy,
                analysis_policy=analysis_policy,
                dimensions=tuple(state["dimensions"]),
                client_policy=client_policy,
                progress_callback=progress_callback,
            )
        from src.application.models import GenerateReviewResult

        if not isinstance(result, GenerateReviewResult):
            raise TypeError("generation service returned an invalid result")
        result = GenerateReviewResult.from_dict(result.to_dict())
    except Exception as exc:
        _set_notice(
            state,
            "error",
            "generation_failed",
            _safe_generation_message(exc, source_mode=state["source_mode"]),
        )
        _invalidate_result(state)
        validate_simple_review_state(state)
        return None
    authority_id = control_authority_id(state)
    state["result_ref"] = {
        "result_id": result.result_id,
        "request_id": result.request.request_id,
        "authority_id": authority_id,
        "status": result.status.value,
    }
    state["notice"] = None
    _cache_runtime("result", result.result_id, result)
    validate_simple_review_state(state)
    return result


def resolve_review_result(state: dict[str, Any]) -> Any | None:
    """Resolve a retained exact result without replaying generation."""
    reference = state.get("result_ref")
    if not isinstance(reference, Mapping):
        return None
    result_id = reference.get("result_id")
    result = _get_runtime("result", result_id if isinstance(result_id, str) else None)
    try:
        from src.application.models import GenerateReviewResult

        valid = (
            isinstance(result, GenerateReviewResult)
            and result.result_id == result_id
            and result.request.request_id == reference.get("request_id")
            and reference.get("authority_id") == control_authority_id(state)
        )
    except Exception:
        valid = False
    if valid:
        return result
    _invalidate_result(state)
    _set_notice(
        state,
        "info",
        "result_unavailable",
        "The saved review is no longer available. Click Generate again.",
    )
    validate_simple_review_state(state)
    return None


def progress_label(event: Any) -> str | None:
    """Map one accepted service stage to the four public labels."""
    stage = getattr(getattr(event, "stage", None), "value", getattr(event, "stage", None))
    state = getattr(getattr(event, "state", None), "value", getattr(event, "state", None))
    if state != "started":
        return None
    return _PROGRESS_LABELS.get(stage)


__all__ = [
    "ARXIV_SOURCE",
    "DEFAULT_ARXIV_RESULT_LIMIT",
    "FIXED_SOURCE",
    "MAX_SELECTED_PAPERS",
    "SIMPLE_REVIEW_SCHEMA_VERSION",
    "SIMPLE_REVIEW_SESSION_KEY",
    "SIMPLE_REVIEW_WIDGET_PREFIX",
    "SOURCE_LABELS",
    "SimpleReviewServices",
    "build_default_review_policies",
    "clear_simple_review_runtime",
    "control_authority_id",
    "drop_simple_review_runtime",
    "generate_review",
    "generation_unavailable_reason",
    "initialize_simple_review_state",
    "new_simple_review_state",
    "paper_widget_authority_key",
    "presentation_papers",
    "progress_label",
    "resolve_arxiv_search",
    "resolve_fixed_catalog",
    "resolve_review_result",
    "search_arxiv_papers",
    "set_simple_review_services_for_testing",
    "source_authority_id",
    "start_another_review",
    "synchronize_source_and_topic",
    "update_dimensions",
    "update_paper_selection",
    "validate_simple_review_state",
]
