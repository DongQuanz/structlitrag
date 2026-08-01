"""Streamlit resource boundary for validated immutable index handles."""

from __future__ import annotations

import re
from typing import Any

import streamlit as st

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@st.cache_resource(show_spinner=False)
def _index_handle_registry() -> dict[tuple[str, str, str], Any]:
    """Return the T02-owned runtime registry; never place it in session state."""
    return {}


@st.cache_resource(show_spinner=False)
def _analysis_workspace_registry() -> dict[tuple[str, ...], Any]:
    """Return the T03-owned runtime registry; never place it in session state."""
    return {}


@st.cache_resource(show_spinner=False)
def _source_lookup_registry() -> dict[str, Any]:
    """Return the T04-owned exact source lookup registry."""
    return {}


@st.cache_resource(show_spinner=False)
def _topic_resource_registry() -> dict[tuple[str, str], Any]:
    """Return runtime-only discovery, plan, corpus, and input resources."""
    return {}


def cache_index_handle(handle: Any) -> tuple[str, str, str]:
    """Cache one validated handle by portable corpus/index/generation identity."""
    status = handle.status
    lifecycle_state = getattr(status.state, "value", status.state)
    if lifecycle_state != "compatible" or status.safe_action != "reuse":
        raise ValueError("only a compatible validated index handle may be cached")
    key = (
        handle.manifest.corpus_id,
        handle.manifest.index_id,
        handle.generation,
    )
    if not all(isinstance(value, str) and value for value in key):
        raise ValueError("a cacheable index handle requires complete portable identity")
    _index_handle_registry()[key] = handle
    return key


def get_cached_index_handle(
    corpus_id: str,
    index_id: str,
    generation: str,
) -> Any | None:
    """Resolve a runtime handle without loading, inspecting, or building an index."""
    return _index_handle_registry().get((corpus_id, index_id, generation))


def clear_readiness_resource_cache() -> None:
    """Clear only the resource cache owned by the readiness UI."""
    _index_handle_registry.clear()


def get_cached_analysis_workspace(key: tuple[str, ...]) -> Any | None:
    """Resolve an analysis workspace without constructing clients or loading data."""
    return _analysis_workspace_registry().get(key)


def cache_analysis_workspace(key: tuple[str, ...], workspace: Any) -> None:
    """Cache one runtime-only analysis workspace by complete portable identity."""
    if not key or not all(isinstance(value, str) and value for value in key):
        raise ValueError("analysis workspace cache key must contain portable identities")
    _analysis_workspace_registry()[key] = workspace


def clear_analysis_resource_cache() -> None:
    """Clear only runtime analysis workspaces owned by the T03 UI."""
    _analysis_workspace_registry.clear()


def cache_source_lookup(lookup: Any) -> str:
    """Cache one immutable source lookup by its validated portable corpus identity."""
    corpus_id = getattr(lookup, "corpus_id", None)
    if not isinstance(corpus_id, str) or _SHA256_RE.fullmatch(corpus_id) is None:
        raise ValueError("source lookup cache key must be a portable corpus identity")
    _source_lookup_registry()[corpus_id] = lookup
    return corpus_id


def get_cached_source_lookup(corpus_id: str) -> Any | None:
    """Resolve exact source text without reading the filesystem."""
    if not isinstance(corpus_id, str) or _SHA256_RE.fullmatch(corpus_id) is None:
        return None
    return _source_lookup_registry().get(corpus_id)


def clear_source_resource_cache() -> None:
    """Clear only runtime source lookups owned by the T04 presentation."""
    _source_lookup_registry.clear()


def cache_topic_resource(kind: str, identity: str, value: Any) -> None:
    """Cache one topic-workflow resource behind a portable identity."""
    if kind not in {"search", "plan", "preparation", "inputs"}:
        raise ValueError("unsupported topic resource kind")
    if not isinstance(identity, str) or _SHA256_RE.fullmatch(identity) is None:
        raise ValueError("topic resource identity must be a portable SHA-256")
    _topic_resource_registry()[(kind, identity)] = value


def get_cached_topic_resource(kind: str, identity: str) -> Any | None:
    """Resolve a topic resource without granting any work authority."""
    if kind not in {"search", "plan", "preparation", "inputs"}:
        return None
    if not isinstance(identity, str) or _SHA256_RE.fullmatch(identity) is None:
        return None
    return _topic_resource_registry().get((kind, identity))


def clear_topic_resource_cache() -> None:
    """Forget application-owned runtime selections without deleting local corpora."""
    _topic_resource_registry.clear()


def clear_topic_search_resource_cache() -> None:
    """Forget only retained search authority while preserving other topic resources."""
    registry = _topic_resource_registry()
    for key in tuple(registry):
        if key[0] == "search":
            registry.pop(key, None)
