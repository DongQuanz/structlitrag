"""Streamlit resource boundary for validated immutable index handles."""

from __future__ import annotations

from typing import Any

import streamlit as st


@st.cache_resource(show_spinner=False)
def _index_handle_registry() -> dict[tuple[str, str, str], Any]:
    """Return the T02-owned runtime registry; never place it in session state."""
    return {}


@st.cache_resource(show_spinner=False)
def _analysis_workspace_registry() -> dict[tuple[str, ...], Any]:
    """Return the T03-owned runtime registry; never place it in session state."""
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
