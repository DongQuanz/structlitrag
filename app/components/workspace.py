"""Serializable Streamlit workspace-shell state."""

from __future__ import annotations

from collections.abc import MutableMapping
from copy import deepcopy
from typing import Any

WORKSPACE_SESSION_KEY = "workspace"
WORKSPACE_SHELL_SCHEMA_VERSION = 1

_LEGACY_SESSION_KEYS = (
    "api_key",
    "api_key_input",
    "papers",
    "chunks",
    "index_ready",
    "matrix",
    "chunk_size",
    "overlap",
    "top_k",
)

_INITIAL_WORKSPACE_STATE = {
    "schema_version": WORKSPACE_SHELL_SCHEMA_VERSION,
    "source_mode": "fixed_local",
    "corpus_id": None,
    "index_id": None,
    "index_generation": None,
    "readiness": {
        "state": "not_ready",
        "reason": "No fixed/local corpus or compatible index is active.",
    },
    "operation": {
        "state": "idle",
        "stage": None,
        "message": None,
    },
    "outcome": {
        "state": "not_run",
        "run_ids": [],
        "message": None,
    },
}


def new_workspace_state() -> dict[str, Any]:
    """Return detached JSON-safe state containing identities, never runtime handles."""
    return deepcopy(_INITIAL_WORKSPACE_STATE)


def _remove_legacy_state(session_state: MutableMapping[str, Any]) -> None:
    for key in _LEGACY_SESSION_KEYS:
        session_state.pop(key, None)


def initialize_workspace_state(
    session_state: MutableMapping[str, Any],
) -> dict[str, Any]:
    """Initialize the shell once while preserving state across passive reruns.

    Serializable corpus/index identities belong in session state. Frozen service handles
    may be resource-cached by later readiness work; mutable clients and secrets never
    belong here.
    """
    _remove_legacy_state(session_state)
    if WORKSPACE_SESSION_KEY not in session_state:
        session_state[WORKSPACE_SESSION_KEY] = new_workspace_state()
    workspace = session_state[WORKSPACE_SESSION_KEY]
    if not isinstance(workspace, dict):
        raise TypeError("workspace session state must be a dictionary")
    return workspace


def reset_workspace_state(session_state: MutableMapping[str, Any]) -> dict[str, Any]:
    """Explicitly replace only the workspace shell and retired mock state."""
    _remove_legacy_state(session_state)
    workspace = new_workspace_state()
    session_state[WORKSPACE_SESSION_KEY] = workspace
    return workspace
