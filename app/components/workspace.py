"""Serializable UI-neutral workspace state retained for internal services."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, MutableMapping
from copy import deepcopy
from typing import Any

WORKSPACE_SESSION_KEY = "workspace"
WORKSPACE_SHELL_SCHEMA_VERSION = 4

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
    "corpus": {
        "source_mode": "fixed_local",
        "corpus_id": None,
        "fingerprint": None,
        "name": None,
        "paper_count": None,
        "chunk_count": None,
        "redistribution_policy": None,
        "rights_statuses": [],
        "licenses": [],
        "policy_warnings": [],
        "paper_registry": [],
    },
    "index": {
        "index_id": None,
        "fingerprint": None,
        "generation": None,
        "lifecycle_state": None,
        "safe_action": "inspect",
        "disposition": None,
        "embedding_provider": None,
        "embedding_model": None,
        "embedding_revision": None,
        "vector_dimension": None,
        "normalized": None,
        "index_type": None,
        "metadata_schema_version": None,
        "chunk_count": None,
        "reason_code": None,
        "warning": "Load and inspect the fixed/local corpus to determine index readiness.",
    },
    "readiness": {
        "state": "not_ready",
        "reason": "No fixed/local corpus or compatible index is active.",
        "analysis_eligible": False,
    },
    "operation": {
        "state": "idle",
        "stage": None,
        "code": None,
        "message": None,
    },
    "outcome": {
        "state": "not_run",
        "run_ids": [],
        "message": None,
    },
    "analysis": {
        "pending_plan": None,
        "active_plan": None,
        "progress": [],
        "runs": [],
    },
    "presentation": {
        "selected_run_id": None,
        "source_lookup_status": "not_loaded",
        "source_lookup_code": "source_lookup_not_loaded",
        "source_lookup_corpus_id": None,
    },
    "topic_workflow": {
        "query": None,
        "result_limit": 10,
        "search": None,
        "selected_paper_ids": [],
        "pending_plan": None,
        "preparation": None,
    },
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PRESENTATION_FIELDS = {
    "selected_run_id",
    "source_lookup_status",
    "source_lookup_code",
    "source_lookup_corpus_id",
}


def new_workspace_state() -> dict[str, Any]:
    """Return detached JSON-safe state containing identities, never runtime handles."""
    return deepcopy(_INITIAL_WORKSPACE_STATE)


def validate_workspace_state(workspace: Mapping[str, Any]) -> None:
    """Require the complete workspace to remain strict portable JSON."""
    if not isinstance(workspace, Mapping):
        raise TypeError("workspace state must be a mapping")
    json.dumps(
        dict(workspace),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
    )


def run_matches_active_identity(
    run: Any,
    *,
    corpus_id: str | None,
    index_id: str | None,
) -> bool:
    """Return whether one portable or restored run matches both active identities."""
    if not isinstance(corpus_id, str) or not isinstance(index_id, str):
        return False
    if isinstance(run, Mapping):
        run_corpus_id = run.get("corpus_id")
        run_index_id = run.get("index_id")
    else:
        run_corpus_id = getattr(run, "corpus_id", None)
        run_index_id = getattr(run, "index_id", None)
    return run_corpus_id == corpus_id and run_index_id == index_id


def active_run_records(
    records: Any,
    *,
    corpus_id: str | None,
    index_id: str | None,
) -> list[Mapping[str, Any]]:
    """Select exact active corpus/index records while retaining the original history."""
    if not isinstance(records, list):
        return []
    return [
        record
        for record in records
        if isinstance(record, Mapping)
        and run_matches_active_identity(record, corpus_id=corpus_id, index_id=index_id)
    ]


def completed_outcome_state(runs: list[Mapping[str, Any]]) -> str:
    """Classify completed runs using the accepted fail/partial/degraded ordering."""
    statuses = [
        result.get("status")
        for run in runs
        if isinstance((result := run.get("sprint2_result")), Mapping)
    ]
    if not statuses or all(status == "failed" for status in statuses):
        return "failed"
    if "failed" in statuses or "partial" in statuses:
        return "partial"
    if "degraded" in statuses:
        return "degraded"
    return "success"


def active_outcome(
    records: Any,
    *,
    corpus_id: str | None,
    index_id: str | None,
) -> dict[str, Any]:
    """Rederive portable outcome authority from exact active runs only."""
    active = active_run_records(records, corpus_id=corpus_id, index_id=index_id)
    if not active:
        return {
            "state": "not_run",
            "run_ids": [],
            "message": None,
        }
    return {
        "state": completed_outcome_state(active),
        "run_ids": [str(run["run_id"]) for run in active],
        "message": "Outcome derived from completed runs for the exact active corpus and index.",
    }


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
    if workspace.get("schema_version") != WORKSPACE_SHELL_SCHEMA_VERSION:
        workspace = new_workspace_state()
        session_state[WORKSPACE_SESSION_KEY] = workspace
    presentation = workspace.get("presentation")
    if not isinstance(presentation, dict) or set(presentation) != _PRESENTATION_FIELDS:
        workspace["presentation"] = deepcopy(_INITIAL_WORKSPACE_STATE["presentation"])
    validate_workspace_state(workspace)
    return workspace


def apply_readiness_patch(
    workspace: dict[str, Any],
    patch: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply readiness and rederive active authority when its exact identity changes."""
    if set(patch) != {"corpus", "index", "readiness", "operation"}:
        raise ValueError("readiness patch fields are invalid")
    detached = deepcopy(dict(patch))
    json.dumps(detached, ensure_ascii=False, allow_nan=False, sort_keys=True)

    corpus = detached["corpus"]
    index = detached["index"]
    readiness = detached["readiness"]
    operation = detached["operation"]
    if not all(isinstance(value, dict) for value in (corpus, index, readiness, operation)):
        raise TypeError("readiness patch records must be dictionaries")

    previous_identity = (
        workspace.get("corpus_id"),
        workspace.get("index_id"),
        workspace.get("index_generation"),
    )
    corpus_id = corpus.get("corpus_id")
    index_id = index.get("index_id")
    generation = index.get("generation")
    for value, name in ((corpus_id, "corpus_id"), (index_id, "index_id")):
        if value is not None and (
            not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None
        ):
            raise ValueError(f"{name} must be a lowercase SHA-256 identity or null")
    if generation is not None and (not isinstance(generation, str) or not generation):
        raise ValueError("index generation must be a non-empty string or null")

    eligible = readiness.get("analysis_eligible")
    state = readiness.get("state")
    if not isinstance(eligible, bool):
        raise ValueError("analysis_eligible must be a boolean")
    if (state == "ready") is not eligible:
        raise ValueError("ready state and analysis eligibility must agree")
    if eligible and not all((corpus_id, index_id, generation)):
        raise ValueError("ready state requires complete corpus/index/generation identity")

    workspace["corpus_id"] = corpus_id
    workspace["index_id"] = index_id
    workspace["index_generation"] = generation
    workspace["corpus"] = corpus
    workspace["index"] = index
    workspace["readiness"] = readiness
    workspace["operation"] = operation
    source_mode = corpus.get("source_mode")
    if source_mode in {"fixed_local", "topic_selected"}:
        workspace["source_mode"] = source_mode
    current_identity = (corpus_id, index_id, generation)
    identity_changed = current_identity != previous_identity
    analysis = workspace.get("analysis")
    if isinstance(analysis, dict) and (current_identity != previous_identity or not eligible):
        analysis["pending_plan"] = None
        analysis["active_plan"] = None
        analysis["progress"] = []
    if identity_changed:
        workspace["presentation"] = deepcopy(_INITIAL_WORKSPACE_STATE["presentation"])
        records = analysis.get("runs") if isinstance(analysis, dict) else []
        workspace["outcome"] = active_outcome(
            records,
            corpus_id=corpus_id,
            index_id=index_id,
        )
    validate_workspace_state(workspace)
    return workspace


def reset_workspace_state(session_state: MutableMapping[str, Any]) -> dict[str, Any]:
    """Explicitly replace only the workspace shell and retired mock state."""
    _remove_legacy_state(session_state)
    workspace = new_workspace_state()
    session_state[WORKSPACE_SESSION_KEY] = workspace
    return workspace
