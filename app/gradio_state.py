"""Pure, versioned portable state for the Gradio presentation adapter."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping
from typing import Any

from src.dimensions import CANONICAL_DIMENSIONS

GRADIO_STATE_SCHEMA_VERSION = 2
PREVIOUS_GRADIO_STATE_SCHEMA_VERSION = 1
LEGACY_GRADIO_STATE_SCHEMA_VERSION = 0

LOCALES = ("en", "vi")
APPEARANCE_MODES = ("system", "light", "dark")
PANE_IDS = ("papers", "configuration", "review")
SOURCE_MODES = ("fixed_local", "arxiv")
MIN_SELECTED_PAPERS = 2
MAX_SELECTED_PAPERS = 10
RESULT_STATUSES = (
    "empty",
    "ready",
    "configuration_invalid",
    "generation_failed",
    "runtime_missing",
    "projection_failed",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_WINDOWS_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]")
_FORBIDDEN_KEY_PARTS = frozenset(
    {
        "bytes",
        "citation",
        "chunk",
        "client",
        "credential",
        "download",
        "error",
        "exception",
        "handle",
        "index",
        "localpath",
        "model",
        "path",
        "payload",
        "pdf",
        "prompt",
        "provider",
        "runtime",
        "secret",
        "service",
        "token",
        "traceback",
    }
)

_STATE_FIELDS = frozenset(
    {
        "schema_version",
        "locale",
        "appearance",
        "active_pane",
        "source_mode",
        "search_summaries",
        "basket_identities",
        "review_configuration",
        "result_reference",
        "result_status",
    }
)

_PREVIOUS_STATE_FIELDS = _STATE_FIELDS - {"result_status"}

_LEGACY_FIELDS = frozenset(
    {
        "schema_version",
        "language",
        "theme",
        "pane",
        "source_mode",
        "search_summaries",
        "basket_identities",
        "review_topic",
        "dimensions",
        "result_reference",
    }
)


def _normalized_key_part(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _is_local_path(value: str) -> bool:
    lowered = value.casefold()
    return (
        lowered.startswith("file:")
        or value.startswith(("/", "\\\\", "//"))
        or _WINDOWS_PATH_RE.match(value) is not None
    )


def _walk_json_safe(value: Any, location: str = "$") -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, str):
        if _is_local_path(value):
            raise ValueError(f"portable state contains a local path at {location}")
        return
    if isinstance(value, float):
        raise TypeError(f"floats are forbidden in portable state at {location}")
    if isinstance(value, list):
        for index, item in enumerate(value):
            _walk_json_safe(item, f"{location}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"portable state key must be text at {location}")
            normalized = _normalized_key_part(key)
            if any(part in normalized for part in _FORBIDDEN_KEY_PARTS):
                raise ValueError(f"runtime or sensitive key is forbidden at {location}.{key}")
            _walk_json_safe(item, f"{location}.{key}")
        return
    raise TypeError(f"runtime value is forbidden at {location}: {type(value).__name__}")


def _require_exact_fields(value: Mapping[str, Any], expected: frozenset[str], name: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"{name} fields differ; missing={missing}, extra={extra}")


def _require_text(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value):
        qualifier = "text" if allow_empty else "non-empty text"
        raise TypeError(f"{name} must be {qualifier}")
    return value


def _require_sha256(value: Any, name: str) -> str:
    text = _require_text(value, name)
    if _SHA256_RE.fullmatch(text) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 identity")
    return text


def _validate_search_summaries(value: Any) -> None:
    if not isinstance(value, list):
        raise TypeError("search_summaries must be a list")
    seen: set[str] = set()
    fields = frozenset({"search_id", "query", "status", "result_count"})
    for index, summary in enumerate(value):
        if not isinstance(summary, Mapping):
            raise TypeError(f"search_summaries[{index}] must be an object")
        _require_exact_fields(summary, fields, f"search_summaries[{index}]")
        search_id = _require_sha256(summary["search_id"], f"search_summaries[{index}].search_id")
        if search_id in seen:
            raise ValueError("search_summaries contains a duplicate search identity")
        seen.add(search_id)
        _require_text(summary["query"], f"search_summaries[{index}].query")
        if summary["status"] not in {"success", "partial", "no_results", "unavailable", "failed"}:
            raise ValueError(f"search_summaries[{index}].status is invalid")
        count = summary["result_count"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(
                f"search_summaries[{index}].result_count must be a non-negative integer"
            )


def _validate_basket(value: Any) -> None:
    if not isinstance(value, list):
        raise TypeError("basket_identities must be a list")
    if len(value) > MAX_SELECTED_PAPERS:
        raise ValueError("basket_identities exceeds the accepted maximum")
    fields = frozenset({"paper_id", "source_version"})
    seen: set[tuple[str, str]] = set()
    for index, paper in enumerate(value):
        if not isinstance(paper, Mapping):
            raise TypeError(f"basket_identities[{index}] must be an object")
        _require_exact_fields(paper, fields, f"basket_identities[{index}]")
        identity = (
            _require_text(paper["paper_id"], f"basket_identities[{index}].paper_id"),
            _require_text(paper["source_version"], f"basket_identities[{index}].source_version"),
        )
        if identity in seen:
            raise ValueError("basket_identities contains a duplicate exact paper identity")
        seen.add(identity)


def _validate_configuration(value: Any) -> None:
    if not isinstance(value, Mapping):
        raise TypeError("review_configuration must be an object")
    _require_exact_fields(value, frozenset({"topic", "dimensions"}), "review_configuration")
    _require_text(value["topic"], "review_configuration.topic", allow_empty=True)
    dimensions = value["dimensions"]
    if not isinstance(dimensions, list) or any(not isinstance(item, str) for item in dimensions):
        raise TypeError("review_configuration.dimensions must be a list of text values")
    canonical = [dimension for dimension in CANONICAL_DIMENSIONS if dimension in dimensions]
    if dimensions != canonical or len(dimensions) != len(set(dimensions)):
        raise ValueError("review_configuration.dimensions must be a canonical subset")


def _validate_result_reference(value: Any) -> None:
    if value is None:
        return
    if not isinstance(value, Mapping):
        raise TypeError("result_reference must be null or an object")
    _require_exact_fields(value, frozenset({"result_id", "request_id"}), "result_reference")
    _require_sha256(value["result_id"], "result_reference.result_id")
    _require_sha256(value["request_id"], "result_reference.request_id")


def new_gradio_state() -> dict[str, Any]:
    """Return a detached default portable state record."""
    return {
        "schema_version": GRADIO_STATE_SCHEMA_VERSION,
        "locale": "en",
        "appearance": "system",
        "active_pane": "papers",
        "source_mode": "fixed_local",
        "search_summaries": [],
        "basket_identities": [],
        "review_configuration": {
            "topic": "",
            "dimensions": list(CANONICAL_DIMENSIONS),
        },
        "result_reference": None,
        "result_status": "empty",
    }


def validate_gradio_state(state: Mapping[str, Any]) -> None:
    """Validate the complete portable boundary without mutating it."""
    if not isinstance(state, Mapping):
        raise TypeError("portable Gradio state must be an object")
    _require_exact_fields(state, _STATE_FIELDS, "portable Gradio state")
    if state["schema_version"] != GRADIO_STATE_SCHEMA_VERSION:
        raise ValueError("unsupported portable Gradio state schema version")
    if state["locale"] not in LOCALES:
        raise ValueError("unsupported locale")
    if state["appearance"] not in APPEARANCE_MODES:
        raise ValueError("unsupported appearance")
    if state["active_pane"] not in PANE_IDS:
        raise ValueError("unsupported active pane")
    if state["source_mode"] not in SOURCE_MODES:
        raise ValueError("unsupported source mode")
    _validate_search_summaries(state["search_summaries"])
    _validate_basket(state["basket_identities"])
    _validate_configuration(state["review_configuration"])
    _validate_result_reference(state["result_reference"])
    if state["result_status"] not in RESULT_STATUSES:
        raise ValueError("unsupported result status")
    if state["result_status"] == "ready" and state["result_reference"] is None:
        raise ValueError("ready result status requires an exact result reference")
    _walk_json_safe(state)
    json.dumps(state, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _validate_legacy_state(state: Mapping[str, Any]) -> None:
    _require_exact_fields(state, _LEGACY_FIELDS, "legacy Gradio state")
    if state["schema_version"] != LEGACY_GRADIO_STATE_SCHEMA_VERSION:
        raise ValueError("unsupported legacy Gradio state schema version")
    if state["language"] not in LOCALES or state["theme"] not in APPEARANCE_MODES:
        raise ValueError("legacy locale or appearance is unsupported")
    pane = state["pane"]
    if isinstance(pane, bool) or not isinstance(pane, int) or pane not in {1, 2, 3}:
        raise ValueError("legacy pane must be 1, 2, or 3")
    if state["source_mode"] not in SOURCE_MODES:
        raise ValueError("legacy source mode is unsupported")
    _validate_search_summaries(state["search_summaries"])
    _validate_basket(state["basket_identities"])
    _validate_configuration({"topic": state["review_topic"], "dimensions": state["dimensions"]})
    _validate_result_reference(state["result_reference"])
    _walk_json_safe(state)


def _validate_previous_state(state: Mapping[str, Any]) -> None:
    _require_exact_fields(state, _PREVIOUS_STATE_FIELDS, "schema-1 Gradio state")
    if state["schema_version"] != PREVIOUS_GRADIO_STATE_SCHEMA_VERSION:
        raise ValueError("unsupported schema-1 Gradio state version")
    candidate = dict(state)
    candidate["schema_version"] = GRADIO_STATE_SCHEMA_VERSION
    candidate["result_status"] = "ready" if candidate["result_reference"] is not None else "empty"
    validate_gradio_state(candidate)


def migrate_gradio_state(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a validated detached current record, migrating schema 0 deterministically."""
    if value is None:
        state = new_gradio_state()
    elif not isinstance(value, Mapping):
        raise TypeError("portable Gradio state must be an object")
    elif value.get("schema_version") == GRADIO_STATE_SCHEMA_VERSION:
        state = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    elif value.get("schema_version") == PREVIOUS_GRADIO_STATE_SCHEMA_VERSION:
        _validate_previous_state(value)
        state = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
        state["schema_version"] = GRADIO_STATE_SCHEMA_VERSION
        state["result_status"] = "ready" if state["result_reference"] is not None else "empty"
    elif value.get("schema_version") == LEGACY_GRADIO_STATE_SCHEMA_VERSION:
        _validate_legacy_state(value)
        state = {
            "schema_version": GRADIO_STATE_SCHEMA_VERSION,
            "locale": value["language"],
            "appearance": value["theme"],
            "active_pane": PANE_IDS[value["pane"] - 1],
            "source_mode": value["source_mode"],
            "search_summaries": value["search_summaries"],
            "basket_identities": value["basket_identities"],
            "review_configuration": {
                "topic": value["review_topic"],
                "dimensions": value["dimensions"],
            },
            "result_reference": value["result_reference"],
            "result_status": "ready" if value["result_reference"] is not None else "empty",
        }
        state = json.loads(json.dumps(state, ensure_ascii=False, allow_nan=False))
    else:
        raise ValueError("unsupported portable Gradio state schema version")
    validate_gradio_state(state)
    return state


def _replace(state: Mapping[str, Any], key: str, value: Any) -> dict[str, Any]:
    updated = migrate_gradio_state(state)
    updated[key] = value
    validate_gradio_state(updated)
    return updated


class SourceSwitchConfirmationRequired(ValueError):
    """Raised when changing source authority would clear a non-empty basket."""


def set_source_mode(
    state: Mapping[str, Any],
    source_mode: str,
    *,
    confirm_clear: bool = False,
) -> dict[str, Any]:
    """Deliberately change the single basket authority, clearing only with confirmation."""
    if source_mode not in SOURCE_MODES:
        raise ValueError("unsupported source mode")
    current = migrate_gradio_state(state)
    if source_mode == current["source_mode"]:
        return current
    if current["basket_identities"] and not confirm_clear:
        raise SourceSwitchConfirmationRequired(
            "changing paper source requires confirmation to clear the selected basket"
        )
    current["source_mode"] = source_mode
    current["basket_identities"] = []
    current["result_reference"] = None
    current["result_status"] = "empty"
    validate_gradio_state(current)
    return current


def append_search_summary(
    state: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Retain one portable explicit-search summary in submission order."""
    current = migrate_gradio_state(state)
    candidate = json.loads(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    _validate_search_summaries([candidate])
    if any(item["search_id"] == candidate["search_id"] for item in current["search_summaries"]):
        return current
    current["search_summaries"].append(candidate)
    validate_gradio_state(current)
    return current


def add_basket_identity(
    state: Mapping[str, Any],
    *,
    source_mode: str,
    paper_id: str,
    source_version: str,
) -> dict[str, Any]:
    """Append one exact paper identity without changing existing deterministic order."""
    current = migrate_gradio_state(state)
    if source_mode != current["source_mode"]:
        raise ValueError("paper authority differs from the active basket source")
    candidate = {
        "paper_id": _require_text(paper_id, "paper_id"),
        "source_version": _require_text(source_version, "source_version"),
    }
    if candidate in current["basket_identities"]:
        return current
    if len(current["basket_identities"]) >= MAX_SELECTED_PAPERS:
        raise ValueError("selected-paper basket reached the accepted maximum")
    current["basket_identities"].append(candidate)
    current["result_reference"] = None
    current["result_status"] = "empty"
    validate_gradio_state(current)
    return current


def remove_basket_identity(state: Mapping[str, Any], selection_index: int) -> dict[str, Any]:
    """Remove one paper by its deterministic basket position."""
    current = migrate_gradio_state(state)
    if (
        isinstance(selection_index, bool)
        or not isinstance(selection_index, int)
        or not 0 <= selection_index < len(current["basket_identities"])
    ):
        raise ValueError("basket selection index is invalid")
    current["basket_identities"].pop(selection_index)
    current["result_reference"] = None
    current["result_status"] = "empty"
    validate_gradio_state(current)
    return current


def move_basket_identity(
    state: Mapping[str, Any],
    selection_index: int,
    offset: int,
) -> dict[str, Any]:
    """Move one selected paper by one position while retaining exact identities."""
    current = migrate_gradio_state(state)
    if isinstance(offset, bool) or offset not in {-1, 1}:
        raise ValueError("basket move offset must be -1 or 1")
    if (
        isinstance(selection_index, bool)
        or not isinstance(selection_index, int)
        or not 0 <= selection_index < len(current["basket_identities"])
    ):
        raise ValueError("basket selection index is invalid")
    target = selection_index + offset
    if not 0 <= target < len(current["basket_identities"]):
        return current
    current["basket_identities"][selection_index], current["basket_identities"][target] = (
        current["basket_identities"][target],
        current["basket_identities"][selection_index],
    )
    current["result_reference"] = None
    current["result_status"] = "empty"
    validate_gradio_state(current)
    return current


def basket_ready(state: Mapping[str, Any]) -> bool:
    """Return whether the selected basket satisfies the accepted generation bounds."""
    current = migrate_gradio_state(state)
    return MIN_SELECTED_PAPERS <= len(current["basket_identities"]) <= MAX_SELECTED_PAPERS


def normalize_review_topic(topic: str) -> str:
    """Normalize the required review topic without deriving it from discovery history."""
    if not isinstance(topic, str):
        raise TypeError("review topic must be text")
    return unicodedata.normalize("NFC", topic.strip())


def normalize_review_dimensions(dimensions: Any) -> list[str]:
    """Normalize a user selection to the shared canonical dimension order."""
    if not isinstance(dimensions, (list, tuple)) or any(
        not isinstance(item, str) for item in dimensions
    ):
        raise TypeError("review dimensions must be a sequence of text values")
    supplied = tuple(dimensions)
    if len(supplied) != len(set(supplied)):
        raise ValueError("review dimensions must be unique")
    unknown = set(supplied) - set(CANONICAL_DIMENSIONS)
    if unknown:
        raise ValueError("review dimensions contain an unknown canonical value")
    return [dimension for dimension in CANONICAL_DIMENSIONS if dimension in supplied]


def set_review_configuration(
    state: Mapping[str, Any],
    *,
    topic: str,
    dimensions: Any,
) -> dict[str, Any]:
    """Replace the draft review configuration and revoke only stale result authority."""
    current = migrate_gradio_state(state)
    configuration = {
        "topic": normalize_review_topic(topic),
        "dimensions": normalize_review_dimensions(dimensions),
    }
    if configuration != current["review_configuration"]:
        current["review_configuration"] = configuration
        current["result_reference"] = None
        current["result_status"] = "empty"
    validate_gradio_state(current)
    return current


def set_result_reference(
    state: Mapping[str, Any],
    *,
    result_id: str,
    request_id: str,
) -> dict[str, Any]:
    """Retain only the safe exact runtime reference after validated generation."""
    current = migrate_gradio_state(state)
    current["result_reference"] = {
        "result_id": _require_sha256(result_id, "result_reference.result_id"),
        "request_id": _require_sha256(request_id, "result_reference.request_id"),
    }
    current["result_status"] = "ready"
    validate_gradio_state(current)
    return current


def clear_result_reference(state: Mapping[str, Any]) -> dict[str, Any]:
    """Forget only portable result authority without touching runtime artifacts."""
    current = migrate_gradio_state(state)
    current["result_reference"] = None
    current["result_status"] = "empty"
    validate_gradio_state(current)
    return current


def set_result_status(state: Mapping[str, Any], status: str) -> dict[str, Any]:
    """Retain one content-free result/recovery status for passive localization."""
    if status not in RESULT_STATUSES:
        raise ValueError("unsupported result status")
    current = migrate_gradio_state(state)
    if status == "ready" and current["result_reference"] is None:
        raise ValueError("ready result status requires an exact result reference")
    current["result_status"] = status
    validate_gradio_state(current)
    return current


def reset_guided_review(state: Mapping[str, Any]) -> dict[str, Any]:
    """Start a new guided review while preserving presentation preferences only.

    Runtime registries and persistent artifacts are deliberately outside portable state, so this
    transition cannot delete catalogs, source files, indexes, runs, or generated exports.
    """
    current = migrate_gradio_state(state)
    reset = new_gradio_state()
    reset["locale"] = current["locale"]
    reset["appearance"] = current["appearance"]
    validate_gradio_state(reset)
    return reset


def set_locale(state: Mapping[str, Any], locale: str) -> dict[str, Any]:
    """Change presentation language while preserving every other state field."""
    if locale not in LOCALES:
        raise ValueError("unsupported locale")
    return _replace(state, "locale", locale)


def set_appearance(state: Mapping[str, Any], appearance: str) -> dict[str, Any]:
    """Change appearance while preserving every other state field."""
    if appearance not in APPEARANCE_MODES:
        raise ValueError("unsupported appearance")
    return _replace(state, "appearance", appearance)


def navigate_to(state: Mapping[str, Any], pane: str) -> dict[str, Any]:
    """Navigate to one of the three shell panes without operational authority."""
    if pane not in PANE_IDS:
        raise ValueError("unsupported active pane")
    return _replace(state, "active_pane", pane)


def navigate_relative(state: Mapping[str, Any], offset: int) -> dict[str, Any]:
    """Move by one pane, clamping at the shell boundaries."""
    if isinstance(offset, bool) or offset not in {-1, 1}:
        raise ValueError("navigation offset must be -1 or 1")
    current = migrate_gradio_state(state)
    index = PANE_IDS.index(current["active_pane"])
    target = PANE_IDS[max(0, min(len(PANE_IDS) - 1, index + offset))]
    return navigate_to(current, target)


def portable_json(state: Mapping[str, Any]) -> str:
    """Serialize a validated state using stable JSON settings."""
    current = migrate_gradio_state(state)
    return json.dumps(
        current,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


__all__ = [
    "APPEARANCE_MODES",
    "GRADIO_STATE_SCHEMA_VERSION",
    "LEGACY_GRADIO_STATE_SCHEMA_VERSION",
    "LOCALES",
    "MAX_SELECTED_PAPERS",
    "MIN_SELECTED_PAPERS",
    "PANE_IDS",
    "PREVIOUS_GRADIO_STATE_SCHEMA_VERSION",
    "RESULT_STATUSES",
    "SOURCE_MODES",
    "SourceSwitchConfirmationRequired",
    "add_basket_identity",
    "append_search_summary",
    "basket_ready",
    "clear_result_reference",
    "migrate_gradio_state",
    "navigate_relative",
    "navigate_to",
    "new_gradio_state",
    "normalize_review_dimensions",
    "normalize_review_topic",
    "portable_json",
    "move_basket_identity",
    "remove_basket_identity",
    "reset_guided_review",
    "set_appearance",
    "set_locale",
    "set_review_configuration",
    "set_result_reference",
    "set_result_status",
    "set_source_mode",
    "validate_gradio_state",
]
