"""Portable JSON-safe state for the spec-aligned public workspace."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from src.dimensions import CANONICAL_DIMENSIONS

UI_STATE_SCHEMA_VERSION = 2
LOCALES = ("en", "vi")
APPEARANCE_MODES = ("light", "dark")
STEP_IDS = ("papers", "configuration", "results")
RESULT_VIEW_IDS = ("matrix", "related_work", "references")
EXPORT_KINDS = (
    "matrix_csv",
    "matrix_markdown",
    "matrix_latex",
    "related_work_markdown",
    "related_work_latex",
    "references_bibtex",
)
MIN_SELECTED_PAPERS = 2
MAX_SELECTED_PAPERS = 10


def new_ui_state() -> dict[str, Any]:
    return {
        "schema_version": UI_STATE_SCHEMA_VERSION,
        "locale": "en",
        "appearance": "light",
        "active_step": "papers",
        "search_summaries": [],
        "basket_identities": [],
        "review_configuration": {
            "topic": "",
            "dimensions": list(CANONICAL_DIMENSIONS),
        },
        "result_reference": None,
        "result_status": "empty",
        "result_view": "matrix",
        "export_kind": "matrix_csv",
    }


def _normalized_state(value: Mapping[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return new_ui_state()
    state = copy.deepcopy(dict(value))
    validate_ui_state(state)
    return state


def validate_ui_state(state: Mapping[str, Any]) -> None:
    expected = {
        "schema_version",
        "locale",
        "appearance",
        "active_step",
        "search_summaries",
        "basket_identities",
        "review_configuration",
        "result_reference",
        "result_status",
        "result_view",
        "export_kind",
    }
    if set(state) != expected:
        raise ValueError("UI state fields are invalid")
    if state["schema_version"] != UI_STATE_SCHEMA_VERSION:
        raise ValueError("UI state schema is unsupported")
    if state["locale"] not in LOCALES:
        raise ValueError("locale is invalid")
    if state["appearance"] not in APPEARANCE_MODES:
        raise ValueError("appearance is invalid")
    if state["active_step"] not in STEP_IDS:
        raise ValueError("active step is invalid")
    if state["result_view"] not in RESULT_VIEW_IDS:
        raise ValueError("result view is invalid")
    if state["export_kind"] not in EXPORT_KINDS:
        raise ValueError("export kind is invalid")
    if state["result_status"] not in {
        "empty",
        "generating",
        "ready",
        "failed",
        "runtime_missing",
    }:
        raise ValueError("result status is invalid")

    summaries = state["search_summaries"]
    if not isinstance(summaries, list):
        raise ValueError("search summaries must be a list")
    for summary in summaries:
        if not isinstance(summary, dict) or set(summary) != {
            "search_id",
            "query",
            "status",
            "result_count",
        }:
            raise ValueError("search summary is invalid")
        if not isinstance(summary["search_id"], str) or not summary["search_id"]:
            raise ValueError("search identity is invalid")
        if not isinstance(summary["query"], str) or not summary["query"]:
            raise ValueError("search query is invalid")
        if summary["status"] not in {
            "success",
            "partial",
            "no_results",
            "unavailable",
            "failed",
        }:
            raise ValueError("search status is invalid")
        if (
            isinstance(summary["result_count"], bool)
            or not isinstance(summary["result_count"], int)
            or summary["result_count"] < 0
        ):
            raise ValueError("search result count is invalid")

    basket = state["basket_identities"]
    if not isinstance(basket, list):
        raise ValueError("basket must be a list")
    identities: list[tuple[str, str]] = []
    for identity in basket:
        if not isinstance(identity, dict) or set(identity) != {
            "paper_id",
            "source_version",
        }:
            raise ValueError("basket identity is invalid")
        pair = (identity["paper_id"], identity["source_version"])
        if any(not isinstance(item, str) or not item for item in pair):
            raise ValueError("basket identity is invalid")
        identities.append(pair)
    if len(identities) != len(set(identities)):
        raise ValueError("basket identities must be unique")
    if len(identities) > MAX_SELECTED_PAPERS:
        raise ValueError("basket is too large")

    configuration = state["review_configuration"]
    if not isinstance(configuration, dict) or set(configuration) != {
        "topic",
        "dimensions",
    }:
        raise ValueError("review configuration is invalid")
    if not isinstance(configuration["topic"], str):
        raise ValueError("review topic is invalid")
    dimensions = configuration["dimensions"]
    if not isinstance(dimensions, list):
        raise ValueError("review dimensions are invalid")
    canonical = [
        dimension for dimension in CANONICAL_DIMENSIONS if dimension in dimensions
    ]
    if canonical != dimensions or len(dimensions) != len(set(dimensions)):
        raise ValueError("review dimensions are invalid")

    reference = state["result_reference"]
    if reference is not None:
        if not isinstance(reference, dict) or set(reference) != {
            "result_id",
            "request_id",
        }:
            raise ValueError("result reference is invalid")
        if any(not isinstance(item, str) or not item for item in reference.values()):
            raise ValueError("result reference is invalid")


def copy_ui_state(state: Mapping[str, Any] | None) -> dict[str, Any]:
    return _normalized_state(state)


def _invalidate_result(state: dict[str, Any]) -> None:
    state["result_reference"] = None
    state["result_status"] = "empty"
    state["result_view"] = "matrix"


def append_search_summary(
    state: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> dict[str, Any]:
    updated = _normalized_state(state)
    candidate = dict(summary)
    updated["search_summaries"].append(candidate)
    validate_ui_state(updated)
    return updated


def add_basket_identity(
    state: Mapping[str, Any],
    *,
    paper_id: str,
    source_version: str,
) -> dict[str, Any]:
    updated = _normalized_state(state)
    identity = {"paper_id": paper_id, "source_version": source_version}
    if identity not in updated["basket_identities"]:
        if len(updated["basket_identities"]) >= MAX_SELECTED_PAPERS:
            raise ValueError("basket is full")
        updated["basket_identities"].append(identity)
        _invalidate_result(updated)
    validate_ui_state(updated)
    return updated


def remove_basket_identity(
    state: Mapping[str, Any], selection_index: int
) -> dict[str, Any]:
    updated = _normalized_state(state)
    if (
        isinstance(selection_index, bool)
        or not isinstance(selection_index, int)
        or selection_index < 0
        or selection_index >= len(updated["basket_identities"])
    ):
        raise ValueError("basket selection is invalid")
    updated["basket_identities"].pop(selection_index)
    _invalidate_result(updated)
    validate_ui_state(updated)
    return updated


def move_basket_identity(
    state: Mapping[str, Any], selection_index: int, offset: int
) -> dict[str, Any]:
    updated = _normalized_state(state)
    if offset not in {-1, 1}:
        raise ValueError("basket offset is invalid")
    target = selection_index + offset
    if (
        isinstance(selection_index, bool)
        or not isinstance(selection_index, int)
        or selection_index < 0
        or selection_index >= len(updated["basket_identities"])
        or target < 0
        or target >= len(updated["basket_identities"])
    ):
        raise ValueError("basket move is invalid")
    updated["basket_identities"][selection_index], updated["basket_identities"][target] = (
        updated["basket_identities"][target],
        updated["basket_identities"][selection_index],
    )
    _invalidate_result(updated)
    validate_ui_state(updated)
    return updated


def replace_basket_identities(
    state: Mapping[str, Any],
    selected_papers: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Replace the basket with an explicit generated-paper subset."""

    updated = _normalized_state(state)
    papers = tuple(selected_papers)
    if not MIN_SELECTED_PAPERS <= len(papers) <= MAX_SELECTED_PAPERS:
        raise ValueError("basket paper count is invalid")
    current = {
        (item["paper_id"], item["source_version"])
        for item in updated["basket_identities"]
    }
    if any(paper not in current for paper in papers):
        raise ValueError("basket replacement is not an authorized subset")
    updated["basket_identities"] = [
        {"paper_id": paper_id, "source_version": source_version}
        for paper_id, source_version in papers
    ]
    _invalidate_result(updated)
    validate_ui_state(updated)
    return updated


def set_review_configuration(
    state: Mapping[str, Any],
    *,
    topic: str,
    dimensions: Sequence[str],
) -> dict[str, Any]:
    updated = _normalized_state(state)
    normalized_topic = " ".join(str(topic).split())
    supplied = tuple(dimensions)
    normalized_dimensions = [
        dimension for dimension in CANONICAL_DIMENSIONS if dimension in supplied
    ]
    if len(normalized_dimensions) != len(set(supplied)):
        raise ValueError("review dimensions are invalid")
    updated["review_configuration"] = {
        "topic": normalized_topic,
        "dimensions": normalized_dimensions,
    }
    _invalidate_result(updated)
    validate_ui_state(updated)
    return updated


def set_result_reference(
    state: Mapping[str, Any], *, result_id: str, request_id: str
) -> dict[str, Any]:
    updated = _normalized_state(state)
    updated["result_reference"] = {
        "result_id": result_id,
        "request_id": request_id,
    }
    updated["result_status"] = "ready"
    updated["active_step"] = "results"
    updated["result_view"] = "matrix"
    validate_ui_state(updated)
    return updated


def set_result_status(state: Mapping[str, Any], status: str) -> dict[str, Any]:
    updated = _normalized_state(state)
    updated["result_status"] = status
    validate_ui_state(updated)
    return updated


def set_locale(state: Mapping[str, Any], locale: str) -> dict[str, Any]:
    updated = _normalized_state(state)
    updated["locale"] = locale
    validate_ui_state(updated)
    return updated


def set_appearance(state: Mapping[str, Any], appearance: str) -> dict[str, Any]:
    updated = _normalized_state(state)
    updated["appearance"] = appearance
    validate_ui_state(updated)
    return updated


def navigate_to(state: Mapping[str, Any], step: str) -> dict[str, Any]:
    updated = _normalized_state(state)
    if step not in STEP_IDS:
        raise ValueError("step is invalid")
    updated["active_step"] = step
    validate_ui_state(updated)
    return updated


def set_result_view(state: Mapping[str, Any], result_view: str) -> dict[str, Any]:
    updated = _normalized_state(state)
    updated["result_view"] = result_view
    validate_ui_state(updated)
    return updated


def set_export_kind(state: Mapping[str, Any], export_kind: str) -> dict[str, Any]:
    updated = _normalized_state(state)
    updated["export_kind"] = export_kind
    validate_ui_state(updated)
    return updated


def basket_ready(state: Mapping[str, Any]) -> bool:
    current = _normalized_state(state)
    return MIN_SELECTED_PAPERS <= len(current["basket_identities"]) <= MAX_SELECTED_PAPERS


def reset_review(state: Mapping[str, Any]) -> dict[str, Any]:
    current = _normalized_state(state)
    reset = new_ui_state()
    reset["locale"] = current["locale"]
    reset["appearance"] = current["appearance"]
    return reset


__all__ = [
    "APPEARANCE_MODES",
    "EXPORT_KINDS",
    "LOCALES",
    "MAX_SELECTED_PAPERS",
    "MIN_SELECTED_PAPERS",
    "RESULT_VIEW_IDS",
    "STEP_IDS",
    "UI_STATE_SCHEMA_VERSION",
    "add_basket_identity",
    "append_search_summary",
    "basket_ready",
    "copy_ui_state",
    "move_basket_identity",
    "navigate_to",
    "new_ui_state",
    "remove_basket_identity",
    "replace_basket_identities",
    "reset_review",
    "set_appearance",
    "set_export_kind",
    "set_locale",
    "set_result_reference",
    "set_result_status",
    "set_result_view",
    "set_review_configuration",
    "validate_ui_state",
]
