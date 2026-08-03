from __future__ import annotations

import json
from copy import deepcopy

import pytest

from app.gradio_state import (
    GRADIO_STATE_SCHEMA_VERSION,
    PANE_IDS,
    migrate_gradio_state,
    navigate_relative,
    navigate_to,
    new_gradio_state,
    portable_json,
    reset_guided_review,
    set_appearance,
    set_locale,
    validate_gradio_state,
)
from src.dimensions import CANONICAL_DIMENSIONS


def _populated_state() -> dict[str, object]:
    state = new_gradio_state()
    state.update(
        {
            "source_mode": "arxiv",
            "search_summaries": [
                {
                    "search_id": "a" * 64,
                    "query": "retrieval augmented generation",
                    "status": "success",
                    "result_count": 5,
                }
            ],
            "basket_identities": [
                {"paper_id": "1809.04281v3", "source_version": "v3"},
                {"paper_id": "hep-th/9901001v3", "source_version": "v3"},
            ],
            "review_configuration": {
                "topic": "How do retrieval methods compare?",
                "dimensions": ["Method", "Results"],
            },
            "result_reference": {"result_id": "b" * 64, "request_id": "c" * 64},
        }
    )
    validate_gradio_state(state)
    return state


def test_default_state_is_complete_versioned_json_safe_and_detached() -> None:
    first = new_gradio_state()
    second = new_gradio_state()

    assert first == {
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
    assert first is not second
    assert first["review_configuration"] is not second["review_configuration"]
    validate_gradio_state(first)
    assert json.loads(portable_json(first)) == first


@pytest.mark.parametrize(
    ("transition", "changed_key", "expected"),
    [
        (lambda state: set_locale(state, "vi"), "locale", "vi"),
        (lambda state: set_appearance(state, "dark"), "appearance", "dark"),
        (lambda state: navigate_to(state, "review"), "active_pane", "review"),
    ],
)
def test_passive_transitions_change_one_field_and_preserve_business_state(
    transition: object,
    changed_key: str,
    expected: str,
) -> None:
    state = _populated_state()
    original = deepcopy(state)
    updated = transition(state)  # type: ignore[operator]

    assert updated[changed_key] == expected
    assert {key: value for key, value in updated.items() if key != changed_key} == {
        key: value for key, value in original.items() if key != changed_key
    }
    assert state == original
    assert updated is not state
    validate_gradio_state(updated)


def test_relative_navigation_is_bounded_and_deterministic() -> None:
    state = new_gradio_state()
    assert navigate_relative(state, -1)["active_pane"] == "papers"
    state = navigate_relative(state, 1)
    assert state["active_pane"] == "configuration"
    state = navigate_relative(state, 1)
    assert state["active_pane"] == "review"
    assert navigate_relative(state, 1)["active_pane"] == "review"
    assert PANE_IDS == ("papers", "configuration", "review")


def test_reset_guided_review_preserves_only_locale_and_appearance() -> None:
    state = _populated_state()
    state["locale"] = "vi"
    state["appearance"] = "dark"
    state["active_pane"] = "review"

    reset = reset_guided_review(state)

    expected = new_gradio_state()
    expected["locale"] = "vi"
    expected["appearance"] = "dark"
    assert reset == expected
    assert state["basket_identities"]
    assert state["result_reference"] is not None
    validate_gradio_state(reset)


def test_schema_zero_migrates_without_losing_portable_authority() -> None:
    current = _populated_state()
    legacy = {
        "schema_version": 0,
        "language": "vi",
        "theme": "dark",
        "pane": 2,
        "source_mode": current["source_mode"],
        "search_summaries": current["search_summaries"],
        "basket_identities": current["basket_identities"],
        "review_topic": current["review_configuration"]["topic"],  # type: ignore[index]
        "dimensions": current["review_configuration"]["dimensions"],  # type: ignore[index]
        "result_reference": current["result_reference"],
    }

    migrated = migrate_gradio_state(legacy)

    assert migrated["schema_version"] == GRADIO_STATE_SCHEMA_VERSION
    assert migrated["locale"] == "vi"
    assert migrated["appearance"] == "dark"
    assert migrated["active_pane"] == "configuration"
    assert migrated["search_summaries"] == current["search_summaries"]
    assert migrated["basket_identities"] == current["basket_identities"]
    assert migrated["review_configuration"] == current["review_configuration"]
    assert migrated["result_reference"] == current["result_reference"]
    assert migrated["result_status"] == "ready"
    assert migrated["basket_identities"] is not legacy["basket_identities"]


def test_schema_one_migrates_with_content_free_result_status() -> None:
    previous = _populated_state()
    previous.pop("result_status")
    previous["schema_version"] = 1

    migrated = migrate_gradio_state(previous)

    assert migrated["schema_version"] == GRADIO_STATE_SCHEMA_VERSION
    assert migrated["result_status"] == "ready"
    assert migrated["result_reference"] == previous["result_reference"]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda state: state.update({"client": object()}),
        lambda state: state.update({"schema_version": 3}),
        lambda state: state.update({"locale": "fr"}),
        lambda state: state.update({"appearance": "sepia"}),
        lambda state: state.update({"active_pane": "operations"}),
        lambda state: state.update({"source_mode": "mixed"}),
        lambda state: state.update({"result_status": "private_failure"}),
        lambda state: state["review_configuration"].update({"prompt": "hidden"}),
        lambda state: state["review_configuration"].update({"citation_objects": []}),
        lambda state: state["review_configuration"].update({"model_payload": {}}),
        lambda state: state["review_configuration"].update({"topic": "/tmp/private"}),
        lambda state: state["review_configuration"].update({"topic": "C:\\private\\file"}),
        lambda state: state.update(
            {"result_reference": {"result_id": "not-a-hash", "request_id": "c" * 64}}
        ),
        lambda state: state.update(
            {
                "search_summaries": [
                    {"search_id": "a" * 64, "query": "q", "status": "success", "result_count": 1.5}
                ]
            }
        ),
        lambda state: state.update(
            {
                "basket_identities": [
                    {"paper_id": "x", "source_version": "v1"},
                    {"paper_id": "x", "source_version": "v1"},
                ]
            }
        ),
        lambda state: state.update({"runtime": RuntimeError("private")}),
        lambda state: state.update({"download_bytes": b"private"}),
    ],
)
def test_portable_boundary_rejects_runtime_sensitive_or_invalid_values(mutation: object) -> None:
    state = new_gradio_state()
    mutation(state)  # type: ignore[operator]
    with pytest.raises((TypeError, ValueError)):
        validate_gradio_state(state)


def test_https_metadata_and_legacy_arxiv_identifiers_are_portable_text() -> None:
    state = _populated_state()
    state["review_configuration"]["topic"] = "https://arxiv.org/abs/1809.04281v3"  # type: ignore[index]
    validate_gradio_state(state)


@pytest.mark.parametrize("offset", [0, 2, -2, True])
def test_relative_navigation_rejects_non_adjacent_intents(offset: object) -> None:
    with pytest.raises(ValueError):
        navigate_relative(new_gradio_state(), offset)  # type: ignore[arg-type]
