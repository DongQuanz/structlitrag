from __future__ import annotations

from copy import deepcopy

from app.components.gradio_configuration import (
    configuration_view,
    configure_review,
    validate_review_configuration,
)
from app.gradio_state import (
    add_basket_identity,
    new_gradio_state,
    set_locale,
    set_review_configuration,
    validate_gradio_state,
)
from src.dimensions import CANONICAL_DIMENSIONS


def _selected_state() -> dict[str, object]:
    state = new_gradio_state()
    for paper_id, source_version in (("paper-b", "v2"), ("paper-a", "v1")):
        state = add_basket_identity(
            state,
            source_mode="fixed_local",
            paper_id=paper_id,
            source_version=source_version,
        )
    return state


def test_all_five_default_and_empty_or_focused_dimension_validation() -> None:
    state = _selected_state()
    assert state["review_configuration"]["dimensions"] == list(CANONICAL_DIMENSIONS)  # type: ignore[index]
    assert not validate_review_configuration(state).valid
    assert validate_review_configuration(state).message_key == "configuration.validation.topic"

    focused = set_review_configuration(
        state,
        topic="  Compare the selected methods  ",
        dimensions=["Results", "Method"],
    )
    validation = validate_review_configuration(focused)
    assert validation.valid
    assert focused["review_configuration"] == {
        "topic": "Compare the selected methods",
        "dimensions": ["Method", "Results"],
    }

    empty = set_review_configuration(focused, topic="Question", dimensions=[])
    validate_gradio_state(empty)
    assert not validate_review_configuration(empty).valid
    assert validate_review_configuration(empty).message_key == "configuration.validation.dimensions"


def test_request_authority_identity_binds_source_basket_order_topic_and_dimensions() -> None:
    state = set_review_configuration(
        _selected_state(),
        topic="Café retrieval",
        dimensions=["Results", "Problem"],
    )
    authority = validate_review_configuration(state).authority
    assert authority is not None
    assert authority.selected_papers == (("paper-b", "v2"), ("paper-a", "v1"))
    assert authority.dimensions == ("Problem", "Results")
    assert authority.identity_fields()["selected_papers"] == [
        {"paper_id": "paper-b", "source_version": "v2"},
        {"paper_id": "paper-a", "source_version": "v1"},
    ]

    variants = []
    source = deepcopy(state)
    source["source_mode"] = "arxiv"
    variants.append(source)
    reversed_basket = deepcopy(state)
    reversed_basket["basket_identities"].reverse()  # type: ignore[union-attr]
    variants.append(reversed_basket)
    variants.append(
        set_review_configuration(state, topic="Different", dimensions=["Problem", "Results"])
    )
    variants.append(set_review_configuration(state, topic="Café retrieval", dimensions=["Method"]))

    assert all(
        validate_review_configuration(variant).authority.request_authority_id  # type: ignore[union-attr]
        != authority.request_authority_id
        for variant in variants
    )

    history_only = deepcopy(state)
    history_only["search_summaries"] = [
        {
            "search_id": "a" * 64,
            "query": "unrelated discovery",
            "status": "success",
            "result_count": 2,
        }
    ]
    assert (
        validate_review_configuration(history_only).authority.request_authority_id  # type: ignore[union-attr]
        == authority.request_authority_id
    )


def test_configuration_edit_invalidates_only_changed_authority() -> None:
    state = set_review_configuration(
        _selected_state(), topic="Question", dimensions=["Problem", "Method"]
    )
    state["result_reference"] = {"result_id": "a" * 64, "request_id": "b" * 64}
    original = deepcopy(state)

    identical = set_review_configuration(
        state,
        topic="  Question ",
        dimensions=["Method", "Problem"],
    )
    assert identical["result_reference"] == original["result_reference"]
    changed_topic = set_review_configuration(
        state,
        topic="Changed question",
        dimensions=["Problem", "Method"],
    )
    changed_dimensions = set_review_configuration(
        state,
        topic="Question",
        dimensions=["Results"],
    )
    assert changed_topic["result_reference"] is None
    assert changed_dimensions["result_reference"] is None
    assert state == original


def test_configuration_messages_are_localized_and_values_remain_canonical() -> None:
    state = _selected_state()
    english = configuration_view(
        state,
        basket_markdown="1. Paper A\n2. Paper B",
        basket_runtime_ready=True,
    )
    vietnamese = configuration_view(
        set_locale(state, "vi"),
        basket_markdown="1. Paper A\n2. Paper B",
        basket_runtime_ready=True,
    )
    assert english["status"] == "Enter the main review topic or research question."
    assert vietnamese["status"] == "Hãy nhập chủ đề chính hoặc câu hỏi nghiên cứu."
    assert [value for _label, value in vietnamese["dimension_choices"]] == list(
        CANONICAL_DIMENSIONS
    )
    assert [label for label, _value in vietnamese["dimension_choices"]] == [
        "Vấn đề",
        "Phương pháp",
        "Tập dữ liệu",
        "Kết quả",
        "Hạn chế",
    ]


def test_invalid_callback_input_fails_closed_without_losing_valid_configuration() -> None:
    state = set_review_configuration(_selected_state(), topic="Question", dimensions=["Method"])
    view = configure_review(
        "Question",
        ["Unknown"],
        state,
        basket_markdown="1. Paper A\n2. Paper B",
        basket_runtime_ready=True,
    )
    assert view["state"] == state
    assert view["status"] == (
        "Review configuration is invalid. Check the topic and canonical dimensions."
    )
