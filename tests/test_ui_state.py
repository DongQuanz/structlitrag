from app.ui.state import (
    add_basket_identity,
    basket_ready,
    new_ui_state,
    reset_review,
    set_appearance,
    set_locale,
    set_review_configuration,
    validate_ui_state,
)


def test_new_ui_state_is_minimal_and_arxiv_only() -> None:
    state = new_ui_state()
    validate_ui_state(state)
    assert "source_mode" not in state
    assert state["active_step"] == "papers"
    assert state["result_view"] == "matrix"
    assert state["appearance"] == "light"


def test_basket_and_configuration_invalidate_stale_result() -> None:
    state = new_ui_state()
    state["result_reference"] = {"result_id": "r", "request_id": "q"}
    state["result_status"] = "ready"
    state = add_basket_identity(state, paper_id="2501.00001v1", source_version="v1")
    assert state["result_reference"] is None
    assert state["result_status"] == "empty"

    state = add_basket_identity(state, paper_id="2501.00002v1", source_version="v1")
    assert basket_ready(state)
    state = set_review_configuration(
        state,
        topic="grounded review",
        dimensions=("Problem", "Method"),
    )
    assert state["review_configuration"]["dimensions"] == ["Problem", "Method"]


def test_reset_preserves_locale_and_appearance_only() -> None:
    state = set_locale(new_ui_state(), "vi")
    state = set_appearance(state, "dark")
    state = add_basket_identity(state, paper_id="2501.00001v1", source_version="v1")
    reset = reset_review(state)
    assert reset["locale"] == "vi"
    assert reset["appearance"] == "dark"
    assert reset["basket_identities"] == []
    assert reset["active_step"] == "papers"
