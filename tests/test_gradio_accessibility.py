from __future__ import annotations

from app.gradio_app import build_app, shell_view
from app.gradio_state import new_gradio_state


def _components_by_id() -> tuple[object, dict[str, dict[str, object]]]:
    demo = build_app()
    return demo, {
        component["props"]["elem_id"]: component
        for component in demo.config["components"]
        if component.get("props", {}).get("elem_id")
    }


def test_keyboard_journey_uses_native_controls_and_explicit_enter_submission() -> None:
    demo, by_id = _components_by_id()
    expected_types = {
        "structlitrag-locale": "dropdown",
        "structlitrag-appearance": "radio",
        "structlitrag-search-query": "textbox",
        "structlitrag-search-submit": "button",
        "structlitrag-search-retry": "button",
        "structlitrag-basket-add": "button",
        "structlitrag-review-topic": "textbox",
        "structlitrag-review-dimensions": "checkboxgroup",
        "structlitrag-generate-review": "button",
        "structlitrag-back": "button",
        "structlitrag-next": "button",
        "structlitrag-start-another": "button",
    }
    assert {key: by_id[key]["type"] for key in expected_types} == expected_types

    query_id = by_id["structlitrag-search-query"]["id"]
    assert any(
        (query_id, "submit") in dependency["targets"] for dependency in demo.config["dependencies"]
    )


def test_skip_link_live_regions_and_warning_have_semantic_html() -> None:
    _demo, by_id = _components_by_id()
    assert 'class="slr-skip-link"' in by_id["structlitrag-skip-link"]["props"]["value"]
    assert 'href="#structlitrag-shell"' in by_id["structlitrag-skip-link"]["props"]["value"]
    for component_id in (
        "structlitrag-paper-status",
        "structlitrag-basket-status",
        "structlitrag-configuration-status",
        "structlitrag-result-status",
        "structlitrag-result-progress",
    ):
        value = by_id[component_id]["props"]["value"]
        assert 'role="status"' in value
        assert 'aria-live="polite"' in value
        assert 'aria-label="' in value
    warning = by_id["structlitrag-result-warning"]["props"]["value"]
    assert 'role="alert"' in warning
    assert 'aria-live="assertive"' in warning


def test_accessibility_copy_is_fully_localized_without_changing_machine_values() -> None:
    english = shell_view(new_gradio_state())
    vietnamese_state = new_gradio_state()
    vietnamese_state["locale"] = "vi"
    vietnamese = shell_view(vietnamese_state)
    assert english["skip_link"] == "Skip to review workspace"
    assert vietnamese["skip_link"] == "Chuyển đến không gian tổng quan"
    assert english["a11y"] != vietnamese["a11y"]
    assert english["state"]["source_mode"] == vietnamese["state"]["source_mode"]
