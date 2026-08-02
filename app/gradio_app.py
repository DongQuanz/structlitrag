"""Bilingual, theme-aware three-pane Gradio presentation shell."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import gradio as gr

from app.gradio_state import (
    PANE_IDS,
    migrate_gradio_state,
    navigate_relative,
    set_appearance,
    set_locale,
)
from app.i18n import appearance_choices, locale_choices, message
from app.theme import appearance_style

_PANE_KEYS = {
    "papers": "pane.papers",
    "configuration": "pane.configuration",
    "review": "pane.review",
}


def component_inventory() -> dict[str, Any]:
    """Return the JSON-safe contract inventory for the intentionally empty shell."""
    return {
        "schema_version": 1,
        "framework": "gradio",
        "primary_panes": [
            {"id": "papers", "position": 1, "operational_controls": []},
            {"id": "configuration", "position": 2, "operational_controls": []},
            {"id": "review", "position": 3, "operational_controls": []},
        ],
        "passive_controls": ["locale", "appearance", "back", "next"],
        "operational_actions": [],
        "source_modes_reserved": ["fixed_local", "arxiv"],
    }


def shell_view(state: Mapping[str, Any]) -> dict[str, Any]:
    """Build a pure localized presentation view from portable state."""
    current = migrate_gradio_state(state)
    locale = current["locale"]
    active_pane = current["active_pane"]
    pane_index = PANE_IDS.index(active_pane)
    pane_copy = {
        pane: {
            "title": message(locale, f"{key}.title"),
            "description": message(locale, f"{key}.description"),
            "visible": pane == active_pane,
        }
        for pane, key in _PANE_KEYS.items()
    }
    return {
        "state": current,
        "title": message(locale, "app.title"),
        "subtitle": message(locale, "app.subtitle"),
        "step": message(
            locale,
            "step.indicator",
            current=pane_index + 1,
            total=len(PANE_IDS),
            name=message(locale, f"{_PANE_KEYS[active_pane]}.name"),
        ),
        "locale_label": message(locale, "controls.locale.label"),
        "locale_info": message(locale, "controls.locale.info"),
        "locale_choices": locale_choices(locale),
        "appearance_label": message(locale, "controls.appearance.label"),
        "appearance_info": message(locale, "controls.appearance.info"),
        "appearance_choices": appearance_choices(locale),
        "panes": pane_copy,
        "back_label": message(locale, "nav.back"),
        "next_label": message(locale, "nav.next"),
        "back_visible": pane_index > 0,
        "next_visible": pane_index < len(PANE_IDS) - 1,
        "appearance_style": appearance_style(current["appearance"]),
    }


def passive_locale_transition(locale: str, state: Mapping[str, Any]) -> dict[str, Any]:
    """Pure locale callback boundary with no operational authority."""
    return shell_view(set_locale(state, locale))


def passive_appearance_transition(appearance: str, state: Mapping[str, Any]) -> dict[str, Any]:
    """Pure appearance callback boundary with no operational authority."""
    return shell_view(set_appearance(state, appearance))


def passive_navigation_transition(offset: int, state: Mapping[str, Any]) -> dict[str, Any]:
    """Pure pane-navigation callback boundary with no operational authority."""
    return shell_view(navigate_relative(state, offset))


def _updates(view: Mapping[str, Any]) -> tuple[Any, ...]:
    panes = view["panes"]
    return (
        view["state"],
        view["appearance_style"],
        gr.update(value=f"# {view['title']}"),
        gr.update(value=view["subtitle"]),
        gr.update(value=view["step"]),
        gr.update(
            label=view["locale_label"],
            info=view["locale_info"],
            choices=view["locale_choices"],
            value=view["state"]["locale"],
        ),
        gr.update(
            label=view["appearance_label"],
            info=view["appearance_info"],
            choices=view["appearance_choices"],
            value=view["state"]["appearance"],
        ),
        gr.update(visible=panes["papers"]["visible"]),
        gr.update(value=f"## {panes['papers']['title']}"),
        gr.update(value=panes["papers"]["description"]),
        gr.update(visible=panes["configuration"]["visible"]),
        gr.update(value=f"## {panes['configuration']['title']}"),
        gr.update(value=panes["configuration"]["description"]),
        gr.update(visible=panes["review"]["visible"]),
        gr.update(value=f"## {panes['review']['title']}"),
        gr.update(value=panes["review"]["description"]),
        gr.update(value=view["back_label"], visible=view["back_visible"]),
        gr.update(value=view["next_label"], visible=view["next_visible"]),
    )


def _locale_callback(locale: str, state: Mapping[str, Any]) -> tuple[Any, ...]:
    return _updates(passive_locale_transition(locale, state))


def _appearance_callback(appearance: str, state: Mapping[str, Any]) -> tuple[Any, ...]:
    return _updates(passive_appearance_transition(appearance, state))


def _back_callback(state: Mapping[str, Any]) -> tuple[Any, ...]:
    return _updates(passive_navigation_transition(-1, state))


def _next_callback(state: Mapping[str, Any]) -> tuple[Any, ...]:
    return _updates(passive_navigation_transition(1, state))


def build_app(initial_state: Mapping[str, Any] | None = None) -> gr.Blocks:
    """Construct the passive Gradio shell without touching application services."""
    view = shell_view(migrate_gradio_state(initial_state))
    panes = view["panes"]

    with gr.Blocks(analytics_enabled=False, title="StructLitRAG") as demo:
        state = gr.State(value=view["state"])
        appearance_css = gr.HTML(
            value=view["appearance_style"],
            elem_id="structlitrag-appearance-style",
            apply_default_css=False,
        )
        with gr.Column(elem_id="structlitrag-shell", elem_classes=["slr-shell"]):
            title = gr.Markdown(f"# {view['title']}", elem_id="structlitrag-title")
            subtitle = gr.Markdown(view["subtitle"], elem_classes=["slr-muted"])
            with gr.Row():
                locale = gr.Dropdown(
                    choices=view["locale_choices"],
                    value=view["state"]["locale"],
                    label=view["locale_label"],
                    info=view["locale_info"],
                    interactive=True,
                    filterable=False,
                    elem_id="structlitrag-locale",
                )
                appearance = gr.Radio(
                    choices=view["appearance_choices"],
                    value=view["state"]["appearance"],
                    label=view["appearance_label"],
                    info=view["appearance_info"],
                    interactive=True,
                    elem_id="structlitrag-appearance",
                )
            step = gr.Markdown(view["step"], elem_classes=["slr-step"])

            with gr.Group(
                visible=panes["papers"]["visible"],
                elem_id="structlitrag-pane-papers",
                elem_classes=["slr-pane", "slr-primary-pane"],
            ) as papers_group:
                papers_title = gr.Markdown(f"## {panes['papers']['title']}")
                papers_description = gr.Markdown(panes["papers"]["description"])

            with gr.Group(
                visible=panes["configuration"]["visible"],
                elem_id="structlitrag-pane-configuration",
                elem_classes=["slr-pane", "slr-primary-pane"],
            ) as configuration_group:
                configuration_title = gr.Markdown(f"## {panes['configuration']['title']}")
                configuration_description = gr.Markdown(panes["configuration"]["description"])

            with gr.Group(
                visible=panes["review"]["visible"],
                elem_id="structlitrag-pane-review",
                elem_classes=["slr-pane", "slr-primary-pane"],
            ) as review_group:
                review_title = gr.Markdown(f"## {panes['review']['title']}")
                review_description = gr.Markdown(panes["review"]["description"])

            with gr.Row():
                back = gr.Button(
                    view["back_label"],
                    visible=view["back_visible"],
                    elem_id="structlitrag-back",
                )
                next_button = gr.Button(
                    view["next_label"],
                    visible=view["next_visible"],
                    variant="primary",
                    elem_id="structlitrag-next",
                )

        outputs = [
            state,
            appearance_css,
            title,
            subtitle,
            step,
            locale,
            appearance,
            papers_group,
            papers_title,
            papers_description,
            configuration_group,
            configuration_title,
            configuration_description,
            review_group,
            review_title,
            review_description,
            back,
            next_button,
        ]
        locale.change(
            _locale_callback,
            inputs=[locale, state],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        appearance.change(
            _appearance_callback,
            inputs=[appearance, state],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        back.click(
            _back_callback,
            inputs=[state],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        next_button.click(
            _next_callback,
            inputs=[state],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )

    demo.structlitrag_inventory = component_inventory()
    return demo


demo = build_app()


if __name__ == "__main__":
    demo.launch()


__all__ = [
    "build_app",
    "component_inventory",
    "demo",
    "passive_appearance_transition",
    "passive_locale_transition",
    "passive_navigation_transition",
    "shell_view",
]
