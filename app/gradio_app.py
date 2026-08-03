"""Bilingual, theme-aware three-pane Gradio presentation shell."""

from __future__ import annotations

import html
from collections.abc import Mapping
from functools import partial
from typing import Any

import gradio as gr

from app.components.gradio_configuration import configuration_view, configure_review
from app.components.gradio_papers import (
    Pane1Services,
    add_discovery_papers,
    default_pane1_services,
    move_selected_paper,
    pane1_view,
    remove_selected_paper,
    retry_arxiv_search,
    submit_arxiv_search,
    switch_paper_source,
)
from app.components.gradio_result import (
    Pane3Services,
    default_pane3_services,
    generate_result,
    result_view,
)
from app.gradio_state import (
    PANE_IDS,
    basket_ready,
    migrate_gradio_state,
    navigate_relative,
    navigate_to,
    reset_guided_review,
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
    """Return the JSON-safe product, accessibility, and recovery inventory."""
    return {
        "schema_version": 1,
        "framework": "gradio",
        "primary_panes": [
            {"id": "papers", "position": 1, "operational_controls": ["search"]},
            {
                "id": "configuration",
                "position": 2,
                "operational_controls": [],
                "configuration_fields": ["main_review_topic", "canonical_dimensions"],
            },
            {
                "id": "review",
                "position": 3,
                "operational_controls": ["generate"],
                "downloads": ["markdown", "bibtex", "latex"],
            },
        ],
        "passive_controls": [
            "locale",
            "appearance",
            "back",
            "next",
            "source_switch",
            "basket_add",
            "basket_remove",
            "basket_reorder",
            "configuration_edit",
            "return_to_papers",
            "start_another_review",
        ],
        "operational_actions": [
            "explicit_arxiv_search",
            "explicit_arxiv_retry",
            "explicit_generate_review",
            "explicit_generate_retry",
        ],
        "appearance_modes": ["system", "light", "dark"],
        "locales": ["en", "vi"],
        "accessibility": {
            "native_keyboard_controls": True,
            "skip_link": True,
            "visible_focus": True,
            "live_status_regions": ["papers", "basket", "configuration", "result", "progress"],
            "semantic_regions": ["paper_cards", "downloads", "warning"],
            "responsive_breakpoints_px": [900, 680],
        },
        "recovery_actions": [
            "retry_arxiv_search",
            "retry_review_generation",
            "start_another_review",
        ],
        "source_modes": ["fixed_local", "arxiv"],
        "canonical_dimensions": [
            "Problem",
            "Method",
            "Dataset",
            "Results",
            "Limitations",
        ],
        "public_backend_controls": [],
    }


def shell_view(
    state: Mapping[str, Any],
    paper_services: Pane1Services | None = None,
    result_services: Pane3Services | None = None,
) -> dict[str, Any]:
    """Build a pure localized presentation view from portable state."""
    current = migrate_gradio_state(state)
    result = result_view(current, result_services)
    current = result["state"]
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
    papers_view = pane1_view(current, paper_services)
    configuration = configuration_view(
        current,
        basket_markdown=papers_view["basket_markdown"],
        basket_runtime_ready=papers_view["basket_runtime_ready"],
    )
    view = {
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
        "next_interactive": (
            basket_ready(current)
            if active_pane == "papers"
            else configuration["ready"]
            if active_pane == "configuration"
            else False
        ),
        "appearance_style": appearance_style(current["appearance"]),
        "skip_link": message(locale, "a11y.skip_to_workspace"),
        "start_another_label": message(locale, "nav.start_another"),
        "a11y": {
            "workspace": message(locale, "a11y.workspace"),
            "paper_status": message(locale, "a11y.paper_status"),
            "basket_status": message(locale, "a11y.basket_status"),
            "configuration_status": message(locale, "a11y.configuration_status"),
            "result_status": message(locale, "a11y.result_status"),
            "result_progress": message(locale, "a11y.result_progress"),
            "result_warning": message(locale, "a11y.result_warning"),
        },
        "configuration_view": configuration,
        "result_view": result,
    }
    view["papers_view"] = papers_view
    return view


def _skip_link_html(label: str) -> str:
    return f'<a class="slr-skip-link" href="#structlitrag-shell">{html.escape(label)}</a>'


def _status_html(text: str, label: str, *, warning: bool = False) -> str:
    role = "alert" if warning else "status"
    live = "assertive" if warning else "polite"
    css_class = "slr-warning" if warning else "slr-status"
    return (
        f'<div class="{css_class}" role="{role}" aria-live="{live}" '
        f'aria-atomic="true" aria-label="{html.escape(label)}">'
        f"<p>{html.escape(text)}</p></div>"
    )


def _progress_html(progress: str, label: str) -> str:
    lines = tuple(line.removeprefix("- ") for line in progress.splitlines() if line.strip())
    items = "".join(f"<li>{html.escape(line)}</li>" for line in lines)
    return (
        '<div class="slr-progress" role="status" aria-live="polite" aria-atomic="true" '
        f'aria-label="{html.escape(label)}"><ul>{items}</ul></div>'
    )


def passive_locale_transition(
    locale: str,
    state: Mapping[str, Any],
    paper_services: Pane1Services | None = None,
    result_services: Pane3Services | None = None,
) -> dict[str, Any]:
    """Pure locale callback boundary with no operational authority."""
    return shell_view(set_locale(state, locale), paper_services, result_services)


def passive_appearance_transition(
    appearance: str,
    state: Mapping[str, Any],
    paper_services: Pane1Services | None = None,
    result_services: Pane3Services | None = None,
) -> dict[str, Any]:
    """Pure appearance callback boundary with no operational authority."""
    return shell_view(set_appearance(state, appearance), paper_services, result_services)


def passive_navigation_transition(
    offset: int,
    state: Mapping[str, Any],
    paper_services: Pane1Services | None = None,
    result_services: Pane3Services | None = None,
) -> dict[str, Any]:
    """Pure pane-navigation callback boundary with no operational authority."""
    current = migrate_gradio_state(state)
    if offset == 1 and current["active_pane"] == "papers" and not basket_ready(current):
        view = shell_view(current, paper_services, result_services)
        view["papers_view"] = pane1_view(
            current,
            paper_services,
            notice=message(current["locale"], "papers.basket.advance_required"),
        )
        return view
    if offset == 1 and current["active_pane"] == "configuration":
        view = shell_view(current, paper_services, result_services)
        if not view["configuration_view"]["ready"]:
            return view
    return shell_view(navigate_relative(current, offset), paper_services, result_services)


def _updates(view: Mapping[str, Any]) -> tuple[Any, ...]:
    panes = view["panes"]
    papers = view["papers_view"]
    configuration = view["configuration_view"]
    result = view["result_view"]
    discovery_selection_update = {
        "choices": papers["discovery_choices"],
        "label": papers["discovery_heading"],
    }
    if papers["clear_discovery_selection"]:
        discovery_selection_update["value"] = []
    basket_selection_update = {
        "choices": papers["basket_choices"],
        "label": papers["basket_heading"],
    }
    if papers["clear_basket_selection"]:
        basket_selection_update["value"] = None
    return (
        view["state"],
        view["appearance_style"],
        gr.update(value=_skip_link_html(view["skip_link"])),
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
        gr.update(
            value=view["next_label"],
            visible=view["next_visible"],
            interactive=view["next_interactive"],
        ),
        gr.update(value=view["start_another_label"]),
        gr.update(
            label=papers["source_label"],
            choices=papers["source_choices"],
            value=view["state"]["source_mode"],
        ),
        gr.update(label=papers["confirm_label"], value=False),
        gr.update(value=papers["switch_label"]),
        gr.update(
            label=papers["query_label"],
            placeholder=papers["query_placeholder"],
            visible=papers["search_visible"],
        ),
        gr.update(value=papers["search_label"], visible=papers["search_visible"]),
        gr.update(value=papers["retry_label"], visible=papers["retry_visible"]),
        gr.update(value=_status_html(papers["status"], view["a11y"]["paper_status"])),
        gr.update(value=f"### {papers['discovery_heading']}"),
        gr.update(value=papers["discovery_markdown"]),
        gr.update(**discovery_selection_update),
        gr.update(value=papers["add_label"]),
        gr.update(value=f"### {papers['basket_heading']}"),
        gr.update(value=papers["basket_markdown"]),
        gr.update(**basket_selection_update),
        gr.update(value=papers["remove_label"]),
        gr.update(value=papers["move_up_label"]),
        gr.update(value=papers["move_down_label"]),
        gr.update(value=_status_html(papers["basket_status"], view["a11y"]["basket_status"])),
        gr.update(
            label=configuration["topic_label"],
            placeholder=configuration["topic_placeholder"],
            info=configuration["topic_info"],
            value=view["state"]["review_configuration"]["topic"],
        ),
        gr.update(
            label=configuration["dimension_label"],
            info=configuration["dimension_info"],
            choices=configuration["dimension_choices"],
            value=view["state"]["review_configuration"]["dimensions"],
        ),
        gr.update(value=f"### {configuration['basket_heading']}"),
        gr.update(value=configuration["basket_markdown"]),
        gr.update(value=configuration["return_label"]),
        gr.update(
            value=_status_html(configuration["status"], view["a11y"]["configuration_status"])
        ),
        gr.update(value=result["generate_label"]),
        gr.update(value=_status_html(result["status"], view["a11y"]["result_status"])),
        gr.update(
            value=_progress_html(result["progress"], view["a11y"]["result_progress"]),
            visible=bool(result["progress"]),
        ),
        gr.update(value=result["review_markdown"]),
        gr.update(value=f"### {result['selected_heading']}", visible=result["has_result"]),
        gr.update(value=result["selected_markdown"], visible=result["has_result"]),
        gr.update(value=f"### {result['references_heading']}", visible=result["has_result"]),
        gr.update(value=result["references_markdown"], visible=result["has_result"]),
        gr.update(
            value=_status_html(result["warning"], view["a11y"]["result_warning"], warning=True),
            visible=result["warning_visible"],
        ),
        gr.update(value=result["disclaimer"]),
        gr.update(value=result["downloads_html"], visible=result["has_result"]),
    )


def _locale_callback(
    locale: str,
    state: Mapping[str, Any],
    services: Pane1Services,
    result_services: Pane3Services,
) -> tuple[Any, ...]:
    return _updates(passive_locale_transition(locale, state, services, result_services))


def _appearance_callback(
    appearance: str,
    state: Mapping[str, Any],
    services: Pane1Services,
    result_services: Pane3Services,
) -> tuple[Any, ...]:
    return _updates(passive_appearance_transition(appearance, state, services, result_services))


def _back_callback(
    state: Mapping[str, Any], services: Pane1Services, result_services: Pane3Services
) -> tuple[Any, ...]:
    return _updates(passive_navigation_transition(-1, state, services, result_services))


def _next_callback(
    state: Mapping[str, Any], services: Pane1Services, result_services: Pane3Services
) -> tuple[Any, ...]:
    return _updates(passive_navigation_transition(1, state, services, result_services))


def _paper_updates(
    papers: Mapping[str, Any], services: Pane1Services, result_services: Pane3Services
) -> tuple[Any, ...]:
    view = shell_view(papers["state"], services, result_services)
    view["papers_view"] = papers
    return _updates(view)


def _source_callback(
    source_mode: str,
    confirm_clear: bool,
    state: Mapping[str, Any],
    services: Pane1Services,
    result_services: Pane3Services,
) -> tuple[Any, ...]:
    return _paper_updates(
        switch_paper_source(source_mode, confirm_clear, state, services), services, result_services
    )


def _search_callback(
    query: str,
    state: Mapping[str, Any],
    services: Pane1Services,
    result_services: Pane3Services,
) -> Any:
    current = migrate_gradio_state(state)
    loading = pane1_view(
        current,
        services,
        notice=message(current["locale"], "papers.search.loading"),
    )
    yield _paper_updates(loading, services, result_services)
    yield _paper_updates(submit_arxiv_search(query, current, services), services, result_services)


def _retry_search_callback(
    state: Mapping[str, Any],
    services: Pane1Services,
    result_services: Pane3Services,
) -> Any:
    current = migrate_gradio_state(state)
    loading = pane1_view(
        current,
        services,
        notice=message(current["locale"], "papers.search.loading"),
    )
    yield _paper_updates(loading, services, result_services)
    yield _paper_updates(retry_arxiv_search(current, services), services, result_services)


def _add_callback(
    selection_indexes: list[str] | None,
    state: Mapping[str, Any],
    services: Pane1Services,
    result_services: Pane3Services,
) -> tuple[Any, ...]:
    return _paper_updates(
        add_discovery_papers(selection_indexes or (), state, services),
        services,
        result_services,
    )


def _remove_callback(
    selection_index: str | None,
    state: Mapping[str, Any],
    services: Pane1Services,
    result_services: Pane3Services,
) -> tuple[Any, ...]:
    return _paper_updates(
        remove_selected_paper(selection_index, state, services), services, result_services
    )


def _move_callback(
    offset: int,
    selection_index: str | None,
    state: Mapping[str, Any],
    services: Pane1Services,
    result_services: Pane3Services,
) -> tuple[Any, ...]:
    return _paper_updates(
        move_selected_paper(selection_index, offset, state, services), services, result_services
    )


def _configuration_callback(
    topic: str,
    dimensions: list[str] | None,
    state: Mapping[str, Any],
    services: Pane1Services,
    result_services: Pane3Services,
) -> tuple[Any, ...]:
    papers = pane1_view(state, services)
    configuration = configure_review(
        topic,
        dimensions,
        state,
        basket_markdown=papers["basket_markdown"],
        basket_runtime_ready=papers["basket_runtime_ready"],
    )
    view = shell_view(configuration["state"], services, result_services)
    view["configuration_view"] = configuration
    return _updates(view)


def _return_to_papers_callback(
    state: Mapping[str, Any], services: Pane1Services, result_services: Pane3Services
) -> tuple[Any, ...]:
    return _updates(shell_view(navigate_to(state, "papers"), services, result_services))


def _start_another_callback(
    state: Mapping[str, Any], services: Pane1Services, result_services: Pane3Services
) -> tuple[Any, ...]:
    reset = reset_guided_review(state)
    view = shell_view(reset, services, result_services)
    view["papers_view"] = pane1_view(
        reset,
        services,
        notice=message(reset["locale"], "nav.reset_notice"),
    )
    return _updates(view)


def _generate_callback(
    state: Mapping[str, Any],
    services: Pane1Services,
    result_services: Pane3Services,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> tuple[Any, ...]:
    completed = 0

    def report(label: str) -> None:
        nonlocal completed
        completed += 1
        progress((completed, 4), desc=label)

    result = generate_result(
        state,
        services,
        result_services,
        progress_sink=report,
    )
    view = shell_view(result["state"], services, result_services)
    view["result_view"] = result
    return _updates(view)


def build_app(
    initial_state: Mapping[str, Any] | None = None,
    *,
    paper_services: Pane1Services | None = None,
    pane3_services: Pane3Services | None = None,
) -> gr.Blocks:
    """Construct the Gradio workspace without executing an operational action."""
    services = paper_services or default_pane1_services()
    results = pane3_services or default_pane3_services()
    view = shell_view(migrate_gradio_state(initial_state), services, results)
    panes = view["panes"]
    papers = view["papers_view"]

    with gr.Blocks(analytics_enabled=False, title="StructLitRAG") as demo:
        state = gr.State(value=view["state"])
        appearance_css = gr.HTML(
            value=view["appearance_style"],
            elem_id="structlitrag-appearance-style",
            apply_default_css=False,
        )
        skip_link = gr.HTML(
            value=_skip_link_html(view["skip_link"]),
            elem_id="structlitrag-skip-link",
            apply_default_css=False,
        )
        with gr.Column(elem_id="structlitrag-shell", elem_classes=["slr-shell"]):
            title = gr.Markdown(f"# {view['title']}", elem_id="structlitrag-title")
            subtitle = gr.Markdown(view["subtitle"], elem_classes=["slr-muted"])
            with gr.Row(elem_classes=["slr-action-row"]):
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
                elem_classes=["slr-pane", "slr-primary-pane", "slr-pane-papers"],
            ) as papers_group:
                papers_title = gr.Markdown(f"## {panes['papers']['title']}")
                papers_description = gr.Markdown(panes["papers"]["description"])
                source_mode = gr.Radio(
                    choices=papers["source_choices"],
                    value=view["state"]["source_mode"],
                    label=papers["source_label"],
                    interactive=True,
                    elem_id="structlitrag-paper-source",
                )
                confirm_clear = gr.Checkbox(
                    value=False,
                    label=papers["confirm_label"],
                    elem_id="structlitrag-source-confirm",
                )
                switch_source = gr.Button(
                    papers["switch_label"], elem_id="structlitrag-source-apply"
                )
                query = gr.Textbox(
                    label=papers["query_label"],
                    placeholder=papers["query_placeholder"],
                    visible=papers["search_visible"],
                    elem_id="structlitrag-search-query",
                )
                search = gr.Button(
                    papers["search_label"],
                    visible=papers["search_visible"],
                    variant="primary",
                    elem_id="structlitrag-search-submit",
                )
                retry_search = gr.Button(
                    papers["retry_label"],
                    visible=papers["retry_visible"],
                    elem_id="structlitrag-search-retry",
                )
                paper_status = gr.HTML(
                    _status_html(papers["status"], view["a11y"]["paper_status"]),
                    elem_id="structlitrag-paper-status",
                    apply_default_css=False,
                )
                discovery_heading = gr.Markdown(f"### {papers['discovery_heading']}")
                discovery_cards = gr.Markdown(
                    papers["discovery_markdown"],
                    elem_id="structlitrag-discovery-cards",
                )
                discovery_choices = gr.CheckboxGroup(
                    choices=papers["discovery_choices"],
                    label=papers["discovery_heading"],
                    elem_id="structlitrag-discovery-selection",
                )
                add_to_basket = gr.Button(papers["add_label"], elem_id="structlitrag-basket-add")
                basket_heading = gr.Markdown(f"### {papers['basket_heading']}")
                basket_cards = gr.Markdown(
                    papers["basket_markdown"], elem_id="structlitrag-basket-cards"
                )
                basket_selection = gr.Radio(
                    choices=papers["basket_choices"],
                    label=papers["basket_heading"],
                    elem_id="structlitrag-basket-selection",
                )
                with gr.Row(elem_classes=["slr-action-row"]):
                    remove_from_basket = gr.Button(papers["remove_label"])
                    move_up = gr.Button(papers["move_up_label"])
                    move_down = gr.Button(papers["move_down_label"])
                basket_status = gr.HTML(
                    _status_html(papers["basket_status"], view["a11y"]["basket_status"]),
                    elem_id="structlitrag-basket-status",
                    apply_default_css=False,
                )

            with gr.Group(
                visible=panes["configuration"]["visible"],
                elem_classes=["slr-pane", "slr-primary-pane", "slr-pane-configuration"],
            ) as configuration_group:
                configuration_title = gr.Markdown(f"## {panes['configuration']['title']}")
                configuration_description = gr.Markdown(panes["configuration"]["description"])
                configuration = view["configuration_view"]
                review_topic = gr.Textbox(
                    value=view["state"]["review_configuration"]["topic"],
                    label=configuration["topic_label"],
                    placeholder=configuration["topic_placeholder"],
                    info=configuration["topic_info"],
                    elem_id="structlitrag-review-topic",
                )
                review_dimensions = gr.CheckboxGroup(
                    choices=configuration["dimension_choices"],
                    value=view["state"]["review_configuration"]["dimensions"],
                    label=configuration["dimension_label"],
                    info=configuration["dimension_info"],
                    elem_id="structlitrag-review-dimensions",
                )
                configuration_basket_heading = gr.Markdown(f"### {configuration['basket_heading']}")
                configuration_basket = gr.Markdown(
                    configuration["basket_markdown"],
                    elem_id="structlitrag-configuration-basket",
                )
                return_to_papers = gr.Button(
                    configuration["return_label"],
                    elem_id="structlitrag-return-to-papers",
                )
                configuration_status = gr.HTML(
                    _status_html(configuration["status"], view["a11y"]["configuration_status"]),
                    elem_id="structlitrag-configuration-status",
                    apply_default_css=False,
                )

            with gr.Group(
                visible=panes["review"]["visible"],
                elem_classes=["slr-pane", "slr-primary-pane", "slr-pane-review"],
            ) as review_group:
                review_title = gr.Markdown(f"## {panes['review']['title']}")
                review_description = gr.Markdown(panes["review"]["description"])
                result = view["result_view"]
                generate = gr.Button(
                    result["generate_label"],
                    variant="primary",
                    elem_id="structlitrag-generate-review",
                )
                result_status = gr.HTML(
                    _status_html(result["status"], view["a11y"]["result_status"]),
                    elem_id="structlitrag-result-status",
                    apply_default_css=False,
                )
                result_progress = gr.HTML(
                    _progress_html(result["progress"], view["a11y"]["result_progress"]),
                    visible=bool(result["progress"]),
                    elem_id="structlitrag-result-progress",
                    apply_default_css=False,
                )
                review_markdown = gr.Markdown(
                    result["review_markdown"], elem_id="structlitrag-review-draft"
                )
                selected_heading = gr.Markdown(
                    f"### {result['selected_heading']}", visible=result["has_result"]
                )
                selected_markdown = gr.Markdown(
                    result["selected_markdown"], visible=result["has_result"]
                )
                references_heading = gr.Markdown(
                    f"### {result['references_heading']}", visible=result["has_result"]
                )
                references_markdown = gr.Markdown(
                    result["references_markdown"], visible=result["has_result"]
                )
                result_warning = gr.HTML(
                    _status_html(result["warning"], view["a11y"]["result_warning"], warning=True),
                    visible=result["warning_visible"],
                    elem_id="structlitrag-result-warning",
                    elem_classes=["slr-warning"],
                    apply_default_css=False,
                )
                result_disclaimer = gr.Markdown(result["disclaimer"], elem_classes=["slr-muted"])
                result_downloads = gr.HTML(
                    result["downloads_html"],
                    visible=result["has_result"],
                    elem_id="structlitrag-result-downloads",
                    apply_default_css=False,
                )

            with gr.Row(elem_classes=["slr-action-row"]):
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
                start_another = gr.Button(
                    view["start_another_label"],
                    elem_id="structlitrag-start-another",
                )

        outputs = [
            state,
            appearance_css,
            skip_link,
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
            start_another,
            source_mode,
            confirm_clear,
            switch_source,
            query,
            search,
            retry_search,
            paper_status,
            discovery_heading,
            discovery_cards,
            discovery_choices,
            add_to_basket,
            basket_heading,
            basket_cards,
            basket_selection,
            remove_from_basket,
            move_up,
            move_down,
            basket_status,
            review_topic,
            review_dimensions,
            configuration_basket_heading,
            configuration_basket,
            return_to_papers,
            configuration_status,
            generate,
            result_status,
            result_progress,
            review_markdown,
            selected_heading,
            selected_markdown,
            references_heading,
            references_markdown,
            result_warning,
            result_disclaimer,
            result_downloads,
        ]
        locale.change(
            partial(_locale_callback, services=services, result_services=results),
            inputs=[locale, state],
            outputs=outputs,
            js="""(locale, state) => {
                document.documentElement.lang = locale;
                return [locale, state];
            }""",
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        appearance.change(
            partial(_appearance_callback, services=services, result_services=results),
            inputs=[appearance, state],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        back.click(
            partial(_back_callback, services=services, result_services=results),
            inputs=[state],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        next_button.click(
            partial(_next_callback, services=services, result_services=results),
            inputs=[state],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        switch_source.click(
            partial(_source_callback, services=services, result_services=results),
            inputs=[source_mode, confirm_clear, state],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        search.click(
            partial(_search_callback, services=services, result_services=results),
            inputs=[query, state],
            outputs=outputs,
            queue=True,
            show_progress="hidden",
            api_visibility="private",
        )
        query.submit(
            partial(_search_callback, services=services, result_services=results),
            inputs=[query, state],
            outputs=outputs,
            queue=True,
            show_progress="hidden",
            api_visibility="private",
        )
        retry_search.click(
            partial(_retry_search_callback, services=services, result_services=results),
            inputs=[state],
            outputs=outputs,
            queue=True,
            show_progress="hidden",
            api_visibility="private",
        )
        add_to_basket.click(
            partial(_add_callback, services=services, result_services=results),
            inputs=[discovery_choices, state],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        remove_from_basket.click(
            partial(_remove_callback, services=services, result_services=results),
            inputs=[basket_selection, state],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        move_up.click(
            partial(_move_callback, -1, services=services, result_services=results),
            inputs=[basket_selection, state],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        move_down.click(
            partial(_move_callback, 1, services=services, result_services=results),
            inputs=[basket_selection, state],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        review_topic.change(
            partial(_configuration_callback, services=services, result_services=results),
            inputs=[review_topic, review_dimensions, state],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        review_dimensions.change(
            partial(_configuration_callback, services=services, result_services=results),
            inputs=[review_topic, review_dimensions, state],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        return_to_papers.click(
            partial(_return_to_papers_callback, services=services, result_services=results),
            inputs=[state],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        start_another.click(
            partial(_start_another_callback, services=services, result_services=results),
            inputs=[state],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        generate.click(
            partial(_generate_callback, services=services, result_services=results),
            inputs=[state],
            outputs=outputs,
            queue=True,
            show_progress="minimal",
            api_visibility="private",
        )

    demo.structlitrag_inventory = component_inventory()
    return demo


demo = build_app()


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False, show_error=False)


__all__ = [
    "build_app",
    "component_inventory",
    "demo",
    "passive_appearance_transition",
    "passive_locale_transition",
    "passive_navigation_transition",
    "shell_view",
]
