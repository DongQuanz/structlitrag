"""Responsive minimal Gradio application for StructLitRAG."""

from __future__ import annotations

import html
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import gradio as gr

from app.paper_discovery import (
    PaperDiscoveryServices,
    PaperSearchInputError,
    default_paper_discovery_services,
    execute_arxiv_search,
    resolve_basket_papers,
    resolve_latest_search_papers,
)
from app.public_matrix import render_public_matrix_html
from app.public_workspace_result import PublicWorkspaceResult, build_public_workspace_result
from app.review_authority import validate_review_configuration
from app.review_runtime import (
    ReviewGenerationServices,
    RuntimeResultMissing,
    default_review_generation_services,
    run_review_generation,
)
from app.search_runtime import RuntimeAuthorityMissing
from app.ui.components.topbar import appearance_choices, brand_html, locale_choices
from app.ui.copy import text
from app.ui.panes.configuration import dimension_choices, render_selected_summary
from app.ui.panes.papers import (
    basket_choices,
    empty_search_html,
    paper_choices,
    render_basket,
    render_paper_cards,
)
from app.ui.panes.results import (
    download_html,
    export_choices,
    references_markdown,
    result_view_choices,
)
from app.ui.state import (
    add_basket_identity,
    append_search_summary,
    basket_ready,
    copy_ui_state,
    move_basket_identity,
    navigate_to,
    new_ui_state,
    remove_basket_identity,
    replace_basket_identities,
    reset_review,
    set_appearance,
    set_export_kind,
    set_locale,
    set_result_reference,
    set_result_status,
    set_result_view,
    set_review_configuration,
)
from app.ui.styles import BASE_CSS, appearance_style

logger = logging.getLogger(__name__)


def component_inventory() -> dict[str, Any]:
    return {
        "app": "StructLitRAG",
        "steps": ("papers", "configuration", "results"),
        "public_source": "arxiv",
        "topbar_controls": ("locale_toggle", "appearance_toggle"),
        "status_bar": False,
        "result_views": ("matrix", "related_work", "references"),
        "exports": (
            "matrix_csv",
            "matrix_markdown",
            "matrix_latex",
            "related_work_markdown",
            "related_work_latex",
            "references_bibtex",
        ),
    }


def _initial_state(value: Mapping[str, Any] | None) -> dict[str, Any]:
    try:
        return copy_ui_state(value)
    except Exception:
        return new_ui_state()


def _dimension_labels(locale: str) -> dict[str, str]:
    return {
        dimension: text(locale, f"dimension.{dimension.casefold()}")
        for dimension in ("Problem", "Method", "Dataset", "Results", "Limitations")
    }


def _resolve_basket(
    state: Mapping[str, Any],
    services: PaperDiscoveryServices,
) -> tuple[Any, ...]:
    current = copy_ui_state(state)
    return resolve_basket_papers(
        search_summaries=current["search_summaries"],
        basket_identities=current["basket_identities"],
        services=services,
    )


def _configuration_validation(
    state: Mapping[str, Any],
    services: PaperDiscoveryServices,
) -> Any:
    current = copy_ui_state(state)
    try:
        _resolve_basket(current, services)
        runtime_ready = True
    except RuntimeAuthorityMissing:
        runtime_ready = False
    configuration = current["review_configuration"]
    return validate_review_configuration(
        basket_identities=current["basket_identities"],
        topic=configuration["topic"],
        dimensions=configuration["dimensions"],
        search_summaries=current["search_summaries"],
        basket_runtime_ready=runtime_ready,
        source_mode="arxiv",
    )


def _public_result(
    state: Mapping[str, Any],
    services: ReviewGenerationServices,
) -> PublicWorkspaceResult:
    current = copy_ui_state(state)
    reference = current["result_reference"]
    if reference is None:
        raise RuntimeResultMissing("no result authority is available")
    result = services.runtime.result(reference["result_id"])
    if result.request.request_id != reference["request_id"]:
        raise RuntimeResultMissing("review request authority changed")
    return build_public_workspace_result(
        result,
        paper_order=tuple(
            (item["paper_id"], item["source_version"])
            for item in current["basket_identities"]
        ),
    )


def _matrix_html(public: PublicWorkspaceResult, locale: str) -> str:
    return render_public_matrix_html(
        public.matrix,
        paper_label=text(locale, "papers.selected"),
        unavailable_label=text(locale, "results.unavailable_cell"),
        dimension_labels=_dimension_labels(locale),
    )


def _pane_visibility(step: str) -> tuple[Any, Any, Any]:
    return (
        gr.update(visible=step == "papers"),
        gr.update(visible=step == "configuration"),
        gr.update(visible=step == "results"),
    )


def _result_group_visibility(view: str) -> tuple[Any, Any, Any]:
    return (
        gr.update(visible=view == "matrix"),
        gr.update(visible=view == "related_work"),
        gr.update(visible=view == "references"),
    )


def _header_html(locale: str, key: str) -> str:
    return (
        '<div class="slr-pane-header">'
        f"<h2>{html.escape(text(locale, key))}</h2>"
        "</div>"
    )


def _search_html(locale: str, status: str, papers: Sequence[Any]) -> str:
    if papers:
        return render_paper_cards(papers, locale=locale)
    return empty_search_html(locale, status)


def _error_html(locale: str) -> str:
    return f'<div class="slr-error">{html.escape(text(locale, "results.failed"))}</div>'


def _loading_html(locale: str) -> str:
    return (
        '<div class="slr-loading-shell" role="status" aria-live="polite">'
        '<div class="slr-loader" aria-hidden="true"></div>'
        f'<strong>{html.escape(text(locale, "results.loading"))}</strong>'
        "</div>"
    )


def build_app(
    initial_state: Mapping[str, Any] | None = None,
    *,
    paper_services: PaperDiscoveryServices | None = None,
    review_services: ReviewGenerationServices | None = None,
) -> gr.Blocks:
    """Construct the public UI without triggering operational work."""

    papers_service = paper_services or default_paper_discovery_services()
    generation_service = review_services or default_review_generation_services()
    initial = _initial_state(initial_state)
    locale_value = initial["locale"]

    with gr.Blocks(
        analytics_enabled=False,
        title="StructLitRAG",
        fill_height=False,
        fill_width=True,
    ) as demo:
        state = gr.State(value=initial)
        appearance_css = gr.HTML(
            value=appearance_style(initial["appearance"]),
            elem_id="structlitrag-appearance-style",
            apply_default_css=False,
        )

        with gr.Row(elem_classes=["slr-topbar"]):
            brand = gr.HTML(
                value=brand_html(locale_value),
                apply_default_css=False,
                elem_classes=["slr-brand-wrap"],
            )
            with gr.Row(elem_classes=["slr-topbar-controls"]):
                locale = gr.Radio(
                    choices=locale_choices(),
                    value=locale_value,
                    label="",
                    show_label=False,
                    container=False,
                    interactive=True,
                    elem_id="structlitrag-locale",
                    elem_classes=["slr-switch", "slr-language-switch"],
                )
                appearance = gr.Radio(
                    choices=appearance_choices(),
                    value=initial["appearance"],
                    label="",
                    show_label=False,
                    container=False,
                    interactive=True,
                    elem_id="structlitrag-appearance",
                    elem_classes=["slr-switch", "slr-theme-switch"],
                )

        with gr.Group(elem_classes=["slr-workspace"]):
            with gr.Group(
                visible=initial["active_step"] == "papers",
                elem_classes=["slr-pane"],
            ) as papers_group:
                papers_header = gr.HTML(
                    _header_html(locale_value, "papers.title"),
                    apply_default_css=False,
                )
                with gr.Row(elem_classes=["slr-search-row"]):
                    query = gr.Textbox(
                        label="",
                        show_label=False,
                        placeholder=text(locale_value, "papers.query.placeholder"),
                        elem_id="structlitrag-search-query",
                    )
                    search = gr.Button(
                        text(locale_value, "papers.search"),
                        elem_classes=["slr-primary-button", "slr-search-button"],
                        elem_id="structlitrag-search",
                    )

                with gr.Group(
                    visible=False,
                    elem_classes=["slr-search-results"],
                ) as search_result_group:
                    results_heading = gr.Markdown(
                        f"### {text(locale_value, 'papers.results')}"
                    )
                    search_cards = gr.HTML("", apply_default_css=False)
                    search_selection = gr.CheckboxGroup(
                        choices=(),
                        label="",
                        show_label=False,
                        value=[],
                        elem_id="structlitrag-search-selection",
                    )
                    add_selected = gr.Button(
                        text(locale_value, "papers.add"),
                        elem_classes=["slr-secondary-button"],
                    )

                basket_heading = gr.Markdown(
                    f"### {text(locale_value, 'papers.selected')} · 0/10"
                )
                basket_cards = gr.HTML(
                    render_basket((), locale=locale_value),
                    apply_default_css=False,
                )
                basket_selection = gr.Radio(
                    choices=(),
                    value=None,
                    label="",
                    show_label=False,
                    elem_id="structlitrag-basket-selection",
                )
                with gr.Row():
                    remove = gr.Button(
                        text(locale_value, "papers.remove"),
                        elem_classes=["slr-secondary-button"],
                    )
                    move_up = gr.Button(
                        text(locale_value, "papers.move_up"),
                        elem_classes=["slr-secondary-button"],
                    )
                    move_down = gr.Button(
                        text(locale_value, "papers.move_down"),
                        elem_classes=["slr-secondary-button"],
                    )
                continue_button = gr.Button(
                    text(locale_value, "papers.continue"),
                    interactive=False,
                    elem_classes=["slr-primary-button"],
                )

            with gr.Group(
                visible=initial["active_step"] == "configuration",
                elem_classes=["slr-pane"],
            ) as configuration_group:
                configuration_header = gr.HTML(
                    _header_html(locale_value, "configuration.title"),
                    apply_default_css=False,
                )
                review_topic = gr.Textbox(
                    value=initial["review_configuration"]["topic"],
                    label=text(locale_value, "configuration.topic"),
                    placeholder=text(locale_value, "configuration.topic.placeholder"),
                    elem_id="structlitrag-review-topic",
                )
                review_dimensions = gr.CheckboxGroup(
                    choices=dimension_choices(locale_value),
                    value=initial["review_configuration"]["dimensions"],
                    label=text(locale_value, "configuration.dimensions"),
                    elem_id="structlitrag-review-dimensions",
                )
                configuration_basket_heading = gr.Markdown(
                    f"### {text(locale_value, 'configuration.selected')}"
                )
                configuration_basket = gr.Markdown("")
                with gr.Row():
                    back = gr.Button(
                        text(locale_value, "configuration.back"),
                        elem_classes=["slr-secondary-button"],
                    )
                    generate = gr.Button(
                        text(locale_value, "configuration.generate"),
                        interactive=False,
                        elem_classes=["slr-primary-button"],
                    )

            with gr.Group(
                visible=initial["active_step"] == "results",
                elem_classes=["slr-pane"],
            ) as results_group:
                results_header = gr.HTML(
                    _header_html(locale_value, "results.title"),
                    apply_default_css=False,
                )
                result_topic = gr.Markdown("")
                result_loading = gr.HTML(
                    _loading_html(locale_value),
                    visible=initial["result_status"] == "generating",
                    apply_default_css=False,
                )
                result_error = gr.HTML(
                    _error_html(locale_value),
                    visible=initial["result_status"] == "failed",
                    apply_default_css=False,
                )
                with gr.Row(
                    visible=initial["result_status"] == "failed",
                    elem_classes=["slr-failure-actions"],
                ) as failure_actions:
                    failure_back = gr.Button(
                        text(locale_value, "results.back"),
                        elem_classes=["slr-secondary-button"],
                    )

                with gr.Group(
                    visible=initial["result_status"] == "ready",
                    elem_classes=["slr-result-content"],
                ) as result_content:
                    result_view = gr.Radio(
                        choices=result_view_choices(locale_value),
                        value="matrix",
                        label="",
                        show_label=False,
                        elem_classes=["slr-segmented"],
                        elem_id="structlitrag-result-view",
                    )
                    with gr.Group(
                        visible=True,
                        elem_id="structlitrag-matrix-panel",
                        elem_classes=["slr-result-panel"],
                    ) as matrix_group:
                        matrix_html = gr.HTML(
                            "",
                            apply_default_css=False,
                            elem_id="structlitrag-matrix",
                        )
                    with gr.Group(
                        visible=False,
                        elem_id="structlitrag-related-work-panel",
                        elem_classes=["slr-result-panel"],
                    ) as related_work_group:
                        related_work = gr.Markdown(
                            "",
                            elem_id="structlitrag-related-work",
                            elem_classes=["slr-result-markdown"],
                        )
                    with gr.Group(
                        visible=False,
                        elem_id="structlitrag-references-panel",
                        elem_classes=["slr-result-panel"],
                    ) as references_group:
                        references = gr.Markdown(
                            "",
                            elem_id="structlitrag-references",
                            elem_classes=["slr-result-markdown"],
                        )
                    disclaimer = gr.Markdown(
                        text(locale_value, "results.disclaimer"),
                        elem_classes=["slr-muted"],
                    )

                with gr.Row(
                    visible=initial["result_status"] == "ready",
                    elem_classes=["slr-result-actions"],
                ) as result_actions:
                    export_kind = gr.Dropdown(
                        choices=export_choices(locale_value),
                        value="matrix_csv",
                        label="",
                        show_label=False,
                        interactive=True,
                        filterable=False,
                    )
                    download = gr.HTML("", apply_default_css=False)
                    new_review = gr.Button(
                        text(locale_value, "results.new_review"),
                        elem_classes=["slr-secondary-button"],
                    )

        def search_callback(
            submitted_query: str,
            portable: Mapping[str, Any],
        ) -> tuple[Any, ...]:
            current = copy_ui_state(portable)
            try:
                execution = execute_arxiv_search(
                    submitted_query,
                    prior_search_ids=tuple(
                        summary["search_id"]
                        for summary in current["search_summaries"]
                    ),
                    services=papers_service,
                )
            except PaperSearchInputError:
                gr.Warning(text(current["locale"], "papers.search.invalid"))
                return current, gr.update(), gr.update(), gr.update()

            updated = append_search_summary(current, execution.summary)
            return (
                updated,
                gr.update(visible=True),
                _search_html(
                    updated["locale"],
                    execution.summary["status"],
                    execution.papers,
                ),
                gr.update(
                    choices=paper_choices(execution.papers),
                    value=[],
                ),
            )

        def add_callback(
            selected: Sequence[str] | None,
            portable: Mapping[str, Any],
        ) -> tuple[Any, ...]:
            current = copy_ui_state(portable)
            if not selected:
                gr.Warning(text(current["locale"], "papers.action.select"))
                return (
                    current,
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
            try:
                papers = resolve_latest_search_papers(
                    current["search_summaries"],
                    papers_service,
                )
                indexes = tuple(int(value) for value in selected)
                if len(indexes) != len(set(indexes)) or any(
                    index < 0 or index >= len(papers) for index in indexes
                ):
                    raise ValueError("selection invalid")
                updated = current
                for index in indexes:
                    paper = papers[index]
                    updated = add_basket_identity(
                        updated,
                        paper_id=paper.paper_id,
                        source_version=paper.source_version,
                    )
                basket = _resolve_basket(updated, papers_service)
            except (RuntimeAuthorityMissing, TypeError, ValueError):
                gr.Warning(text(current["locale"], "papers.action.select"))
                return (
                    current,
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
            return (
                updated,
                render_basket(basket, locale=updated["locale"]),
                gr.update(choices=basket_choices(basket), value=None),
                f"### {text(updated['locale'], 'papers.selected')} · {len(basket)}/10",
                gr.update(interactive=basket_ready(updated)),
                gr.update(value=[]),
            )

        def basket_callback(
            action: str,
            selected: str | None,
            portable: Mapping[str, Any],
        ) -> tuple[Any, ...]:
            current = copy_ui_state(portable)
            try:
                index = int(selected) if selected is not None else -1
                if action == "remove":
                    updated = remove_basket_identity(current, index)
                elif action == "up":
                    updated = move_basket_identity(current, index, -1)
                else:
                    updated = move_basket_identity(current, index, 1)
                basket = _resolve_basket(updated, papers_service)
            except (RuntimeAuthorityMissing, TypeError, ValueError):
                gr.Warning(text(current["locale"], "papers.action.basket"))
                return (
                    current,
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
            return (
                updated,
                render_basket(basket, locale=updated["locale"]),
                gr.update(choices=basket_choices(basket), value=None),
                f"### {text(updated['locale'], 'papers.selected')} · {len(basket)}/10",
                gr.update(interactive=basket_ready(updated)),
            )

        def continue_callback(portable: Mapping[str, Any]) -> tuple[Any, ...]:
            current = copy_ui_state(portable)
            if not basket_ready(current):
                gr.Warning(text(current["locale"], "papers.minimum"))
                return (
                    current,
                    *_pane_visibility("papers"),
                    gr.update(),
                    gr.update(interactive=False),
                )
            updated = navigate_to(current, "configuration")
            try:
                summary = render_selected_summary(
                    _resolve_basket(updated, papers_service)
                )
            except RuntimeAuthorityMissing:
                summary = ""
            validation = _configuration_validation(updated, papers_service)
            return (
                updated,
                *_pane_visibility("configuration"),
                summary,
                gr.update(interactive=validation.valid),
            )

        def configuration_callback(
            topic: str,
            dimensions: Sequence[str] | None,
            portable: Mapping[str, Any],
        ) -> tuple[Any, ...]:
            current = copy_ui_state(portable)
            try:
                updated = set_review_configuration(
                    current,
                    topic=topic,
                    dimensions=tuple(dimensions or ()),
                )
            except (TypeError, ValueError):
                updated = current
            validation = _configuration_validation(updated, papers_service)
            return updated, gr.update(interactive=validation.valid)

        def back_callback(portable: Mapping[str, Any]) -> tuple[Any, ...]:
            updated = navigate_to(portable, "papers")
            return updated, *_pane_visibility("papers")

        def generate_callback(portable: Mapping[str, Any]):
            current = copy_ui_state(portable)
            validation = _configuration_validation(current, papers_service)
            if not validation.valid or validation.authority is None:
                gr.Warning(text(current["locale"], "results.failed"))
                yield (
                    current,
                    *_pane_visibility("configuration"),
                    "",
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(choices=result_view_choices(current["locale"]), value="matrix"),
                    "",
                    "",
                    "",
                    gr.update(choices=export_choices(current["locale"]), value="matrix_csv"),
                    "",
                    gr.update(visible=False),
                    *_result_group_visibility("matrix"),
                )
                return

            working = set_result_status(
                navigate_to(current, "results"),
                "generating",
            )
            topic_summary = f"**{validation.authority.topic}**"
            yield (
                working,
                *_pane_visibility("results"),
                topic_summary,
                gr.update(
                    visible=True,
                    value=_loading_html(working["locale"]),
                ),
                gr.update(visible=False, value=_error_html(working["locale"])),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(choices=result_view_choices(working["locale"]), value="matrix"),
                "",
                "",
                "",
                gr.update(choices=export_choices(working["locale"]), value=working["export_kind"]),
                "",
                gr.update(visible=False),
                *_result_group_visibility("matrix"),
            )

            try:
                execution = run_review_generation(
                    validation.authority,
                    papers_service,
                    generation_service,
                    progress_sink=None,
                )
                effective_authority = getattr(
                    execution, "authority", validation.authority
                )
                skipped_papers = tuple(getattr(execution, "skipped_papers", ()))
                generated_state = working
                if skipped_papers:
                    generated_state = replace_basket_identities(
                        working,
                        effective_authority.selected_papers,
                    )
                updated = set_result_reference(
                    generated_state,
                    result_id=execution.result.result_id,
                    request_id=execution.result.request.request_id,
                )
                public = build_public_workspace_result(
                    execution.result,
                    paper_order=effective_authority.selected_papers,
                )
                artifact = public.export(updated["export_kind"])
                result_summary = f"**{public.matrix.topic}**"
                if skipped_papers:
                    notice = html.escape(
                        text(
                            updated["locale"],
                            "results.skipped",
                            count=len(skipped_papers),
                        )
                    )
                    result_summary += f'\n\n<div class="slr-result-note">{notice}</div>'
                yield (
                    updated,
                    *_pane_visibility("results"),
                    result_summary,
                    gr.update(visible=False),
                    gr.update(visible=False, value=_error_html(updated["locale"])),
                    gr.update(visible=False),
                    gr.update(visible=True),
                    gr.update(choices=result_view_choices(updated["locale"]), value="matrix"),
                    _matrix_html(public, updated["locale"]),
                    public.related_work.review_display_markdown,
                    references_markdown(public),
                    gr.update(
                        choices=export_choices(updated["locale"]),
                        value=updated["export_kind"],
                    ),
                    download_html(artifact, locale=updated["locale"]),
                    gr.update(visible=True),
                    *_result_group_visibility("matrix"),
                )
            except Exception:
                logger.exception("Review generation failed after entering Pane 3")
                failed = set_result_status(working, "failed")
                gr.Warning(text(failed["locale"], "results.failed"))
                yield (
                    failed,
                    *_pane_visibility("results"),
                    topic_summary,
                    gr.update(visible=False),
                    gr.update(visible=True, value=_error_html(failed["locale"])),
                    gr.update(visible=True),
                    gr.update(visible=False),
                    gr.update(choices=result_view_choices(failed["locale"]), value="matrix"),
                    "",
                    "",
                    "",
                    gr.update(choices=export_choices(failed["locale"]), value="matrix_csv"),
                    "",
                    gr.update(visible=False),
                    *_result_group_visibility("matrix"),
                )

        def failure_back_callback(portable: Mapping[str, Any]) -> tuple[Any, ...]:
            updated = set_result_status(
                navigate_to(portable, "configuration"),
                "empty",
            )
            return updated, *_pane_visibility("configuration")

        def result_view_callback(
            selected_view: str,
            portable: Mapping[str, Any],
        ) -> tuple[Any, ...]:
            try:
                updated = set_result_view(portable, selected_view)
            except ValueError:
                updated = copy_ui_state(portable)
            return updated, *_result_group_visibility(updated["result_view"])

        def export_callback(
            selected_export: str,
            portable: Mapping[str, Any],
        ) -> tuple[Any, str]:
            current = copy_ui_state(portable)
            try:
                updated = set_export_kind(current, selected_export)
                public = _public_result(updated, generation_service)
                rendered = download_html(
                    public.export(updated["export_kind"]),
                    locale=updated["locale"],
                )
            except (KeyError, RuntimeResultMissing, ValueError):
                updated = current
                rendered = ""
            return updated, rendered

        def new_review_callback(portable: Mapping[str, Any]) -> tuple[Any, ...]:
            updated = reset_review(portable)
            return (
                updated,
                *_pane_visibility("papers"),
                "",
                gr.update(visible=False),
                "",
                gr.update(choices=(), value=[]),
                render_basket((), locale=updated["locale"]),
                gr.update(choices=(), value=None),
                f"### {text(updated['locale'], 'papers.selected')} · 0/10",
                gr.update(interactive=False),
                "",
                gr.update(value=""),
                gr.update(value=list(updated["review_configuration"]["dimensions"])),
                "",
                gr.update(visible=False, value=""),
            )

        def locale_callback(
            selected_locale: str,
            portable: Mapping[str, Any],
        ) -> tuple[Any, ...]:
            updated = set_locale(portable, selected_locale)
            locale_name = updated["locale"]
            try:
                latest = resolve_latest_search_papers(
                    updated["search_summaries"],
                    papers_service,
                )
            except RuntimeAuthorityMissing:
                latest = ()
            try:
                basket = _resolve_basket(updated, papers_service)
            except RuntimeAuthorityMissing:
                basket = ()

            latest_status = (
                updated["search_summaries"][-1]["status"]
                if updated["search_summaries"]
                else None
            )
            search_rendered = (
                _search_html(locale_name, latest_status or "", latest)
                if updated["search_summaries"]
                else ""
            )

            matrix_rendered = ""
            related_rendered = ""
            references_rendered = ""
            download_rendered = ""
            loading_rendered: Any = gr.update(
                visible=updated["result_status"] == "generating",
                value=_loading_html(locale_name),
            )
            error_rendered: Any = gr.update(
                visible=updated["result_status"] == "failed",
                value=_error_html(locale_name),
            )
            if updated["result_reference"] is not None:
                try:
                    public = _public_result(updated, generation_service)
                    matrix_rendered = _matrix_html(public, locale_name)
                    related_rendered = public.related_work.review_display_markdown
                    references_rendered = references_markdown(public)
                    download_rendered = download_html(
                        public.export(updated["export_kind"]),
                        locale=locale_name,
                    )
                except Exception:
                    logger.exception("Failed to reproject result after locale change")

            return (
                updated,
                brand_html(locale_name),
                _header_html(locale_name, "papers.title"),
                gr.update(placeholder=text(locale_name, "papers.query.placeholder")),
                text(locale_name, "papers.search"),
                f"### {text(locale_name, 'papers.results')}",
                search_rendered,
                text(locale_name, "papers.add"),
                f"### {text(locale_name, 'papers.selected')} · {len(basket)}/10",
                render_basket(basket, locale=locale_name),
                text(locale_name, "papers.remove"),
                text(locale_name, "papers.move_up"),
                text(locale_name, "papers.move_down"),
                text(locale_name, "papers.continue"),
                _header_html(locale_name, "configuration.title"),
                gr.update(
                    label=text(locale_name, "configuration.topic"),
                    placeholder=text(locale_name, "configuration.topic.placeholder"),
                ),
                gr.update(
                    label=text(locale_name, "configuration.dimensions"),
                    choices=dimension_choices(locale_name),
                    value=updated["review_configuration"]["dimensions"],
                ),
                f"### {text(locale_name, 'configuration.selected')}",
                text(locale_name, "configuration.back"),
                text(locale_name, "configuration.generate"),
                _header_html(locale_name, "results.title"),
                loading_rendered,
                error_rendered,
                text(locale_name, "results.back"),
                gr.update(
                    choices=result_view_choices(locale_name),
                    value=updated["result_view"],
                ),
                matrix_rendered,
                related_rendered,
                references_rendered,
                gr.update(
                    choices=export_choices(locale_name),
                    value=updated["export_kind"],
                ),
                download_rendered,
                text(locale_name, "results.disclaimer"),
                text(locale_name, "results.new_review"),
            )

        def appearance_callback(
            selected_appearance: str,
            portable: Mapping[str, Any],
        ) -> tuple[Any, str]:
            updated = set_appearance(portable, selected_appearance)
            return updated, appearance_style(updated["appearance"])

        search_outputs = [
            state,
            search_result_group,
            search_cards,
            search_selection,
        ]
        search.click(
            search_callback,
            inputs=[query, state],
            outputs=search_outputs,
            queue=True,
            show_progress="hidden",
            api_visibility="private",
        )
        query.submit(
            search_callback,
            inputs=[query, state],
            outputs=search_outputs,
            queue=True,
            show_progress="hidden",
            api_visibility="private",
        )
        add_selected.click(
            add_callback,
            inputs=[search_selection, state],
            outputs=[
                state,
                basket_cards,
                basket_selection,
                basket_heading,
                continue_button,
                search_selection,
            ],
            queue=False,
            api_visibility="private",
        )
        remove.click(
            lambda selected, portable: basket_callback("remove", selected, portable),
            inputs=[basket_selection, state],
            outputs=[
                state,
                basket_cards,
                basket_selection,
                basket_heading,
                continue_button,
            ],
            queue=False,
            api_visibility="private",
        )
        move_up.click(
            lambda selected, portable: basket_callback("up", selected, portable),
            inputs=[basket_selection, state],
            outputs=[
                state,
                basket_cards,
                basket_selection,
                basket_heading,
                continue_button,
            ],
            queue=False,
            api_visibility="private",
        )
        move_down.click(
            lambda selected, portable: basket_callback("down", selected, portable),
            inputs=[basket_selection, state],
            outputs=[
                state,
                basket_cards,
                basket_selection,
                basket_heading,
                continue_button,
            ],
            queue=False,
            api_visibility="private",
        )
        continue_button.click(
            continue_callback,
            inputs=[state],
            outputs=[
                state,
                papers_group,
                configuration_group,
                results_group,
                configuration_basket,
                generate,
            ],
            queue=False,
            api_visibility="private",
        )
        review_topic.change(
            configuration_callback,
            inputs=[review_topic, review_dimensions, state],
            outputs=[state, generate],
            queue=False,
            api_visibility="private",
        )
        review_dimensions.change(
            configuration_callback,
            inputs=[review_topic, review_dimensions, state],
            outputs=[state, generate],
            queue=False,
            api_visibility="private",
        )
        back.click(
            back_callback,
            inputs=[state],
            outputs=[state, papers_group, configuration_group, results_group],
            queue=False,
            api_visibility="private",
        )
        generate.click(
            generate_callback,
            inputs=[state],
            outputs=[
                state,
                papers_group,
                configuration_group,
                results_group,
                result_topic,
                result_loading,
                result_error,
                failure_actions,
                result_content,
                result_view,
                matrix_html,
                related_work,
                references,
                export_kind,
                download,
                result_actions,
                matrix_group,
                related_work_group,
                references_group,
            ],
            queue=True,
            show_progress="hidden",
            api_visibility="private",
        )
        failure_back.click(
            failure_back_callback,
            inputs=[state],
            outputs=[state, papers_group, configuration_group, results_group],
            queue=False,
            api_visibility="private",
        )
        result_view.change(
            result_view_callback,
            inputs=[result_view, state],
            outputs=[state, matrix_group, related_work_group, references_group],
            queue=False,
            api_visibility="private",
        )
        export_kind.change(
            export_callback,
            inputs=[export_kind, state],
            outputs=[state, download],
            queue=False,
            api_visibility="private",
        )
        new_review.click(
            new_review_callback,
            inputs=[state],
            outputs=[
                state,
                papers_group,
                configuration_group,
                results_group,
                query,
                search_result_group,
                search_cards,
                search_selection,
                basket_cards,
                basket_selection,
                basket_heading,
                continue_button,
                configuration_basket,
                review_topic,
                review_dimensions,
                result_topic,
                result_error,
            ],
            queue=False,
            api_visibility="private",
        )
        locale.change(
            locale_callback,
            inputs=[locale, state],
            outputs=[
                state,
                brand,
                papers_header,
                query,
                search,
                results_heading,
                search_cards,
                add_selected,
                basket_heading,
                basket_cards,
                remove,
                move_up,
                move_down,
                continue_button,
                configuration_header,
                review_topic,
                review_dimensions,
                configuration_basket_heading,
                back,
                generate,
                results_header,
                result_loading,
                result_error,
                failure_back,
                result_view,
                matrix_html,
                related_work,
                references,
                export_kind,
                download,
                disclaimer,
                new_review,
            ],
            queue=False,
            show_progress="hidden",
            api_visibility="private",
            js="""(locale, state) => {
                document.documentElement.lang = locale;
                return [locale, state];
            }""",
        )
        appearance.change(
            appearance_callback,
            inputs=[appearance, state],
            outputs=[state, appearance_css],
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )

    demo.queue(default_concurrency_limit=1)
    demo.structlitrag_inventory = component_inventory()
    demo.structlitrag_css = BASE_CSS
    return demo


__all__ = ["build_app", "component_inventory"]
