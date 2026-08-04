"""Spec-aligned minimal Gradio application for StructLitRAG."""

from __future__ import annotations

import html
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
from app.public_workspace_result import (
    PublicWorkspaceResult,
    build_public_workspace_result,
)
from app.review_authority import validate_review_configuration
from app.review_runtime import (
    ReviewGenerationServices,
    RuntimeResultMissing,
    default_review_generation_services,
    run_review_generation,
)
from app.search_runtime import RuntimeAuthorityMissing
from app.ui.components.status import status_html
from app.ui.components.stepper import render_stepper
from app.ui.components.topbar import (
    appearance_choices,
    brand_html,
    locale_choices,
)
from app.ui.copy import text
from app.ui.panes.configuration import (
    dimension_choices,
    render_selected_summary,
    validation_message,
)
from app.ui.panes.papers import (
    basket_choices,
    paper_choices,
    render_basket,
    render_paper_cards,
    search_status,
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


def component_inventory() -> dict[str, Any]:
    return {
        "app": "StructLitRAG",
        "steps": ("papers", "configuration", "results"),
        "public_source": "arxiv",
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
        paper_label=text(locale, "step.papers"),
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


def _header_html(locale: str, title_key: str, description_key: str) -> str:
    return (
        '<div class="slr-pane-header">'
        f"<h2>{html.escape(text(locale, title_key))}</h2>"
        f"<p>{html.escape(text(locale, description_key))}</p>"
        "</div>"
    )


def build_app(
    initial_state: Mapping[str, Any] | None = None,
    *,
    paper_services: PaperDiscoveryServices | None = None,
    review_services: ReviewGenerationServices | None = None,
) -> gr.Blocks:
    """Construct the new public UI without triggering operational work."""

    papers_service = paper_services or default_paper_discovery_services()
    generation_service = review_services or default_review_generation_services()
    initial = _initial_state(initial_state)
    locale_value = initial["locale"]

    with gr.Blocks(
        analytics_enabled=False,
        title="StructLitRAG",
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
                locale = gr.Dropdown(
                    choices=locale_choices(),
                    value=locale_value,
                    label=text(locale_value, "topbar.language"),
                    interactive=True,
                    filterable=False,
                    elem_id="structlitrag-locale",
                )
                appearance = gr.Dropdown(
                    choices=appearance_choices(locale_value),
                    value=initial["appearance"],
                    label=text(locale_value, "topbar.appearance"),
                    interactive=True,
                    filterable=False,
                    elem_id="structlitrag-appearance",
                )

        stepper = gr.HTML(
            value=render_stepper(
                active_step=initial["active_step"],
                locale=locale_value,
            ),
            apply_default_css=False,
            elem_id="structlitrag-stepper",
        )

        with gr.Group(elem_classes=["slr-workspace"]):
            with gr.Group(
                visible=initial["active_step"] == "papers",
                elem_classes=["slr-pane"],
            ) as papers_group:
                papers_header = gr.HTML(
                    _header_html(
                        locale_value,
                        "papers.title",
                        "papers.description",
                    ),
                    apply_default_css=False,
                )
                with gr.Row(elem_classes=["slr-search-row"]):
                    query = gr.Textbox(
                        label="",
                        placeholder=text(
                            locale_value,
                            "papers.query.placeholder",
                        ),
                        elem_id="structlitrag-search-query",
                    )
                    search = gr.Button(
                        text(locale_value, "papers.search"),
                        elem_classes=["slr-primary-button"],
                        elem_id="structlitrag-search",
                    )
                paper_status = gr.HTML(
                    status_html(text(locale_value, "papers.empty")),
                    apply_default_css=False,
                )
                results_heading = gr.Markdown(
                    f"### {text(locale_value, 'papers.results')}"
                )
                search_cards = gr.HTML(
                    render_paper_cards((), locale=locale_value),
                    apply_default_css=False,
                )
                search_selection = gr.CheckboxGroup(
                    choices=(),
                    label="",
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
                    _header_html(
                        locale_value,
                        "configuration.title",
                        "configuration.description",
                    ),
                    apply_default_css=False,
                )
                review_topic = gr.Textbox(
                    value=initial["review_configuration"]["topic"],
                    label=text(locale_value, "configuration.topic"),
                    placeholder=text(
                        locale_value,
                        "configuration.topic.placeholder",
                    ),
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
                configuration_status = gr.HTML(
                    status_html(
                        text(
                            locale_value,
                            "configuration.status.papers_required",
                        )
                    ),
                    apply_default_css=False,
                )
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
                    '<div class="slr-pane-header">'
                    f"<h2>{html.escape(text(locale_value, 'results.title'))}</h2>"
                    "</div>",
                    apply_default_css=False,
                )
                result_topic = gr.Markdown("")
                result_status = gr.HTML(
                    status_html(text(locale_value, "results.generating")),
                    apply_default_css=False,
                )
                result_view = gr.Radio(
                    choices=result_view_choices(locale_value),
                    value="matrix",
                    label="",
                    elem_classes=["slr-segmented"],
                    elem_id="structlitrag-result-view",
                )
                with gr.Group(visible=True) as matrix_group:
                    matrix_html = gr.HTML("", apply_default_css=False)
                with gr.Group(visible=False) as related_work_group:
                    related_work = gr.Markdown("")
                with gr.Group(visible=False) as references_group:
                    references = gr.Markdown("")
                result_warning = gr.HTML(
                    "",
                    visible=False,
                    apply_default_css=False,
                )
                disclaimer = gr.Markdown(
                    text(locale_value, "results.disclaimer"),
                    elem_classes=["slr-muted"],
                )
                with gr.Row(elem_classes=["slr-result-toolbar"]):
                    export_kind = gr.Dropdown(
                        choices=export_choices(locale_value),
                        value="matrix_csv",
                        label=text(locale_value, "results.export"),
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
                updated = append_search_summary(current, execution.summary)
                papers = execution.papers
                message_text = search_status(
                    updated["locale"],
                    execution.summary["status"],
                )
                kind = (
                    "success"
                    if execution.summary["status"] == "success"
                    else "warning"
                    if execution.summary["status"] == "partial"
                    else "error"
                )
            except PaperSearchInputError:
                updated = current
                papers = ()
                message_text = text(updated["locale"], "papers.status.invalid")
                kind = "error"
            return (
                updated,
                status_html(message_text, kind=kind),
                render_paper_cards(papers, locale=updated["locale"]),
                gr.update(choices=paper_choices(papers), value=[]),
            )

        def add_callback(
            selected: Sequence[str] | None,
            portable: Mapping[str, Any],
        ) -> tuple[Any, ...]:
            current = copy_ui_state(portable)
            locale_name = current["locale"]
            try:
                papers = resolve_latest_search_papers(
                    current["search_summaries"],
                    papers_service,
                )
                indexes = tuple(int(value) for value in (selected or ()))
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
                notice = text(locale_name, "papers.status.added")
                kind = "success"
            except (RuntimeAuthorityMissing, TypeError, ValueError):
                updated = current
                try:
                    basket = _resolve_basket(current, papers_service)
                except RuntimeAuthorityMissing:
                    basket = ()
                notice = text(locale_name, "papers.status.basket_action")
                kind = "error"
            return (
                updated,
                render_basket(basket, locale=locale_name),
                gr.update(choices=basket_choices(basket), value=None),
                f"### {text(locale_name, 'papers.selected')} · {len(basket)}/10",
                gr.update(interactive=basket_ready(updated)),
                gr.update(value=[]),
                status_html(notice, kind=kind),
            )

        def basket_callback(
            action: str,
            selected: str | None,
            portable: Mapping[str, Any],
        ) -> tuple[Any, ...]:
            current = copy_ui_state(portable)
            locale_name = current["locale"]
            try:
                index = int(selected) if selected is not None else -1
                if action == "remove":
                    updated = remove_basket_identity(current, index)
                elif action == "up":
                    updated = move_basket_identity(current, index, -1)
                else:
                    updated = move_basket_identity(current, index, 1)
                basket = _resolve_basket(updated, papers_service)
                notice = ""
            except (RuntimeAuthorityMissing, TypeError, ValueError):
                updated = current
                try:
                    basket = _resolve_basket(current, papers_service)
                except RuntimeAuthorityMissing:
                    basket = ()
                notice = status_html(
                    text(locale_name, "papers.status.basket_action"),
                    kind="error",
                )
            return (
                updated,
                render_basket(basket, locale=locale_name),
                gr.update(choices=basket_choices(basket), value=None),
                f"### {text(locale_name, 'papers.selected')} · {len(basket)}/10",
                gr.update(interactive=basket_ready(updated)),
                notice,
            )

        def continue_callback(
            portable: Mapping[str, Any],
        ) -> tuple[Any, ...]:
            current = copy_ui_state(portable)
            if not basket_ready(current):
                return (
                    current,
                    *_pane_visibility("papers"),
                    render_stepper(active_step="papers", locale=current["locale"]),
                    "",
                    status_html(
                        text(current["locale"], "papers.minimum"),
                        kind="error",
                    ),
                    gr.update(interactive=False),
                )
            updated = navigate_to(current, "configuration")
            try:
                basket = _resolve_basket(updated, papers_service)
                summary = render_selected_summary(basket)
            except RuntimeAuthorityMissing:
                summary = ""
            validation = _configuration_validation(updated, papers_service)
            return (
                updated,
                *_pane_visibility("configuration"),
                render_stepper(
                    active_step="configuration",
                    locale=updated["locale"],
                ),
                summary,
                status_html(
                    validation_message(updated["locale"], validation),
                    kind="success" if validation.valid else "neutral",
                ),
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
            return (
                updated,
                status_html(
                    validation_message(updated["locale"], validation),
                    kind="success" if validation.valid else "neutral",
                ),
                gr.update(interactive=validation.valid),
            )

        def back_callback(portable: Mapping[str, Any]) -> tuple[Any, ...]:
            updated = navigate_to(portable, "papers")
            return (
                updated,
                *_pane_visibility("papers"),
                render_stepper(
                    active_step="papers",
                    locale=updated["locale"],
                ),
            )

        def generate_callback(
            portable: Mapping[str, Any],
            progress: gr.Progress = gr.Progress(),
        ) -> tuple[Any, ...]:
            current = copy_ui_state(portable)
            validation = _configuration_validation(current, papers_service)
            if not validation.valid or validation.authority is None:
                failed = set_result_status(current, "failed")
                return (
                    failed,
                    *_pane_visibility("configuration"),
                    render_stepper(
                        active_step="configuration",
                        locale=failed["locale"],
                    ),
                    status_html(
                        validation_message(failed["locale"], validation),
                        kind="error",
                    ),
                    "",
                    gr.update(choices=result_view_choices(failed["locale"]), value="matrix"),
                    "",
                    "",
                    "",
                    gr.update(visible=False, value=""),
                    gr.update(choices=export_choices(failed["locale"]), value="matrix_csv"),
                    "",
                    *_result_group_visibility("matrix"),
                )

            progress_map = {
                "preparing_papers": 0.15,
                "preparing_index": 0.35,
                "analyzing": 0.65,
                "writing": 0.88,
            }

            def sink(stage: str) -> None:
                progress(
                    progress_map.get(stage, 0.5),
                    desc=text(current["locale"], f"progress.{stage}"),
                )

            try:
                execution = run_review_generation(
                    validation.authority,
                    papers_service,
                    generation_service,
                    progress_sink=sink,
                )
                updated = set_result_reference(
                    current,
                    result_id=execution.result.result_id,
                    request_id=execution.result.request.request_id,
                )
                public = build_public_workspace_result(
                    execution.result,
                    paper_order=validation.authority.selected_papers,
                )
                artifact = public.export(updated["export_kind"])
                warning = (
                    status_html(
                        text(updated["locale"], "results.warning"),
                        kind="warning",
                    )
                    if public.related_work.quality_notice
                    else ""
                )
                progress(1.0, desc=text(updated["locale"], "results.ready"))
                return (
                    updated,
                    *_pane_visibility("results"),
                    render_stepper(
                        active_step="results",
                        locale=updated["locale"],
                    ),
                    status_html(
                        text(updated["locale"], "results.ready"),
                        kind="success",
                    ),
                    f"**{public.matrix.topic}** · {len(public.matrix.rows)} papers · {len(public.matrix.dimensions)} dimensions",
                    gr.update(choices=result_view_choices(updated["locale"]), value="matrix"),
                    _matrix_html(public, updated["locale"]),
                    public.related_work.review_display_markdown,
                    references_markdown(public),
                    gr.update(visible=bool(warning), value=warning),
                    gr.update(choices=export_choices(updated["locale"]), value=updated["export_kind"]),
                    download_html(artifact, locale=updated["locale"]),
                    *_result_group_visibility("matrix"),
                )
            except Exception:
                failed = set_result_status(current, "failed")
                return (
                    failed,
                    *_pane_visibility("configuration"),
                    render_stepper(
                        active_step="configuration",
                        locale=failed["locale"],
                    ),
                    status_html(
                        text(failed["locale"], "results.failed"),
                        kind="error",
                    ),
                    "",
                    gr.update(choices=result_view_choices(failed["locale"]), value="matrix"),
                    "",
                    "",
                    "",
                    gr.update(visible=False, value=""),
                    gr.update(choices=export_choices(failed["locale"]), value="matrix_csv"),
                    "",
                    *_result_group_visibility("matrix"),
                )

        def result_view_callback(
            selected_view: str,
            portable: Mapping[str, Any],
        ) -> tuple[Any, ...]:
            try:
                updated = set_result_view(portable, selected_view)
            except ValueError:
                updated = copy_ui_state(portable)
            return (updated, *_result_group_visibility(updated["result_view"]))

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
                render_stepper(active_step="papers", locale=updated["locale"]),
                "",
                gr.update(choices=(), value=[]),
                render_paper_cards((), locale=updated["locale"]),
                render_basket((), locale=updated["locale"]),
                gr.update(choices=(), value=None),
                f"### {text(updated['locale'], 'papers.selected')} · 0/10",
                gr.update(interactive=False),
                "",
                gr.update(value=""),
                gr.update(value=list(updated["review_configuration"]["dimensions"])),
            )

        def locale_callback(
            selected_locale: str,
            portable: Mapping[str, Any],
        ) -> tuple[Any, ...]:
            updated = set_locale(portable, selected_locale)
            locale_name = updated["locale"]
            try:
                latest = resolve_latest_search_papers(
                    updated["search_summaries"], papers_service
                )
            except RuntimeAuthorityMissing:
                latest = ()
            try:
                basket = _resolve_basket(updated, papers_service)
            except RuntimeAuthorityMissing:
                basket = ()
            validation = _configuration_validation(updated, papers_service)
            result_matrix = ""
            result_related = ""
            result_references = ""
            result_download = ""
            warning = ""
            if updated["result_reference"] is not None:
                try:
                    public = _public_result(updated, generation_service)
                    result_matrix = _matrix_html(public, locale_name)
                    result_related = public.related_work.review_display_markdown
                    result_references = references_markdown(public)
                    result_download = download_html(
                        public.export(updated["export_kind"]),
                        locale=locale_name,
                    )
                    if public.related_work.quality_notice:
                        warning = status_html(
                            text(locale_name, "results.warning"),
                            kind="warning",
                        )
                except Exception:
                    pass
            latest_status = (
                updated["search_summaries"][-1]["status"]
                if updated["search_summaries"]
                else None
            )
            return (
                updated,
                brand_html(locale_name),
                gr.update(label=text(locale_name, "topbar.language")),
                gr.update(
                    label=text(locale_name, "topbar.appearance"),
                    choices=appearance_choices(locale_name),
                    value=updated["appearance"],
                ),
                render_stepper(
                    active_step=updated["active_step"], locale=locale_name
                ),
                _header_html(locale_name, "papers.title", "papers.description"),
                gr.update(placeholder=text(locale_name, "papers.query.placeholder")),
                text(locale_name, "papers.search"),
                f"### {text(locale_name, 'papers.results')}",
                render_paper_cards(latest, locale=locale_name),
                status_html(
                    search_status(locale_name, latest_status)
                    if latest_status
                    else text(locale_name, "papers.empty")
                ),
                text(locale_name, "papers.add"),
                f"### {text(locale_name, 'papers.selected')} · {len(basket)}/10",
                render_basket(basket, locale=locale_name),
                text(locale_name, "papers.remove"),
                text(locale_name, "papers.move_up"),
                text(locale_name, "papers.move_down"),
                text(locale_name, "papers.continue"),
                _header_html(
                    locale_name,
                    "configuration.title",
                    "configuration.description",
                ),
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
                status_html(
                    validation_message(locale_name, validation),
                    kind="success" if validation.valid else "neutral",
                ),
                '<div class="slr-pane-header">'
                f"<h2>{html.escape(text(locale_name, 'results.title'))}</h2></div>",
                gr.update(
                    choices=result_view_choices(locale_name),
                    value=updated["result_view"],
                ),
                result_matrix,
                result_related,
                result_references,
                gr.update(visible=bool(warning), value=warning),
                text(locale_name, "results.disclaimer"),
                gr.update(
                    label=text(locale_name, "results.export"),
                    choices=export_choices(locale_name),
                    value=updated["export_kind"],
                ),
                result_download,
                text(locale_name, "results.new_review"),
            )

        def appearance_callback(
            selected_appearance: str,
            portable: Mapping[str, Any],
        ) -> tuple[Any, str]:
            updated = set_appearance(portable, selected_appearance)
            return updated, appearance_style(updated["appearance"])

        search_outputs = [state, paper_status, search_cards, search_selection]
        search.click(
            search_callback,
            inputs=[query, state],
            outputs=search_outputs,
            queue=True,
            show_progress="minimal",
            api_visibility="private",
        )
        query.submit(
            search_callback,
            inputs=[query, state],
            outputs=search_outputs,
            queue=True,
            show_progress="minimal",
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
                paper_status,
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
                paper_status,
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
                paper_status,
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
                paper_status,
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
                stepper,
                configuration_basket,
                configuration_status,
                generate,
            ],
            queue=False,
            api_visibility="private",
        )
        review_topic.change(
            configuration_callback,
            inputs=[review_topic, review_dimensions, state],
            outputs=[state, configuration_status, generate],
            queue=False,
            api_visibility="private",
        )
        review_dimensions.change(
            configuration_callback,
            inputs=[review_topic, review_dimensions, state],
            outputs=[state, configuration_status, generate],
            queue=False,
            api_visibility="private",
        )
        back.click(
            back_callback,
            inputs=[state],
            outputs=[state, papers_group, configuration_group, results_group, stepper],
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
                stepper,
                result_status,
                result_topic,
                result_view,
                matrix_html,
                related_work,
                references,
                result_warning,
                export_kind,
                download,
                matrix_group,
                related_work_group,
                references_group,
            ],
            queue=True,
            show_progress="minimal",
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
                stepper,
                query,
                search_selection,
                search_cards,
                basket_cards,
                basket_selection,
                basket_heading,
                continue_button,
                configuration_basket,
                review_topic,
                review_dimensions,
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
                locale,
                appearance,
                stepper,
                papers_header,
                query,
                search,
                results_heading,
                search_cards,
                paper_status,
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
                configuration_status,
                results_header,
                result_view,
                matrix_html,
                related_work,
                references,
                result_warning,
                disclaimer,
                export_kind,
                download,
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
