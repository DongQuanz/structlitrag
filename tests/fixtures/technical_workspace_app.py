"""Tests-only harness preserving the retired technical workspace."""

import streamlit as st

import app.analysis as analysis
import app.topic_workflow as topic_workflow
from app.components.analysis_controls import render_analysis_controls
from app.components.corpus_panel import render_corpus_panel
from app.components.evidence import (
    COMPLETED_RUN_WIDGET_KEY,
    render_completed_run_selector,
    render_evidence_panel,
)
from app.components.index_panel import render_index_panel
from app.components.matrix import MATRIX_WIDGET_KEYS, render_matrix, render_matrix_controls
from app.components.review_export import render_review_export
from app.components.status import render_workspace_status
from app.components.synthesis import render_synthesis_panel
from app.components.topic_workflow import (
    create_preparation_progress_display,
    render_topic_workflow,
)
from app.components.workspace import (
    apply_readiness_patch,
    initialize_workspace_state,
    reset_workspace_state,
    validate_workspace_state,
)
from app.matrix_presentation import build_matrix_view, restore_completed_matrix_runs
from app.readiness import (
    DEFAULT_FIXED_LOCAL_INPUTS,
    build_fixed_local_index,
    inspect_fixed_local_readiness,
    readiness_operation_failed,
)
from app.result_presentation import (
    SourceLookup,
    build_completed_run_catalog,
    load_source_lookup_for_run,
)
from app.runtime_cache import (
    cache_analysis_workspace,
    cache_index_handle,
    cache_source_lookup,
    clear_analysis_resource_cache,
    clear_readiness_resource_cache,
    clear_source_resource_cache,
    clear_topic_resource_cache,
    get_cached_analysis_workspace,
    get_cached_index_handle,
    get_cached_source_lookup,
)
from src.dimensions import CANONICAL_DIMENSIONS
from src.output.matrix_builder import build_literature_matrix

st.set_page_config(
    page_title="StructLitRAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

workspace = initialize_workspace_state(st.session_state)

with st.sidebar:
    st.markdown("## 📚 StructLitRAG")
    st.caption("Local literature workspace")
    st.divider()
    if st.button("Reset workspace", type="secondary", use_container_width=True):
        clear_readiness_resource_cache()
        clear_analysis_resource_cache()
        clear_source_resource_cache()
        clear_topic_resource_cache()
        reset_workspace_state(st.session_state)
        st.session_state.pop(COMPLETED_RUN_WIDGET_KEY, None)
        for widget_key in MATRIX_WIDGET_KEYS:
            st.session_state.pop(widget_key, None)
        st.rerun()
    workflow_mode = st.radio(
        "Workflow",
        ("Fixed/local corpus", "Topic to review"),
        index=0 if workspace["source_mode"] == "fixed_local" else 1,
        key="workflow_mode",
    )
    load_requested = (
        st.button(
            "Load and inspect fixed/local corpus",
            type="primary",
            use_container_width=True,
        )
        if workflow_mode == "Fixed/local corpus"
        else False
    )

st.title(
    "Fixed/local literature workspace"
    if workflow_mode == "Fixed/local corpus"
    else "Topic-to-review literature workspace"
)
st.markdown(
    "Discover and prepare a topic-selected corpus, or inspect the configured fixed/local "
    "corpus, through shared application contracts."
)


def apply_result(result) -> None:
    """Keep runtime handles in the resource cache and portable values in session state."""
    if result.handle is not None:
        try:
            cache_index_handle(result.handle)
        except Exception:
            result = readiness_operation_failed("inspect")
    apply_readiness_patch(workspace, result.state_patch())


if workflow_mode == "Topic to review":
    topic_intent = render_topic_workflow(workspace)
    try:
        topic_workflow.select_papers(workspace, topic_intent.selected_paper_ids)
        if topic_intent.search:
            topic_workflow.search_topic(
                workspace,
                topic=topic_intent.topic,
                result_limit=topic_intent.result_limit,
            )
            st.rerun()
        if topic_intent.prepare:
            topic_workflow.prepare_topic_corpus_plan(workspace)
            st.rerun()
        if topic_intent.confirm_plan_id is not None:
            progress = create_preparation_progress_display(topic_intent.selected_paper_ids)
            try:
                preparation_result = topic_workflow.confirm_topic_corpus(
                    workspace,
                    confirmed_plan_id=topic_intent.confirm_plan_id,
                    progress_callback=progress.callback,
                )
            except Exception:
                progress.finish("failed")
                raise
            progress.finish(preparation_result.status.value)
            st.rerun()
        if topic_intent.activate_plan_id is not None:
            apply_result(
                topic_workflow.activate_topic_corpus(
                    workspace,
                    plan_id=topic_intent.activate_plan_id,
                )
            )
            st.rerun()
        pending_topic_plan = workspace["topic_workflow"].get("pending_plan")
        if (
            pending_topic_plan is not None
            and topic_intent.confirm_plan_id is None
            and not topic_workflow.pending_topic_corpus_plan_matches(workspace)
        ):
            topic_workflow.invalidate_topic_corpus_plan(workspace)
            st.rerun()
    except Exception:
        st.error(
            "The explicit topic workflow action failed safely. Review the current "
            "selection or retry the action."
        )
elif load_requested:
    with st.spinner("Validating the fixed/local corpus and inspecting its active index…"):
        try:
            apply_result(inspect_fixed_local_readiness())
        except Exception:
            apply_result(readiness_operation_failed("inspect"))

render_workspace_status(workspace)
render_corpus_panel(workspace["corpus"])
render_index_panel(workspace["index"])

safe_action = workspace["index"]["safe_action"]
lifecycle_state = workspace["index"]["lifecycle_state"]
if (
    workflow_mode == "Fixed/local corpus"
    and safe_action in {"build", "rebuild"}
    and lifecycle_state in {"missing", "stale", "corrupt"}
    and workspace["corpus_id"]
):
    action_label = "Build compatible index" if safe_action == "build" else "Rebuild index"
    if st.button(action_label, type="primary", use_container_width=True):
        with st.spinner(f"{action_label}…"):
            try:
                result = build_fixed_local_index(
                    expected_corpus_id=workspace["corpus_id"],
                    prior_lifecycle_state=lifecycle_state,
                )
                apply_result(result)
            except Exception:
                apply_result(readiness_operation_failed("build"))
        st.rerun()

st.subheader("Canonical dimensions")
st.markdown(" · ".join(CANONICAL_DIMENSIONS))

if workspace["readiness"]["state"] == "ready":
    st.info(
        "The fixed/local corpus and compatible index are ready."
        if workspace["source_mode"] == "fixed_local"
        else "The topic-selected corpus and compatible index are ready."
    )
elif not workspace["corpus_id"]:
    if workflow_mode == "Fixed/local corpus":
        st.info(
            "No fixed/local corpus is active. Use the explicit load and inspect action; "
            "analysis remains unavailable."
        )
    else:
        st.info(
            "No topic-selected corpus is active. Search, select, prepare, confirm, "
            "and activate a corpus before analysis."
        )
else:
    st.info(
        "Analysis remains unavailable until an explicit inspection yields a compatible "
        "validated index."
    )

control_intent = render_analysis_controls(workspace)
runtime_inputs = topic_workflow.active_topic_inputs(workspace) or DEFAULT_FIXED_LOCAL_INPUTS
current_pending_plan = workspace["analysis"]["pending_plan"]
if control_intent.prepare_scope is not None:
    with st.spinner("Preparing exact analysis identities and conservative call bounds…"):
        try:
            analysis.prepare_analysis_plan(
                workspace,
                scope=control_intent.prepare_scope,
                topic=control_intent.topic,
                dimension=control_intent.dimension,
                top_k=control_intent.top_k,
                get_index_handle=get_cached_index_handle,
            )
        except Exception:
            analysis.analysis_operation_failed(workspace, "prepare")
    st.rerun()
elif control_intent.confirm_requested:
    prepared_scope = (
        current_pending_plan.get("scope")
        if isinstance(current_pending_plan, dict)
        else analysis.SCOPE_ONE
    )
    with st.spinner("Running the explicitly confirmed analysis…"):
        try:
            analysis.execute_prepared_plan(
                workspace,
                scope=prepared_scope,
                topic=control_intent.topic,
                dimension=control_intent.dimension,
                top_k=control_intent.top_k,
                get_index_handle=get_cached_index_handle,
                get_cached_workspace=get_cached_analysis_workspace,
                cache_workspace=cache_analysis_workspace,
                fixed_inputs=runtime_inputs,
            )
        except Exception:
            analysis.analysis_operation_failed(workspace, "execute")
    st.rerun()
elif current_pending_plan is not None and not analysis.pending_plan_matches_controls(
    workspace,
    topic=control_intent.topic,
    dimension=control_intent.dimension,
    top_k=control_intent.top_k,
):
    analysis.invalidate_pending_plan(workspace)
    st.rerun()

presentation_state = workspace["presentation"]
current_corpus_id = workspace.get("corpus_id")
current_index_id = workspace.get("index_id")
source_lookup = (
    get_cached_source_lookup(current_corpus_id) if isinstance(current_corpus_id, str) else None
)
if isinstance(source_lookup, SourceLookup) and source_lookup.corpus_id == current_corpus_id:
    presentation_state["source_lookup_status"] = "available"
    presentation_state["source_lookup_code"] = "source_lookup_available"
    presentation_state["source_lookup_corpus_id"] = current_corpus_id
elif presentation_state["source_lookup_status"] == "available":
    presentation_state["source_lookup_status"] = "unavailable"
    presentation_state["source_lookup_code"] = "source_lookup_cache_unavailable"
    presentation_state["source_lookup_corpus_id"] = None

catalog = build_completed_run_catalog(
    workspace["analysis"]["runs"],
    current_corpus_id=current_corpus_id,
    current_index_id=current_index_id,
    source_lookup=source_lookup if isinstance(source_lookup, SourceLookup) else None,
)
selected_run_id = render_completed_run_selector(
    catalog,
    presentation_state["selected_run_id"],
)
presentation_state["selected_run_id"] = selected_run_id
selected_run = catalog.selected(selected_run_id)
if selected_run is not None:
    evidence_intent = render_evidence_panel(
        selected_run,
        current_corpus_id=current_corpus_id,
        source_lookup_available=(
            isinstance(source_lookup, SourceLookup)
            and source_lookup.corpus_id == selected_run.corpus_id
        ),
    )
    render_synthesis_panel(selected_run)
    if evidence_intent.load_sources_requested:
        with st.spinner("Validating and loading exact source excerpts…"):
            load_result = load_source_lookup_for_run(
                run_corpus_id=selected_run.corpus_id,
                current_corpus_id=current_corpus_id,
                get_cached_lookup=get_cached_source_lookup,
                cache_lookup=cache_source_lookup,
                inputs=runtime_inputs,
            )
        presentation_state["source_lookup_status"] = load_result.status
        presentation_state["source_lookup_code"] = load_result.code
        presentation_state["source_lookup_corpus_id"] = (
            load_result.lookup.corpus_id if load_result.lookup is not None else None
        )
        validate_workspace_state(workspace)
        st.rerun()

matrix_runs = restore_completed_matrix_runs(
    workspace["analysis"]["runs"],
    current_corpus_id=current_corpus_id,
    current_index_id=current_index_id,
)
paper_registry_value = workspace["corpus"].get("paper_registry")
paper_registry = paper_registry_value if isinstance(paper_registry_value, list) else []
matrix_intent = render_matrix_controls(
    matrix_runs,
    paper_ids=tuple(
        str(record["paper_id"])
        for record in paper_registry
        if isinstance(record, dict) and isinstance(record.get("paper_id"), str)
    ),
)
active_matrix = None
if isinstance(current_corpus_id, str) and paper_registry:
    try:
        matrix = build_literature_matrix(
            corpus_id=current_corpus_id,
            paper_registry=paper_registry,
            completed_runs=matrix_runs.runs,
            selected_run_ids=dict(matrix_intent.selected_run_ids),
            topic=matrix_intent.topic,
        )
        matrix_view = build_matrix_view(matrix, catalog)
        render_matrix(matrix_view, matrix_intent)
        active_matrix = matrix
    except Exception:
        st.warning("The literature matrix is unavailable because its records failed validation.")
else:
    st.info(
        "The literature matrix becomes available after explicit corpus inspection "
        "provides a safe paper registry."
    )
render_review_export(
    workspace,
    active_matrix,
    inputs=runtime_inputs,
    get_index_handle=get_cached_index_handle,
)
validate_workspace_state(workspace)
