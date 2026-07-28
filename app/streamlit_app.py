"""StructLitRAG fixed/local-corpus workspace shell."""

import streamlit as st

from app.components.corpus_panel import render_corpus_panel
from app.components.index_panel import render_index_panel
from app.components.status import render_workspace_status
from app.components.workspace import (
    apply_readiness_patch,
    initialize_workspace_state,
    reset_workspace_state,
)
from app.readiness import (
    build_fixed_local_index,
    inspect_fixed_local_readiness,
    readiness_operation_failed,
)
from app.runtime_cache import cache_index_handle, clear_readiness_resource_cache
from src.dimensions import CANONICAL_DIMENSIONS

st.set_page_config(
    page_title="StructLitRAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

workspace = initialize_workspace_state(st.session_state)

with st.sidebar:
    st.markdown("## 📚 StructLitRAG")
    st.caption("Fixed/local corpus mode")
    st.divider()
    if st.button("Reset workspace", type="secondary", use_container_width=True):
        clear_readiness_resource_cache()
        reset_workspace_state(st.session_state)
        st.rerun()
    load_requested = st.button(
        "Load and inspect fixed/local corpus",
        type="primary",
        use_container_width=True,
    )

st.title("Fixed/local literature workspace")
st.markdown("Inspect corpus readiness and analysis state through the shared application contracts.")


def apply_result(result) -> None:
    """Keep runtime handles in the resource cache and portable values in session state."""
    if result.handle is not None:
        try:
            cache_index_handle(result.handle)
        except Exception:
            result = readiness_operation_failed("inspect")
    apply_readiness_patch(workspace, result.state_patch())


if load_requested:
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
    safe_action in {"build", "rebuild"}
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
    st.info("The fixed/local corpus and compatible index are ready.")
elif not workspace["corpus_id"]:
    st.info(
        "No fixed/local corpus is active. Use the explicit load and inspect action; "
        "analysis remains unavailable."
    )
else:
    st.info(
        "Analysis remains unavailable until an explicit inspection yields a compatible "
        "validated index."
    )
