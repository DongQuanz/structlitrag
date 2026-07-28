"""StructLitRAG fixed/local-corpus workspace shell."""

import streamlit as st

from app.components.status import render_workspace_status
from app.components.workspace import (
    initialize_workspace_state,
    reset_workspace_state,
)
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
        reset_workspace_state(st.session_state)
        st.rerun()

st.title("Fixed/local literature workspace")
st.markdown("Inspect corpus readiness and analysis state through the shared application contracts.")

render_workspace_status(workspace)

st.subheader("Workspace identity")
identity_columns = st.columns(3)
identity_columns[0].metric("Source mode", "Fixed/local")
identity_columns[1].metric("Corpus", workspace["corpus_id"] or "Not selected")
identity_columns[2].metric("Index", workspace["index_id"] or "Not selected")

st.subheader("Canonical dimensions")
st.markdown(" · ".join(CANONICAL_DIMENSIONS))

readiness_state = workspace["readiness"]["state"]
if readiness_state == "not_ready":
    st.info(
        "No fixed/local corpus is active. Establish corpus and compatible-index readiness "
        "explicitly before running an analysis."
    )
elif readiness_state == "ready":
    st.info("The fixed/local corpus and compatible index are ready.")
else:
    st.info("Review workspace readiness before running an analysis.")
