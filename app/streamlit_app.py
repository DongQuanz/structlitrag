"""StructLitRAG guided literature-review generator."""

import streamlit as st

from app.components.paper_selector import render_paper_selector
from app.components.review_result import render_review_result
from app.components.simple_review import (
    ReviewProgressDisplay,
    render_dimension_controls,
    render_generate_action,
    render_notice,
    render_source_topic_controls,
)
from app.simple_review import (
    ARXIV_SOURCE,
    FIXED_SOURCE,
    generate_review,
    initialize_simple_review_state,
    paper_widget_authority_key,
    presentation_papers,
    resolve_arxiv_search,
    resolve_fixed_catalog,
    resolve_review_result,
    search_arxiv_papers,
    source_authority_id,
    start_another_review,
    synchronize_source_and_topic,
    update_dimensions,
    update_paper_selection,
    validate_simple_review_state,
)

st.set_page_config(
    page_title="StructLitRAG",
    page_icon="📚",
    layout="centered",
    initial_sidebar_state="collapsed",
)

state = initialize_simple_review_state(st.session_state)

st.title("StructLitRAG")
st.markdown("Generate a literature-review draft from a fixed corpus or arXiv papers.")

source_intent = render_source_topic_controls(state)
synchronize_source_and_topic(
    state,
    source_mode=source_intent.source_mode,
    topic=source_intent.topic,
)

if state["source_mode"] == FIXED_SOURCE:
    resolve_fixed_catalog(state)
elif state["source_mode"] == ARXIV_SOURCE:
    if source_intent.search_requested:
        search_arxiv_papers(state)
    else:
        resolve_arxiv_search(state)

st.header("2. Choose papers")
papers = presentation_papers(state)
selected_paper_ids = render_paper_selector(
    papers,
    selected_paper_ids=state["selected_paper_ids"],
    authority_key=paper_widget_authority_key(state),
)
update_paper_selection(state, selected_paper_ids)

selected_dimensions = render_dimension_controls(state)
update_dimensions(state, selected_dimensions)

generate_requested = render_generate_action(state)
result = None
if generate_requested:
    progress = ReviewProgressDisplay()
    result = generate_review(state, progress_callback=progress.callback)
    progress.finish(successful=result is not None)
elif source_authority_id(state) is not None:
    result = resolve_review_result(state)

render_notice(state["notice"])
render_review_result(
    result,
    on_start_another_review=lambda: start_another_review(st.session_state),
)
validate_simple_review_state(state)
