"""Presentation-only controls for explicit topic discovery and corpus preparation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import streamlit as st


@dataclass(frozen=True)
class TopicIntent:
    search: bool
    topic: str
    result_limit: int
    selected_paper_ids: tuple[str, ...]
    prepare: bool
    confirm_plan_id: str | None
    activate_plan_id: str | None


def render_topic_workflow(workspace: Mapping[str, Any]) -> TopicIntent:
    """Render portable topic state and return explicit action intent only."""
    state = workspace["topic_workflow"]
    st.header("Discover")
    topic = st.text_input(
        "Research topic",
        value=state["query"] if isinstance(state["query"], str) else "",
        key="topic_query",
    )
    result_limit = st.number_input(
        "Result limit",
        min_value=1,
        max_value=100,
        value=int(state["result_limit"]),
        step=1,
        key="topic_result_limit",
    )
    search_requested = st.button("Search arXiv metadata", type="primary")

    search_record = state.get("search")
    selected: list[str] = []
    if isinstance(search_record, Mapping):
        status = search_record.get("status", "failed")
        st.caption(f"Search status: {status}")
        duplicates = set(search_record.get("duplicate_paper_ids", []))
        for paper in search_record.get("papers", []):
            if not isinstance(paper, Mapping):
                continue
            paper_id = str(paper["paper_id"])
            checked = st.checkbox(
                f"{paper['title']} ({paper['year']})",
                value=paper_id in state["selected_paper_ids"],
                key=f"topic_select_{paper_id}",
            )
            if checked:
                selected.append(paper_id)
            st.caption(
                f"{', '.join(paper['authors'])} · "
                f"{'duplicate metadata removed · ' if paper_id in duplicates else ''}"
                f"[arXiv]({paper['source_url']})"
            )
            abstract = str(paper["abstract"])
            st.write(abstract[:320] + ("…" if len(abstract) > 320 else ""))
        if search_record.get("conflicting_paper_ids"):
            st.warning("Conflicting metadata records were excluded.")
    st.caption(f"Selected papers: {len(selected)}")
    prepare_requested = st.button(
        "Prepare exact corpus plan",
        disabled=not selected,
    )

    plan_record = state.get("pending_plan")
    confirm_plan_id = None
    if isinstance(plan_record, Mapping):
        st.subheader("Prepare corpus")
        st.json(
            {
                "plan_id": plan_record["plan_id"],
                "topic": plan_record["topic"],
                "selected_paper_ids": plan_record["selected_paper_ids"],
                "expected_actions": plan_record["expected_actions"],
                "config": plan_record["config"],
            }
        )
        if st.button("Confirm exact corpus plan", type="primary"):
            confirm_plan_id = str(plan_record["plan_id"])

    preparation = state.get("preparation")
    activate_plan_id = None
    if isinstance(preparation, Mapping):
        st.subheader("Corpus preparation status")
        for record in preparation.get("paper_records", []):
            if isinstance(record, Mapping):
                st.write(
                    f"`{record['paper_id']}` — {record['final_state']} "
                    f"({record['chunk_count']} chunks)"
                )
                if record.get("message"):
                    st.caption(str(record["message"]))
        if preparation.get("status") in {"ready", "reused"}:
            prepared = preparation.get("prepared_corpus") or {}
            st.success(
                f"Finalized {prepared.get('paper_count', 0)} papers / "
                f"{prepared.get('chunk_count', 0)} chunks."
            )
            if st.button("Build or reuse compatible index", type="primary"):
                activate_plan_id = str(preparation["plan_id"])
        else:
            st.warning(
                str(preparation.get("message") or "Fix recoverable paper failures and retry.")
            )

    return TopicIntent(
        search=search_requested,
        topic=topic,
        result_limit=int(result_limit),
        selected_paper_ids=tuple(selected),
        prepare=prepare_requested,
        confirm_plan_id=confirm_plan_id,
        activate_plan_id=activate_plan_id,
    )
