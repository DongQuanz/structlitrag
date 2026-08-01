"""Presentation-only controls for explicit topic discovery and corpus preparation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import streamlit as st

_PREPARATION_STATES = {
    "selected",
    "cached",
    "downloaded",
    "download_failed",
    "invalid_pdf",
    "scanned_unsupported",
    "parse_failed",
    "chunk_failed",
    "chunked",
}
_TERMINAL_PREPARATION_STATES = {
    "download_failed",
    "invalid_pdf",
    "scanned_unsupported",
    "parse_failed",
    "chunk_failed",
    "chunked",
}


@dataclass(frozen=True)
class TopicIntent:
    search: bool
    topic: str
    result_limit: int
    selected_paper_ids: tuple[str, ...]
    prepare: bool
    confirm_plan_id: str | None
    activate_plan_id: str | None


class PreparationProgressDisplay:
    """Bounded synchronous Streamlit progress for validated selected paper IDs."""

    def __init__(self, paper_ids: tuple[str, ...]) -> None:
        if not paper_ids or len(set(paper_ids)) != len(paper_ids):
            raise ValueError("progress requires unique selected paper identities")
        self._paper_ids = paper_ids
        self._states: dict[str, str] = {}
        self._status = st.status("Preparing the exact selected corpus…", expanded=True)
        self._progress = st.progress(0.0)
        self._rows = st.empty()

    def callback(self, paper_id: str, state: Any) -> None:
        """Render one safe service state without exposing runtime details."""
        value = getattr(state, "value", None)
        if paper_id not in self._paper_ids or value not in _PREPARATION_STATES:
            return
        self._states[paper_id] = value
        rows = [
            f"- `{selected_id}` — {self._states.get(selected_id, 'selected')}"
            for selected_id in self._paper_ids
        ]
        self._rows.markdown("\n".join(rows))
        completed = sum(
            self._states.get(selected_id) in _TERMINAL_PREPARATION_STATES
            for selected_id in self._paper_ids
        )
        self._progress.progress(completed / len(self._paper_ids))
        self._status.update(
            label=f"Preparing corpus: {paper_id} — {value}",
            state="running",
        )

    def finish(self, status: str) -> None:
        """Close the status container with a safe aggregate service state."""
        successful = status in {"ready", "reused"}
        self._status.update(
            label=(
                "Corpus preparation completed."
                if successful
                else "Corpus preparation finished with recoverable failures."
            ),
            state="complete" if successful else "error",
            expanded=not successful,
        )


def create_preparation_progress_display(
    paper_ids: tuple[str, ...],
) -> PreparationProgressDisplay:
    """Create progress UI only in the explicit confirmation execution path."""
    return PreparationProgressDisplay(paper_ids)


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
