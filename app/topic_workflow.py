"""Explicit-action adapter for the local topic-to-review corpus workflow."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from app.readiness import FixedLocalInputs, ReadinessResult, prepared_topic_readiness
from app.runtime_cache import cache_topic_resource, get_cached_topic_resource
from src.application.corpus_preparation import (
    CorpusPreparationConfig,
    CorpusPreparationPlan,
    CorpusPreparationResult,
    PreparedCorpus,
    build_prepared_corpus_index,
    corpus_plan_matches,
    execute_corpus_plan,
    prepare_corpus_plan,
)
from src.application.discovery import (
    LiteratureSearchRequest,
    LiteratureSearchResult,
    search_literature,
)

TOPIC_WORKSPACE_ROOT = Path("data/cache/topic-workspaces")


def _state(workspace: dict[str, Any]) -> dict[str, Any]:
    value = workspace.get("topic_workflow")
    if not isinstance(value, dict):
        raise ValueError("topic workflow state is unavailable")
    return value


def _workspace_root(value: str | Path | None) -> Path:
    return Path(value) if value is not None else TOPIC_WORKSPACE_ROOT


def inspect_selected_pdf_cache(
    workspace: dict[str, Any],
    *,
    workspace_root: str | Path | None = None,
) -> dict[str, bool]:
    """Inspect selected validated PDF cache entries without acquiring content."""
    from src.ingestion.pdf_downloader import get_cached_path

    selected = _state(workspace).get("selected_paper_ids")
    if not isinstance(selected, list):
        raise ValueError("selected paper identities are unavailable")
    cache_root = _workspace_root(workspace_root) / "pdf-cache"
    return {
        paper_id: get_cached_path(paper_id, str(cache_root)) is not None
        for paper_id in selected
        if isinstance(paper_id, str)
    }


def pending_topic_corpus_plan_matches(
    workspace: dict[str, Any],
    *,
    workspace_root: str | Path | None = None,
) -> bool:
    """Check pending authority against current controls, identities, and PDF cache state."""
    state = _state(workspace)
    record = state.get("pending_plan")
    plan_id = record.get("plan_id") if isinstance(record, Mapping) else None
    plan = get_cached_topic_resource("plan", plan_id) if isinstance(plan_id, str) else None
    search_record = state.get("search")
    result_id = search_record.get("result_id") if isinstance(search_record, Mapping) else None
    result = get_cached_topic_resource("search", result_id) if isinstance(result_id, str) else None
    if not isinstance(plan, CorpusPreparationPlan) or not isinstance(
        result, LiteratureSearchResult
    ):
        return False
    return corpus_plan_matches(
        plan,
        result,
        state.get("selected_paper_ids", ()),
        plan.config,
        cache_available=inspect_selected_pdf_cache(
            workspace,
            workspace_root=workspace_root,
        ),
        active_corpus_id=workspace.get("corpus_id"),
        active_index_id=workspace.get("index_id"),
    )


def invalidate_topic_corpus_plan(workspace: dict[str, Any]) -> None:
    """Remove stale confirmation and preparation authority without touching cache files."""
    state = _state(workspace)
    state["pending_plan"] = None
    state["preparation"] = None


def search_topic(
    workspace: dict[str, Any],
    *,
    topic: str,
    result_limit: int,
    search_service: Callable[[LiteratureSearchRequest], LiteratureSearchResult] | None = None,
) -> LiteratureSearchResult:
    """Execute only an explicit metadata search and replace prior selection authority."""
    request = LiteratureSearchRequest.create(topic=topic, result_limit=result_limit)
    result = (search_service or search_literature)(request)
    cache_topic_resource("search", result.result_id, result)
    state = _state(workspace)
    state.update(
        {
            "query": request.topic,
            "result_limit": request.result_limit,
            "search": result.to_dict(),
            "selected_paper_ids": [],
            "pending_plan": None,
            "preparation": None,
        }
    )
    return result


def select_papers(workspace: dict[str, Any], paper_ids: Sequence[str]) -> None:
    """Store an exact valid selection and invalidate any older prepared authority."""
    state = _state(workspace)
    search_record = state.get("search")
    if not isinstance(search_record, Mapping):
        if not paper_ids:
            return
        raise ValueError("search before selecting papers")
    available = {
        paper["paper_id"]
        for paper in search_record.get("papers", [])
        if isinstance(paper, Mapping) and isinstance(paper.get("paper_id"), str)
    }
    selected = list(paper_ids)
    if len(set(selected)) != len(selected) or any(value not in available for value in selected):
        raise ValueError("selection contains duplicate or unavailable papers")
    if selected != state["selected_paper_ids"]:
        state["selected_paper_ids"] = selected
        state["pending_plan"] = None
        state["preparation"] = None


def prepare_topic_corpus_plan(
    workspace: dict[str, Any],
    *,
    config: CorpusPreparationConfig | None = None,
    cache_available: Mapping[str, bool] | None = None,
    workspace_root: str | Path | None = None,
) -> CorpusPreparationPlan:
    """Freeze exact selection/configuration/readiness without acquiring content."""
    state = _state(workspace)
    search_record = state.get("search")
    result_id = search_record.get("result_id") if isinstance(search_record, Mapping) else None
    result = get_cached_topic_resource("search", result_id) if isinstance(result_id, str) else None
    if not isinstance(result, LiteratureSearchResult):
        raise ValueError("the exact search result is no longer available")
    effective_cache = (
        dict(cache_available)
        if cache_available is not None
        else inspect_selected_pdf_cache(workspace, workspace_root=workspace_root)
    )
    plan = prepare_corpus_plan(
        result,
        state["selected_paper_ids"],
        config or CorpusPreparationConfig(),
        cache_available=effective_cache,
        active_corpus_id=workspace.get("corpus_id"),
        active_index_id=workspace.get("index_id"),
    )
    cache_topic_resource("plan", plan.plan_id, plan)
    state["pending_plan"] = plan.to_dict()
    state["preparation"] = None
    return plan


def confirm_topic_corpus(
    workspace: dict[str, Any],
    *,
    confirmed_plan_id: str,
    workspace_root: str | Path | None = None,
    execute_service: Callable[..., CorpusPreparationResult] | None = None,
    progress_callback: Callable[[str, Any], None] | None = None,
) -> CorpusPreparationResult:
    """Execute only the exact separately confirmed corpus plan."""
    state = _state(workspace)
    record = state.get("pending_plan")
    plan_id = record.get("plan_id") if isinstance(record, Mapping) else None
    if plan_id != confirmed_plan_id:
        raise ValueError("exact pending plan confirmation is required")
    plan = get_cached_topic_resource("plan", plan_id)
    if not isinstance(plan, CorpusPreparationPlan):
        raise ValueError("the exact corpus plan is no longer available")
    if not pending_topic_corpus_plan_matches(workspace, workspace_root=workspace_root):
        invalidate_topic_corpus_plan(workspace)
        raise ValueError("the pending corpus plan no longer matches current cache state")
    result = (execute_service or execute_corpus_plan)(
        plan,
        confirmed_plan_id=confirmed_plan_id,
        workspace_root=_workspace_root(workspace_root),
        progress_callback=progress_callback,
    )
    cache_topic_resource("preparation", plan_id, result)
    state["pending_plan"] = None
    state["preparation"] = result.to_dict()
    return result


def activate_topic_corpus(
    workspace: dict[str, Any],
    *,
    plan_id: str,
    workspace_root: str | Path = TOPIC_WORKSPACE_ROOT,
    index_service: Callable[..., Any] | None = None,
) -> ReadinessResult:
    """Build/reuse a compatible index, then atomically activate the prepared corpus."""
    result = get_cached_topic_resource("preparation", plan_id)
    prepared = getattr(result, "prepared_corpus", None)
    if not isinstance(prepared, PreparedCorpus):
        raise ValueError("a finalized prepared corpus is required")
    index_root = Path(workspace_root) / "indexes" / prepared.manifest.corpus_id
    prepared_index = (index_service or build_prepared_corpus_index)(
        prepared,
        index_root=index_root,
    )
    inputs = FixedLocalInputs(
        manifest_path=prepared.workspace_dir / "manifest.json",
        chunks_path=prepared.workspace_dir / "chunks.json",
        index_root=index_root,
    )
    cache_topic_resource("inputs", prepared.manifest.corpus_id, inputs)
    return prepared_topic_readiness(prepared, prepared_index, inputs=inputs)


def active_topic_inputs(workspace: Mapping[str, Any]) -> FixedLocalInputs | None:
    """Resolve runtime paths for shared analysis/source services without filesystem work."""
    if workspace.get("source_mode") != "topic_selected":
        return None
    corpus_id = workspace.get("corpus_id")
    value = get_cached_topic_resource("inputs", corpus_id) if isinstance(corpus_id, str) else None
    return value if isinstance(value, FixedLocalInputs) else None
