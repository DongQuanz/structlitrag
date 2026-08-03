"""Lazy composition of the accepted services used by the default Gradio adapter.

Importing this module performs no network, filesystem, indexing, embedding, retrieval, or
provider work. The public generation boundary is called only by an explicit Generate intent.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


class _InactiveSourceAdapter:
    def prepare(self, _request: Any) -> Any:
        raise RuntimeError("inactive review source adapter cannot prepare papers")


def build_default_review_policies() -> tuple[Any, Any, Any]:
    """Build accepted typed policies without constructing a provider client."""
    from app.analysis import (
        DEFAULT_TOP_K,
        EXTRACTION_POLICY_VERSION,
        RETRIEVAL_POLICY_VERSION,
        SEARCH_K,
        SYNTHESIS_POLICY_VERSION,
        resolve_software_commit,
    )
    from src.application.client_policy import INTERACTIVE_CLIENT_POLICY
    from src.application.index_service import DEFAULT_INDEX_CONFIG
    from src.application.models import (
        ReviewAnalysisPolicy,
        ReviewIndexPolicy,
        ReviewModelIdentity,
        ReviewPromptHashes,
    )
    from src.application.orchestrator import (
        DEFAULT_HAIKU_MODEL,
        DEFAULT_PROMPT_HASHES,
        DEFAULT_SONNET_MODEL,
    )

    index_policy = ReviewIndexPolicy.create(
        provider=DEFAULT_INDEX_CONFIG.provider,
        model=DEFAULT_INDEX_CONFIG.model,
        revision=DEFAULT_INDEX_CONFIG.revision,
        dimension=DEFAULT_INDEX_CONFIG.dimension,
        normalized=DEFAULT_INDEX_CONFIG.normalized,
        index_type=DEFAULT_INDEX_CONFIG.index_type,
        metadata_schema_version=DEFAULT_INDEX_CONFIG.metadata_schema_version,
    )
    analysis_policy = ReviewAnalysisPolicy.create(
        software_commit=resolve_software_commit(),
        top_k=DEFAULT_TOP_K,
        search_k=SEARCH_K,
        retrieval_policy_version=RETRIEVAL_POLICY_VERSION,
        extraction_policy_version=EXTRACTION_POLICY_VERSION,
        synthesis_policy_version=SYNTHESIS_POLICY_VERSION,
        client_policy_id=INTERACTIVE_CLIENT_POLICY.policy_id,
        haiku_model=ReviewModelIdentity(**DEFAULT_HAIKU_MODEL),
        sonnet_model=ReviewModelIdentity(**DEFAULT_SONNET_MODEL),
        prompt_hashes=ReviewPromptHashes(**DEFAULT_PROMPT_HASHES),
    )
    return index_policy, analysis_policy, INTERACTIVE_CLIENT_POLICY


def _selected_identities(authority: Any) -> tuple[Any, ...]:
    from src.application.models import SelectedPaperIdentity

    return tuple(
        sorted(
            (
                SelectedPaperIdentity.create(
                    paper_id=paper_id,
                    source_version=source_version,
                )
                for paper_id, source_version in authority.selected_papers
            ),
            key=lambda paper: (paper.paper_id, paper.source_version),
        )
    )


def _combined_arxiv_authority(authority: Any, paper_services: Any) -> Any:
    """Build one exact, local selection authority from retained multi-query metadata."""
    from src.application.discovery import LiteratureSearchRequest, search_literature

    registry: dict[tuple[str, str], Any] = {}
    for summary in authority.search_summaries:
        if summary["status"] not in {"success", "partial"}:
            continue
        result = paper_services.runtime.search_result(summary["search_id"])
        for paper in result.papers:
            key = (paper.paper_id, paper.source_version)
            previous = registry.get(key)
            if previous is not None and previous.metadata_id != paper.metadata_id:
                raise ValueError("conflicting retained paper metadata")
            registry[key] = paper
    try:
        selected = tuple(registry[key] for key in authority.selected_papers)
    except KeyError as exc:
        raise ValueError("selected arXiv metadata authority is unavailable") from exc
    request = LiteratureSearchRequest.create(
        topic=authority.topic,
        result_limit=len(selected),
    )
    rows = tuple(paper.to_dict() for paper in selected)
    return search_literature(request, search_backend=lambda *_args: rows)


def generate_default_review(authority: Any, paper_services: Any, progress: Any) -> Any:
    """Execute the accepted unified service for one explicit Gradio Generate intent."""
    from app.components.gradio_configuration import ReviewRequestAuthority
    from app.readiness import DEFAULT_FIXED_LOCAL_INPUTS
    from app.topic_workflow import TOPIC_WORKSPACE_ROOT
    from src.application.arxiv_review import ArxivReviewSourceAdapter
    from src.application.fixed_corpus_selection import FixedLocalReviewSourceAdapter
    from src.application.models import GenerateReviewRequest, ReviewSourceMode
    from src.application.review_generation import ReviewGenerationService

    if not isinstance(authority, ReviewRequestAuthority):
        raise TypeError("authority must be a ReviewRequestAuthority")
    selected_papers = _selected_identities(authority)
    index_policy, analysis_policy, client_policy = build_default_review_policies()
    inactive = _InactiveSourceAdapter()
    retained_runs: list[Any] = []
    if authority.source_mode == "fixed_local":
        if paper_services.fixed_catalog_id is None:
            raise ValueError("fixed catalog authority is unavailable")
        paper_services.runtime.fixed_catalog(paper_services.fixed_catalog_id)
        state_home = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
        active = FixedLocalReviewSourceAdapter(
            manifest_path=DEFAULT_FIXED_LOCAL_INPUTS.manifest_path,
            chunks_path=DEFAULT_FIXED_LOCAL_INPUTS.chunks_path,
            selected_papers=selected_papers,
            derived_workspace_root=state_home / "structlitrag" / "gradio-review",
            existing_analysis_runs=retained_runs,
            persist_analysis_run=retained_runs.append,
        )
        source_mode = ReviewSourceMode.FIXED_LOCAL
        adapters = {source_mode: active, ReviewSourceMode.ARXIV: inactive}
    else:
        combined = _combined_arxiv_authority(authority, paper_services)
        active = ArxivReviewSourceAdapter(
            combined,
            workspace_root=TOPIC_WORKSPACE_ROOT,
            existing_analysis_runs=retained_runs,
            persist_analysis_run=retained_runs.append,
        )
        source_mode = ReviewSourceMode.ARXIV
        adapters = {ReviewSourceMode.FIXED_LOCAL: inactive, source_mode: active}
    request = GenerateReviewRequest.create(
        source_mode=source_mode,
        topic=authority.topic,
        selected_papers=selected_papers,
        dimensions=authority.dimensions,
        index_policy=index_policy,
        analysis_policy=analysis_policy,
    )
    return ReviewGenerationService(adapters).generate(
        request,
        client_policy=client_policy,
        progress_callback=progress,
    )


__all__ = ["build_default_review_policies", "generate_default_review"]
