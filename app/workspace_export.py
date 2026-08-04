"""UI-neutral assembly of canonical internal workspace exports."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from app.components.workspace import active_outcome, active_run_records

if TYPE_CHECKING:
    from app.readiness import FixedLocalInputs
    from src.output.matrix_builder import LiteratureMatrix


def build_active_workspace_export(
    workspace: Mapping[str, Any],
    matrix: LiteratureMatrix,
    *,
    inputs: FixedLocalInputs,
    get_index_handle: Callable[[str, str, str], Any | None],
):
    """Build one export from the exact active corpus, index and completed runs."""
    from src.application.index_manifest import load_corpus_manifest
    from src.application.models import AnalysisRun
    from src.output.exporter import build_workspace_export

    corpus_id = workspace.get("corpus_id")
    index_id = workspace.get("index_id")
    generation = workspace.get("index_generation")
    if not all(isinstance(value, str) and value for value in (corpus_id, index_id, generation)):
        raise ValueError("complete active identities are required")
    handle = get_index_handle(corpus_id, index_id, generation)
    if handle is None:
        raise ValueError("the exact active index handle is unavailable")
    manifest = load_corpus_manifest(inputs.manifest_path)
    if manifest.corpus_id != corpus_id or handle.manifest.index_id != index_id:
        raise ValueError("active export identity changed")
    active_records = active_run_records(
        workspace["analysis"]["runs"],
        corpus_id=corpus_id,
        index_id=index_id,
    )
    runs = tuple(AnalysisRun.from_dict(record) for record in active_records)
    if not runs:
        raise ValueError("at least one exact active completed analysis is required")
    exported_at = max(run.completed_at for run in runs)
    return build_workspace_export(
        exported_at=exported_at,
        corpus_manifest=manifest,
        index_manifest=handle.manifest,
        completed_analyses=runs,
        outcome=active_outcome(active_records, corpus_id=corpus_id, index_id=index_id),
        literature_matrix=matrix,
        paper_registry=workspace["corpus"]["paper_registry"],
    )


__all__ = ["build_active_workspace_export"]
