"""Versioned application contracts for StructLitRAG."""

from .models import (
    ANALYSIS_RUN_SCHEMA_VERSION,
    CORPUS_MANIFEST_SCHEMA_VERSION,
    IDENTITY_VERSION,
    WORKSPACE_SCHEMA_VERSION,
    AnalysisRequest,
    AnalysisRun,
    CorpusManifest,
    WorkspaceExport,
    canonical_json,
    canonical_records_digest,
    identity_digest,
)
from .orchestrator import (
    AnalysisWorkspace,
    DuplicateAnalysisError,
    analyze,
    analyze_all,
    run_dimension,
)
from .progress import ProgressCallback, ProgressEvent, ProgressStage, ProgressState
from .provenance import (
    PROVENANCE_AVAILABLE,
    PROVENANCE_UNAVAILABLE,
    RetrievalSnapshotRecord,
    build_retrieval_snapshot,
    evidence_records_from_result,
    group_chunks_for_extraction,
    normalize_evidence_records,
    validate_retrieval_snapshot,
)

__all__ = [
    "ANALYSIS_RUN_SCHEMA_VERSION",
    "CORPUS_MANIFEST_SCHEMA_VERSION",
    "IDENTITY_VERSION",
    "WORKSPACE_SCHEMA_VERSION",
    "AnalysisRequest",
    "AnalysisRun",
    "CorpusManifest",
    "WorkspaceExport",
    "canonical_json",
    "canonical_records_digest",
    "identity_digest",
    "AnalysisWorkspace",
    "DuplicateAnalysisError",
    "analyze",
    "analyze_all",
    "run_dimension",
    "ProgressCallback",
    "ProgressEvent",
    "ProgressStage",
    "ProgressState",
    "PROVENANCE_AVAILABLE",
    "PROVENANCE_UNAVAILABLE",
    "RetrievalSnapshotRecord",
    "build_retrieval_snapshot",
    "evidence_records_from_result",
    "group_chunks_for_extraction",
    "normalize_evidence_records",
    "validate_retrieval_snapshot",
]
