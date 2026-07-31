"""Versioned application contracts for StructLitRAG."""

from .client_policy import (
    CLIENT_UNSET,
    EVALUATION_CLIENT_POLICY,
    INTERACTIVE_CLIENT_POLICY,
    ClientContext,
    ClientPolicy,
    ModelCallResult,
    build_anthropic_client,
    call_messages,
    client_error_context,
    resolve_client,
    validate_client_configuration,
)
from .discovery import (
    SEARCH_LIMIT_MAX,
    SEARCH_LIMIT_MIN,
    LiteraturePaper,
    LiteratureSearchRequest,
    LiteratureSearchResult,
    SearchStatus,
    canonical_arxiv_id,
    resolve_literature_search,
    search_literature,
)
from .errors import (
    ApplicationErrorRecord,
    ClientConfigurationError,
    ProviderCallError,
    translate_provider_error,
)
from .index_manifest import (
    CORPUS_POLICY_VERSION,
    INDEX_MANIFEST_SCHEMA_VERSION,
    IndexBuildConfig,
    IndexManifest,
    build_corpus_manifest,
    load_corpus_manifest,
    load_index_manifest,
    persist_corpus_manifest,
    persist_index_manifest,
    validate_corpus_manifest,
)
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

_ORCHESTRATOR_EXPORTS = {
    "AnalysisWorkspace",
    "CompletedRerunAuthorization",
    "DuplicateAnalysisError",
    "analyze",
    "analyze_all",
    "run_dimension",
}
_CORPUS_PREPARATION_EXPORTS = {
    "CORPUS_PLAN_SCHEMA_VERSION",
    "WORKSPACE_POLICY",
    "CorpusPreparationConfig",
    "CorpusPreparationPlan",
    "CorpusPreparationResult",
    "CorpusPreparationStatus",
    "DownloadArtifact",
    "ExpectedAcquisitionAction",
    "PaperPreparationRecord",
    "PaperPreparationState",
    "PreparedCorpus",
    "PreparedIndexResult",
    "build_prepared_corpus_index",
    "corpus_plan_matches",
    "execute_corpus_plan",
    "prepare_corpus_plan",
}
_INDEX_SERVICE_EXPORTS = {
    "DEFAULT_INDEX_CONFIG",
    "IndexHandle",
    "IndexInspection",
    "IndexLifecycleState",
    "IndexLifecycleStatus",
    "build_or_load_index",
    "inspect_index",
}


def __getattr__(name: str):
    if name in _CORPUS_PREPARATION_EXPORTS:
        from . import corpus_preparation

        return getattr(corpus_preparation, name)
    if name in _INDEX_SERVICE_EXPORTS:
        from . import index_service

        return getattr(index_service, name)
    if name in _ORCHESTRATOR_EXPORTS:
        from . import orchestrator

        return getattr(orchestrator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CLIENT_UNSET",
    "EVALUATION_CLIENT_POLICY",
    "INTERACTIVE_CLIENT_POLICY",
    "ClientContext",
    "ClientPolicy",
    "ModelCallResult",
    "build_anthropic_client",
    "call_messages",
    "client_error_context",
    "resolve_client",
    "validate_client_configuration",
    "CORPUS_PLAN_SCHEMA_VERSION",
    "WORKSPACE_POLICY",
    "CorpusPreparationConfig",
    "CorpusPreparationPlan",
    "CorpusPreparationResult",
    "CorpusPreparationStatus",
    "DownloadArtifact",
    "ExpectedAcquisitionAction",
    "PaperPreparationRecord",
    "PaperPreparationState",
    "PreparedCorpus",
    "PreparedIndexResult",
    "build_prepared_corpus_index",
    "corpus_plan_matches",
    "execute_corpus_plan",
    "prepare_corpus_plan",
    "ApplicationErrorRecord",
    "ClientConfigurationError",
    "ProviderCallError",
    "translate_provider_error",
    "SEARCH_LIMIT_MAX",
    "SEARCH_LIMIT_MIN",
    "LiteraturePaper",
    "LiteratureSearchRequest",
    "LiteratureSearchResult",
    "SearchStatus",
    "canonical_arxiv_id",
    "resolve_literature_search",
    "search_literature",
    "CORPUS_POLICY_VERSION",
    "INDEX_MANIFEST_SCHEMA_VERSION",
    "IndexBuildConfig",
    "IndexManifest",
    "build_corpus_manifest",
    "load_corpus_manifest",
    "load_index_manifest",
    "persist_corpus_manifest",
    "persist_index_manifest",
    "validate_corpus_manifest",
    "DEFAULT_INDEX_CONFIG",
    "IndexHandle",
    "IndexInspection",
    "IndexLifecycleState",
    "IndexLifecycleStatus",
    "build_or_load_index",
    "inspect_index",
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
    "CompletedRerunAuthorization",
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
