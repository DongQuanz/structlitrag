"""Exact-plan, staged corpus preparation for selected literature metadata."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

from .discovery import LiteraturePaper, LiteratureSearchResult, SearchStatus
from .index_manifest import (
    IndexBuildConfig,
    build_corpus_manifest,
    load_corpus_manifest,
    persist_corpus_manifest,
    validate_corpus_manifest,
)
from .models import IDENTITY_VERSION, CorpusManifest, JSONValue, identity_digest

if TYPE_CHECKING:
    from .index_service import IndexHandle

CORPUS_PLAN_SCHEMA_VERSION = 1
CORPUS_PREPARATION_SCHEMA_VERSION = 1
WORKSPACE_POLICY = "local_topic_corpora_v1"
MANIFEST_FILE = "manifest.json"
CHUNKS_FILE = "chunks.json"


class ExpectedAcquisitionAction(str, Enum):
    CACHE_REUSE = "cache_reuse"
    DOWNLOAD = "download"


class PaperPreparationState(str, Enum):
    SELECTED = "selected"
    CACHED = "cached"
    DOWNLOADED = "downloaded"
    DOWNLOAD_FAILED = "download_failed"
    INVALID_PDF = "invalid_pdf"
    SCANNED_UNSUPPORTED = "scanned_unsupported"
    PARSE_FAILED = "parse_failed"
    CHUNK_FAILED = "chunk_failed"
    CHUNKED = "chunked"
    EXCLUDED = "excluded"


class CorpusPreparationStatus(str, Enum):
    READY = "ready"
    REUSED = "reused"
    INSUFFICIENT = "insufficient"
    FAILED = "failed"


class _CorpusIdentityCollision(ValueError):
    """A finalized path is occupied by a different normative corpus."""


class _FinalizedCorpusInvalid(ValueError):
    """A finalized path exists but its accepted artifacts do not validate."""


DownloadBoundary: TypeAlias = Callable[
    [LiteraturePaper, Path, ExpectedAcquisitionAction], "DownloadArtifact | Path | str | None"
]
ParserBoundary: TypeAlias = Callable[[str], Mapping[str, Any] | None]
ChunkerBoundary: TypeAlias = Callable[
    [dict[str, Any], dict[str, Any], int, int], list[dict[str, Any]]
]
PreparationProgress: TypeAlias = Callable[[str, PaperPreparationState], None]

_FORBIDDEN_CONFIG_KEYS = frozenset(
    {"api_key", "client", "credential", "local_path", "password", "path", "secret", "token"}
)
_WINDOWS_ABSOLUTE_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")


def _validate_portable_config(value: Any, location: str = "$") -> None:
    if value is None or isinstance(value, bool | int):
        return
    if isinstance(value, float):
        raise ValueError(f"floating-point configuration is forbidden at {location}")
    if isinstance(value, str):
        if (
            Path(value).is_absolute()
            or _WINDOWS_ABSOLUTE_RE.match(value)
            or value.startswith("file://")
        ):
            raise ValueError(f"local paths are forbidden in portable configuration at {location}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"configuration keys must be text at {location}")
            if key.casefold() in _FORBIDDEN_CONFIG_KEYS:
                raise ValueError(f"runtime or credential configuration is forbidden at {location}")
            _validate_portable_config(item, f"{location}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_portable_config(item, f"{location}[{index}]")
        return
    raise ValueError(f"unsupported portable configuration value at {location}")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_code(value: str | None, default: str) -> str:
    if value and value.replace("_", "").isalnum() and value[0].isalpha():
        return value[:64].casefold()
    return default


@dataclass(frozen=True)
class CorpusPreparationConfig:
    parser_implementation_version: str = "pdf-parser-v1"
    parser_config: Mapping[str, JSONValue] = field(default_factory=lambda: {"two_column": True})
    chunker_implementation_version: str = "chunker-v1"
    tokenizer_id: str = "cl100k_base"
    chunk_size: int = 512
    overlap: int = 64
    redistribution_policy: str = "local-only; redistribution not approved"

    def __post_init__(self) -> None:
        for name in (
            "parser_implementation_version",
            "chunker_implementation_version",
            "tokenizer_id",
            "redistribution_policy",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty text")
        if not isinstance(self.parser_config, Mapping):
            raise ValueError("parser_config must be an object")
        _validate_portable_config(self.parser_config)
        normalized = json.loads(
            json.dumps(self.parser_config, ensure_ascii=False, sort_keys=True, allow_nan=False)
        )
        if not isinstance(normalized, dict):
            raise ValueError("parser_config must be an object")
        object.__setattr__(self, "parser_config", normalized)
        if isinstance(self.chunk_size, bool) or not isinstance(self.chunk_size, int):
            raise ValueError("chunk_size must be an integer")
        if isinstance(self.overlap, bool) or not isinstance(self.overlap, int):
            raise ValueError("overlap must be an integer")
        if self.chunk_size <= 0 or self.overlap < 0 or self.overlap >= self.chunk_size:
            raise ValueError("chunking configuration is invalid")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "parser": {
                "implementation_version": self.parser_implementation_version,
                "config": dict(self.parser_config),
            },
            "chunking": {
                "implementation_version": self.chunker_implementation_version,
                "tokenizer_id": self.tokenizer_id,
                "chunk_size": self.chunk_size,
                "overlap": self.overlap,
            },
            "redistribution_policy": self.redistribution_policy,
        }


@dataclass(frozen=True)
class CorpusPreparationPlan:
    schema_version: int
    plan_id: str
    search_result_id: str
    search_request_id: str
    topic: str
    selected_paper_ids: tuple[str, ...]
    selected_papers: tuple[LiteraturePaper, ...]
    config: CorpusPreparationConfig
    workspace_policy: str
    expected_actions: tuple[tuple[str, ExpectedAcquisitionAction], ...]
    active_corpus_id: str | None
    active_index_id: str | None

    def __post_init__(self) -> None:
        if self.schema_version != CORPUS_PLAN_SCHEMA_VERSION:
            raise ValueError("unsupported corpus plan schema")
        if self.workspace_policy != WORKSPACE_POLICY:
            raise ValueError("unsupported local workspace policy")
        if self.selected_paper_ids != tuple(p.paper_id for p in self.selected_papers):
            raise ValueError("selected metadata order does not match selected_paper_ids")
        if len(set(self.selected_paper_ids)) != len(self.selected_paper_ids):
            raise ValueError("selected paper IDs must be unique")
        if not self.selected_paper_ids:
            raise ValueError("at least one paper must be selected")
        if tuple(paper_id for paper_id, _ in self.expected_actions) != self.selected_paper_ids:
            raise ValueError("expected acquisition actions do not match selection order")
        if self.plan_id != _plan_identity(self):
            raise ValueError("corpus preparation plan identity mismatch")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "plan_id": self.plan_id,
            "search_result_id": self.search_result_id,
            "search_request_id": self.search_request_id,
            "topic": self.topic,
            "selected_paper_ids": list(self.selected_paper_ids),
            "selected_papers": [paper.to_dict() for paper in self.selected_papers],
            "config": self.config.to_dict(),
            "workspace_policy": self.workspace_policy,
            "expected_actions": [
                {"paper_id": paper_id, "action": action.value}
                for paper_id, action in self.expected_actions
            ],
            "active_corpus_id": self.active_corpus_id,
            "active_index_id": self.active_index_id,
        }


def _plan_identity(plan: CorpusPreparationPlan) -> str:
    return _plan_identity_values(
        schema_version=plan.schema_version,
        search_result_id=plan.search_result_id,
        search_request_id=plan.search_request_id,
        topic=plan.topic,
        selected_paper_ids=plan.selected_paper_ids,
        selected_papers=plan.selected_papers,
        config=plan.config,
        workspace_policy=plan.workspace_policy,
        expected_actions=plan.expected_actions,
        active_corpus_id=plan.active_corpus_id,
        active_index_id=plan.active_index_id,
    )


def _plan_identity_values(
    *,
    schema_version: int,
    search_result_id: str,
    search_request_id: str,
    topic: str,
    selected_paper_ids: tuple[str, ...],
    selected_papers: tuple[LiteraturePaper, ...],
    config: CorpusPreparationConfig,
    workspace_policy: str,
    expected_actions: tuple[tuple[str, ExpectedAcquisitionAction], ...],
    active_corpus_id: str | None,
    active_index_id: str | None,
) -> str:
    return identity_digest(
        {
            "identity_type": "corpus_preparation_plan",
            "identity_version": IDENTITY_VERSION,
            "schema_version": schema_version,
            "search_result_id": search_result_id,
            "search_request_id": search_request_id,
            "topic": topic,
            "selected_paper_ids": list(selected_paper_ids),
            "selected_metadata": [paper.to_dict() for paper in selected_papers],
            "config": config.to_dict(),
            "workspace_policy": workspace_policy,
            "expected_actions": [
                {"paper_id": paper_id, "action": action.value}
                for paper_id, action in expected_actions
            ],
            "active_corpus_id": active_corpus_id,
            "active_index_id": active_index_id,
        }
    )


def prepare_corpus_plan(
    search_result: LiteratureSearchResult,
    selected_paper_ids: Sequence[str],
    config: CorpusPreparationConfig,
    *,
    cache_available: Mapping[str, bool] | None = None,
    active_corpus_id: str | None = None,
    active_index_id: str | None = None,
) -> CorpusPreparationPlan:
    """Freeze the exact selected metadata, configuration, and readiness authority."""
    if search_result.status not in {SearchStatus.SUCCESS, SearchStatus.PARTIAL}:
        raise ValueError("a successful or partial search result is required")
    selected = tuple(selected_paper_ids)
    if not selected:
        raise ValueError("at least one paper must be selected")
    if len(set(selected)) != len(selected):
        raise ValueError("selected paper IDs must be unique")
    registry = {paper.paper_id: paper for paper in search_result.papers}
    if any(paper_id not in registry for paper_id in selected):
        raise ValueError("selection contains a paper absent from the search result")
    papers = tuple(registry[paper_id] for paper_id in selected)
    availability = dict(cache_available or {})
    actions = tuple(
        (
            paper_id,
            ExpectedAcquisitionAction.CACHE_REUSE
            if availability.get(paper_id) is True
            else ExpectedAcquisitionAction.DOWNLOAD,
        )
        for paper_id in selected
    )
    plan_id = _plan_identity_values(
        schema_version=CORPUS_PLAN_SCHEMA_VERSION,
        search_result_id=search_result.result_id,
        search_request_id=search_result.request.request_id,
        topic=search_result.request.topic,
        selected_paper_ids=selected,
        selected_papers=papers,
        config=config,
        workspace_policy=WORKSPACE_POLICY,
        expected_actions=actions,
        active_corpus_id=active_corpus_id,
        active_index_id=active_index_id,
    )
    return CorpusPreparationPlan(
        schema_version=CORPUS_PLAN_SCHEMA_VERSION,
        plan_id=plan_id,
        search_result_id=search_result.result_id,
        search_request_id=search_result.request.request_id,
        topic=search_result.request.topic,
        selected_paper_ids=selected,
        selected_papers=papers,
        config=config,
        workspace_policy=WORKSPACE_POLICY,
        expected_actions=actions,
        active_corpus_id=active_corpus_id,
        active_index_id=active_index_id,
    )


def corpus_plan_matches(
    plan: CorpusPreparationPlan,
    search_result: LiteratureSearchResult,
    selected_paper_ids: Sequence[str],
    config: CorpusPreparationConfig,
    *,
    cache_available: Mapping[str, bool] | None = None,
    active_corpus_id: str | None = None,
    active_index_id: str | None = None,
) -> bool:
    try:
        current = prepare_corpus_plan(
            search_result,
            selected_paper_ids,
            config,
            cache_available=cache_available,
            active_corpus_id=active_corpus_id,
            active_index_id=active_index_id,
        )
    except (TypeError, ValueError):
        return False
    return current.plan_id == plan.plan_id


@dataclass(frozen=True)
class DownloadArtifact:
    path: Path = field(repr=False)
    state: PaperPreparationState

    def __post_init__(self) -> None:
        if self.state not in {PaperPreparationState.CACHED, PaperPreparationState.DOWNLOADED}:
            raise ValueError("download artifact state must be cached or downloaded")


@dataclass(frozen=True)
class PaperPreparationRecord:
    paper_id: str
    states: tuple[PaperPreparationState, ...]
    chunk_count: int = 0
    error_code: str | None = None
    message: str | None = None

    @property
    def final_state(self) -> PaperPreparationState:
        return self.states[-1]

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "paper_id": self.paper_id,
            "states": [state.value for state in self.states],
            "final_state": self.final_state.value,
            "chunk_count": self.chunk_count,
            "error_code": self.error_code,
            "message": self.message,
        }


@dataclass(frozen=True)
class PreparedCorpus:
    manifest: CorpusManifest
    chunks: tuple[dict[str, Any], ...] = field(repr=False)
    workspace_dir: Path = field(repr=False, compare=False)

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "corpus_id": self.manifest.corpus_id,
            "paper_count": len(self.manifest.papers),
            "chunk_count": len(self.chunks),
            "manifest": self.manifest.to_dict(),
        }


@dataclass(frozen=True)
class CorpusPreparationResult:
    schema_version: int
    plan_id: str
    status: CorpusPreparationStatus
    paper_records: tuple[PaperPreparationRecord, ...]
    prepared_corpus: PreparedCorpus | None = field(default=None, repr=False)
    error_code: str | None = None
    message: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != CORPUS_PREPARATION_SCHEMA_VERSION:
            raise ValueError("unsupported corpus preparation result schema")
        if self.status in {CorpusPreparationStatus.READY, CorpusPreparationStatus.REUSED}:
            if self.prepared_corpus is None:
                raise ValueError("ready preparation requires a finalized corpus")
        elif self.prepared_corpus is not None:
            raise ValueError("failed preparation cannot expose a candidate corpus")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "plan_id": self.plan_id,
            "status": self.status.value,
            "paper_records": [record.to_dict() for record in self.paper_records],
            "prepared_corpus": (
                self.prepared_corpus.to_dict() if self.prepared_corpus is not None else None
            ),
            "error_code": self.error_code,
            "message": self.message,
        }


def _default_downloader(
    paper: LiteraturePaper,
    cache_dir: Path,
    expected_action: ExpectedAcquisitionAction,
) -> DownloadArtifact | None:
    from src.ingestion.pdf_downloader import download_pdfs, get_cached_path

    del expected_action
    cached_before = get_cached_path(paper.paper_id, str(cache_dir))
    result = download_pdfs(
        [{"id": paper.paper_id, "pdf_url": paper.pdf_url}],
        cache_dir=str(cache_dir),
    )
    local_value = result[0].get("local_pdf_path") if result else None
    if not isinstance(local_value, str):
        return None
    validated = get_cached_path(paper.paper_id, str(cache_dir))
    if validated is None or Path(validated) != Path(local_value):
        return None
    state = (
        PaperPreparationState.CACHED
        if cached_before is not None
        else PaperPreparationState.DOWNLOADED
    )
    return DownloadArtifact(path=Path(validated), state=state)


def _default_parser(path: str) -> Mapping[str, Any] | None:
    from src.ingestion.pdf_parser import parse_pdf

    return parse_pdf(path)


def _default_chunker(
    parsed: dict[str, Any],
    metadata: dict[str, Any],
    chunk_size: int,
    overlap: int,
) -> list[dict[str, Any]]:
    from src.indexing.chunker import chunk_text

    return chunk_text(parsed, metadata, chunk_size=chunk_size, overlap=overlap)


def _pdf_valid(path: Path) -> bool:
    from src.ingestion.pdf_downloader import get_cached_path

    cached = get_cached_path(path.stem, str(path.parent))
    return cached is not None and Path(cached) == path.resolve()


def _emit(
    callback: PreparationProgress | None,
    paper_id: str,
    state: PaperPreparationState,
) -> None:
    if callback is not None:
        callback(paper_id, state)


def _atomic_json(path: Path, value: Any) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as file:
            json.dump(value, file, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _safe_cleanup(staging: Path, staging_root: Path) -> None:
    if not staging.exists():
        return
    resolved_root = staging_root.resolve()
    resolved = staging.resolve()
    if resolved.parent != resolved_root or not resolved.name.startswith(".prepare-"):
        raise RuntimeError("refusing to remove a non-owned staging workspace")
    shutil.rmtree(resolved)


def _load_finalized(path: Path) -> PreparedCorpus:
    if path.is_symlink() or not path.is_dir():
        raise ValueError("finalized corpus workspace is invalid")
    manifest = load_corpus_manifest(path / MANIFEST_FILE)
    chunks_value = json.loads((path / CHUNKS_FILE).read_text(encoding="utf-8"))
    if not isinstance(chunks_value, list):
        raise ValueError("finalized chunks must be a list")
    validate_corpus_manifest(manifest, chunks_value)
    if path.name != manifest.corpus_id:
        raise ValueError("finalized workspace name does not match corpus identity")
    return PreparedCorpus(manifest=manifest, chunks=tuple(chunks_value), workspace_dir=path)


def _manifest_matches_plan(
    prepared: PreparedCorpus,
    plan: CorpusPreparationPlan,
    *,
    require_all_selected: bool,
) -> bool:
    manifest = prepared.manifest
    expected_parser = {
        "implementation_version": plan.config.parser_implementation_version,
        "config": dict(plan.config.parser_config),
    }
    expected_chunking = {
        "implementation_version": plan.config.chunker_implementation_version,
        "tokenizer_id": plan.config.tokenizer_id,
        "chunk_size": plan.config.chunk_size,
        "overlap": plan.config.overlap,
    }
    if manifest.parser != expected_parser or manifest.chunking != expected_chunking:
        return False

    selected = {paper.paper_id: paper for paper in plan.selected_papers}
    manifested = {str(paper["paper_id"]): paper for paper in manifest.papers}
    if not set(manifested).issubset(selected):
        return False
    if require_all_selected and set(manifested) != set(selected):
        return False
    return all(
        paper["source"] == "arxiv" and paper["source_version"] == selected[paper_id].source_version
        for paper_id, paper in manifested.items()
    )


def _cached_candidate_corpus_id(
    prepared: PreparedCorpus,
    plan: CorpusPreparationPlan,
    cache_root: Path,
) -> str | None:
    if not _manifest_matches_plan(prepared, plan, require_all_selected=True):
        return None
    manifested = {str(paper["paper_id"]): paper for paper in prepared.manifest.papers}
    identity_papers: list[dict[str, JSONValue]] = []
    for paper in plan.selected_papers:
        cache_path = cache_root / f"{paper.paper_id}.pdf"
        if not _pdf_valid(cache_path):
            return None
        digest = _sha256_file(cache_path)
        manifest_paper = manifested[paper.paper_id]
        if manifest_paper["content_sha256"] != digest:
            return None
        local_digest = manifest_paper["pdf_sha256_when_local"]
        if local_digest is not None and local_digest != digest:
            return None
        identity_papers.append(
            {
                "paper_id": paper.paper_id,
                "source_version": paper.source_version,
                "content_sha256": digest,
            }
        )
    return identity_digest(
        {
            "identity_type": "corpus",
            "identity_version": IDENTITY_VERSION,
            "papers": sorted(identity_papers, key=lambda item: str(item["paper_id"])),
            "parser": prepared.manifest.parser,
            "chunking": prepared.manifest.chunking,
            "chunks_digest": prepared.manifest.chunks_digest,
        }
    )


def _find_reusable(
    corpora_root: Path,
    cache_root: Path,
    plan: CorpusPreparationPlan,
) -> PreparedCorpus | None:
    if not corpora_root.exists():
        return None
    for child in sorted(corpora_root.iterdir(), key=lambda item: item.name):
        try:
            prepared = _load_finalized(child)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue
        if not _manifest_matches_plan(prepared, plan, require_all_selected=False):
            continue
        if prepared.manifest.extensions.get("preparation_plan_id") == plan.plan_id:
            return prepared
        candidate_corpus_id = _cached_candidate_corpus_id(prepared, plan, cache_root)
        if candidate_corpus_id == prepared.manifest.corpus_id:
            return prepared
    return None


def _reuse_result(
    plan: CorpusPreparationPlan,
    prepared: PreparedCorpus,
    progress_callback: PreparationProgress | None,
    *,
    message: str,
) -> CorpusPreparationResult:
    manifested_ids = {str(paper["paper_id"]) for paper in prepared.manifest.papers}
    records: list[PaperPreparationRecord] = []
    for paper in plan.selected_papers:
        if paper.paper_id not in manifested_ids:
            continue
        states = (
            PaperPreparationState.SELECTED,
            PaperPreparationState.CACHED,
            PaperPreparationState.CHUNKED,
        )
        for state in states:
            _emit(progress_callback, paper.paper_id, state)
        records.append(
            PaperPreparationRecord(
                paper_id=paper.paper_id,
                states=states,
                chunk_count=sum(
                    1 for chunk in prepared.chunks if chunk["paper_id"] == paper.paper_id
                ),
            )
        )
    return CorpusPreparationResult(
        schema_version=CORPUS_PREPARATION_SCHEMA_VERSION,
        plan_id=plan.plan_id,
        status=CorpusPreparationStatus.REUSED,
        paper_records=tuple(records),
        prepared_corpus=prepared,
        message=message,
    )


def _failure_record(
    paper_id: str,
    states: list[PaperPreparationState],
    state: PaperPreparationState,
    code: str,
    message: str,
) -> PaperPreparationRecord:
    states.append(state)
    return PaperPreparationRecord(
        paper_id=paper_id,
        states=tuple(states),
        error_code=_safe_code(code, "preparation_failed"),
        message=message,
    )


def execute_corpus_plan(
    plan: CorpusPreparationPlan,
    *,
    confirmed_plan_id: str,
    workspace_root: str | Path,
    downloader: DownloadBoundary = _default_downloader,
    parser: ParserBoundary = _default_parser,
    chunker: ChunkerBoundary = _default_chunker,
    progress_callback: PreparationProgress | None = None,
    created_at: str | None = None,
) -> CorpusPreparationResult:
    """Execute one exactly confirmed plan and atomically finalize a usable corpus."""
    if confirmed_plan_id != plan.plan_id:
        raise ValueError("exact corpus preparation plan confirmation is required")
    root = Path(workspace_root).resolve()
    if root.exists() and (root.is_symlink() or not root.is_dir()):
        raise ValueError("workspace_root must be a local directory")
    root.mkdir(parents=True, exist_ok=True)
    cache_root = root / "pdf-cache"
    corpora_root = root / "corpora"
    staging_root = root / "staging"
    cache_root.mkdir(exist_ok=True)
    corpora_root.mkdir(exist_ok=True)
    staging_root.mkdir(exist_ok=True)

    reusable = _find_reusable(corpora_root, cache_root, plan)
    if reusable is not None:
        return _reuse_result(
            plan,
            reusable,
            progress_callback,
            message="A validated identical finalized corpus was reused.",
        )

    staging = Path(tempfile.mkdtemp(dir=staging_root, prefix=f".prepare-{plan.plan_id[:12]}-"))
    records: list[PaperPreparationRecord] = []
    all_chunks: list[dict[str, Any]] = []
    manifest_papers: list[dict[str, Any]] = []
    try:
        action_by_id = dict(plan.expected_actions)
        for paper in plan.selected_papers:
            states = [PaperPreparationState.SELECTED]
            _emit(progress_callback, paper.paper_id, PaperPreparationState.SELECTED)
            try:
                acquired = downloader(paper, cache_root, action_by_id[paper.paper_id])
            except Exception:
                acquired = None
            if acquired is None:
                record = _failure_record(
                    paper.paper_id,
                    states,
                    PaperPreparationState.DOWNLOAD_FAILED,
                    "download_failed",
                    "The selected PDF could not be acquired or reused.",
                )
                records.append(record)
                _emit(progress_callback, paper.paper_id, record.final_state)
                continue
            if isinstance(acquired, DownloadArtifact):
                artifact = acquired
            else:
                state = (
                    PaperPreparationState.CACHED
                    if action_by_id[paper.paper_id] is ExpectedAcquisitionAction.CACHE_REUSE
                    else PaperPreparationState.DOWNLOADED
                )
                artifact = DownloadArtifact(path=Path(acquired), state=state)
            states.append(artifact.state)
            _emit(progress_callback, paper.paper_id, artifact.state)
            if not _pdf_valid(artifact.path):
                record = _failure_record(
                    paper.paper_id,
                    states,
                    PaperPreparationState.INVALID_PDF,
                    "invalid_pdf",
                    "The acquired file is not a supported PDF.",
                )
                records.append(record)
                _emit(progress_callback, paper.paper_id, record.final_state)
                continue
            pdf_digest = _sha256_file(artifact.path)
            try:
                parsed_value = parser(str(artifact.path))
            except Exception:
                parsed_value = None
            if not isinstance(parsed_value, Mapping):
                record = _failure_record(
                    paper.paper_id,
                    states,
                    PaperPreparationState.PARSE_FAILED,
                    "parse_failed",
                    "The PDF could not be parsed.",
                )
                records.append(record)
                _emit(progress_callback, paper.paper_id, record.final_state)
                continue
            parsed = dict(parsed_value)
            parsed["paper_id"] = paper.paper_id
            if parsed.get("is_scanned") is True:
                record = _failure_record(
                    paper.paper_id,
                    states,
                    PaperPreparationState.SCANNED_UNSUPPORTED,
                    "scanned_unsupported",
                    "The PDF appears scanned and OCR is not supported.",
                )
                records.append(record)
                _emit(progress_callback, paper.paper_id, record.final_state)
                continue
            if not isinstance(parsed.get("full_text"), str) or not parsed["full_text"].strip():
                record = _failure_record(
                    paper.paper_id,
                    states,
                    PaperPreparationState.PARSE_FAILED,
                    "empty_parsed_text",
                    "The PDF produced no usable text.",
                )
                records.append(record)
                _emit(progress_callback, paper.paper_id, record.final_state)
                continue
            metadata = {
                "id": paper.paper_id,
                "paper_id": paper.paper_id,
                "title": paper.title,
                "authors": list(paper.authors),
                "year": paper.year,
            }
            try:
                chunks = chunker(
                    parsed,
                    metadata,
                    plan.config.chunk_size,
                    plan.config.overlap,
                )
            except Exception:
                chunks = []
            if not isinstance(chunks, list) or not chunks:
                record = _failure_record(
                    paper.paper_id,
                    states,
                    PaperPreparationState.CHUNK_FAILED,
                    "chunk_failed",
                    "Parsed text could not be converted into validated chunks.",
                )
                records.append(record)
                _emit(progress_callback, paper.paper_id, record.final_state)
                continue
            states.append(PaperPreparationState.CHUNKED)
            records.append(
                PaperPreparationRecord(
                    paper_id=paper.paper_id,
                    states=tuple(states),
                    chunk_count=len(chunks),
                )
            )
            _emit(progress_callback, paper.paper_id, PaperPreparationState.CHUNKED)
            all_chunks.extend(chunks)
            manifest_papers.append(
                {
                    "paper_id": paper.paper_id,
                    "source": "arxiv",
                    "source_version": paper.source_version,
                    "title": paper.title,
                    "authors": list(paper.authors),
                    "year": paper.year,
                    "acquisition_url": paper.source_url,
                    "license_when_known": None,
                    "rights_status": "review-required",
                    "pdf_sha256_when_local": pdf_digest,
                    "content_sha256": pdf_digest,
                }
            )

        if len(manifest_papers) < 2:
            return CorpusPreparationResult(
                schema_version=CORPUS_PREPARATION_SCHEMA_VERSION,
                plan_id=plan.plan_id,
                status=CorpusPreparationStatus.INSUFFICIENT,
                paper_records=tuple(records),
                error_code="fewer_than_two_usable_papers",
                message="At least two usable papers are required before activation.",
            )

        manifest = build_corpus_manifest(
            name=f"Topic corpus: {plan.topic}",
            created_at=created_at or _utc_now(),
            papers=manifest_papers,
            parser={
                "implementation_version": plan.config.parser_implementation_version,
                "config": dict(plan.config.parser_config),
            },
            chunking={
                "implementation_version": plan.config.chunker_implementation_version,
                "tokenizer_id": plan.config.tokenizer_id,
                "chunk_size": plan.config.chunk_size,
                "overlap": plan.config.overlap,
            },
            chunks=all_chunks,
            redistribution_policy=plan.config.redistribution_policy,
        )
        manifest = CorpusManifest(
            schema_version=manifest.schema_version,
            corpus_id=manifest.corpus_id,
            name=manifest.name,
            created_at=manifest.created_at,
            papers=manifest.papers,
            parser=manifest.parser,
            chunking=manifest.chunking,
            chunks_digest=manifest.chunks_digest,
            extensions={
                **manifest.extensions,
                "preparation_plan_id": plan.plan_id,
                "selected_paper_order": list(plan.selected_paper_ids),
                "workspace_policy": WORKSPACE_POLICY,
            },
        )
        validate_corpus_manifest(manifest, all_chunks)
        _atomic_json(staging / CHUNKS_FILE, all_chunks)
        persist_corpus_manifest(manifest, staging / MANIFEST_FILE, chunks=all_chunks)
        staged = _load_finalized_for_staging(staging, manifest.corpus_id, plan.plan_id)
        final_path = corpora_root / manifest.corpus_id
        if final_path.exists():
            try:
                existing = _load_finalized(final_path)
            except Exception as exc:
                raise _FinalizedCorpusInvalid from exc
            if existing.manifest.corpus_id != staged.manifest.corpus_id:
                raise _CorpusIdentityCollision
            return CorpusPreparationResult(
                schema_version=CORPUS_PREPARATION_SCHEMA_VERSION,
                plan_id=plan.plan_id,
                status=CorpusPreparationStatus.REUSED,
                paper_records=tuple(records),
                prepared_corpus=existing,
                message="A concurrently finalized exact corpus was reused.",
            )
        staging.replace(final_path)
        finalized = PreparedCorpus(
            manifest=staged.manifest,
            chunks=staged.chunks,
            workspace_dir=final_path,
        )
        return CorpusPreparationResult(
            schema_version=CORPUS_PREPARATION_SCHEMA_VERSION,
            plan_id=plan.plan_id,
            status=CorpusPreparationStatus.READY,
            paper_records=tuple(records),
            prepared_corpus=finalized,
            message="The selected corpus was validated and finalized.",
        )
    except _CorpusIdentityCollision:
        return CorpusPreparationResult(
            schema_version=CORPUS_PREPARATION_SCHEMA_VERSION,
            plan_id=plan.plan_id,
            status=CorpusPreparationStatus.FAILED,
            paper_records=tuple(records),
            error_code="corpus_identity_collision",
            message="The finalized corpus path contains a different normative corpus.",
        )
    except _FinalizedCorpusInvalid:
        return CorpusPreparationResult(
            schema_version=CORPUS_PREPARATION_SCHEMA_VERSION,
            plan_id=plan.plan_id,
            status=CorpusPreparationStatus.FAILED,
            paper_records=tuple(records),
            error_code="finalized_corpus_invalid",
            message="The finalized corpus path failed validation and was left unchanged.",
        )
    except Exception:
        return CorpusPreparationResult(
            schema_version=CORPUS_PREPARATION_SCHEMA_VERSION,
            plan_id=plan.plan_id,
            status=CorpusPreparationStatus.FAILED,
            paper_records=tuple(records),
            error_code="candidate_validation_failed",
            message="The candidate corpus failed validation; the active corpus was unchanged.",
        )
    finally:
        _safe_cleanup(staging, staging_root)


def _load_finalized_for_staging(staging: Path, corpus_id: str, plan_id: str) -> PreparedCorpus:
    manifest = load_corpus_manifest(staging / MANIFEST_FILE)
    chunks = json.loads((staging / CHUNKS_FILE).read_text(encoding="utf-8"))
    if not isinstance(chunks, list):
        raise ValueError("staged chunks must be a list")
    validate_corpus_manifest(manifest, chunks)
    if manifest.corpus_id != corpus_id:
        raise ValueError("staged corpus identity changed")
    if manifest.extensions.get("preparation_plan_id") != plan_id:
        raise ValueError("staged corpus plan identity changed")
    return PreparedCorpus(manifest=manifest, chunks=tuple(chunks), workspace_dir=staging)


@dataclass(frozen=True)
class PreparedIndexResult:
    handle: IndexHandle = field(repr=False)
    action: str
    prior_state: str

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "index_id": self.handle.manifest.index_id,
            "action": self.action,
            "prior_state": self.prior_state,
            "status": self.handle.status.to_dict(),
        }


def build_prepared_corpus_index(
    prepared: PreparedCorpus,
    *,
    index_root: str | Path,
    config: IndexBuildConfig | None = None,
    embedder: Callable[[list[dict[str, Any]]], Any] | None = None,
    created_at: str | None = None,
) -> PreparedIndexResult:
    """Reuse/build the accepted index lifecycle only for a finalized candidate."""
    from .index_service import (
        DEFAULT_INDEX_CONFIG,
        IndexLifecycleState,
        build_or_load_index,
        inspect_index,
    )

    effective_config = config or DEFAULT_INDEX_CONFIG
    finalized = _load_finalized(prepared.workspace_dir)
    if finalized.manifest.corpus_id != prepared.manifest.corpus_id:
        raise ValueError("prepared corpus runtime handle is stale")
    chunks = list(finalized.chunks)
    inspection = inspect_index(
        corpus_manifest=finalized.manifest,
        chunks=chunks,
        index_root=index_root,
        config=effective_config,
    )
    handle = build_or_load_index(
        corpus_manifest=finalized.manifest,
        chunks=chunks,
        index_root=index_root,
        config=effective_config,
        embedder=embedder,
        show_progress_bar=False,
        created_at=created_at,
    )
    action = "reused" if inspection.status.state is IndexLifecycleState.COMPATIBLE else "rebuilt"
    return PreparedIndexResult(
        handle=handle,
        action=action,
        prior_state=inspection.status.state.value,
    )
