"""Deterministic fixed-corpus catalog, selection, and subset preparation.

The original manifest and chunks are immutable inputs. Catalog inspection performs only
local validation. Selected artifacts are derived from existing chunks and are persisted
only below an explicit caller-provided workspace root. Indexing and analysis remain owned
by :class:`src.application.review_generation.ReviewGenerationService`.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import tempfile
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, ClassVar

from .index_manifest import (
    build_corpus_manifest,
    load_corpus_manifest,
    persist_corpus_manifest,
    validate_corpus_manifest,
)
from .models import (
    IDENTITY_VERSION,
    AnalysisRun,
    CorpusManifest,
    GenerateReviewRequest,
    JSONValue,
    ReviewSourceMode,
    SelectedPaperIdentity,
    identity_digest,
)
from .review_generation import PreparedReviewSource

FIXED_CORPUS_CATALOG_SCHEMA_VERSION = 1
FIXED_CORPUS_SELECTION_SCHEMA_VERSION = 1
SELECTED_SUBCORPUS_EXTENSION_SCHEMA_VERSION = 1

MANIFEST_FILE = "manifest.json"
CHUNKS_FILE = "chunks.json"
CORPORA_DIRECTORY = "corpora"
INDEXES_DIRECTORY = "indexes"
STAGING_DIRECTORY = "staging"

_WINDOWS_ABSOLUTE_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")
_FORBIDDEN_PORTABLE_KEYS = frozenset(
    {
        "api_key",
        "client",
        "credential",
        "exception",
        "file_path",
        "index_object",
        "local_path",
        "password",
        "path",
        "pdf_path",
        "provider_payload",
        "secret",
        "token",
        "traceback",
    }
)
_DERIVED_PAPER_FIELDS = (
    "paper_id",
    "source",
    "source_version",
    "title",
    "authors",
    "year",
    "acquisition_url",
    "license_when_known",
    "rights_status",
    "pdf_sha256_when_local",
    "content_sha256",
)


class FixedCorpusSelectionError(ValueError):
    """The requested fixed-corpus paper identities are invalid."""


class FixedCorpusIntegrityError(ValueError):
    """Source or derived fixed-corpus artifacts failed closed validation."""


class DerivedCorpusConflictError(FixedCorpusIntegrityError):
    """A deterministic derived path is occupied by incompatible content."""


def _non_empty_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise FixedCorpusIntegrityError(f"{name} must be non-empty text")
    return unicodedata.normalize("NFC", value)


def _portable_text(value: Any, name: str) -> str:
    text = _non_empty_text(value, name)
    path_candidate = text.strip()
    if (
        Path(path_candidate).is_absolute()
        or PurePosixPath(path_candidate).is_absolute()
        or PureWindowsPath(path_candidate).is_absolute()
        or _WINDOWS_ABSOLUTE_RE.match(path_candidate)
        or path_candidate.casefold().startswith("file://")
    ):
        raise FixedCorpusIntegrityError(f"{name} must not contain an absolute local path")
    return text


def _plain_year(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise FixedCorpusIntegrityError(f"{name} must be a positive integer")
    return value


def _validate_portable_value(value: Any, location: str = "$") -> None:
    if value is None or isinstance(value, bool | int):
        return
    if isinstance(value, float):
        raise FixedCorpusIntegrityError(f"floating-point portable metadata at {location}")
    if isinstance(value, str):
        _portable_text(value, location)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise FixedCorpusIntegrityError(f"portable metadata key at {location} is invalid")
            if key.casefold() in _FORBIDDEN_PORTABLE_KEYS:
                raise FixedCorpusIntegrityError(
                    f"runtime or secret metadata is forbidden at {location}.{key}"
                )
            _validate_portable_value(item, f"{location}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_portable_value(item, f"{location}[{index}]")
        return
    raise FixedCorpusIntegrityError(
        f"unsupported portable metadata value at {location}: {type(value).__name__}"
    )


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    normalized: set[str] = set()
    for key, item in pairs:
        normalized_key = unicodedata.normalize("NFC", key)
        if normalized_key in normalized:
            raise FixedCorpusIntegrityError(f"duplicate JSON object key: {key!r}")
        normalized.add(normalized_key)
        value[key] = item
    return value


def _reject_json_constant(value: str) -> None:
    raise FixedCorpusIntegrityError(f"non-finite JSON number is forbidden: {value}")


def _read_chunks(path: Path) -> list[dict[str, Any]]:
    if path.is_symlink() or not path.is_file():
        raise FixedCorpusIntegrityError("source chunks path must be a regular local file")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except FixedCorpusIntegrityError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FixedCorpusIntegrityError("source chunks could not be loaded safely") from exc
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise FixedCorpusIntegrityError("source chunks must be a JSON array of objects")
    return copy.deepcopy(value)


def _load_validated_source(
    manifest_path: str | Path,
    chunks_path: str | Path,
) -> tuple[CorpusManifest, list[dict[str, Any]]]:
    resolved_manifest_path = Path(manifest_path)
    resolved_chunks_path = Path(chunks_path)
    if resolved_manifest_path.is_symlink() or not resolved_manifest_path.is_file():
        raise FixedCorpusIntegrityError("source manifest path must be a regular local file")
    try:
        manifest = load_corpus_manifest(resolved_manifest_path)
    except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise FixedCorpusIntegrityError("source corpus manifest is invalid") from exc
    chunks = _read_chunks(resolved_chunks_path)
    try:
        validate_corpus_manifest(manifest, chunks)
    except (TypeError, ValueError) as exc:
        raise FixedCorpusIntegrityError(
            "source manifest and complete chunk set failed validation"
        ) from exc
    return CorpusManifest.from_dict(manifest.to_dict()), copy.deepcopy(chunks)


@dataclass(frozen=True, slots=True)
class FixedCorpusCatalogPaper:
    """Portable paper metadata exposed for fixed-corpus selection."""

    paper_id: str
    source_version: str
    title: str
    authors: tuple[str, ...]
    year: int
    source: str
    acquisition_url: str
    license_when_known: str | None
    rights_status: str

    def __post_init__(self) -> None:
        for name in (
            "paper_id",
            "source_version",
            "title",
            "source",
            "acquisition_url",
            "rights_status",
        ):
            original = getattr(self, name)
            normalized = _portable_text(original, name)
            if name in {"paper_id", "source_version"} and original != normalized.strip():
                raise FixedCorpusIntegrityError(f"{name} must already be canonical")
            object.__setattr__(self, name, normalized)
        authors = tuple(
            _portable_text(author, f"authors[{index}]") for index, author in enumerate(self.authors)
        )
        if not authors:
            raise FixedCorpusIntegrityError("catalog paper authors must be non-empty")
        object.__setattr__(self, "authors", authors)
        object.__setattr__(self, "year", _plain_year(self.year, "year"))
        if self.license_when_known is not None:
            object.__setattr__(
                self,
                "license_when_known",
                _portable_text(self.license_when_known, "license_when_known"),
            )

    @property
    def identity(self) -> SelectedPaperIdentity:
        return SelectedPaperIdentity.create(
            paper_id=self.paper_id,
            source_version=self.source_version,
        )

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "paper_id": self.paper_id,
            "source_version": self.source_version,
            "title": self.title,
            "authors": list(self.authors),
            "year": self.year,
            "source": self.source,
            "acquisition_url": self.acquisition_url,
            "license_when_known": self.license_when_known,
            "rights_status": self.rights_status,
        }


@dataclass(frozen=True, slots=True)
class FixedCorpusCatalog:
    """Immutable portable catalog backed by one validated local corpus."""

    schema_version: int
    catalog_id: str
    source_corpus_id: str
    papers: tuple[FixedCorpusCatalogPaper, ...]

    SCHEMA_VERSION: ClassVar[int] = FIXED_CORPUS_CATALOG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise FixedCorpusIntegrityError("unsupported fixed-corpus catalog schema")
        papers = tuple(self.papers)
        if not papers or any(not isinstance(paper, FixedCorpusCatalogPaper) for paper in papers):
            raise FixedCorpusIntegrityError("catalog papers must be typed and non-empty")
        expected_order = tuple(
            sorted(papers, key=lambda paper: (paper.paper_id, paper.source_version))
        )
        if papers != expected_order:
            raise FixedCorpusIntegrityError("catalog papers must use canonical identity order")
        identities = [(paper.paper_id, paper.source_version) for paper in papers]
        if len(identities) != len(set(identities)) or len({item[0] for item in identities}) != len(
            identities
        ):
            raise FixedCorpusIntegrityError("catalog contains duplicate canonical paper identities")
        if self.catalog_id != identity_digest(self.identity_fields()):
            raise FixedCorpusIntegrityError("catalog_id does not match catalog identity")
        _validate_portable_value(self.to_dict())

    def identity_fields(self) -> dict[str, JSONValue]:
        return {
            "identity_type": "fixed_corpus_catalog",
            "identity_version": IDENTITY_VERSION,
            "schema_version": self.schema_version,
            "source_corpus_id": self.source_corpus_id,
            "papers": [paper.to_dict() for paper in self.papers],
        }

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "catalog_id": self.catalog_id,
            "source_corpus_id": self.source_corpus_id,
            "papers": [paper.to_dict() for paper in self.papers],
        }


def _catalog_from_validated(manifest: CorpusManifest) -> FixedCorpusCatalog:
    papers = tuple(
        sorted(
            (
                FixedCorpusCatalogPaper(
                    paper_id=str(paper["paper_id"]),
                    source_version=str(paper["source_version"]),
                    title=str(paper["title"]),
                    authors=tuple(paper["authors"]),
                    year=paper["year"],
                    source=str(paper["source"]),
                    acquisition_url=str(paper["acquisition_url"]),
                    license_when_known=paper["license_when_known"],
                    rights_status=str(paper["rights_status"]),
                )
                for paper in manifest.papers
            ),
            key=lambda paper: (paper.paper_id, paper.source_version),
        )
    )
    identity: dict[str, JSONValue] = {
        "identity_type": "fixed_corpus_catalog",
        "identity_version": IDENTITY_VERSION,
        "schema_version": FIXED_CORPUS_CATALOG_SCHEMA_VERSION,
        "source_corpus_id": manifest.corpus_id,
        "papers": [paper.to_dict() for paper in papers],
    }
    return FixedCorpusCatalog(
        schema_version=FIXED_CORPUS_CATALOG_SCHEMA_VERSION,
        catalog_id=identity_digest(identity),
        source_corpus_id=manifest.corpus_id,
        papers=papers,
    )


def load_fixed_corpus_catalog(
    manifest_path: str | Path,
    chunks_path: str | Path,
) -> FixedCorpusCatalog:
    """Load a catalog only after validating the complete manifest/chunk authority."""
    manifest, _chunks = _load_validated_source(manifest_path, chunks_path)
    return _catalog_from_validated(manifest)


@dataclass(frozen=True, slots=True)
class FixedCorpusSelection:
    """Canonical exact paper selection for one validated fixed corpus."""

    schema_version: int
    selection_id: str
    source_corpus_id: str
    selected_papers: tuple[SelectedPaperIdentity, ...]

    SCHEMA_VERSION: ClassVar[int] = FIXED_CORPUS_SELECTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise FixedCorpusSelectionError("unsupported fixed-corpus selection schema")
        papers = tuple(self.selected_papers)
        if len(papers) < 2:
            raise FixedCorpusSelectionError("at least two papers must be selected")
        if any(not isinstance(paper, SelectedPaperIdentity) for paper in papers):
            raise FixedCorpusSelectionError("selection requires typed paper identities")
        canonical = tuple(sorted(papers, key=lambda paper: (paper.paper_id, paper.source_version)))
        if papers != canonical:
            raise FixedCorpusSelectionError("selected papers must use canonical identity order")
        if len({paper.paper_id for paper in papers}) != len(papers):
            raise FixedCorpusSelectionError("selected paper IDs must be unique")
        if self.selection_id != identity_digest(self.identity_fields()):
            raise FixedCorpusSelectionError("selection_id does not match selection identity")

    @property
    def papers(self) -> tuple[SelectedPaperIdentity, ...]:
        return self.selected_papers

    def identity_fields(self) -> dict[str, JSONValue]:
        return {
            "identity_type": "fixed_corpus_selection",
            "identity_version": IDENTITY_VERSION,
            "schema_version": self.schema_version,
            "source_corpus_id": self.source_corpus_id,
            "selected_papers": [paper.to_dict() for paper in self.selected_papers],
        }

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "selection_id": self.selection_id,
            "source_corpus_id": self.source_corpus_id,
            "selected_papers": [paper.to_dict() for paper in self.selected_papers],
        }


def select_fixed_corpus_papers(
    catalog: FixedCorpusCatalog,
    selected_papers: Sequence[SelectedPaperIdentity],
) -> FixedCorpusSelection:
    """Validate exact IDs/versions and normalize caller order canonically."""
    if not isinstance(catalog, FixedCorpusCatalog):
        raise TypeError("catalog must be a FixedCorpusCatalog")
    supplied = tuple(selected_papers)
    if len(supplied) < 2:
        raise FixedCorpusSelectionError("at least two papers must be selected")
    if len(supplied) > len(catalog.papers):
        raise FixedCorpusSelectionError("selection exceeds the validated catalog size")
    if any(not isinstance(paper, SelectedPaperIdentity) for paper in supplied):
        raise FixedCorpusSelectionError("selection requires typed paper identities")
    if len({paper.paper_id for paper in supplied}) != len(supplied):
        raise FixedCorpusSelectionError("selected paper IDs must be unique")
    registry = {paper.paper_id: paper for paper in catalog.papers}
    for paper in supplied:
        catalog_paper = registry.get(paper.paper_id)
        if catalog_paper is None:
            raise FixedCorpusSelectionError(f"unknown selected paper_id: {paper.paper_id}")
        if paper.source_version != catalog_paper.source_version:
            raise FixedCorpusSelectionError(
                f"source version mismatch for selected paper_id: {paper.paper_id}"
            )
    canonical = tuple(sorted(supplied, key=lambda paper: (paper.paper_id, paper.source_version)))
    identity: dict[str, JSONValue] = {
        "identity_type": "fixed_corpus_selection",
        "identity_version": IDENTITY_VERSION,
        "schema_version": FIXED_CORPUS_SELECTION_SCHEMA_VERSION,
        "source_corpus_id": catalog.source_corpus_id,
        "selected_papers": [paper.to_dict() for paper in canonical],
    }
    return FixedCorpusSelection(
        schema_version=FIXED_CORPUS_SELECTION_SCHEMA_VERSION,
        selection_id=identity_digest(identity),
        source_corpus_id=catalog.source_corpus_id,
        selected_papers=canonical,
    )


@dataclass(frozen=True, slots=True)
class SelectedSubcorpus:
    """Pure deterministic selected manifest and detached selected chunk records."""

    selection: FixedCorpusSelection
    manifest: CorpusManifest
    _chunks: tuple[dict[str, Any], ...] = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.selection, FixedCorpusSelection):
            raise TypeError("selection must be a FixedCorpusSelection")
        if not isinstance(self.manifest, CorpusManifest):
            raise TypeError("manifest must be a CorpusManifest")
        manifest = CorpusManifest.from_dict(self.manifest.to_dict())
        chunks = copy.deepcopy(list(self._chunks))
        try:
            validate_corpus_manifest(manifest, chunks)
        except (TypeError, ValueError) as exc:
            raise FixedCorpusIntegrityError("derived selected subcorpus is invalid") from exc
        manifest_identities = tuple(
            sorted(
                (
                    SelectedPaperIdentity.create(
                        paper_id=str(paper["paper_id"]),
                        source_version=str(paper["source_version"]),
                    )
                    for paper in manifest.papers
                ),
                key=lambda paper: (paper.paper_id, paper.source_version),
            )
        )
        if manifest_identities != self.selection.selected_papers:
            raise FixedCorpusIntegrityError("derived manifest changed the exact paper selection")
        object.__setattr__(self, "manifest", manifest)
        object.__setattr__(self, "_chunks", tuple(chunks))

    @property
    def chunks(self) -> tuple[dict[str, Any], ...]:
        return tuple(copy.deepcopy(self._chunks))

    def manifest_bytes(self) -> bytes:
        return (self.manifest.to_json() + "\n").encode("utf-8")

    def chunks_bytes(self) -> bytes:
        return (
            json.dumps(
                list(self._chunks),
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "corpus_id": self.manifest.corpus_id,
            "selection": self.selection.to_dict(),
            "paper_count": len(self.manifest.papers),
            "chunk_count": len(self._chunks),
            "manifest": self.manifest.to_dict(),
        }


def _paper_aliases(manifest: CorpusManifest) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for paper in manifest.papers:
        paper_id = str(paper["paper_id"])
        source_version = str(paper["source_version"])
        for alias in {paper_id, f"{paper_id}{source_version}"}:
            owner = aliases.get(alias)
            if owner is not None and owner != paper_id:
                raise FixedCorpusIntegrityError(f"ambiguous canonical paper alias: {alias}")
            aliases[alias] = paper_id
    return aliases


def derive_selected_subcorpus(
    source_manifest: CorpusManifest,
    source_chunks: Sequence[dict[str, Any]],
    selection: FixedCorpusSelection,
) -> SelectedSubcorpus:
    """Derive a selected subcorpus without mutating caller-owned values or files."""
    if not isinstance(source_manifest, CorpusManifest):
        raise TypeError("source_manifest must be a CorpusManifest")
    if not isinstance(selection, FixedCorpusSelection):
        raise TypeError("selection must be a FixedCorpusSelection")
    chunks = copy.deepcopy(list(source_chunks))
    try:
        validate_corpus_manifest(source_manifest, chunks)
    except (TypeError, ValueError) as exc:
        raise FixedCorpusIntegrityError("source manifest/chunk state is invalid") from exc
    catalog = _catalog_from_validated(source_manifest)
    if selection.source_corpus_id != source_manifest.corpus_id:
        raise FixedCorpusSelectionError("selection belongs to a different source corpus")
    if select_fixed_corpus_papers(catalog, selection.selected_papers) != selection:
        raise FixedCorpusSelectionError("selection does not match the validated source catalog")

    selected_ids = {paper.paper_id for paper in selection.selected_papers}
    selected_manifest_papers = sorted(
        (
            {key: copy.deepcopy(paper[key]) for key in _DERIVED_PAPER_FIELDS}
            for paper in source_manifest.papers
            if paper["paper_id"] in selected_ids
        ),
        key=lambda paper: (str(paper["paper_id"]), str(paper["source_version"])),
    )
    if {str(paper["paper_id"]) for paper in selected_manifest_papers} != selected_ids:
        raise FixedCorpusIntegrityError("selected manifest paper set is incomplete")

    aliases = _paper_aliases(source_manifest)
    selected_chunks: list[dict[str, Any]] = []
    present_ids: set[str] = set()
    for chunk in chunks:
        paper_alias = chunk.get("paper_id")
        canonical_paper_id = aliases.get(str(paper_alias))
        if canonical_paper_id is None:
            raise FixedCorpusIntegrityError("source chunk references an unknown paper")
        if canonical_paper_id in selected_ids:
            selected_chunks.append(copy.deepcopy(chunk))
            present_ids.add(canonical_paper_id)
    if present_ids != selected_ids:
        missing = sorted(selected_ids - present_ids)
        raise FixedCorpusIntegrityError(f"selected papers have no validated chunks: {missing}")
    selected_chunks.sort(key=lambda chunk: str(chunk["chunk_id"]))

    redistribution_policy = source_manifest.extensions.get("redistribution_policy")
    if not isinstance(redistribution_policy, str) or not redistribution_policy.strip():
        raise FixedCorpusIntegrityError("source redistribution policy is unavailable")
    _validate_portable_value(
        {
            "papers": selected_manifest_papers,
            "parser": source_manifest.parser,
            "chunking": source_manifest.chunking,
            "redistribution_policy": redistribution_policy,
        }
    )
    derived = build_corpus_manifest(
        name="Selected fixed-corpus subset",
        created_at=source_manifest.created_at,
        papers=selected_manifest_papers,
        parser=copy.deepcopy(source_manifest.parser),
        chunking=copy.deepcopy(source_manifest.chunking),
        chunks=selected_chunks,
        redistribution_policy=redistribution_policy,
    )
    extensions: dict[str, JSONValue] = {
        **derived.extensions,
        "selected_subcorpus": {
            "schema_version": SELECTED_SUBCORPUS_EXTENSION_SCHEMA_VERSION,
            "parent_corpus_id": source_manifest.corpus_id,
            "selection_id": selection.selection_id,
            "selected_papers": [paper.to_dict() for paper in selection.selected_papers],
        },
    }
    _validate_portable_value(extensions)
    derived = CorpusManifest(
        schema_version=derived.schema_version,
        corpus_id=derived.corpus_id,
        name=derived.name,
        created_at=derived.created_at,
        papers=derived.papers,
        parser=derived.parser,
        chunking=derived.chunking,
        chunks_digest=derived.chunks_digest,
        extensions=extensions,
    )
    try:
        validate_corpus_manifest(derived, selected_chunks)
    except (TypeError, ValueError) as exc:
        raise FixedCorpusIntegrityError("derived manifest failed validation") from exc
    return SelectedSubcorpus(selection=selection, manifest=derived, _chunks=tuple(selected_chunks))


@dataclass(frozen=True, slots=True)
class PreparedSelectedSubcorpus:
    """Runtime paths for one validated finalized selected subcorpus."""

    selected: SelectedSubcorpus
    workspace_dir: Path = field(repr=False, compare=False)
    chunks_path: Path = field(repr=False, compare=False)
    index_root: Path = field(repr=False, compare=False)
    reused: bool = False

    @property
    def manifest(self) -> CorpusManifest:
        return self.selected.manifest

    @property
    def chunks(self) -> tuple[dict[str, Any], ...]:
        return self.selected.chunks

    @property
    def selection(self) -> FixedCorpusSelection:
        return self.selected.selection

    def to_dict(self) -> dict[str, JSONValue]:
        return {**self.selected.to_dict(), "reused": self.reused}


def _ensure_directory(path: Path, name: str) -> None:
    if path.exists():
        if path.is_symlink() or not path.is_dir():
            raise FixedCorpusIntegrityError(f"{name} must be a non-symlink directory")
        return
    path.mkdir(parents=False)


def _atomic_write_bytes(path: Path, value: bytes) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(value)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _safe_cleanup(staging: Path, staging_root: Path) -> None:
    if not staging.exists():
        return
    resolved = staging.resolve()
    resolved_root = staging_root.resolve()
    if resolved.parent != resolved_root or not resolved.name.startswith(".select-"):
        raise RuntimeError("refusing to remove a non-owned selected-subcorpus staging path")
    shutil.rmtree(resolved)


def _load_finalized(
    path: Path,
    expected: SelectedSubcorpus,
    *,
    require_identity_name: bool,
) -> SelectedSubcorpus:
    if path.is_symlink() or not path.is_dir():
        raise DerivedCorpusConflictError("derived corpus workspace is not a regular directory")
    children = tuple(path.iterdir())
    if any(child.is_symlink() for child in children):
        raise DerivedCorpusConflictError("derived corpus workspace contains an unexpected symlink")
    if {child.name for child in children} != {MANIFEST_FILE, CHUNKS_FILE}:
        raise DerivedCorpusConflictError("derived corpus workspace has unexpected contents")
    manifest_path = path / MANIFEST_FILE
    chunks_path = path / CHUNKS_FILE
    try:
        manifest = load_corpus_manifest(manifest_path)
        chunks = _read_chunks(chunks_path)
        validate_corpus_manifest(manifest, chunks)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise DerivedCorpusConflictError("derived corpus workspace failed validation") from exc
    if require_identity_name and path.name != manifest.corpus_id:
        raise DerivedCorpusConflictError("derived workspace name does not match corpus identity")
    if manifest != expected.manifest or chunks != list(expected.chunks):
        raise DerivedCorpusConflictError("derived workspace differs from expected portable content")
    try:
        if manifest_path.read_bytes() != expected.manifest_bytes():
            raise DerivedCorpusConflictError("derived manifest bytes are not canonical")
        if chunks_path.read_bytes() != expected.chunks_bytes():
            raise DerivedCorpusConflictError("derived chunk bytes are not canonical")
    except OSError as exc:
        raise DerivedCorpusConflictError("derived workspace bytes could not be verified") from exc
    return SelectedSubcorpus(
        selection=expected.selection,
        manifest=manifest,
        _chunks=tuple(chunks),
    )


def persist_selected_subcorpus(
    selected: SelectedSubcorpus,
    workspace_root: str | Path,
) -> PreparedSelectedSubcorpus:
    """Atomically finalize or strictly reuse one deterministic selected subcorpus."""
    if not isinstance(selected, SelectedSubcorpus):
        raise TypeError("selected must be a SelectedSubcorpus")
    root = Path(workspace_root)
    if root.exists():
        if root.is_symlink() or not root.is_dir():
            raise FixedCorpusIntegrityError("derived workspace root must be a local directory")
    else:
        root.mkdir(parents=True)
    corpora_root = root / CORPORA_DIRECTORY
    staging_root = root / STAGING_DIRECTORY
    indexes_root = root / INDEXES_DIRECTORY
    for path, name in (
        (corpora_root, "derived corpora directory"),
        (staging_root, "derived staging directory"),
    ):
        _ensure_directory(path, name)
    if indexes_root.exists() and (indexes_root.is_symlink() or not indexes_root.is_dir()):
        raise FixedCorpusIntegrityError("derived indexes path is invalid")

    final_path = corpora_root / selected.manifest.corpus_id
    index_root = indexes_root / selected.manifest.corpus_id
    if index_root.exists() and (index_root.is_symlink() or not index_root.is_dir()):
        raise FixedCorpusIntegrityError("selected-subcorpus index root is invalid")
    if final_path.exists() or final_path.is_symlink():
        finalized = _load_finalized(final_path, selected, require_identity_name=True)
        return PreparedSelectedSubcorpus(
            selected=finalized,
            workspace_dir=final_path,
            chunks_path=final_path / CHUNKS_FILE,
            index_root=index_root,
            reused=True,
        )

    staging = Path(
        tempfile.mkdtemp(
            dir=staging_root,
            prefix=f".select-{selected.manifest.corpus_id[:12]}-",
        )
    )
    try:
        _atomic_write_bytes(staging / CHUNKS_FILE, selected.chunks_bytes())
        persist_corpus_manifest(
            selected.manifest,
            staging / MANIFEST_FILE,
            chunks=list(selected.chunks),
        )
        staged = _load_finalized(staging, selected, require_identity_name=False)
        try:
            staging.replace(final_path)
        except FileExistsError:
            finalized = _load_finalized(final_path, selected, require_identity_name=True)
            return PreparedSelectedSubcorpus(
                selected=finalized,
                workspace_dir=final_path,
                chunks_path=final_path / CHUNKS_FILE,
                index_root=index_root,
                reused=True,
            )
        finalized = _load_finalized(final_path, staged, require_identity_name=True)
        return PreparedSelectedSubcorpus(
            selected=finalized,
            workspace_dir=final_path,
            chunks_path=final_path / CHUNKS_FILE,
            index_root=index_root,
            reused=False,
        )
    except DerivedCorpusConflictError:
        raise
    except Exception as exc:
        raise FixedCorpusIntegrityError("selected subcorpus could not be finalized safely") from exc
    finally:
        _safe_cleanup(staging, staging_root)


def prepare_selected_subcorpus(
    *,
    manifest_path: str | Path,
    chunks_path: str | Path,
    selected_papers: Sequence[SelectedPaperIdentity],
    workspace_root: str | Path,
) -> PreparedSelectedSubcorpus:
    """Validate, derive, and persist one exact local selected subcorpus."""
    source_manifest, source_chunks = _load_validated_source(manifest_path, chunks_path)
    catalog = _catalog_from_validated(source_manifest)
    selection = select_fixed_corpus_papers(catalog, selected_papers)
    selected = derive_selected_subcorpus(source_manifest, source_chunks, selection)

    root = Path(workspace_root).resolve()
    source_parents = {
        Path(manifest_path).resolve().parent,
        Path(chunks_path).resolve().parent,
    }
    if any(
        root == source_parent or root.is_relative_to(source_parent)
        for source_parent in source_parents
    ):
        raise FixedCorpusIntegrityError(
            "derived workspace root must not be an original corpus artifact directory or inside one"
        )
    return persist_selected_subcorpus(selected, workspace_root)


@dataclass(frozen=True)
class FixedLocalReviewSourceAdapter:
    """Explicit fixed-local adapter for the accepted unified generation service."""

    manifest_path: Path = field(repr=False, compare=False)
    chunks_path: Path = field(repr=False, compare=False)
    selected_papers: tuple[SelectedPaperIdentity, ...]
    derived_workspace_root: Path = field(repr=False, compare=False)
    existing_analysis_runs: Sequence[AnalysisRun] = field(default=(), repr=False, compare=False)
    persist_analysis_run: Callable[[AnalysisRun], None] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    embedder: Callable[[list[dict[str, Any]]], Any] | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "manifest_path", Path(self.manifest_path))
        object.__setattr__(self, "chunks_path", Path(self.chunks_path))
        object.__setattr__(self, "derived_workspace_root", Path(self.derived_workspace_root))
        papers = tuple(self.selected_papers)
        if len(papers) < 2:
            raise FixedCorpusSelectionError("at least two papers must be selected")
        if any(not isinstance(paper, SelectedPaperIdentity) for paper in papers):
            raise FixedCorpusSelectionError("adapter selection requires typed paper identities")
        if len({paper.paper_id for paper in papers}) != len(papers):
            raise FixedCorpusSelectionError("adapter selected paper IDs must be unique")
        object.__setattr__(
            self,
            "selected_papers",
            tuple(sorted(papers, key=lambda paper: (paper.paper_id, paper.source_version))),
        )
        if self.persist_analysis_run is not None and not callable(self.persist_analysis_run):
            raise TypeError("persist_analysis_run must be callable")
        if self.embedder is not None and not callable(self.embedder):
            raise TypeError("embedder must be callable")

    def prepare(self, request: GenerateReviewRequest) -> PreparedReviewSource:
        """Prepare/reuse selected artifacts without indexing or analysis."""
        if not isinstance(request, GenerateReviewRequest):
            raise TypeError("request must be a GenerateReviewRequest")
        if request.source_mode is not ReviewSourceMode.FIXED_LOCAL:
            raise FixedCorpusSelectionError("fixed-local adapter cannot change source mode")
        if request.selected_papers != self.selected_papers:
            raise FixedCorpusSelectionError(
                "fixed-local request does not match the adapter's exact paper selection"
            )
        prepared = prepare_selected_subcorpus(
            manifest_path=self.manifest_path,
            chunks_path=self.chunks_path,
            selected_papers=self.selected_papers,
            workspace_root=self.derived_workspace_root,
        )
        return PreparedReviewSource(
            source_mode=ReviewSourceMode.FIXED_LOCAL,
            selected_papers=prepared.selection.selected_papers,
            corpus_manifest=prepared.manifest,
            chunks=prepared.chunks,
            chunks_path=prepared.chunks_path,
            index_root=prepared.index_root,
            existing_analysis_runs=tuple(self.existing_analysis_runs),
            persist_analysis_run=self.persist_analysis_run,
            embedder=self.embedder,
            index_created_at=prepared.manifest.created_at,
        )


__all__ = [
    "CHUNKS_FILE",
    "CORPORA_DIRECTORY",
    "DerivedCorpusConflictError",
    "FIXED_CORPUS_CATALOG_SCHEMA_VERSION",
    "FIXED_CORPUS_SELECTION_SCHEMA_VERSION",
    "FixedCorpusCatalog",
    "FixedCorpusCatalogPaper",
    "FixedCorpusIntegrityError",
    "FixedCorpusSelection",
    "FixedCorpusSelectionError",
    "FixedLocalReviewSourceAdapter",
    "INDEXES_DIRECTORY",
    "MANIFEST_FILE",
    "PreparedSelectedSubcorpus",
    "SelectedSubcorpus",
    "derive_selected_subcorpus",
    "load_fixed_corpus_catalog",
    "persist_selected_subcorpus",
    "prepare_selected_subcorpus",
    "select_fixed_corpus_papers",
]
