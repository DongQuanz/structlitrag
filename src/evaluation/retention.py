"""Atomic private retention, inventory, resume, and offline dry-run gates."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, ClassVar, Mapping, Sequence

from src.application.models import IDENTITY_VERSION, AnalysisRun, JSONValue, identity_digest

from .manifest import (
    EvaluationManifest,
    canonical_evaluation_bytes,
    ensure_portable_json,
    load_strict_json_object,
    require_non_empty,
    require_plain_int,
    require_safe_role,
    require_sha256,
)
from .records import (
    DimensionEvidenceRecord,
    UsageRecord,
    canonical_analysis_run_bytes,
    load_canonical_analysis_run,
    validate_analysis_run_manifest,
)

ARTIFACT_INVENTORY_SCHEMA_VERSION = 2
DRY_RUN_RESULT_SCHEMA_VERSION = 1

_SAFE_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,159}$")
_INVENTORY_FIELDS = frozenset(
    {"schema_version", "inventory_id", "manifest_id", "closed", "entries"}
)
_ENTRY_FIELDS = frozenset({"role", "reference", "storage", "size_bytes", "sha256"})
_DRY_RUN_FIELDS = frozenset(
    {
        "schema_version",
        "result_id",
        "manifest_id",
        "execution_mode",
        "provider_usage",
        "operations",
        "manifest_reload_valid",
        "resume_compatible",
        "normative_mismatch_rejected",
        "evidence_records",
        "claim_scope",
    }
)


def _exact_fields(value: Mapping[str, Any], fields: frozenset[str], name: str) -> None:
    missing = fields - set(value)
    unknown = set(value) - fields
    if missing:
        raise ValueError(f"{name} is missing fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"{name} has unknown fields: {sorted(unknown)}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_reference(value: Any, name: str = "artifact reference") -> str:
    text = require_non_empty(value, name, limit=512)
    posix = PurePosixPath(text)
    windows = PureWindowsPath(text)
    if (
        posix.is_absolute()
        or windows.is_absolute()
        or ".." in posix.parts
        or ".." in windows.parts
        or "\\" in text
    ):
        raise ValueError(f"{name} must be a portable relative reference")
    return posix.as_posix()


def _safe_file_name(value: Any) -> str:
    text = require_non_empty(value, "file name", limit=160)
    if _SAFE_FILE_RE.fullmatch(text) is None or text in {".", ".."}:
        raise ValueError("file name must be one portable basename")
    return text


def _entry(value: Any, name: str) -> dict[str, JSONValue]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    _exact_fields(value, _ENTRY_FIELDS, name)
    storage = require_non_empty(value["storage"], f"{name}.storage")
    if storage not in {"retained", "logical"}:
        raise ValueError(f"unsupported artifact storage: {storage!r}")
    reference = _safe_reference(value["reference"], f"{name}.reference")
    if storage == "retained" and "/" in reference:
        raise ValueError("retained inventory references must be direct child files")
    role = require_safe_role(value["role"])
    if (
        role != "dimension_evidence"
        and role.startswith("dimension_evidence")
        or role != "analysis_run"
        and role.startswith("analysis_run")
    ):
        raise ValueError("typed artifact roles must use their exact semantic role")
    return {
        "role": role,
        "reference": reference,
        "storage": storage,
        "size_bytes": require_plain_int(value["size_bytes"], f"{name}.size_bytes"),
        "sha256": require_sha256(value["sha256"], f"{name}.sha256"),
    }


def _inventory_identity(value: Mapping[str, Any]) -> dict[str, JSONValue]:
    return {
        "identity_type": "evaluation_artifact_inventory",
        "identity_version": IDENTITY_VERSION,
        **{key: value[key] for key in sorted(_INVENTORY_FIELDS - {"inventory_id"})},
    }


@dataclass(frozen=True)
class ArtifactInventory:
    """Closed, portable artifact names and content hashes for one manifest."""

    schema_version: int
    inventory_id: str
    manifest_id: str
    closed: bool
    entries: tuple[dict[str, JSONValue], ...]

    SCHEMA_VERSION: ClassVar[int] = ARTIFACT_INVENTORY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError(f"inventory schema_version must be {self.SCHEMA_VERSION}")
        object.__setattr__(self, "manifest_id", require_sha256(self.manifest_id, "manifest_id"))
        if not isinstance(self.closed, bool):
            raise ValueError("inventory closed must be a boolean")
        entries = tuple(
            sorted(
                (_entry(item, f"entries[{index}]") for index, item in enumerate(self.entries)),
                key=lambda item: (str(item["role"]), str(item["reference"])),
            )
        )
        references = [str(item["reference"]) for item in entries]
        if len(references) != len(set(references)):
            raise ValueError("duplicate inventory references are forbidden")
        object.__setattr__(self, "entries", entries)
        if self.inventory_id != identity_digest(_inventory_identity(self.to_dict())):
            raise ValueError("inventory_id does not match the artifact inventory")
        ensure_portable_json(self.to_dict(), "ArtifactInventory")

    @classmethod
    def create(
        cls,
        *,
        manifest: EvaluationManifest,
        entries: Sequence[Mapping[str, Any]],
        closed: bool = True,
    ) -> ArtifactInventory:
        normalized_entries = sorted(
            (_entry(item, f"entries[{index}]") for index, item in enumerate(entries)),
            key=lambda item: (str(item["role"]), str(item["reference"])),
        )
        roles = {str(item["role"]) for item in normalized_entries}
        expected_roles = set(manifest.expected_artifact_roles)
        if roles != expected_roles:
            raise ValueError("inventory roles do not exactly match the evaluation manifest")
        value: dict[str, Any] = {
            "schema_version": cls.SCHEMA_VERSION,
            "inventory_id": "0" * 64,
            "manifest_id": manifest.manifest_id,
            "closed": closed,
            "entries": normalized_entries,
        }
        value["inventory_id"] = identity_digest(_inventory_identity(value))
        return cls.from_dict(value)

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "inventory_id": self.inventory_id,
            "manifest_id": self.manifest_id,
            "closed": self.closed,
            "entries": [dict(item) for item in self.entries],
        }

    def canonical_bytes(self) -> bytes:
        return canonical_evaluation_bytes(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ArtifactInventory:
        _exact_fields(value, _INVENTORY_FIELDS, "ArtifactInventory")
        if not isinstance(value["entries"], list | tuple):
            raise ValueError("inventory entries must be a list")
        return cls(
            schema_version=value["schema_version"],
            inventory_id=value["inventory_id"],
            manifest_id=value["manifest_id"],
            closed=value["closed"],
            entries=tuple(value["entries"]),
        )

    @classmethod
    def from_json(cls, data: bytes | str) -> ArtifactInventory:
        value = load_strict_json_object(data)
        inventory = cls.from_dict(value)
        supplied = data.encode("utf-8") if isinstance(data, str) else data
        if inventory.canonical_bytes() != supplied:
            raise ValueError("artifact inventory must use canonical JSON bytes")
        return inventory


class RetentionStore:
    """An explicit, UI-neutral, immutable JSON retention boundary."""

    def __init__(self, output_root: str | os.PathLike[str]) -> None:
        if not isinstance(output_root, str | os.PathLike):
            raise TypeError("output_root must be explicitly supplied")
        root = Path(output_root)
        if not root.is_absolute():
            raise ValueError("retention output root must be an explicit absolute path")
        for component in (root, *root.parents):
            if component.exists() and component.is_symlink():
                raise ValueError("retention output path must not traverse a symlink")
        existing_parent = root
        while not existing_parent.exists():
            if existing_parent.parent == existing_parent:
                break
            existing_parent = existing_parent.parent
        if existing_parent.is_symlink():
            raise ValueError("retention output parent must not be a symlink")
        root.mkdir(parents=True, exist_ok=True)
        if root.is_symlink() or not root.is_dir():
            raise ValueError("retention output root must be a real directory")
        self._root = root

    @property
    def root(self) -> Path:
        return self._root

    def _target(self, file_name: str) -> Path:
        safe_name = _safe_file_name(file_name)
        target = self._root / safe_name
        if target.is_symlink():
            raise ValueError("retention targets must not be symlinks")
        return target

    def write_bytes(self, file_name: str, data: bytes) -> Path:
        """Write immutable bytes atomically, allowing only exact idempotent repeats."""
        if not isinstance(data, bytes):
            raise TypeError("retained content must be bytes")
        target = self._target(file_name)
        if target.exists():
            if not target.is_file():
                raise ValueError("retention target must be a regular file")
            if target.read_bytes() == data:
                return target
            raise FileExistsError("retained identity already exists with different content")
        descriptor, temporary_name = tempfile.mkstemp(
            dir=self._root,
            prefix=f".{target.name}.",
            suffix=".tmp",
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            if target.exists() or target.is_symlink():
                raise FileExistsError("retention target appeared during atomic write")
            os.replace(temporary, target)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return target

    def write_manifest(
        self,
        manifest: EvaluationManifest,
        *,
        file_name: str = "evaluation_manifest.json",
    ) -> Path:
        path = self.write_bytes(file_name, manifest.canonical_bytes())
        loaded = EvaluationManifest.from_json(path.read_bytes())
        if loaded != manifest:
            raise ValueError("retained manifest failed strict reload validation")
        return path

    def write_analysis_run(
        self,
        run: AnalysisRun,
        *,
        file_name: str | None = None,
    ) -> Path:
        """Atomically retain one canonical authoritative AnalysisRun artifact."""
        if not isinstance(run, AnalysisRun):
            raise TypeError("run must be an AnalysisRun")
        name = file_name or f"analysis_run_{run.request.dimension.casefold()}.json"
        path = self.write_bytes(name, canonical_analysis_run_bytes(run))
        loaded = load_canonical_analysis_run(path.read_bytes())
        if loaded != run:
            raise ValueError("retained analysis run failed strict reload validation")
        return path

    def write_dimension_record(
        self,
        record: DimensionEvidenceRecord,
        *,
        manifest: EvaluationManifest,
        file_name: str | None = None,
    ) -> Path:
        record.validate_manifest(manifest)
        run_path = self._target(record.analysis_run_reference)
        if not run_path.is_file():
            raise FileNotFoundError("dimension evidence requires its retained analysis run")
        run = load_canonical_analysis_run(run_path.read_bytes())
        record.validate_analysis_run(
            run,
            manifest=manifest,
            reference=run_path.name,
        )
        name = file_name or f"dimension_{record.dimension.casefold()}.json"
        path = self.write_bytes(name, record.canonical_bytes())
        loaded = DimensionEvidenceRecord.from_json(path.read_bytes())
        loaded.validate_manifest(manifest)
        loaded.validate_analysis_run(
            run,
            manifest=manifest,
            reference=run_path.name,
        )
        if loaded != record:
            raise ValueError("retained dimension record failed strict reload validation")
        return path

    def write_inventory(
        self,
        inventory: ArtifactInventory,
        *,
        file_name: str = "artifact_inventory.json",
    ) -> Path:
        path = self.write_bytes(file_name, inventory.canonical_bytes())
        loaded = ArtifactInventory.from_json(path.read_bytes())
        if loaded != inventory:
            raise ValueError("retained inventory failed strict reload validation")
        return path

    def validate_inventory(
        self,
        inventory: ArtifactInventory,
        *,
        inventory_file_name: str = "artifact_inventory.json",
        manifest: EvaluationManifest | None = None,
    ) -> None:
        typed_roles = {"analysis_run", "dimension_evidence"}
        if manifest is not None:
            if inventory.manifest_id != manifest.manifest_id:
                raise ValueError("inventory manifest_id does not match evaluation manifest")
            roles = {str(item["role"]) for item in inventory.entries}
            if roles != set(manifest.expected_artifact_roles):
                raise ValueError("inventory roles disagree with evaluation manifest")
            if manifest.execution_mode == "dry_run" and roles.intersection(typed_roles):
                raise ValueError("manifest-only dry run cannot claim executed dimension artifacts")
            if manifest.execution_mode == "benchmark" and not typed_roles.issubset(roles):
                raise ValueError("benchmark inventory requires run and dimension evidence roles")
        elif any(str(item["role"]) in typed_roles for item in inventory.entries):
            raise ValueError("typed retained artifacts require an evaluation manifest")
        retained_names: set[str] = set()
        runs_by_reference: dict[str, AnalysisRun] = {}
        records_by_dimension: dict[str, DimensionEvidenceRecord] = {}
        for item in inventory.entries:
            role = str(item["role"])
            if role in typed_roles and item["storage"] != "retained":
                raise ValueError(f"{role} inventory entries must be retained artifacts")
            if item["storage"] != "retained":
                continue
            reference = str(item["reference"])
            retained_names.add(reference)
            target = self._target(reference)
            if not target.is_file():
                raise FileNotFoundError(f"missing retained artifact: {reference}")
            data = target.read_bytes()
            if len(data) != item["size_bytes"] or _sha256_bytes(data) != item["sha256"]:
                raise ValueError(f"retained artifact hash mismatch: {reference}")
            if role == "analysis_run":
                run = load_canonical_analysis_run(data)
                assert manifest is not None
                validate_analysis_run_manifest(run, manifest)
                if reference in runs_by_reference:
                    raise ValueError("duplicate authoritative analysis run reference")
                runs_by_reference[reference] = run
            elif role == "dimension_evidence":
                record = DimensionEvidenceRecord.from_json(data)
                assert manifest is not None
                record.validate_manifest(manifest)
                if record.dimension in records_by_dimension:
                    raise ValueError("duplicate dimension evidence record")
                records_by_dimension[record.dimension] = record
        if manifest is not None and manifest.execution_mode == "benchmark":
            selected_dimensions = set(manifest.dimensions)
            observed_dimensions = set(records_by_dimension)
            if observed_dimensions != selected_dimensions:
                missing = sorted(selected_dimensions - observed_dimensions)
                extra = sorted(observed_dimensions - selected_dimensions)
                raise ValueError(
                    f"dimension evidence coverage mismatch: missing={missing}, extra={extra}"
                )
            used_run_references: set[str] = set()
            for dimension in manifest.dimensions:
                record = records_by_dimension[dimension]
                run = runs_by_reference.get(record.analysis_run_reference)
                if run is None:
                    raise ValueError("dimension evidence has no matching analysis run artifact")
                record.validate_analysis_run(
                    run,
                    manifest=manifest,
                    reference=record.analysis_run_reference,
                )
                if record.analysis_run_reference in used_run_references:
                    raise ValueError("analysis run artifact is bound to multiple dimensions")
                used_run_references.add(record.analysis_run_reference)
            unused_runs = set(runs_by_reference) - used_run_references
            if unused_runs:
                raise ValueError("analysis run artifact has no matching dimension evidence")
        if inventory.closed:
            allowed = retained_names | {_safe_file_name(inventory_file_name)}
            observed = {
                item.name
                for item in self._root.iterdir()
                if item.is_file() and not item.name.startswith(".")
            }
            unexpected_files = observed - allowed
            if unexpected_files:
                raise ValueError(
                    f"closed inventory contains unexpected files: {sorted(unexpected_files)}"
                )


_RESUME_FIELDS = (
    "schema_version",
    "software_commit",
    "source_mode",
    "selected_papers",
    "corpus",
    "index",
    "dimensions",
    "policy_versions",
    "models",
    "prompt_hashes",
    "client_policy",
    "environment",
    "pricing_policy_id",
    "resume_policy_version",
)


def validate_resume_compatibility(
    retained: EvaluationManifest,
    candidate: EvaluationManifest,
    *,
    inventory: ArtifactInventory | None = None,
    store: RetentionStore | None = None,
    inventory_file_name: str = "artifact_inventory.json",
) -> None:
    """Fail closed on the first normative mismatch or retained hash failure."""
    retained_value = retained.to_dict()
    candidate_value = candidate.to_dict()
    for field_name in _RESUME_FIELDS:
        if retained_value[field_name] != candidate_value[field_name]:
            raise ValueError(f"resume_incompatible:{field_name}")
    if retained.manifest_id != candidate.manifest_id:
        raise ValueError("resume_incompatible:manifest_id")
    if inventory is not None:
        if store is None:
            raise ValueError("resume inventory validation requires its retention store")
        store.validate_inventory(
            inventory,
            inventory_file_name=inventory_file_name,
            manifest=retained,
        )


def _dry_run_result_identity(value: Mapping[str, Any]) -> dict[str, JSONValue]:
    return {
        "identity_type": "evaluation_dry_run_result",
        "identity_version": IDENTITY_VERSION,
        **{key: value[key] for key in sorted(_DRY_RUN_FIELDS - {"result_id"})},
    }


def _validate_dry_run_result(value: Mapping[str, Any]) -> dict[str, JSONValue]:
    _exact_fields(value, _DRY_RUN_FIELDS, "DryRunResult")
    if value["schema_version"] != DRY_RUN_RESULT_SCHEMA_VERSION:
        raise ValueError(f"dry-run schema_version must be {DRY_RUN_RESULT_SCHEMA_VERSION}")
    if value["execution_mode"] != "dry_run":
        raise ValueError("dry-run result execution_mode must be dry_run")
    if not isinstance(value["provider_usage"], Mapping):
        raise ValueError("dry-run provider_usage must be an object")
    usage = UsageRecord.from_dict(value["provider_usage"])
    if usage.status != "not_executed":
        raise ValueError("dry-run provider usage must be not_executed")
    operations = value["operations"]
    expected_operations = {
        "network",
        "provider",
        "model",
        "download",
        "embedding",
        "index_build",
    }
    if not isinstance(operations, Mapping) or set(operations) != expected_operations:
        raise ValueError("dry-run operation proof fields are invalid")
    if any(item is not False for item in operations.values()):
        raise ValueError("dry-run operation proof must contain only false values")
    for field_name in (
        "manifest_reload_valid",
        "resume_compatible",
        "normative_mismatch_rejected",
    ):
        if value[field_name] is not True:
            raise ValueError(f"dry-run {field_name} must be true")
    if value["evidence_records"] != []:
        raise ValueError("manifest-only dry run must not claim dimension executions")
    if value["claim_scope"] != "evidence_infrastructure_only":
        raise ValueError("dry-run result must not make a benchmark or quality claim")
    safe = ensure_portable_json(dict(value), "DryRunResult")
    assert isinstance(safe, dict)
    if value["result_id"] != identity_digest(_dry_run_result_identity(safe)):
        raise ValueError("result_id does not match the dry-run result")
    return safe


def load_dry_run_result(data: bytes | str) -> dict[str, JSONValue]:
    value = load_strict_json_object(data)
    result = _validate_dry_run_result(value)
    supplied = data.encode("utf-8") if isinstance(data, str) else data
    if canonical_evaluation_bytes(result) != supplied:
        raise ValueError("dry-run result must use canonical JSON bytes")
    return result


def run_dry_run(
    *,
    manifest: EvaluationManifest,
    output_root: str | os.PathLike[str],
) -> dict[str, JSONValue]:
    """Run the deterministic manifest-only gate without operational boundaries."""
    if manifest.execution_mode != "dry_run":
        raise ValueError("dry-run gate requires a dry_run evaluation manifest")
    store = RetentionStore(output_root)
    manifest_name = "dry_run_manifest.json"
    result_name = "dry_run_result.json"
    inventory_name = "dry_run_inventory.json"
    manifest_path = store.write_manifest(manifest, file_name=manifest_name)
    retained = EvaluationManifest.from_json(manifest_path.read_bytes())
    validate_resume_compatibility(retained, manifest)
    replacement = "0" if manifest.software_commit[-1] != "0" else "1"
    changed = manifest.with_normative_changes(
        software_commit=f"{manifest.software_commit[:-1]}{replacement}"
    )
    mismatch_rejected = False
    try:
        validate_resume_compatibility(retained, changed)
    except ValueError as exc:
        mismatch_rejected = str(exc) == "resume_incompatible:software_commit"
    if not mismatch_rejected:
        raise ValueError("dry-run normative mismatch did not fail closed")
    result: dict[str, Any] = {
        "schema_version": DRY_RUN_RESULT_SCHEMA_VERSION,
        "result_id": "0" * 64,
        "manifest_id": manifest.manifest_id,
        "execution_mode": "dry_run",
        "provider_usage": UsageRecord.not_executed().to_dict(),
        "operations": {
            "network": False,
            "provider": False,
            "model": False,
            "download": False,
            "embedding": False,
            "index_build": False,
        },
        "manifest_reload_valid": True,
        "resume_compatible": True,
        "normative_mismatch_rejected": True,
        "evidence_records": [],
        "claim_scope": "evidence_infrastructure_only",
    }
    result["result_id"] = identity_digest(_dry_run_result_identity(result))
    validated_result = _validate_dry_run_result(result)
    result_path = store.write_bytes(result_name, canonical_evaluation_bytes(validated_result))
    load_dry_run_result(result_path.read_bytes())
    entries = [
        {
            "role": "evaluation_manifest",
            "reference": manifest_name,
            "storage": "retained",
            "size_bytes": manifest_path.stat().st_size,
            "sha256": _sha256_bytes(manifest_path.read_bytes()),
        },
        {
            "role": "dry_run_result",
            "reference": result_name,
            "storage": "retained",
            "size_bytes": result_path.stat().st_size,
            "sha256": _sha256_bytes(result_path.read_bytes()),
        },
    ]
    inventory = ArtifactInventory.create(manifest=manifest, entries=entries, closed=True)
    inventory_path = store.write_inventory(inventory, file_name=inventory_name)
    store.validate_inventory(
        inventory,
        inventory_file_name=inventory_name,
        manifest=manifest,
    )
    validate_resume_compatibility(
        retained,
        manifest,
        inventory=inventory,
        store=store,
        inventory_file_name=inventory_name,
    )
    return {
        **validated_result,
        "artifacts": [
            {
                "role": role,
                "name": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_bytes(path.read_bytes()),
            }
            for role, path in (
                ("evaluation_manifest", manifest_path),
                ("artifact_inventory", inventory_path),
                ("dry_run_result", result_path),
            )
        ],
        "inventory_id": inventory.inventory_id,
    }


__all__ = [
    "ARTIFACT_INVENTORY_SCHEMA_VERSION",
    "DRY_RUN_RESULT_SCHEMA_VERSION",
    "ArtifactInventory",
    "RetentionStore",
    "load_dry_run_result",
    "run_dry_run",
    "validate_resume_compatibility",
]
