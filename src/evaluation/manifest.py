"""Deterministic, privacy-safe identities for retained evaluation evidence."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import re
import sys
import unicodedata
from dataclasses import dataclass
from typing import Any, ClassVar, Mapping, Sequence

from src.application.client_policy import ClientPolicy
from src.application.index_manifest import IndexManifest
from src.application.models import (
    IDENTITY_VERSION,
    CorpusManifest,
    JSONValue,
    canonical_json,
    identity_digest,
)
from src.dimensions import CANONICAL_DIMENSIONS

EVALUATION_MANIFEST_SCHEMA_VERSION = 1
ENVIRONMENT_FINGERPRINT_SCHEMA_VERSION = 1
RESUME_COMPATIBILITY_POLICY_VERSION = 1

SOURCE_MODES = frozenset({"fixed_local", "topic_selected"})
EXECUTION_MODES = frozenset({"dry_run", "benchmark"})

EXPECTED_ARTIFACT_ROLES = (
    "analysis_run",
    "benchmark_summary",
    "bibtex",
    "chunks",
    "citation_text",
    "corpus_manifest",
    "dimension_evidence",
    "dry_run_result",
    "evaluation_manifest",
    "index_binary",
    "index_manifest",
    "index_metadata",
    "literature_review_markdown",
    "workspace_export_json",
)

_PAPER_FIELDS = frozenset(
    {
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
    }
)
_MODEL_FIELDS = frozenset({"id", "revision"})
_POLICY_VERSION_FIELDS = frozenset({"retrieval", "extraction", "synthesis"})
_PROMPT_HASH_FIELDS = frozenset({"extraction", "synthesis", "repair"})
_MODEL_STAGE_FIELDS = frozenset({"extraction", "synthesis", "repair"})
_CLIENT_POLICY_FIELDS = frozenset(
    {
        "policy_id",
        "mode",
        "timeout_seconds",
        "max_transport_retries",
        "repair_attempt_limit",
    }
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{7,64}$")
_SAFE_ROLE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_WINDOWS_ABSOLUTE_RE = re.compile(r"(?i)^[A-Z]:[\\/]")
_PRIVATE_PATH_RE = re.compile(r"(?i)(?:^|[\s\"'])(?:/home/|/Users/|file://|~[/\\])")
_PLACEHOLDER_RE = re.compile(r"(?i)(?:placeholder|unpin|unknown|synthetic|fixture|test-only)")
_FORBIDDEN_KEYS = frozenset(
    {
        "api_key",
        "authorization",
        "client_secret",
        "credential",
        "credentials",
        "error",
        "error_message",
        "exception",
        "hostname",
        "host_name",
        "password",
        "path",
        "process_id",
        "prompt",
        "provider_request",
        "provider_response",
        "raw_error",
        "request_envelope",
        "response_envelope",
        "secret",
        "stack",
        "stack_trace",
        "traceback",
        "username",
    }
)
_FORBIDDEN_KEY_PARTS = frozenset(
    {
        "api_key",
        "apikey",
        "auth_token",
        "authorization",
        "credential",
        "credentials",
        "password",
        "provider_payload",
        "raw_exception",
        "secret",
        "stack_trace",
        "traceback",
    }
)


def require_non_empty(value: Any, name: str, *, limit: int = 512) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    normalized = unicodedata.normalize("NFC", value.strip())
    if len(normalized) > limit:
        raise ValueError(f"{name} exceeds the {limit}-character limit")
    if "\x00" in normalized:
        raise ValueError(f"{name} contains a null byte")
    return normalized


def require_plain_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def require_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hexadecimal digest")
    return value


def require_commit(value: Any, name: str = "software_commit") -> str:
    if not isinstance(value, str) or _COMMIT_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase Git object ID")
    return value


def require_safe_role(value: Any, name: str = "artifact_role") -> str:
    text = require_non_empty(value, name, limit=64)
    if _SAFE_ROLE_RE.fullmatch(text) is None:
        raise ValueError(f"{name} must be a lowercase portable role")
    return text


def _normalized_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")


def _reject_private_path(value: str, name: str) -> None:
    if (
        value.startswith("/")
        or _WINDOWS_ABSOLUTE_RE.match(value) is not None
        or _PRIVATE_PATH_RE.search(value) is not None
        or re.search(r"(?:^|[/\\])\.\.(?:[/\\]|$)", value) is not None
    ):
        raise ValueError(f"absolute or private paths are forbidden at {name}")


def ensure_portable_json(
    value: Any,
    name: str = "$",
    *,
    allow_floats: bool = False,
) -> JSONValue:
    """Detach safe JSON while rejecting raw runtime/private/provider content."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = unicodedata.normalize("NFC", value)
        if "\x00" in normalized:
            raise ValueError(f"null bytes are forbidden at {name}")
        _reject_private_path(normalized, name)
        return normalized
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not allow_floats:
            raise ValueError(f"floating-point values are forbidden at {name}")
        if value != value or value in {float("inf"), float("-inf")}:
            raise ValueError(f"non-finite values are forbidden at {name}")
        return value
    if isinstance(value, list | tuple):
        return [
            ensure_portable_json(item, f"{name}[{index}]", allow_floats=allow_floats)
            for index, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        normalized: dict[str, JSONValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"JSON keys must be strings at {name}")
            safe_key = unicodedata.normalize("NFC", key)
            if safe_key in normalized:
                raise ValueError(f"duplicate normalized key at {name}: {safe_key!r}")
            key_code = _normalized_key(safe_key)
            if (
                key_code in _FORBIDDEN_KEYS
                or key_code.endswith("_path")
                or any(part in key_code for part in _FORBIDDEN_KEY_PARTS)
            ):
                raise ValueError(f"forbidden serialized field at {name}: {safe_key}")
            normalized[safe_key] = ensure_portable_json(
                item,
                f"{name}.{safe_key}",
                allow_floats=allow_floats,
            )
        return normalized
    raise TypeError(f"unsupported JSON value at {name}: {type(value).__name__}")


def canonical_evaluation_bytes(value: Mapping[str, Any]) -> bytes:
    safe = ensure_portable_json(value)
    if not isinstance(safe, dict):
        raise ValueError("evaluation document must be an object")
    return canonical_json(safe).encode("utf-8")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        normalized = unicodedata.normalize("NFC", key)
        if normalized in value:
            raise ValueError(f"duplicate JSON key: {key!r}")
        value[normalized] = item
    return value


def load_strict_json_object(data: bytes | str) -> dict[str, Any]:
    if isinstance(data, bytes):
        try:
            text = data.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            raise ValueError("evaluation JSON must be valid UTF-8") from None
    elif isinstance(data, str):
        text = data
    else:
        raise TypeError("evaluation JSON must be bytes or text")
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=lambda item: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON value: {item}")
            ),
        )
    except json.JSONDecodeError:
        raise ValueError("invalid evaluation JSON") from None
    if not isinstance(value, dict):
        raise ValueError("evaluation JSON must contain one object")
    return value


def _exact_fields(value: Mapping[str, Any], fields: frozenset[str], name: str) -> None:
    missing = fields - set(value)
    unknown = set(value) - fields
    if missing:
        raise ValueError(f"{name} is missing fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"{name} has unknown fields: {sorted(unknown)}")


def _model_identity(value: Any, name: str) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    _exact_fields(value, _MODEL_FIELDS, name)
    return {
        "id": require_non_empty(value["id"], f"{name}.id", limit=240),
        "revision": require_non_empty(value["revision"], f"{name}.revision", limit=240),
    }


def _selected_paper(value: Any, name: str) -> dict[str, JSONValue]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    _exact_fields(value, _PAPER_FIELDS, name)
    authors = value["authors"]
    if not isinstance(authors, list | tuple) or not authors:
        raise ValueError(f"{name}.authors must be a non-empty list")
    normalized_authors = [
        require_non_empty(author, f"{name}.authors[]", limit=240) for author in authors
    ]
    license_value = value["license_when_known"]
    if license_value is not None:
        license_value = require_non_empty(license_value, f"{name}.license_when_known")
    pdf_digest = value["pdf_sha256_when_local"]
    if pdf_digest is not None:
        pdf_digest = require_sha256(pdf_digest, f"{name}.pdf_sha256_when_local")
    result: dict[str, JSONValue] = {
        "paper_id": require_non_empty(value["paper_id"], f"{name}.paper_id", limit=240),
        "source": require_non_empty(value["source"], f"{name}.source", limit=120),
        "source_version": require_non_empty(
            value["source_version"], f"{name}.source_version", limit=120
        ),
        "title": require_non_empty(value["title"], f"{name}.title", limit=1000),
        "authors": normalized_authors,
        "year": require_plain_int(value["year"], f"{name}.year", minimum=1),
        "acquisition_url": require_non_empty(
            value["acquisition_url"], f"{name}.acquisition_url", limit=1000
        ),
        "license_when_known": license_value,
        "rights_status": require_non_empty(
            value["rights_status"], f"{name}.rights_status", limit=240
        ),
        "pdf_sha256_when_local": pdf_digest,
        "content_sha256": require_sha256(value["content_sha256"], f"{name}.content_sha256"),
    }
    safe = ensure_portable_json(result, name)
    assert isinstance(safe, dict)
    return safe


def _selected_papers(values: Sequence[Mapping[str, Any]]) -> tuple[dict[str, JSONValue], ...]:
    normalized = [
        _selected_paper(value, f"selected_papers[{index}]") for index, value in enumerate(values)
    ]
    seen: set[str] = set()
    for paper in normalized:
        paper_id = str(paper["paper_id"])
        if paper_id in seen:
            raise ValueError(f"duplicate selected paper: {paper_id}")
        seen.add(paper_id)
    return tuple(
        sorted(
            normalized,
            key=lambda paper: (str(paper["paper_id"]), str(paper["source_version"])),
        )
    )


def _dimensions(values: Sequence[str]) -> tuple[str, ...]:
    supplied = list(values)
    if not supplied:
        raise ValueError("at least one canonical dimension is required")
    if len(supplied) != len(set(supplied)):
        raise ValueError("duplicate selected dimensions are forbidden")
    unknown = set(supplied) - set(CANONICAL_DIMENSIONS)
    if unknown:
        raise ValueError(f"unsupported selected dimensions: {sorted(unknown)}")
    return tuple(dimension for dimension in CANONICAL_DIMENSIONS if dimension in supplied)


def _application_versions(value: Mapping[str, Any]) -> dict[str, str | int]:
    normalized: dict[str, str | int] = {}
    for key, item in value.items():
        safe_key = require_non_empty(key, "application version key", limit=120)
        if isinstance(item, bool) or not isinstance(item, str | int):
            raise ValueError(f"application version {safe_key!r} must be text or an integer")
        normalized[safe_key] = (
            require_non_empty(item, f"application_versions.{safe_key}", limit=240)
            if isinstance(item, str)
            else item
        )
    return dict(sorted(normalized.items()))


@dataclass(frozen=True)
class EnvironmentFingerprint:
    """Portable environment facts that exclude host, path, and secret state."""

    schema_version: int
    fingerprint_id: str
    python: dict[str, str]
    platform: dict[str, str]
    packages: tuple[dict[str, str], ...]
    application_versions: dict[str, str | int]

    SCHEMA_VERSION: ClassVar[int] = ENVIRONMENT_FINGERPRINT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError(f"environment schema_version must be {self.SCHEMA_VERSION}")
        if set(self.python) != {"implementation", "version"}:
            raise ValueError("python fingerprint fields are invalid")
        if set(self.platform) != {"os_family", "machine"}:
            raise ValueError("platform fingerprint fields are invalid")
        python_value = {
            key: require_non_empty(value, f"python.{key}", limit=120)
            for key, value in self.python.items()
        }
        platform_value = {
            key: require_non_empty(value, f"platform.{key}", limit=120)
            for key, value in self.platform.items()
        }
        packages: list[dict[str, str]] = []
        names: set[str] = set()
        for index, package in enumerate(self.packages):
            if set(package) != {"name", "version"}:
                raise ValueError(f"packages[{index}] fields are invalid")
            name = require_non_empty(package["name"], f"packages[{index}].name", limit=120)
            version = require_non_empty(package["version"], f"packages[{index}].version", limit=120)
            if name.casefold() in names:
                raise ValueError(f"duplicate environment package: {name}")
            names.add(name.casefold())
            packages.append({"name": name, "version": version})
        packages.sort(key=lambda package: package["name"].casefold())
        applications = _application_versions(self.application_versions)
        object.__setattr__(self, "python", python_value)
        object.__setattr__(self, "platform", platform_value)
        object.__setattr__(self, "packages", tuple(packages))
        object.__setattr__(self, "application_versions", applications)
        ensure_portable_json(self.to_dict(), "environment_fingerprint")
        expected = identity_digest(self.identity_fields())
        if self.fingerprint_id != expected:
            raise ValueError("fingerprint_id does not match the environment identity")

    def identity_fields(self) -> dict[str, JSONValue]:
        return {
            "identity_type": "evaluation_environment",
            "identity_version": IDENTITY_VERSION,
            "schema_version": self.schema_version,
            "python": dict(self.python),
            "platform": dict(self.platform),
            "packages": [dict(package) for package in self.packages],
            "application_versions": dict(self.application_versions),
        }

    @classmethod
    def create(
        cls,
        *,
        python: Mapping[str, str],
        platform: Mapping[str, str],
        packages: Sequence[Mapping[str, str]],
        application_versions: Mapping[str, str | int],
    ) -> EnvironmentFingerprint:
        normalized_python = {
            key: require_non_empty(value, f"python.{key}", limit=120)
            for key, value in python.items()
        }
        normalized_platform = {
            key: require_non_empty(value, f"platform.{key}", limit=120)
            for key, value in platform.items()
        }
        normalized_packages = sorted(
            [
                {
                    "name": require_non_empty(package.get("name"), "package.name", limit=120),
                    "version": require_non_empty(
                        package.get("version"), "package.version", limit=120
                    ),
                }
                for package in packages
            ],
            key=lambda package: package["name"].casefold(),
        )
        normalized_versions = _application_versions(application_versions)
        payload = {
            "identity_type": "evaluation_environment",
            "identity_version": IDENTITY_VERSION,
            "schema_version": cls.SCHEMA_VERSION,
            "python": normalized_python,
            "platform": normalized_platform,
            "packages": normalized_packages,
            "application_versions": normalized_versions,
        }
        return cls(
            schema_version=cls.SCHEMA_VERSION,
            fingerprint_id=identity_digest(payload),
            python=normalized_python,
            platform=normalized_platform,
            packages=tuple(normalized_packages),
            application_versions=normalized_versions,
        )

    @classmethod
    def from_current(
        cls,
        *,
        package_names: Sequence[str],
        application_versions: Mapping[str, str | int],
    ) -> EnvironmentFingerprint:
        packages: list[dict[str, str]] = []
        for name in sorted(set(package_names), key=str.casefold):
            safe_name = require_non_empty(name, "package name", limit=120)
            try:
                version = importlib.metadata.version(safe_name)
            except importlib.metadata.PackageNotFoundError:
                version = "not_installed"
            packages.append({"name": safe_name, "version": version})
        return cls.create(
            python={
                "implementation": platform.python_implementation(),
                "version": ".".join(str(value) for value in sys.version_info[:3]),
            },
            platform={
                "os_family": platform.system() or "unspecified",
                "machine": platform.machine() or "unspecified",
            },
            packages=packages,
            application_versions=application_versions,
        )

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "fingerprint_id": self.fingerprint_id,
            "python": dict(self.python),
            "platform": dict(self.platform),
            "packages": [dict(package) for package in self.packages],
            "application_versions": dict(self.application_versions),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EnvironmentFingerprint:
        fields = frozenset(
            {
                "schema_version",
                "fingerprint_id",
                "python",
                "platform",
                "packages",
                "application_versions",
            }
        )
        _exact_fields(value, fields, "EnvironmentFingerprint")
        if not isinstance(value["python"], Mapping) or not isinstance(value["platform"], Mapping):
            raise ValueError("environment python and platform values must be objects")
        if not isinstance(value["packages"], list) or not isinstance(
            value["application_versions"], Mapping
        ):
            raise ValueError("environment packages/application versions are invalid")
        return cls(
            schema_version=value["schema_version"],
            fingerprint_id=value["fingerprint_id"],
            python=dict(value["python"]),
            platform=dict(value["platform"]),
            packages=tuple(dict(package) for package in value["packages"]),
            application_versions=dict(value["application_versions"]),
        )


_MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "manifest_id",
        "software_commit",
        "evaluation_case",
        "source_mode",
        "selected_papers",
        "corpus",
        "index",
        "dimensions",
        "policy_versions",
        "models",
        "prompt_hashes",
        "client_policy",
        "execution_mode",
        "environment",
        "expected_artifact_roles",
        "resume_policy_version",
        "pricing_policy_id",
    }
)


def _manifest_identity_fields(value: Mapping[str, Any]) -> dict[str, JSONValue]:
    return {
        "identity_type": "evaluation_manifest",
        "identity_version": IDENTITY_VERSION,
        **{key: value[key] for key in sorted(_MANIFEST_FIELDS - {"manifest_id"})},
    }


@dataclass(frozen=True)
class EvaluationManifest:
    """One strict normative contract for an evaluation case and its retained evidence."""

    schema_version: int
    manifest_id: str
    software_commit: str
    evaluation_case: dict[str, str]
    source_mode: str
    selected_papers: tuple[dict[str, JSONValue], ...]
    corpus: dict[str, JSONValue]
    index: dict[str, JSONValue]
    dimensions: tuple[str, ...]
    policy_versions: dict[str, str]
    models: dict[str, dict[str, str]]
    prompt_hashes: dict[str, str]
    client_policy: dict[str, JSONValue]
    execution_mode: str
    environment: EnvironmentFingerprint
    expected_artifact_roles: tuple[str, ...]
    resume_policy_version: int
    pricing_policy_id: str | None = None

    SCHEMA_VERSION: ClassVar[int] = EVALUATION_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError(f"evaluation schema_version must be {self.SCHEMA_VERSION}")
        object.__setattr__(self, "software_commit", require_commit(self.software_commit))
        if set(self.evaluation_case) != {"case_id", "label", "topic"}:
            raise ValueError("evaluation_case fields are invalid")
        case = {
            "case_id": require_sha256(self.evaluation_case["case_id"], "evaluation_case.case_id"),
            "label": require_non_empty(self.evaluation_case["label"], "evaluation_case.label"),
            "topic": require_non_empty(self.evaluation_case["topic"], "evaluation_case.topic"),
        }
        if self.source_mode not in SOURCE_MODES:
            raise ValueError(f"unsupported source_mode: {self.source_mode!r}")
        papers = _selected_papers(self.selected_papers)
        expected_case_id = identity_digest(
            {
                "identity_type": "evaluation_case",
                "identity_version": IDENTITY_VERSION,
                "label": case["label"],
                "topic": case["topic"],
                "source_mode": self.source_mode,
                "selected_papers": [
                    {
                        "paper_id": paper["paper_id"],
                        "source_version": paper["source_version"],
                    }
                    for paper in papers
                ],
            }
        )
        if case["case_id"] != expected_case_id:
            raise ValueError("evaluation case identity does not match its normative fields")
        dimensions = _dimensions(self.dimensions)
        if set(self.corpus) != {"schema_version", "corpus_id", "chunks_digest"}:
            raise ValueError("corpus binding fields are invalid")
        corpus = {
            "schema_version": require_plain_int(
                self.corpus["schema_version"], "corpus.schema_version", minimum=1
            ),
            "corpus_id": require_sha256(self.corpus["corpus_id"], "corpus.corpus_id"),
            "chunks_digest": require_sha256(self.corpus["chunks_digest"], "corpus.chunks_digest"),
        }
        index_fields = {
            "schema_version",
            "index_id",
            "generation",
            "corpus_id",
            "chunks_digest",
            "embedding",
            "vector_dimension",
            "metadata_digest",
            "artifact_hashes",
        }
        if set(self.index) != index_fields:
            raise ValueError("index binding fields are invalid")
        embedding = _model_identity(self.index["embedding"], "index.embedding")
        artifact_hashes = self.index["artifact_hashes"]
        if not isinstance(artifact_hashes, Mapping) or set(artifact_hashes) != {
            "index_sha256",
            "metadata_sha256",
        }:
            raise ValueError("index artifact hashes are invalid")
        index: dict[str, JSONValue] = {
            "schema_version": require_plain_int(
                self.index["schema_version"], "index.schema_version", minimum=1
            ),
            "index_id": require_sha256(self.index["index_id"], "index.index_id"),
            "generation": require_non_empty(
                self.index["generation"], "index.generation", limit=240
            ),
            "corpus_id": require_sha256(self.index["corpus_id"], "index.corpus_id"),
            "chunks_digest": require_sha256(self.index["chunks_digest"], "index.chunks_digest"),
            "embedding": embedding,
            "vector_dimension": require_plain_int(
                self.index["vector_dimension"], "index.vector_dimension", minimum=1
            ),
            "metadata_digest": require_sha256(
                self.index["metadata_digest"], "index.metadata_digest"
            ),
            "artifact_hashes": {
                key: require_sha256(artifact_hashes[key], f"index.artifact_hashes.{key}")
                for key in sorted(artifact_hashes)
            },
        }
        if index["corpus_id"] != corpus["corpus_id"]:
            raise ValueError("index corpus_id does not match the corpus binding")
        if index["chunks_digest"] != corpus["chunks_digest"]:
            raise ValueError("index chunks_digest does not match the corpus binding")
        if not isinstance(self.policy_versions, Mapping) or set(self.policy_versions) != set(
            _POLICY_VERSION_FIELDS
        ):
            raise ValueError("policy_versions fields are invalid")
        policies = {
            key: require_non_empty(self.policy_versions[key], f"policy_versions.{key}", limit=240)
            for key in sorted(_POLICY_VERSION_FIELDS)
        }
        if not isinstance(self.models, Mapping) or set(self.models) != set(_MODEL_STAGE_FIELDS):
            raise ValueError("model identity fields are invalid")
        models = {
            key: _model_identity(self.models[key], f"models.{key}")
            for key in sorted(_MODEL_STAGE_FIELDS)
        }
        if not isinstance(self.prompt_hashes, Mapping) or set(self.prompt_hashes) != set(
            _PROMPT_HASH_FIELDS
        ):
            raise ValueError("prompt_hashes fields are invalid")
        prompts = {
            key: require_sha256(self.prompt_hashes[key], f"prompt_hashes.{key}")
            for key in sorted(_PROMPT_HASH_FIELDS)
        }
        if not isinstance(self.client_policy, Mapping) or set(self.client_policy) != set(
            _CLIENT_POLICY_FIELDS
        ):
            raise ValueError("client_policy fields are invalid")
        client_policy = {
            "policy_id": require_sha256(self.client_policy["policy_id"], "client_policy.policy_id"),
            "mode": require_non_empty(self.client_policy["mode"], "client_policy.mode"),
            "timeout_seconds": require_non_empty(
                self.client_policy["timeout_seconds"], "client_policy.timeout_seconds"
            ),
            "max_transport_retries": require_plain_int(
                self.client_policy["max_transport_retries"],
                "client_policy.max_transport_retries",
            ),
            "repair_attempt_limit": require_plain_int(
                self.client_policy["repair_attempt_limit"],
                "client_policy.repair_attempt_limit",
            ),
        }
        expected_client_policy_id = identity_digest(
            {
                "identity_type": "client_policy",
                "identity_version": IDENTITY_VERSION,
                "timeout_seconds": client_policy["timeout_seconds"],
                "max_transport_retries": client_policy["max_transport_retries"],
                "repair_attempt_limit": client_policy["repair_attempt_limit"],
                "mode": client_policy["mode"],
            }
        )
        if client_policy["policy_id"] != expected_client_policy_id:
            raise ValueError("client policy identity does not match its sanitized fields")
        if self.execution_mode not in EXECUTION_MODES:
            raise ValueError(f"unsupported execution_mode: {self.execution_mode!r}")
        roles = tuple(sorted(require_safe_role(role) for role in self.expected_artifact_roles))
        if len(roles) != len(set(roles)):
            raise ValueError("duplicate expected artifact roles are forbidden")
        if not roles:
            raise ValueError("expected_artifact_roles must not be empty")
        if self.resume_policy_version != RESUME_COMPATIBILITY_POLICY_VERSION:
            raise ValueError(f"resume_policy_version must be {RESUME_COMPATIBILITY_POLICY_VERSION}")
        pricing_policy_id = self.pricing_policy_id
        if pricing_policy_id is not None:
            pricing_policy_id = require_sha256(pricing_policy_id, "pricing_policy_id")
        if self.execution_mode == "benchmark":
            benchmark_values = [
                *(item for model in models.values() for item in model.values()),
                *prompts.values(),
                client_policy["policy_id"],
            ]
            if any(_PLACEHOLDER_RE.search(value) is not None for value in benchmark_values):
                raise ValueError("benchmark manifests forbid placeholder identities")
        object.__setattr__(self, "evaluation_case", case)
        object.__setattr__(self, "selected_papers", papers)
        object.__setattr__(self, "corpus", corpus)
        object.__setattr__(self, "index", index)
        object.__setattr__(self, "dimensions", dimensions)
        object.__setattr__(self, "policy_versions", policies)
        object.__setattr__(self, "models", models)
        object.__setattr__(self, "prompt_hashes", prompts)
        object.__setattr__(self, "client_policy", client_policy)
        object.__setattr__(self, "expected_artifact_roles", roles)
        object.__setattr__(self, "pricing_policy_id", pricing_policy_id)
        expected = identity_digest(_manifest_identity_fields(self.to_dict()))
        if self.manifest_id != expected:
            raise ValueError("manifest_id does not match the normative evaluation identity")
        ensure_portable_json(self.to_dict(), "EvaluationManifest")

    @classmethod
    def create(
        cls,
        *,
        software_commit: str,
        case_label: str,
        topic: str,
        source_mode: str,
        selected_papers: Sequence[Mapping[str, Any]],
        corpus_manifest: CorpusManifest,
        index_manifest: IndexManifest,
        index_generation: str,
        dimensions: Sequence[str],
        policy_versions: Mapping[str, str],
        models: Mapping[str, Mapping[str, str]],
        prompt_hashes: Mapping[str, str],
        client_policy: ClientPolicy,
        execution_mode: str,
        environment: EnvironmentFingerprint,
        expected_artifact_roles: Sequence[str] = EXPECTED_ARTIFACT_ROLES,
        pricing_policy_id: str | None = None,
    ) -> EvaluationManifest:
        if not isinstance(corpus_manifest, CorpusManifest):
            raise TypeError("corpus_manifest must be a CorpusManifest")
        if not isinstance(index_manifest, IndexManifest):
            raise TypeError("index_manifest must be an IndexManifest")
        if not isinstance(client_policy, ClientPolicy):
            raise TypeError("client_policy must be a ClientPolicy")
        if not isinstance(environment, EnvironmentFingerprint):
            raise TypeError("environment must be an EnvironmentFingerprint")
        papers = _selected_papers(selected_papers)
        corpus_papers = {
            str(paper["paper_id"]): _selected_paper(paper, "corpus_manifest.papers[]")
            for paper in corpus_manifest.papers
        }
        for paper in papers:
            authoritative = corpus_papers.get(str(paper["paper_id"]))
            if authoritative is None or authoritative != paper:
                raise ValueError("selected paper metadata does not match the corpus manifest")
        if index_manifest.corpus_id != corpus_manifest.corpus_id:
            raise ValueError("index manifest does not match the corpus manifest")
        if index_manifest.chunks_digest != corpus_manifest.chunks_digest:
            raise ValueError("index and corpus chunk digests do not match")
        normalized_label = require_non_empty(case_label, "case_label")
        normalized_topic = require_non_empty(topic, "topic")
        normalized_source_mode = require_non_empty(source_mode, "source_mode")
        case_identity = {
            "identity_type": "evaluation_case",
            "identity_version": IDENTITY_VERSION,
            "label": normalized_label,
            "topic": normalized_topic,
            "source_mode": normalized_source_mode,
            "selected_papers": [
                {
                    "paper_id": paper["paper_id"],
                    "source_version": paper["source_version"],
                }
                for paper in papers
            ],
        }
        value: dict[str, Any] = {
            "schema_version": cls.SCHEMA_VERSION,
            "manifest_id": "0" * 64,
            "software_commit": software_commit,
            "evaluation_case": {
                "case_id": identity_digest(case_identity),
                "label": normalized_label,
                "topic": normalized_topic,
            },
            "source_mode": normalized_source_mode,
            "selected_papers": [dict(paper) for paper in papers],
            "corpus": {
                "schema_version": corpus_manifest.schema_version,
                "corpus_id": corpus_manifest.corpus_id,
                "chunks_digest": corpus_manifest.chunks_digest,
            },
            "index": {
                "schema_version": index_manifest.schema_version,
                "index_id": index_manifest.index_id,
                "generation": index_generation,
                "corpus_id": index_manifest.corpus_id,
                "chunks_digest": index_manifest.chunks_digest,
                "embedding": {
                    "id": f"{index_manifest.embedding['provider']}:{index_manifest.embedding['model']}",
                    "revision": str(index_manifest.embedding["revision"]),
                },
                "vector_dimension": index_manifest.embedding["dimension"],
                "metadata_digest": index_manifest.metadata_digest,
                "artifact_hashes": dict(index_manifest.artifacts),
            },
            "dimensions": list(_dimensions(dimensions)),
            "policy_versions": {
                key: require_non_empty(policy_versions[key], f"policy_versions.{key}")
                for key in sorted(_POLICY_VERSION_FIELDS)
            },
            "models": {
                key: _model_identity(models[key], f"models.{key}")
                for key in sorted(_MODEL_STAGE_FIELDS)
            },
            "prompt_hashes": {
                key: require_sha256(prompt_hashes[key], f"prompt_hashes.{key}")
                for key in sorted(_PROMPT_HASH_FIELDS)
            },
            "client_policy": client_policy.to_dict(),
            "execution_mode": execution_mode,
            "environment": environment.to_dict(),
            "expected_artifact_roles": sorted(
                require_safe_role(role) for role in expected_artifact_roles
            ),
            "resume_policy_version": RESUME_COMPATIBILITY_POLICY_VERSION,
            "pricing_policy_id": pricing_policy_id,
        }
        value["manifest_id"] = identity_digest(_manifest_identity_fields(value))
        return cls.from_dict(value)

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "manifest_id": self.manifest_id,
            "software_commit": self.software_commit,
            "evaluation_case": dict(self.evaluation_case),
            "source_mode": self.source_mode,
            "selected_papers": [dict(paper) for paper in self.selected_papers],
            "corpus": dict(self.corpus),
            "index": dict(self.index),
            "dimensions": list(self.dimensions),
            "policy_versions": dict(self.policy_versions),
            "models": {key: dict(value) for key, value in self.models.items()},
            "prompt_hashes": dict(self.prompt_hashes),
            "client_policy": dict(self.client_policy),
            "execution_mode": self.execution_mode,
            "environment": self.environment.to_dict(),
            "expected_artifact_roles": list(self.expected_artifact_roles),
            "resume_policy_version": self.resume_policy_version,
            "pricing_policy_id": self.pricing_policy_id,
        }

    def canonical_bytes(self) -> bytes:
        return canonical_evaluation_bytes(self.to_dict())

    def to_json(self) -> str:
        return self.canonical_bytes().decode("utf-8")

    def with_normative_changes(self, **changes: Any) -> EvaluationManifest:
        unknown = set(changes) - (_MANIFEST_FIELDS - {"manifest_id", "schema_version"})
        if unknown:
            raise ValueError(f"unsupported manifest changes: {sorted(unknown)}")
        value = self.to_dict()
        value.update(changes)
        if {"evaluation_case", "source_mode", "selected_papers"}.intersection(changes):
            papers = _selected_papers(value["selected_papers"])
            case = value["evaluation_case"]
            value["evaluation_case"] = {
                **case,
                "case_id": identity_digest(
                    {
                        "identity_type": "evaluation_case",
                        "identity_version": IDENTITY_VERSION,
                        "label": case["label"],
                        "topic": case["topic"],
                        "source_mode": value["source_mode"],
                        "selected_papers": [
                            {
                                "paper_id": paper["paper_id"],
                                "source_version": paper["source_version"],
                            }
                            for paper in papers
                        ],
                    }
                ),
            }
        value["manifest_id"] = identity_digest(_manifest_identity_fields(value))
        return self.from_dict(value)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EvaluationManifest:
        _exact_fields(value, _MANIFEST_FIELDS, "EvaluationManifest")
        for field_name in (
            "evaluation_case",
            "corpus",
            "index",
            "policy_versions",
            "models",
            "prompt_hashes",
            "client_policy",
            "environment",
        ):
            if not isinstance(value[field_name], Mapping):
                raise ValueError(f"EvaluationManifest.{field_name} must be an object")
        if not isinstance(value["selected_papers"], list):
            raise ValueError("EvaluationManifest.selected_papers must be a list")
        if not isinstance(value["dimensions"], list) or not isinstance(
            value["expected_artifact_roles"], list
        ):
            raise ValueError("EvaluationManifest dimensions/roles must be lists")
        return cls(
            schema_version=value["schema_version"],
            manifest_id=value["manifest_id"],
            software_commit=value["software_commit"],
            evaluation_case=dict(value["evaluation_case"]),
            source_mode=value["source_mode"],
            selected_papers=tuple(dict(paper) for paper in value["selected_papers"]),
            corpus=dict(value["corpus"]),
            index=dict(value["index"]),
            dimensions=tuple(value["dimensions"]),
            policy_versions=dict(value["policy_versions"]),
            models={key: dict(item) for key, item in value["models"].items()},
            prompt_hashes=dict(value["prompt_hashes"]),
            client_policy=dict(value["client_policy"]),
            execution_mode=value["execution_mode"],
            environment=EnvironmentFingerprint.from_dict(value["environment"]),
            expected_artifact_roles=tuple(value["expected_artifact_roles"]),
            resume_policy_version=value["resume_policy_version"],
            pricing_policy_id=value["pricing_policy_id"],
        )

    @classmethod
    def from_json(cls, data: bytes | str) -> EvaluationManifest:
        value = load_strict_json_object(data)
        manifest = cls.from_dict(value)
        supplied = data.encode("utf-8") if isinstance(data, str) else data
        if manifest.canonical_bytes() != supplied:
            raise ValueError("evaluation manifest must use canonical JSON bytes")
        return manifest


__all__ = [
    "ENVIRONMENT_FINGERPRINT_SCHEMA_VERSION",
    "EVALUATION_MANIFEST_SCHEMA_VERSION",
    "EXECUTION_MODES",
    "EXPECTED_ARTIFACT_ROLES",
    "EnvironmentFingerprint",
    "EvaluationManifest",
    "RESUME_COMPATIBILITY_POLICY_VERSION",
    "SOURCE_MODES",
    "canonical_evaluation_bytes",
    "ensure_portable_json",
    "load_strict_json_object",
    "require_commit",
    "require_non_empty",
    "require_plain_int",
    "require_safe_role",
    "require_sha256",
]
