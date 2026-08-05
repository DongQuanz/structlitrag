"""Minimal versioned application and workspace contracts.

Compatibility policy
--------------------
Schema version 1 uses strict top-level fields. Additive application metadata belongs in
``extensions`` and must remain JSON-safe. Breaking field or semantic changes require a
schema-version increment. The nested ``sprint2_result`` is deliberately opaque: every
legacy and additive analysis field is retained under its original name and round-tripped
without projection or renaming.

These models define validation and serialization only. They do not run retrieval, models,
exports, UI code, or persistence.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import secrets
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, ClassVar, Mapping, Sequence, TypeAlias

from src.dimensions import CANONICAL_DIMENSIONS

from .errors import ApplicationErrorRecord
from .provenance import evidence_records_from_result, validate_retrieval_snapshot

IDENTITY_VERSION = 1
CORPUS_MANIFEST_SCHEMA_VERSION = 1
ANALYSIS_RUN_SCHEMA_VERSION = 1
WORKSPACE_SCHEMA_VERSION = 1
GENERATE_REVIEW_REQUEST_SCHEMA_VERSION = 1
GENERATE_REVIEW_RESULT_SCHEMA_VERSION = 1

VALID_DIMENSIONS = frozenset(CANONICAL_DIMENSIONS)
VALID_OUTCOME_STATES = frozenset({"success", "partial", "degraded", "failed"})

JSONValue: TypeAlias = None | bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{7,64}$")
_RUN_SUFFIX_RE = re.compile(r"^[A-Za-z0-9]{6,32}$")
_FORBIDDEN_SERIALIZED_KEYS = frozenset(
    {
        "anthropic_api_key",
        "api_key",
        "authorization",
        "client",
        "exception",
        "faiss_index",
        "file_path",
        "index_object",
        "index_path",
        "local_path",
        "output_path",
        "password",
        "path",
        "pdf_path",
        "secret",
        "streamlit_state",
        "traceback",
    }
)


def _require_plain_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _require_non_empty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hexadecimal digest")
    return value


def _require_schema_version(value: Any, expected: int, name: str) -> int:
    if value != expected:
        raise ValueError(f"{name} must be {expected}, received {value!r}")
    return expected


def _normalize_identity_value(value: Any, path: str = "$") -> JSONValue:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        raise TypeError(f"floats are forbidden in identity fields at {path}")
    if isinstance(value, list | tuple):
        return [
            _normalize_identity_value(item, f"{path}[{index}]") for index, item in enumerate(value)
        ]
    if isinstance(value, dict):
        normalized: dict[str, JSONValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"identity object key at {path} must be a string")
            normalized_key = unicodedata.normalize("NFC", key)
            if normalized_key in normalized:
                raise ValueError(f"duplicate normalized identity key at {path}: {normalized_key!r}")
            normalized[normalized_key] = _normalize_identity_value(
                item,
                f"{path}.{normalized_key}",
            )
        return normalized
    raise TypeError(f"unsupported identity value at {path}: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Return normative UTF-8 canonical JSON text for identity construction."""
    normalized = _normalize_identity_value(value)
    return json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def identity_digest(value: Any) -> str:
    """Return the lowercase SHA-256 digest of normative canonical JSON."""
    if not isinstance(value, Mapping):
        raise ValueError("identity fields must be an object")
    _require_non_empty_string(value.get("identity_type"), "identity_type")
    _require_plain_int(value.get("identity_version"), "identity_version", minimum=1)
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def canonical_records_digest(records: list[dict[str, Any]], sort_key: str) -> str:
    """Digest a set-like record list after validating and sorting its stable key."""
    _require_non_empty_string(sort_key, "sort_key")
    copied: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"record {index} must be a dictionary")
        stable_value = _require_non_empty_string(
            record.get(sort_key), f"record[{index}].{sort_key}"
        )
        if stable_value in seen:
            raise ValueError(f"duplicate {sort_key}: {stable_value}")
        seen.add(stable_value)
        copied.append(record)
    canonical_records = canonical_json(sorted(copied, key=lambda item: str(item[sort_key])))
    return hashlib.sha256(canonical_records.encode("utf-8")).hexdigest()


def _copy_json_value(value: Any, path: str = "$") -> JSONValue:
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float is not serializable at {path}")
        return value
    if isinstance(value, list | tuple):
        return [_copy_json_value(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, dict):
        copied: dict[str, JSONValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"JSON object key at {path} must be a string")
            if key.casefold() in _FORBIDDEN_SERIALIZED_KEYS:
                raise ValueError(f"forbidden serialized field at {path}: {key}")
            copied[key] = _copy_json_value(item, f"{path}.{key}")
        return copied
    raise TypeError(f"unsupported runtime value at {path}: {type(value).__name__}")


def _reject_duplicate_object_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    normalized_keys: set[str] = set()
    for key, value in pairs:
        normalized_key = unicodedata.normalize("NFC", key)
        if normalized_key in normalized_keys:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        normalized_keys.add(normalized_key)
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number is forbidden: {value}")


def _load_json_object(text: str) -> dict[str, Any]:
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_object_keys,
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON document: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("serialized aggregate must be a JSON object")
    return value


def _json_text(value: dict[str, Any]) -> str:
    safe_value = _copy_json_value(value)
    return json.dumps(
        safe_value,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    )


def _check_fields(
    value: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str] | None = None,
    name: str,
) -> None:
    keys = set(value)
    missing = required - keys
    unknown = keys - required - (optional or set())
    if missing:
        raise ValueError(f"{name} is missing fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"{name} has unknown fields: {sorted(unknown)}")


def _normalize_utc_timestamp(value: Any, name: str) -> str:
    text = _require_non_empty_string(value, name)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError(f"{name} must include the UTC offset")
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _timestamp_value(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _validate_model(value: Any, name: str) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    _check_fields(value, required={"id", "revision"}, name=name)
    return {
        "id": _require_non_empty_string(value["id"], f"{name}.id"),
        "revision": _require_non_empty_string(value["revision"], f"{name}.revision"),
    }


def _validate_prompt_hashes(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError("prompt_hashes must be an object")
    required = {"extraction", "synthesis", "repair"}
    _check_fields(value, required=required, name="prompt_hashes")
    return {key: _require_sha256(value[key], f"prompt_hashes.{key}") for key in sorted(required)}


def _validate_sprint2_result(
    value: Any,
    request: AnalysisRequest,
) -> dict[str, JSONValue]:
    if not isinstance(value, Mapping):
        raise ValueError("sprint2_result must be an object")
    copied = _copy_json_value(dict(value), "$.sprint2_result")
    assert isinstance(copied, dict)
    required = {
        "dimension",
        "n_papers",
        "paper_summaries",
        "status",
        "synthesis",
        "top_k",
        "topic",
    }
    missing = required - set(copied)
    if missing:
        raise ValueError(f"sprint2_result is missing fields: {sorted(missing)}")
    if copied["topic"] != request.topic:
        raise ValueError("sprint2_result.topic must match request.topic")
    if copied["dimension"] != request.dimension:
        raise ValueError("sprint2_result.dimension must match request.dimension")
    if copied["top_k"] != request.top_k:
        raise ValueError("sprint2_result.top_k must match request.top_k")
    if copied["status"] not in VALID_OUTCOME_STATES:
        raise ValueError(f"unsupported analysis outcome state: {copied['status']!r}")
    _require_plain_int(copied["n_papers"], "sprint2_result.n_papers")
    if not isinstance(copied["paper_summaries"], dict):
        raise ValueError("sprint2_result.paper_summaries must be an object")
    if not isinstance(copied["synthesis"], str):
        raise ValueError("sprint2_result.synthesis must be a string")
    for paper_id, summary in copied["paper_summaries"].items():
        _require_non_empty_string(paper_id, "paper_summaries paper_id")
        if not isinstance(summary, dict):
            raise ValueError(f"paper_summaries[{paper_id!r}] must be an object")
        evidence_status = summary.get("evidence_status")
        if evidence_status is not None and evidence_status not in {"usable", "unavailable"}:
            raise ValueError(f"invalid evidence_status for paper {paper_id!r}")
    return copied


@dataclass(frozen=True)
class CorpusManifest:
    """Versioned corpus metadata and normative corpus identity."""

    schema_version: int
    corpus_id: str
    name: str
    created_at: str
    papers: tuple[dict[str, JSONValue], ...]
    parser: dict[str, JSONValue]
    chunking: dict[str, JSONValue]
    chunks_digest: str
    extensions: dict[str, JSONValue] = field(default_factory=dict)

    SCHEMA_VERSION: ClassVar[int] = CORPUS_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version, self.SCHEMA_VERSION, "schema_version")
        object.__setattr__(self, "name", _require_non_empty_string(self.name, "name"))
        object.__setattr__(
            self,
            "created_at",
            _normalize_utc_timestamp(self.created_at, "created_at"),
        )
        object.__setattr__(
            self, "chunks_digest", _require_sha256(self.chunks_digest, "chunks_digest")
        )

        papers = _copy_json_value(list(self.papers), "$.papers")
        if not isinstance(papers, list) or not papers:
            raise ValueError("papers must be a non-empty list")
        paper_ids: set[str] = set()
        for index, paper in enumerate(papers):
            if not isinstance(paper, dict):
                raise ValueError(f"papers[{index}] must be an object")
            for field_name in ("paper_id", "source_version", "content_sha256"):
                if field_name not in paper:
                    raise ValueError(f"papers[{index}] is missing {field_name}")
            paper_id = _require_non_empty_string(paper["paper_id"], f"papers[{index}].paper_id")
            if paper_id in paper_ids:
                raise ValueError(f"duplicate paper_id: {paper_id}")
            paper_ids.add(paper_id)
            _require_non_empty_string(
                paper["source_version"],
                f"papers[{index}].source_version",
            )
            _require_sha256(paper["content_sha256"], f"papers[{index}].content_sha256")
        object.__setattr__(self, "papers", tuple(copy.deepcopy(papers)))

        parser = _copy_json_value(self.parser, "$.parser")
        chunking = _copy_json_value(self.chunking, "$.chunking")
        if not isinstance(parser, dict) or not isinstance(parser.get("config"), dict):
            raise ValueError("parser must contain an object-valued config")
        _check_fields(
            parser,
            required={"implementation_version", "config"},
            name="parser",
        )
        _require_non_empty_string(
            parser.get("implementation_version"), "parser.implementation_version"
        )
        if not isinstance(chunking, dict):
            raise ValueError("chunking must be an object")
        _check_fields(
            chunking,
            required={"implementation_version", "tokenizer_id", "chunk_size", "overlap"},
            name="chunking",
        )
        _require_non_empty_string(
            chunking.get("implementation_version"),
            "chunking.implementation_version",
        )
        _require_non_empty_string(chunking.get("tokenizer_id"), "chunking.tokenizer_id")
        chunk_size = _require_plain_int(
            chunking.get("chunk_size"), "chunking.chunk_size", minimum=1
        )
        overlap = _require_plain_int(chunking.get("overlap"), "chunking.overlap")
        if overlap >= chunk_size:
            raise ValueError("chunking.overlap must be smaller than chunking.chunk_size")
        object.__setattr__(self, "parser", copy.deepcopy(parser))
        object.__setattr__(self, "chunking", copy.deepcopy(chunking))

        extensions = _copy_json_value(self.extensions, "$.extensions")
        if not isinstance(extensions, dict):
            raise ValueError("extensions must be an object")
        object.__setattr__(self, "extensions", copy.deepcopy(extensions))

        expected = identity_digest(self.identity_fields())
        if self.corpus_id != expected:
            raise ValueError("corpus_id does not match the normative corpus identity")

    def identity_fields(self) -> dict[str, JSONValue]:
        identity_papers = [
            {
                "paper_id": paper["paper_id"],
                "source_version": paper["source_version"],
                "content_sha256": paper["content_sha256"],
            }
            for paper in sorted(self.papers, key=lambda item: str(item["paper_id"]))
        ]
        return {
            "identity_type": "corpus",
            "identity_version": IDENTITY_VERSION,
            "papers": identity_papers,
            "parser": copy.deepcopy(self.parser),
            "chunking": copy.deepcopy(self.chunking),
            "chunks_digest": self.chunks_digest,
        }

    @classmethod
    def create(
        cls,
        *,
        name: str,
        created_at: str,
        papers: list[dict[str, Any]],
        parser: dict[str, Any],
        chunking: dict[str, Any],
        chunks_digest: str,
        extensions: dict[str, Any] | None = None,
    ) -> CorpusManifest:
        identity_papers = [
            {
                "paper_id": paper.get("paper_id"),
                "source_version": paper.get("source_version"),
                "content_sha256": paper.get("content_sha256"),
            }
            for paper in sorted(papers, key=lambda item: str(item.get("paper_id", "")))
        ]
        identity_fields = {
            "identity_type": "corpus",
            "identity_version": IDENTITY_VERSION,
            "papers": identity_papers,
            "parser": parser,
            "chunking": chunking,
            "chunks_digest": chunks_digest,
        }
        return cls(
            schema_version=cls.SCHEMA_VERSION,
            corpus_id=identity_digest(identity_fields),
            name=name,
            created_at=created_at,
            papers=tuple(papers),
            parser=parser,
            chunking=chunking,
            chunks_digest=chunks_digest,
            extensions=extensions or {},
        )

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "corpus_id": self.corpus_id,
            "name": self.name,
            "created_at": self.created_at,
            "papers": copy.deepcopy(list(self.papers)),
            "parser": copy.deepcopy(self.parser),
            "chunking": copy.deepcopy(self.chunking),
            "chunks_digest": self.chunks_digest,
            "extensions": copy.deepcopy(self.extensions),
        }

    def to_json(self) -> str:
        return _json_text(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CorpusManifest:
        required = {
            "schema_version",
            "corpus_id",
            "name",
            "created_at",
            "papers",
            "parser",
            "chunking",
            "chunks_digest",
        }
        _check_fields(value, required=required, optional={"extensions"}, name="CorpusManifest")
        papers = value["papers"]
        if not isinstance(papers, list):
            raise ValueError("CorpusManifest.papers must be a list")
        return cls(
            schema_version=value["schema_version"],
            corpus_id=value["corpus_id"],
            name=value["name"],
            created_at=value["created_at"],
            papers=tuple(papers),
            parser=value["parser"],
            chunking=value["chunking"],
            chunks_digest=value["chunks_digest"],
            extensions=value.get("extensions", {}),
        )

    @classmethod
    def from_json(cls, text: str) -> CorpusManifest:
        return cls.from_dict(_load_json_object(text))


@dataclass(frozen=True)
class AnalysisRequest:
    """Immutable logical analysis input."""

    identity_version: int
    request_id: str
    corpus_id: str
    index_id: str
    topic: str
    dimension: str
    top_k: int
    search_k: int
    retrieval_policy_version: str
    extraction_policy_version: str
    synthesis_policy_version: str

    def __post_init__(self) -> None:
        _require_schema_version(self.identity_version, IDENTITY_VERSION, "identity_version")
        object.__setattr__(self, "corpus_id", _require_sha256(self.corpus_id, "corpus_id"))
        object.__setattr__(self, "index_id", _require_sha256(self.index_id, "index_id"))
        normalized_topic = unicodedata.normalize(
            "NFC",
            _require_non_empty_string(self.topic, "topic").strip(),
        )
        object.__setattr__(self, "topic", normalized_topic)
        if self.dimension not in VALID_DIMENSIONS:
            raise ValueError(f"dimension must be one of {sorted(VALID_DIMENSIONS)}")
        _require_plain_int(self.top_k, "top_k", minimum=1)
        _require_plain_int(self.search_k, "search_k", minimum=1)
        for field_name in (
            "retrieval_policy_version",
            "extraction_policy_version",
            "synthesis_policy_version",
        ):
            _require_non_empty_string(getattr(self, field_name), field_name)
        expected = identity_digest(self.identity_fields())
        if self.request_id != expected:
            raise ValueError("request_id does not match the normative analysis request identity")

    def identity_fields(self) -> dict[str, JSONValue]:
        return {
            "identity_type": "analysis_request",
            "identity_version": self.identity_version,
            "corpus_id": self.corpus_id,
            "index_id": self.index_id,
            "topic": self.topic,
            "dimension": self.dimension,
            "top_k": self.top_k,
            "search_k": self.search_k,
            "retrieval_policy_version": self.retrieval_policy_version,
            "extraction_policy_version": self.extraction_policy_version,
            "synthesis_policy_version": self.synthesis_policy_version,
        }

    @classmethod
    def create(
        cls,
        *,
        corpus_id: str,
        index_id: str,
        topic: str,
        dimension: str,
        top_k: int,
        search_k: int,
        retrieval_policy_version: str,
        extraction_policy_version: str,
        synthesis_policy_version: str,
    ) -> AnalysisRequest:
        normalized_topic = unicodedata.normalize(
            "NFC",
            _require_non_empty_string(topic, "topic").strip(),
        )
        identity_fields: dict[str, JSONValue] = {
            "identity_type": "analysis_request",
            "identity_version": IDENTITY_VERSION,
            "corpus_id": corpus_id,
            "index_id": index_id,
            "topic": normalized_topic,
            "dimension": dimension,
            "top_k": top_k,
            "search_k": search_k,
            "retrieval_policy_version": retrieval_policy_version,
            "extraction_policy_version": extraction_policy_version,
            "synthesis_policy_version": synthesis_policy_version,
        }
        return cls(
            identity_version=IDENTITY_VERSION,
            request_id=identity_digest(identity_fields),
            corpus_id=corpus_id,
            index_id=index_id,
            topic=normalized_topic,
            dimension=dimension,
            top_k=top_k,
            search_k=search_k,
            retrieval_policy_version=retrieval_policy_version,
            extraction_policy_version=extraction_policy_version,
            synthesis_policy_version=synthesis_policy_version,
        )

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "identity_version": self.identity_version,
            "request_id": self.request_id,
            "corpus_id": self.corpus_id,
            "index_id": self.index_id,
            "topic": self.topic,
            "dimension": self.dimension,
            "top_k": self.top_k,
            "search_k": self.search_k,
            "retrieval_policy_version": self.retrieval_policy_version,
            "extraction_policy_version": self.extraction_policy_version,
            "synthesis_policy_version": self.synthesis_policy_version,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AnalysisRequest:
        required = {
            "identity_version",
            "request_id",
            "corpus_id",
            "index_id",
            "topic",
            "dimension",
            "top_k",
            "search_k",
            "retrieval_policy_version",
            "extraction_policy_version",
            "synthesis_policy_version",
        }
        _check_fields(value, required=required, name="AnalysisRequest")
        return cls(**{key: value[key] for key in required})


@dataclass(frozen=True)
class AnalysisRun:
    """Versioned run provenance containing one lossless analysis result."""

    schema_version: int
    run_id: str
    logical_run_key: str
    started_at: str
    completed_at: str
    software_commit: str
    corpus_id: str
    index_id: str
    request: AnalysisRequest
    haiku_model: dict[str, str]
    sonnet_model: dict[str, str]
    prompt_hashes: dict[str, str]
    client_policy_id: str
    retrieval_snapshot: tuple[dict[str, JSONValue], ...]
    sprint2_result: dict[str, JSONValue]
    usage: dict[str, JSONValue] = field(default_factory=dict)
    latency_ms: int | None = None
    extensions: dict[str, JSONValue] = field(default_factory=dict)

    SCHEMA_VERSION: ClassVar[int] = ANALYSIS_RUN_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version, self.SCHEMA_VERSION, "schema_version")
        started_at = _normalize_utc_timestamp(self.started_at, "started_at")
        completed_at = _normalize_utc_timestamp(self.completed_at, "completed_at")
        if _timestamp_value(completed_at) < _timestamp_value(started_at):
            raise ValueError("completed_at must not precede started_at")
        object.__setattr__(self, "started_at", started_at)
        object.__setattr__(self, "completed_at", completed_at)
        if (
            not isinstance(self.software_commit, str)
            or _COMMIT_RE.fullmatch(self.software_commit) is None
        ):
            raise ValueError("software_commit must be a lowercase Git object ID")

        object.__setattr__(self, "corpus_id", _require_sha256(self.corpus_id, "corpus_id"))
        object.__setattr__(self, "index_id", _require_sha256(self.index_id, "index_id"))
        if self.request.corpus_id != self.corpus_id or self.request.index_id != self.index_id:
            raise ValueError("run corpus/index identities must match the request")

        haiku_model = _validate_model(self.haiku_model, "haiku_model")
        sonnet_model = _validate_model(self.sonnet_model, "sonnet_model")
        prompt_hashes = _validate_prompt_hashes(self.prompt_hashes)
        object.__setattr__(self, "haiku_model", haiku_model)
        object.__setattr__(self, "sonnet_model", sonnet_model)
        object.__setattr__(self, "prompt_hashes", prompt_hashes)
        object.__setattr__(
            self,
            "client_policy_id",
            _require_sha256(self.client_policy_id, "client_policy_id"),
        )

        expected_key = self.compute_logical_run_key(
            request_id=self.request.request_id,
            software_commit=self.software_commit,
            haiku_model=haiku_model,
            sonnet_model=sonnet_model,
            prompt_hashes=prompt_hashes,
            client_policy_id=self.client_policy_id,
        )
        if self.logical_run_key != expected_key:
            raise ValueError("logical_run_key does not match the normative run identity")
        self._validate_run_id()

        snapshot_value = _copy_json_value(
            list(self.retrieval_snapshot),
            "$.retrieval_snapshot",
        )
        if not isinstance(snapshot_value, list):
            raise ValueError("retrieval_snapshot must be a list")
        snapshot = validate_retrieval_snapshot(snapshot_value, allow_legacy=True)
        object.__setattr__(self, "retrieval_snapshot", tuple(copy.deepcopy(snapshot)))

        result = _validate_sprint2_result(self.sprint2_result, self.request)
        object.__setattr__(self, "sprint2_result", copy.deepcopy(result))

        usage = _copy_json_value(self.usage, "$.usage")
        extensions = _copy_json_value(self.extensions, "$.extensions")
        if not isinstance(usage, dict) or not isinstance(extensions, dict):
            raise ValueError("usage and extensions must be objects")
        object.__setattr__(self, "usage", copy.deepcopy(usage))
        object.__setattr__(self, "extensions", copy.deepcopy(extensions))
        if self.latency_ms is not None:
            _require_plain_int(self.latency_ms, "latency_ms")

    def _validate_run_id(self) -> None:
        prefix = f"{self.logical_run_key[:12]}-"
        if not self.run_id.startswith(prefix):
            raise ValueError("run_id must start with the logical run key prefix")
        remainder = self.run_id[len(prefix) :]
        try:
            timestamp_text, suffix = remainder.rsplit("-", 1)
        except ValueError as exc:
            raise ValueError("run_id must contain timestamp and random suffix") from exc
        try:
            datetime.strptime(timestamp_text, "%Y%m%dT%H%M%SZ")
        except ValueError as exc:
            raise ValueError("run_id timestamp must use YYYYMMDDTHHMMSSZ") from exc
        expected_timestamp = _timestamp_value(self.started_at).strftime("%Y%m%dT%H%M%SZ")
        if timestamp_text != expected_timestamp:
            raise ValueError("run_id timestamp must match started_at")
        if _RUN_SUFFIX_RE.fullmatch(suffix) is None:
            raise ValueError("run_id suffix must contain 6-32 ASCII letters or digits")

    @staticmethod
    def compute_logical_run_key(
        *,
        request_id: str,
        software_commit: str,
        haiku_model: Mapping[str, Any],
        sonnet_model: Mapping[str, Any],
        prompt_hashes: Mapping[str, Any],
        client_policy_id: str,
    ) -> str:
        payload = {
            "identity_type": "analysis_run",
            "identity_version": IDENTITY_VERSION,
            "request_id": _require_sha256(request_id, "request_id"),
            "software_commit": software_commit,
            "haiku_model": _validate_model(haiku_model, "haiku_model"),
            "sonnet_model": _validate_model(sonnet_model, "sonnet_model"),
            "prompt_hashes": _validate_prompt_hashes(prompt_hashes),
            "client_policy_id": _require_sha256(client_policy_id, "client_policy_id"),
        }
        if _COMMIT_RE.fullmatch(software_commit) is None:
            raise ValueError("software_commit must be a lowercase Git object ID")
        return identity_digest(payload)

    @classmethod
    def from_sprint2_result(
        cls,
        sprint2_result: Mapping[str, Any],
        *,
        corpus_id: str,
        index_id: str,
        software_commit: str,
        started_at: str,
        completed_at: str,
        haiku_model: Mapping[str, Any],
        sonnet_model: Mapping[str, Any],
        prompt_hashes: Mapping[str, Any],
        client_policy_id: str,
        retrieval_policy_version: str,
        extraction_policy_version: str,
        synthesis_policy_version: str,
        search_k: int = 50,
        retrieval_snapshot: list[dict[str, Any]] | None = None,
        usage: dict[str, Any] | None = None,
        latency_ms: int | None = None,
        extensions: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> AnalysisRun:
        if retrieval_snapshot is None:
            embedded_snapshot = sprint2_result.get("retrieval_snapshot", [])
            if not isinstance(embedded_snapshot, list):
                raise ValueError("sprint2_result.retrieval_snapshot must be a list")
            retrieval_snapshot = copy.deepcopy(embedded_snapshot)
        request = AnalysisRequest.create(
            corpus_id=corpus_id,
            index_id=index_id,
            topic=str(sprint2_result.get("topic", "")),
            dimension=str(sprint2_result.get("dimension", "")),
            top_k=sprint2_result.get("top_k"),
            search_k=search_k,
            retrieval_policy_version=retrieval_policy_version,
            extraction_policy_version=extraction_policy_version,
            synthesis_policy_version=synthesis_policy_version,
        )
        logical_run_key = cls.compute_logical_run_key(
            request_id=request.request_id,
            software_commit=software_commit,
            haiku_model=haiku_model,
            sonnet_model=sonnet_model,
            prompt_hashes=prompt_hashes,
            client_policy_id=client_policy_id,
        )
        normalized_started_at = _normalize_utc_timestamp(started_at, "started_at")
        if run_id is None:
            timestamp = _timestamp_value(normalized_started_at).strftime("%Y%m%dT%H%M%SZ")
            run_id = f"{logical_run_key[:12]}-{timestamp}-{secrets.token_hex(4)}"
        return cls(
            schema_version=cls.SCHEMA_VERSION,
            run_id=run_id,
            logical_run_key=logical_run_key,
            started_at=normalized_started_at,
            completed_at=completed_at,
            software_commit=software_commit,
            corpus_id=corpus_id,
            index_id=index_id,
            request=request,
            haiku_model=dict(haiku_model),
            sonnet_model=dict(sonnet_model),
            prompt_hashes=dict(prompt_hashes),
            client_policy_id=client_policy_id,
            retrieval_snapshot=tuple(retrieval_snapshot),
            sprint2_result=dict(sprint2_result),
            usage=usage or {},
            latency_ms=latency_ms,
            extensions=extensions or {},
        )

    def to_sprint2_result(self) -> dict[str, JSONValue]:
        """Return a detached, lossless copy of the original analysis aggregate."""
        return copy.deepcopy(self.sprint2_result)

    def evidence_records(self) -> dict[str, dict[str, Any]]:
        """Expose linked evidence or explicit unavailability for legacy results."""
        return evidence_records_from_result(
            self.sprint2_result,
            self.retrieval_snapshot,
        )

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "logical_run_key": self.logical_run_key,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "software_commit": self.software_commit,
            "corpus_id": self.corpus_id,
            "index_id": self.index_id,
            "request": self.request.to_dict(),
            "haiku_model": copy.deepcopy(self.haiku_model),
            "sonnet_model": copy.deepcopy(self.sonnet_model),
            "prompt_hashes": copy.deepcopy(self.prompt_hashes),
            "client_policy_id": self.client_policy_id,
            "retrieval_snapshot": copy.deepcopy(list(self.retrieval_snapshot)),
            "sprint2_result": copy.deepcopy(self.sprint2_result),
            "usage": copy.deepcopy(self.usage),
            "latency_ms": self.latency_ms,
            "extensions": copy.deepcopy(self.extensions),
        }

    def to_json(self) -> str:
        return _json_text(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AnalysisRun:
        required = {
            "schema_version",
            "run_id",
            "logical_run_key",
            "started_at",
            "completed_at",
            "software_commit",
            "corpus_id",
            "index_id",
            "request",
            "haiku_model",
            "sonnet_model",
            "prompt_hashes",
            "client_policy_id",
            "retrieval_snapshot",
            "sprint2_result",
        }
        optional = {"usage", "latency_ms", "extensions"}
        _check_fields(value, required=required, optional=optional, name="AnalysisRun")
        if not isinstance(value["request"], Mapping):
            raise ValueError("AnalysisRun.request must be an object")
        if not isinstance(value["retrieval_snapshot"], list):
            raise ValueError("AnalysisRun.retrieval_snapshot must be a list")
        return cls(
            schema_version=value["schema_version"],
            run_id=value["run_id"],
            logical_run_key=value["logical_run_key"],
            started_at=value["started_at"],
            completed_at=value["completed_at"],
            software_commit=value["software_commit"],
            corpus_id=value["corpus_id"],
            index_id=value["index_id"],
            request=AnalysisRequest.from_dict(value["request"]),
            haiku_model=value["haiku_model"],
            sonnet_model=value["sonnet_model"],
            prompt_hashes=value["prompt_hashes"],
            client_policy_id=value["client_policy_id"],
            retrieval_snapshot=tuple(value["retrieval_snapshot"]),
            sprint2_result=value["sprint2_result"],
            usage=value.get("usage", {}),
            latency_ms=value.get("latency_ms"),
            extensions=value.get("extensions", {}),
        )

    @classmethod
    def from_json(cls, text: str) -> AnalysisRun:
        return cls.from_dict(_load_json_object(text))


@dataclass(frozen=True)
class WorkspaceExport:
    """Canonical workspace aggregate containing one corpus and its analysis runs."""

    schema_version: int
    exported_at: str
    corpus_manifest: CorpusManifest
    index_id: str
    analysis_runs: tuple[AnalysisRun, ...]
    extensions: dict[str, JSONValue] = field(default_factory=dict)

    SCHEMA_VERSION: ClassVar[int] = WORKSPACE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version, self.SCHEMA_VERSION, "schema_version")
        object.__setattr__(
            self,
            "exported_at",
            _normalize_utc_timestamp(self.exported_at, "exported_at"),
        )
        object.__setattr__(self, "index_id", _require_sha256(self.index_id, "index_id"))
        run_ids: set[str] = set()
        for run in self.analysis_runs:
            if not isinstance(run, AnalysisRun):
                raise TypeError("analysis_runs may contain only AnalysisRun values")
            if run.run_id in run_ids:
                raise ValueError(f"duplicate run_id: {run.run_id}")
            run_ids.add(run.run_id)
            if run.corpus_id != self.corpus_manifest.corpus_id:
                raise ValueError("analysis run corpus_id does not match the workspace corpus")
            if run.index_id != self.index_id:
                raise ValueError("analysis run index_id does not match the workspace index")
        extensions = _copy_json_value(self.extensions, "$.extensions")
        if not isinstance(extensions, dict):
            raise ValueError("extensions must be an object")
        object.__setattr__(self, "extensions", copy.deepcopy(extensions))

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "exported_at": self.exported_at,
            "corpus_manifest": self.corpus_manifest.to_dict(),
            "index_id": self.index_id,
            "analysis_runs": [run.to_dict() for run in self.analysis_runs],
            "extensions": copy.deepcopy(self.extensions),
        }

    def to_json(self) -> str:
        return _json_text(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> WorkspaceExport:
        required = {
            "schema_version",
            "exported_at",
            "corpus_manifest",
            "index_id",
            "analysis_runs",
        }
        _check_fields(value, required=required, optional={"extensions"}, name="WorkspaceExport")
        if not isinstance(value["corpus_manifest"], Mapping):
            raise ValueError("WorkspaceExport.corpus_manifest must be an object")
        if not isinstance(value["analysis_runs"], list):
            raise ValueError("WorkspaceExport.analysis_runs must be a list")
        return cls(
            schema_version=value["schema_version"],
            exported_at=value["exported_at"],
            corpus_manifest=CorpusManifest.from_dict(value["corpus_manifest"]),
            index_id=value["index_id"],
            analysis_runs=tuple(AnalysisRun.from_dict(run) for run in value["analysis_runs"]),
            extensions=value.get("extensions", {}),
        )

    @classmethod
    def from_json(cls, text: str) -> WorkspaceExport:
        return cls.from_dict(_load_json_object(text))


class ReviewSourceMode(str, Enum):
    """Public source vocabulary for the unified review operation."""

    FIXED_LOCAL = "fixed_local"
    ARXIV = "arxiv"


class ReviewStatus(str, Enum):
    """Truthful terminal state across every selected dimension."""

    SUCCESS = "success"
    PARTIAL = "partial"
    DEGRADED = "degraded"
    FAILED = "failed"


def _content_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _normalized_string_tuple(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be an array")
    return tuple(
        unicodedata.normalize("NFC", _require_non_empty_string(item, f"{name}[{index}]")).strip()
        for index, item in enumerate(value)
    )


@dataclass(frozen=True, slots=True)
class SelectedPaperIdentity:
    """One exact selected paper identity and source version."""

    paper_id: str
    source_version: str
    selection_id: str

    def __post_init__(self) -> None:
        paper_id = unicodedata.normalize(
            "NFC", _require_non_empty_string(self.paper_id, "paper_id").strip()
        )
        source_version = unicodedata.normalize(
            "NFC", _require_non_empty_string(self.source_version, "source_version").strip()
        )
        object.__setattr__(self, "paper_id", paper_id)
        object.__setattr__(self, "source_version", source_version)
        if self.selection_id != self.compute_id(paper_id, source_version):
            raise ValueError("selection_id does not match the selected paper identity")

    @staticmethod
    def compute_id(paper_id: str, source_version: str) -> str:
        return identity_digest(
            {
                "identity_type": "selected_paper",
                "identity_version": IDENTITY_VERSION,
                "paper_id": paper_id,
                "source_version": source_version,
            }
        )

    @classmethod
    def create(cls, *, paper_id: str, source_version: str) -> SelectedPaperIdentity:
        normalized_id = unicodedata.normalize(
            "NFC", _require_non_empty_string(paper_id, "paper_id").strip()
        )
        normalized_version = unicodedata.normalize(
            "NFC", _require_non_empty_string(source_version, "source_version").strip()
        )
        return cls(
            paper_id=normalized_id,
            source_version=normalized_version,
            selection_id=cls.compute_id(normalized_id, normalized_version),
        )

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "paper_id": self.paper_id,
            "source_version": self.source_version,
            "selection_id": self.selection_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SelectedPaperIdentity:
        required = {"paper_id", "source_version", "selection_id"}
        _check_fields(value, required=required, name="SelectedPaperIdentity")
        return cls(**{key: value[key] for key in required})


@dataclass(frozen=True, slots=True)
class ReviewIndexPolicy:
    """Typed index compatibility inputs bound into a generation request."""

    policy_id: str
    provider: str
    model: str
    revision: str
    dimension: int
    normalized: bool
    index_type: str
    metadata_schema_version: int

    def __post_init__(self) -> None:
        for name in ("provider", "model", "revision", "index_type"):
            object.__setattr__(self, name, _require_non_empty_string(getattr(self, name), name))
        _require_plain_int(self.dimension, "dimension", minimum=1)
        if not isinstance(self.normalized, bool):
            raise ValueError("normalized must be a boolean")
        _require_plain_int(
            self.metadata_schema_version,
            "metadata_schema_version",
            minimum=1,
        )
        if self.policy_id != identity_digest(self.identity_fields()):
            raise ValueError("policy_id does not match the review index policy")

    def identity_fields(self) -> dict[str, JSONValue]:
        return {
            "identity_type": "review_index_policy",
            "identity_version": IDENTITY_VERSION,
            "provider": self.provider,
            "model": self.model,
            "revision": self.revision,
            "dimension": self.dimension,
            "normalized": self.normalized,
            "index_type": self.index_type,
            "metadata_schema_version": self.metadata_schema_version,
        }

    @classmethod
    def create(
        cls,
        *,
        provider: str,
        model: str,
        revision: str,
        dimension: int,
        normalized: bool,
        index_type: str,
        metadata_schema_version: int,
    ) -> ReviewIndexPolicy:
        values: dict[str, JSONValue] = {
            "identity_type": "review_index_policy",
            "identity_version": IDENTITY_VERSION,
            "provider": provider,
            "model": model,
            "revision": revision,
            "dimension": dimension,
            "normalized": normalized,
            "index_type": index_type,
            "metadata_schema_version": metadata_schema_version,
        }
        return cls(
            policy_id=identity_digest(values),
            **{
                key: values[key]
                for key in values
                if key not in {"identity_type", "identity_version"}
            },
        )

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "policy_id": self.policy_id,
            "provider": self.provider,
            "model": self.model,
            "revision": self.revision,
            "dimension": self.dimension,
            "normalized": self.normalized,
            "index_type": self.index_type,
            "metadata_schema_version": self.metadata_schema_version,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ReviewIndexPolicy:
        required = {
            "policy_id",
            "provider",
            "model",
            "revision",
            "dimension",
            "normalized",
            "index_type",
            "metadata_schema_version",
        }
        _check_fields(value, required=required, name="ReviewIndexPolicy")
        return cls(**{key: value[key] for key in required})


@dataclass(frozen=True, slots=True)
class ReviewModelIdentity:
    id: str
    revision: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _require_non_empty_string(self.id, "model.id"))
        object.__setattr__(
            self,
            "revision",
            _require_non_empty_string(self.revision, "model.revision"),
        )

    def to_dict(self) -> dict[str, JSONValue]:
        return {"id": self.id, "revision": self.revision}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ReviewModelIdentity:
        _check_fields(value, required={"id", "revision"}, name="ReviewModelIdentity")
        return cls(id=value["id"], revision=value["revision"])


@dataclass(frozen=True, slots=True)
class ReviewPromptHashes:
    extraction: str
    synthesis: str
    repair: str

    def __post_init__(self) -> None:
        for name in ("extraction", "synthesis", "repair"):
            object.__setattr__(self, name, _require_sha256(getattr(self, name), name))

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "extraction": self.extraction,
            "synthesis": self.synthesis,
            "repair": self.repair,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ReviewPromptHashes:
        required = {"extraction", "synthesis", "repair"}
        _check_fields(value, required=required, name="ReviewPromptHashes")
        return cls(**{key: value[key] for key in required})


@dataclass(frozen=True, slots=True)
class ReviewAnalysisPolicy:
    """Every accepted analysis input that participates in logical-run identity."""

    policy_id: str
    software_commit: str
    top_k: int
    search_k: int
    retrieval_policy_version: str
    extraction_policy_version: str
    synthesis_policy_version: str
    client_policy_id: str
    haiku_model: ReviewModelIdentity
    sonnet_model: ReviewModelIdentity
    prompt_hashes: ReviewPromptHashes

    def __post_init__(self) -> None:
        if (
            not isinstance(self.software_commit, str)
            or _COMMIT_RE.fullmatch(self.software_commit) is None
        ):
            raise ValueError("software_commit must be a lowercase Git object ID")
        _require_plain_int(self.top_k, "top_k", minimum=1)
        _require_plain_int(self.search_k, "search_k", minimum=1)
        for name in (
            "retrieval_policy_version",
            "extraction_policy_version",
            "synthesis_policy_version",
        ):
            object.__setattr__(self, name, _require_non_empty_string(getattr(self, name), name))
        object.__setattr__(
            self,
            "client_policy_id",
            _require_sha256(self.client_policy_id, "client_policy_id"),
        )
        if not isinstance(self.haiku_model, ReviewModelIdentity):
            raise TypeError("haiku_model must be a ReviewModelIdentity")
        if not isinstance(self.sonnet_model, ReviewModelIdentity):
            raise TypeError("sonnet_model must be a ReviewModelIdentity")
        if not isinstance(self.prompt_hashes, ReviewPromptHashes):
            raise TypeError("prompt_hashes must be ReviewPromptHashes")
        if self.policy_id != identity_digest(self.identity_fields()):
            raise ValueError("policy_id does not match the review analysis policy")

    def identity_fields(self) -> dict[str, JSONValue]:
        return {
            "identity_type": "review_analysis_policy",
            "identity_version": IDENTITY_VERSION,
            "software_commit": self.software_commit,
            "top_k": self.top_k,
            "search_k": self.search_k,
            "retrieval_policy_version": self.retrieval_policy_version,
            "extraction_policy_version": self.extraction_policy_version,
            "synthesis_policy_version": self.synthesis_policy_version,
            "client_policy_id": self.client_policy_id,
            "haiku_model": self.haiku_model.to_dict(),
            "sonnet_model": self.sonnet_model.to_dict(),
            "prompt_hashes": self.prompt_hashes.to_dict(),
        }

    @classmethod
    def create(
        cls,
        *,
        software_commit: str,
        top_k: int,
        search_k: int,
        retrieval_policy_version: str,
        extraction_policy_version: str,
        synthesis_policy_version: str,
        client_policy_id: str,
        haiku_model: ReviewModelIdentity,
        sonnet_model: ReviewModelIdentity,
        prompt_hashes: ReviewPromptHashes,
    ) -> ReviewAnalysisPolicy:
        identity = {
            "identity_type": "review_analysis_policy",
            "identity_version": IDENTITY_VERSION,
            "software_commit": software_commit,
            "top_k": top_k,
            "search_k": search_k,
            "retrieval_policy_version": retrieval_policy_version,
            "extraction_policy_version": extraction_policy_version,
            "synthesis_policy_version": synthesis_policy_version,
            "client_policy_id": client_policy_id,
            "haiku_model": haiku_model.to_dict(),
            "sonnet_model": sonnet_model.to_dict(),
            "prompt_hashes": prompt_hashes.to_dict(),
        }
        return cls(
            policy_id=identity_digest(identity),
            software_commit=software_commit,
            top_k=top_k,
            search_k=search_k,
            retrieval_policy_version=retrieval_policy_version,
            extraction_policy_version=extraction_policy_version,
            synthesis_policy_version=synthesis_policy_version,
            client_policy_id=client_policy_id,
            haiku_model=haiku_model,
            sonnet_model=sonnet_model,
            prompt_hashes=prompt_hashes,
        )

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "policy_id": self.policy_id,
            "software_commit": self.software_commit,
            "top_k": self.top_k,
            "search_k": self.search_k,
            "retrieval_policy_version": self.retrieval_policy_version,
            "extraction_policy_version": self.extraction_policy_version,
            "synthesis_policy_version": self.synthesis_policy_version,
            "client_policy_id": self.client_policy_id,
            "haiku_model": self.haiku_model.to_dict(),
            "sonnet_model": self.sonnet_model.to_dict(),
            "prompt_hashes": self.prompt_hashes.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ReviewAnalysisPolicy:
        required = {
            "policy_id",
            "software_commit",
            "top_k",
            "search_k",
            "retrieval_policy_version",
            "extraction_policy_version",
            "synthesis_policy_version",
            "client_policy_id",
            "haiku_model",
            "sonnet_model",
            "prompt_hashes",
        }
        _check_fields(value, required=required, name="ReviewAnalysisPolicy")
        for name in ("haiku_model", "sonnet_model", "prompt_hashes"):
            if not isinstance(value[name], Mapping):
                raise ValueError(f"ReviewAnalysisPolicy.{name} must be an object")
        return cls(
            policy_id=value["policy_id"],
            software_commit=value["software_commit"],
            top_k=value["top_k"],
            search_k=value["search_k"],
            retrieval_policy_version=value["retrieval_policy_version"],
            extraction_policy_version=value["extraction_policy_version"],
            synthesis_policy_version=value["synthesis_policy_version"],
            client_policy_id=value["client_policy_id"],
            haiku_model=ReviewModelIdentity.from_dict(value["haiku_model"]),
            sonnet_model=ReviewModelIdentity.from_dict(value["sonnet_model"]),
            prompt_hashes=ReviewPromptHashes.from_dict(value["prompt_hashes"]),
        )


def _canonical_dimensions(value: Sequence[str]) -> tuple[str, ...]:
    supplied = tuple(value)
    if not supplied:
        raise ValueError("at least one canonical dimension must be selected")
    if len(supplied) != len(set(supplied)):
        raise ValueError("selected dimensions must be unique")
    unknown = set(supplied) - VALID_DIMENSIONS
    if unknown:
        raise ValueError(f"unknown canonical dimensions: {sorted(unknown)}")
    return tuple(dimension for dimension in CANONICAL_DIMENSIONS if dimension in supplied)


@dataclass(frozen=True, slots=True)
class GenerateReviewRequest:
    """Strict immutable public input for one unified review generation."""

    schema_version: int
    request_id: str
    source_mode: ReviewSourceMode
    topic: str
    selected_papers: tuple[SelectedPaperIdentity, ...]
    dimensions: tuple[str, ...]
    index_policy: ReviewIndexPolicy
    analysis_policy: ReviewAnalysisPolicy

    SCHEMA_VERSION: ClassVar[int] = GENERATE_REVIEW_REQUEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version, self.SCHEMA_VERSION, "schema_version")
        try:
            source_mode = ReviewSourceMode(self.source_mode)
        except ValueError as exc:
            raise ValueError("source_mode must be fixed_local or arxiv") from exc
        object.__setattr__(self, "source_mode", source_mode)
        topic = unicodedata.normalize("NFC", _require_non_empty_string(self.topic, "topic").strip())
        object.__setattr__(self, "topic", topic)
        papers = tuple(self.selected_papers)
        if not papers or any(not isinstance(paper, SelectedPaperIdentity) for paper in papers):
            raise ValueError("selected_papers must contain at least one typed paper identity")
        if len({paper.paper_id for paper in papers}) != len(papers):
            raise ValueError("selected paper IDs must be unique")
        if papers != tuple(
            sorted(papers, key=lambda paper: (paper.paper_id, paper.source_version))
        ):
            raise ValueError("selected_papers must use canonical paper identity order")
        object.__setattr__(self, "selected_papers", papers)
        dimensions = _canonical_dimensions(self.dimensions)
        if dimensions != tuple(self.dimensions):
            raise ValueError("dimensions must use canonical order")
        object.__setattr__(self, "dimensions", dimensions)
        if not isinstance(self.index_policy, ReviewIndexPolicy):
            raise TypeError("index_policy must be a ReviewIndexPolicy")
        if not isinstance(self.analysis_policy, ReviewAnalysisPolicy):
            raise TypeError("analysis_policy must be a ReviewAnalysisPolicy")
        if self.request_id != identity_digest(self.identity_fields()):
            raise ValueError("request_id does not match the generate-review request identity")

    def identity_fields(self) -> dict[str, JSONValue]:
        return {
            "identity_type": "generate_review_request",
            "identity_version": IDENTITY_VERSION,
            "schema_version": self.schema_version,
            "source_mode": self.source_mode.value,
            "topic": self.topic,
            "selected_papers": [paper.to_dict() for paper in self.selected_papers],
            "dimensions": list(self.dimensions),
            "index_policy_id": self.index_policy.policy_id,
            "analysis_policy_id": self.analysis_policy.policy_id,
        }

    @classmethod
    def create(
        cls,
        *,
        source_mode: str | ReviewSourceMode,
        topic: str,
        selected_papers: Sequence[SelectedPaperIdentity],
        index_policy: ReviewIndexPolicy,
        analysis_policy: ReviewAnalysisPolicy,
        dimensions: Sequence[str] | None = None,
    ) -> GenerateReviewRequest:
        try:
            normalized_source = ReviewSourceMode(source_mode)
        except ValueError as exc:
            raise ValueError("source_mode must be fixed_local or arxiv") from exc
        normalized_topic = unicodedata.normalize(
            "NFC", _require_non_empty_string(topic, "topic").strip()
        )
        papers = tuple(
            sorted(tuple(selected_papers), key=lambda paper: (paper.paper_id, paper.source_version))
        )
        normalized_dimensions = (
            tuple(CANONICAL_DIMENSIONS)
            if dimensions is None
            else _canonical_dimensions(tuple(dimensions))
        )
        identity = {
            "identity_type": "generate_review_request",
            "identity_version": IDENTITY_VERSION,
            "schema_version": cls.SCHEMA_VERSION,
            "source_mode": normalized_source.value,
            "topic": normalized_topic,
            "selected_papers": [paper.to_dict() for paper in papers],
            "dimensions": list(normalized_dimensions),
            "index_policy_id": index_policy.policy_id,
            "analysis_policy_id": analysis_policy.policy_id,
        }
        return cls(
            schema_version=cls.SCHEMA_VERSION,
            request_id=identity_digest(identity),
            source_mode=normalized_source,
            topic=normalized_topic,
            selected_papers=papers,
            dimensions=normalized_dimensions,
            index_policy=index_policy,
            analysis_policy=analysis_policy,
        )

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "request_id": self.request_id,
            "source_mode": self.source_mode.value,
            "topic": self.topic,
            "selected_papers": [paper.to_dict() for paper in self.selected_papers],
            "dimensions": list(self.dimensions),
            "index_policy": self.index_policy.to_dict(),
            "analysis_policy": self.analysis_policy.to_dict(),
        }

    def to_json(self) -> str:
        return _json_text(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> GenerateReviewRequest:
        required = {
            "schema_version",
            "request_id",
            "source_mode",
            "topic",
            "selected_papers",
            "dimensions",
            "index_policy",
            "analysis_policy",
        }
        _check_fields(value, required=required, name="GenerateReviewRequest")
        if not isinstance(value["selected_papers"], list):
            raise ValueError("GenerateReviewRequest.selected_papers must be a list")
        if not isinstance(value["dimensions"], list):
            raise ValueError("GenerateReviewRequest.dimensions must be a list")
        if not isinstance(value["index_policy"], Mapping):
            raise ValueError("GenerateReviewRequest.index_policy must be an object")
        if not isinstance(value["analysis_policy"], Mapping):
            raise ValueError("GenerateReviewRequest.analysis_policy must be an object")
        return cls(
            schema_version=value["schema_version"],
            request_id=value["request_id"],
            source_mode=value["source_mode"],
            topic=value["topic"],
            selected_papers=tuple(
                SelectedPaperIdentity.from_dict(paper) for paper in value["selected_papers"]
            ),
            dimensions=tuple(value["dimensions"]),
            index_policy=ReviewIndexPolicy.from_dict(value["index_policy"]),
            analysis_policy=ReviewAnalysisPolicy.from_dict(value["analysis_policy"]),
        )

    @classmethod
    def from_json(cls, text: str) -> GenerateReviewRequest:
        return cls.from_dict(_load_json_object(text))


@dataclass(frozen=True, slots=True)
class ReviewDimensionOutcome:
    dimension: str
    status: ReviewStatus
    analysis_request_id: str
    run_id: str | None
    logical_run_key: str | None
    reused: bool
    warnings: tuple[str, ...] = ()
    error_code: str | None = None
    message: str | None = None
    resumable: bool = False
    failure: ApplicationErrorRecord | None = None

    def __post_init__(self) -> None:
        if self.dimension not in VALID_DIMENSIONS:
            raise ValueError("dimension outcome must use a canonical dimension")
        try:
            status = ReviewStatus(self.status)
        except ValueError as exc:
            raise ValueError("dimension outcome status is invalid") from exc
        object.__setattr__(self, "status", status)
        object.__setattr__(
            self,
            "analysis_request_id",
            _require_sha256(self.analysis_request_id, "analysis_request_id"),
        )
        if not isinstance(self.reused, bool) or not isinstance(self.resumable, bool):
            raise ValueError("reused and resumable must be booleans")
        warnings = _normalized_string_tuple(self.warnings, "warnings")
        object.__setattr__(self, "warnings", warnings)
        if (self.run_id is None) != (self.logical_run_key is None):
            raise ValueError("run_id and logical_run_key must be present together")
        if self.logical_run_key is not None:
            _require_sha256(self.logical_run_key, "logical_run_key")
            _require_non_empty_string(self.run_id, "run_id")
        if status is not ReviewStatus.FAILED and self.run_id is None:
            raise ValueError("non-failed dimension outcomes require an authoritative run")
        if (
            self.error_code is not None
            and re.fullmatch(r"[a-z][a-z0-9_]{1,63}", self.error_code) is None
        ):
            raise ValueError("error_code must be a stable lowercase identifier")
        if self.message is not None:
            object.__setattr__(self, "message", _require_non_empty_string(self.message, "message"))
        if self.run_id is None and (self.error_code is None or self.message is None):
            raise ValueError("a failed dimension without a run requires a stable error record")
        if self.failure is not None:
            if not isinstance(self.failure, ApplicationErrorRecord):
                raise TypeError("failure must be an ApplicationErrorRecord")
            if self.error_code != self.failure.code or self.message != self.failure.user_action:
                raise ValueError("failure record must match the public error code and action")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "dimension": self.dimension,
            "status": self.status.value,
            "analysis_request_id": self.analysis_request_id,
            "run_id": self.run_id,
            "logical_run_key": self.logical_run_key,
            "reused": self.reused,
            "warnings": list(self.warnings),
            "error_code": self.error_code,
            "message": self.message,
            "resumable": self.resumable,
            "failure": self.failure.to_dict() if self.failure is not None else None,
        }

    def identity_fields(self) -> dict[str, JSONValue]:
        """Exclude only the execution disposition from normative result identity."""
        value = self.to_dict()
        value.pop("reused")
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ReviewDimensionOutcome:
        required = {
            "dimension",
            "status",
            "analysis_request_id",
            "run_id",
            "logical_run_key",
            "reused",
            "warnings",
            "error_code",
            "message",
            "resumable",
            "failure",
        }
        _check_fields(value, required=required, name="ReviewDimensionOutcome")
        if not isinstance(value["warnings"], list):
            raise ValueError("ReviewDimensionOutcome.warnings must be a list")
        failure = value["failure"]
        if failure is not None:
            if not isinstance(failure, Mapping):
                raise ValueError("ReviewDimensionOutcome.failure must be an object or null")
            failure_fields = {
                "stage",
                "category",
                "code",
                "retry_safe",
                "terminal",
                "retry_exhausted",
                "user_action",
                "provider_status_code",
                "provider_request_id",
            }
            _check_fields(failure, required=failure_fields, name="ApplicationErrorRecord")
            if failure["stage"] not in {"client", "extraction", "synthesis", "repair"}:
                raise ValueError("ApplicationErrorRecord.stage is invalid")
            if failure["category"] not in {
                "authentication",
                "authorization",
                "configuration",
                "provider_request",
                "provider_response",
                "provider_server",
                "provider_unknown",
                "rate_limit",
                "timeout",
                "transport",
            }:
                raise ValueError("ApplicationErrorRecord.category is invalid")
            if not isinstance(failure["retry_safe"], bool) or not isinstance(
                failure["terminal"], bool
            ):
                raise ValueError("ApplicationErrorRecord boolean fields are invalid")
            if failure["retry_exhausted"] is not None and not isinstance(
                failure["retry_exhausted"], bool
            ):
                raise ValueError("ApplicationErrorRecord.retry_exhausted is invalid")
            failure = ApplicationErrorRecord(**{key: failure[key] for key in failure_fields})
        return cls(
            dimension=value["dimension"],
            status=value["status"],
            analysis_request_id=value["analysis_request_id"],
            run_id=value["run_id"],
            logical_run_key=value["logical_run_key"],
            reused=value["reused"],
            warnings=tuple(value["warnings"]),
            error_code=value["error_code"],
            message=value["message"],
            resumable=value["resumable"],
            failure=failure,
        )


def review_status_for_outcomes(outcomes: Sequence[ReviewDimensionOutcome]) -> ReviewStatus:
    statuses = tuple(outcome.status for outcome in outcomes)
    if not statuses or all(status is ReviewStatus.FAILED for status in statuses):
        return ReviewStatus.FAILED
    if ReviewStatus.FAILED in statuses or ReviewStatus.PARTIAL in statuses:
        return ReviewStatus.PARTIAL
    if ReviewStatus.DEGRADED in statuses:
        return ReviewStatus.DEGRADED
    return ReviewStatus.SUCCESS


@dataclass(frozen=True, slots=True)
class GenerateReviewResult:
    """Validated source-neutral result retaining authoritative internal evidence."""

    schema_version: int
    result_id: str
    request: GenerateReviewRequest
    status: ReviewStatus
    corpus_id: str
    index_id: str
    index_generation: str
    analysis_requests: tuple[AnalysisRequest, ...]
    analysis_runs: tuple[AnalysisRun, ...]
    dimension_outcomes: tuple[ReviewDimensionOutcome, ...]
    matrix_sha256: str
    workspace_export_sha256: str
    workspace_export: WorkspaceExport
    literature_review: str
    literature_review_sha256: str
    warnings: tuple[str, ...]
    resume_dimensions: tuple[str, ...]

    SCHEMA_VERSION: ClassVar[int] = GENERATE_REVIEW_RESULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        from src.output import (
            canonical_workspace_json_bytes,
            render_literature_review,
            validate_workspace_export,
            workspace_export_to_dict,
        )

        _require_schema_version(self.schema_version, self.SCHEMA_VERSION, "schema_version")
        if not isinstance(self.request, GenerateReviewRequest):
            raise TypeError("request must be a GenerateReviewRequest")
        try:
            status = ReviewStatus(self.status)
        except ValueError as exc:
            raise ValueError("review result status is invalid") from exc
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "corpus_id", _require_sha256(self.corpus_id, "corpus_id"))
        object.__setattr__(self, "index_id", _require_sha256(self.index_id, "index_id"))
        object.__setattr__(
            self,
            "index_generation",
            _require_non_empty_string(self.index_generation, "index_generation"),
        )
        requests = tuple(self.analysis_requests)
        runs = tuple(self.analysis_runs)
        outcomes = tuple(self.dimension_outcomes)
        if any(not isinstance(item, AnalysisRequest) for item in requests):
            raise TypeError("analysis_requests must contain only AnalysisRequest values")
        if any(not isinstance(item, AnalysisRun) for item in runs):
            raise TypeError("analysis_runs must contain only AnalysisRun values")
        if any(not isinstance(item, ReviewDimensionOutcome) for item in outcomes):
            raise TypeError("dimension_outcomes must contain only ReviewDimensionOutcome values")
        object.__setattr__(self, "analysis_requests", requests)
        object.__setattr__(self, "analysis_runs", runs)
        object.__setattr__(self, "dimension_outcomes", outcomes)
        if tuple(item.dimension for item in outcomes) != self.request.dimensions:
            raise ValueError("dimension outcomes must cover the exact selected dimensions")
        if tuple(item.dimension for item in requests) != self.request.dimensions:
            raise ValueError("analysis requests must cover the exact selected dimensions")
        request_by_id = {item.request_id: item for item in requests}
        if len(request_by_id) != len(requests):
            raise ValueError("analysis request IDs must be unique")
        if any(outcome.analysis_request_id not in request_by_id for outcome in outcomes):
            raise ValueError("dimension outcome refers to an unknown analysis request")
        run_by_id = {run.run_id: run for run in runs}
        if len(run_by_id) != len(runs):
            raise ValueError("analysis run IDs must be unique")
        selected_run_ids = {outcome.run_id for outcome in outcomes if outcome.run_id is not None}
        if selected_run_ids != set(run_by_id):
            raise ValueError("analysis_runs must be the exact authoritative outcome runs")
        policy = self.request.analysis_policy
        for analysis_request in requests:
            if (
                analysis_request.corpus_id != self.corpus_id
                or analysis_request.index_id != self.index_id
                or analysis_request.topic != self.request.topic
                or analysis_request.top_k != policy.top_k
                or analysis_request.search_k != policy.search_k
                or analysis_request.retrieval_policy_version != policy.retrieval_policy_version
                or analysis_request.extraction_policy_version != policy.extraction_policy_version
                or analysis_request.synthesis_policy_version != policy.synthesis_policy_version
            ):
                raise ValueError("analysis request does not match the generation request")
        for outcome in outcomes:
            if request_by_id[outcome.analysis_request_id].dimension != outcome.dimension:
                raise ValueError("dimension outcome request identity is mismatched")
            if outcome.run_id is None:
                continue
            run = run_by_id[outcome.run_id]
            if (
                run.logical_run_key != outcome.logical_run_key
                or run.request.request_id != outcome.analysis_request_id
                or run.software_commit != policy.software_commit
                or run.client_policy_id != policy.client_policy_id
                or run.haiku_model != policy.haiku_model.to_dict()
                or run.sonnet_model != policy.sonnet_model.to_dict()
                or run.prompt_hashes != policy.prompt_hashes.to_dict()
                or run.sprint2_result["status"] != outcome.status.value
            ):
                raise ValueError("dimension outcome does not match its authoritative run")
        if review_status_for_outcomes(outcomes) is not status:
            raise ValueError("review result status does not match dimension outcomes")
        expected_resume = tuple(
            dimension
            for dimension in self.request.dimensions
            if next(item for item in outcomes if item.dimension == dimension).resumable
        )
        if tuple(self.resume_dimensions) != expected_resume:
            raise ValueError("resume_dimensions does not match resumable outcomes")
        warnings = _normalized_string_tuple(self.warnings, "warnings")
        object.__setattr__(self, "warnings", warnings)
        if not isinstance(self.workspace_export, WorkspaceExport):
            raise TypeError("workspace_export must be a WorkspaceExport")
        validate_workspace_export(self.workspace_export)
        if (
            self.workspace_export.corpus_manifest.corpus_id != self.corpus_id
            or self.workspace_export.index_id != self.index_id
            or self.workspace_export.analysis_runs != runs
        ):
            raise ValueError("workspace export identity does not match the review result")
        manifest_papers = tuple(
            sorted(
                (
                    SelectedPaperIdentity.create(
                        paper_id=str(paper["paper_id"]),
                        source_version=str(paper["source_version"]),
                    )
                    for paper in self.workspace_export.corpus_manifest.papers
                ),
                key=lambda paper: (paper.paper_id, paper.source_version),
            )
        )
        if manifest_papers != self.request.selected_papers:
            raise ValueError("workspace corpus does not match the exact paper selection")
        payload = workspace_export_to_dict(self.workspace_export)
        matrix = payload["literature_matrix"]
        expected_matrix_sha = _content_sha256(matrix)
        if self.matrix_sha256 != expected_matrix_sha:
            raise ValueError("matrix_sha256 does not match the canonical matrix")
        expected_export_sha = hashlib.sha256(
            canonical_workspace_json_bytes(self.workspace_export)
        ).hexdigest()
        if self.workspace_export_sha256 != expected_export_sha:
            raise ValueError("workspace_export_sha256 does not match canonical JSON")
        rendered = render_literature_review(self.workspace_export)
        if self.literature_review != rendered:
            raise ValueError("literature_review is not the deterministic canonical rendering")
        expected_review_sha = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
        if self.literature_review_sha256 != expected_review_sha:
            raise ValueError("literature_review_sha256 does not match the rendered review")
        if self.result_id != identity_digest(self.identity_fields()):
            raise ValueError("result_id does not match the generate-review result identity")

    def identity_fields(self) -> dict[str, JSONValue]:
        return {
            "identity_type": "generate_review_result",
            "identity_version": IDENTITY_VERSION,
            "schema_version": self.schema_version,
            "request_id": self.request.request_id,
            "status": self.status.value,
            "corpus_id": self.corpus_id,
            "index_id": self.index_id,
            "index_generation": self.index_generation,
            "analysis_request_ids": [item.request_id for item in self.analysis_requests],
            "dimension_outcomes": [item.identity_fields() for item in self.dimension_outcomes],
            "matrix_sha256": self.matrix_sha256,
            "workspace_export_sha256": self.workspace_export_sha256,
            "literature_review_sha256": self.literature_review_sha256,
            "warnings": list(self.warnings),
            "resume_dimensions": list(self.resume_dimensions),
        }

    @classmethod
    def create(
        cls,
        *,
        request: GenerateReviewRequest,
        corpus_id: str,
        index_id: str,
        index_generation: str,
        analysis_requests: Sequence[AnalysisRequest],
        analysis_runs: Sequence[AnalysisRun],
        dimension_outcomes: Sequence[ReviewDimensionOutcome],
        workspace_export: WorkspaceExport,
        literature_review: str,
        warnings: Sequence[str],
    ) -> GenerateReviewResult:
        from src.output import canonical_workspace_json_bytes, workspace_export_to_dict

        outcomes = tuple(dimension_outcomes)
        matrix_sha256 = _content_sha256(
            workspace_export_to_dict(workspace_export)["literature_matrix"]
        )
        workspace_export_sha256 = hashlib.sha256(
            canonical_workspace_json_bytes(workspace_export)
        ).hexdigest()
        literature_review_sha256 = hashlib.sha256(literature_review.encode("utf-8")).hexdigest()
        status = review_status_for_outcomes(outcomes)
        resume_dimensions = tuple(item.dimension for item in outcomes if item.resumable)
        values = {
            "schema_version": cls.SCHEMA_VERSION,
            "request": request,
            "status": status,
            "corpus_id": corpus_id,
            "index_id": index_id,
            "index_generation": index_generation,
            "analysis_requests": tuple(analysis_requests),
            "analysis_runs": tuple(analysis_runs),
            "dimension_outcomes": outcomes,
            "matrix_sha256": matrix_sha256,
            "workspace_export_sha256": workspace_export_sha256,
            "workspace_export": workspace_export,
            "literature_review": literature_review,
            "literature_review_sha256": literature_review_sha256,
            "warnings": tuple(warnings),
            "resume_dimensions": resume_dimensions,
        }
        result_identity = {
            "identity_type": "generate_review_result",
            "identity_version": IDENTITY_VERSION,
            "schema_version": cls.SCHEMA_VERSION,
            "request_id": request.request_id,
            "status": status.value,
            "corpus_id": corpus_id,
            "index_id": index_id,
            "index_generation": index_generation,
            "analysis_request_ids": [item.request_id for item in analysis_requests],
            "dimension_outcomes": [item.identity_fields() for item in outcomes],
            "matrix_sha256": matrix_sha256,
            "workspace_export_sha256": workspace_export_sha256,
            "literature_review_sha256": literature_review_sha256,
            "warnings": list(warnings),
            "resume_dimensions": list(resume_dimensions),
        }
        return cls(result_id=identity_digest(result_identity), **values)

    def to_dict(self) -> dict[str, JSONValue]:
        from src.output import workspace_export_to_dict

        return {
            "schema_version": self.schema_version,
            "result_id": self.result_id,
            "request": self.request.to_dict(),
            "status": self.status.value,
            "corpus_id": self.corpus_id,
            "index_id": self.index_id,
            "index_generation": self.index_generation,
            "analysis_requests": [item.to_dict() for item in self.analysis_requests],
            "analysis_runs": [item.to_dict() for item in self.analysis_runs],
            "dimension_outcomes": [item.to_dict() for item in self.dimension_outcomes],
            "matrix_sha256": self.matrix_sha256,
            "workspace_export_sha256": self.workspace_export_sha256,
            "workspace_export": workspace_export_to_dict(self.workspace_export),
            "literature_review": self.literature_review,
            "literature_review_sha256": self.literature_review_sha256,
            "warnings": list(self.warnings),
            "resume_dimensions": list(self.resume_dimensions),
        }

    def to_json(self) -> str:
        return _json_text(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> GenerateReviewResult:
        from src.output import load_workspace_export

        required = {
            "schema_version",
            "result_id",
            "request",
            "status",
            "corpus_id",
            "index_id",
            "index_generation",
            "analysis_requests",
            "analysis_runs",
            "dimension_outcomes",
            "matrix_sha256",
            "workspace_export_sha256",
            "workspace_export",
            "literature_review",
            "literature_review_sha256",
            "warnings",
            "resume_dimensions",
        }
        _check_fields(value, required=required, name="GenerateReviewResult")
        for name in ("request", "workspace_export"):
            if not isinstance(value[name], Mapping):
                raise ValueError(f"GenerateReviewResult.{name} must be an object")
        for name in (
            "analysis_requests",
            "analysis_runs",
            "dimension_outcomes",
            "warnings",
            "resume_dimensions",
        ):
            if not isinstance(value[name], list):
                raise ValueError(f"GenerateReviewResult.{name} must be a list")
        workspace_bytes = json.dumps(
            value["workspace_export"],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return cls(
            schema_version=value["schema_version"],
            result_id=value["result_id"],
            request=GenerateReviewRequest.from_dict(value["request"]),
            status=value["status"],
            corpus_id=value["corpus_id"],
            index_id=value["index_id"],
            index_generation=value["index_generation"],
            analysis_requests=tuple(
                AnalysisRequest.from_dict(item) for item in value["analysis_requests"]
            ),
            analysis_runs=tuple(AnalysisRun.from_dict(item) for item in value["analysis_runs"]),
            dimension_outcomes=tuple(
                ReviewDimensionOutcome.from_dict(item) for item in value["dimension_outcomes"]
            ),
            matrix_sha256=value["matrix_sha256"],
            workspace_export_sha256=value["workspace_export_sha256"],
            workspace_export=load_workspace_export(workspace_bytes),
            literature_review=value["literature_review"],
            literature_review_sha256=value["literature_review_sha256"],
            warnings=tuple(value["warnings"]),
            resume_dimensions=tuple(value["resume_dimensions"]),
        )

    @classmethod
    def from_json(cls, text: str) -> GenerateReviewResult:
        return cls.from_dict(_load_json_object(text))
