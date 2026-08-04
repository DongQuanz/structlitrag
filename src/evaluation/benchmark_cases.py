"""Strict contracts for the frozen paired review benchmark v2.

The v2 benchmark is additive.  It does not migrate or reinterpret the accepted
evaluation-manifest and retention schemas.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from src.application.models import IDENTITY_VERSION, JSONValue, canonical_json, identity_digest
from src.dimensions import CANONICAL_DIMENSIONS

from .manifest import (
    ensure_portable_json,
    load_strict_json_object,
    require_non_empty,
    require_plain_int,
    require_sha256,
)

BENCHMARK_SUITE_SCHEMA_VERSION = 2
BENCHMARK_QUESTION_SCHEMA_VERSION = 2
BENCHMARK_AUTHORITY_SCHEMA_VERSION = 1
BENCHMARK_PROTOCOL_VERSION = "review-benchmark-v2.0.0"
SOURCE_PAIR_ORDER = ("fixed_local", "arxiv_replay")

_ARXIV_ID_RE = re.compile(r"^(?P<base>\d{4}\.\d{4,5})v(?P<version>[1-9]\d*)$")
_QUESTION_ID_RE = re.compile(r"^RBV2-Q\d{3}$")
_CASE_KEY_RE = re.compile(r"^[a-z][a-z0-9-]{2,63}$")
_SECRET_VALUE_RE = re.compile(r"(?i)(?:sk-ant-|api[_-]?key\s*[:=]|bearer\s+[a-z0-9._-]{8,})")
_RAW_CONTENT_KEYS = frozenset(
    {
        "abstract",
        "chunk_text",
        "generated_output",
        "model_output",
        "paper_text",
        "provider_payload",
        "provider_request",
        "provider_response",
        "raw_text",
    }
)

_QUESTION_SET_FIELDS = frozenset(
    {
        "schema_version",
        "question_set_id",
        "protocol_version",
        "corpus_authority_id",
        "support_subset_question_ids",
        "questions",
    }
)
_QUESTION_FIELDS = frozenset(
    {
        "question_id",
        "topic",
        "dimension",
        "question",
        "reference_answer",
        "source_paper_ids",
        "reference_sha256",
        "ambiguity_status",
        "reference_audit_status",
        "paper_relevance",
    }
)
_RELEVANCE_FIELDS = frozenset({"paper_id", "label", "note"})
_CORPUS_AUTHORITY_FIELDS = frozenset(
    {
        "schema_version",
        "authority_id",
        "paper_set_id",
        "strategy",
        "ordered_paper_ids",
        "papers",
        "rights_policy",
        "redistribution",
        "local_evidence",
        "preparation",
    }
)
_PAPER_FIELDS = frozenset(
    {
        "paper_id",
        "source_version",
        "title",
        "authors",
        "year",
        "acquisition_url",
        "license_when_known",
        "rights_status",
        "pdf_sha256_when_local",
        "chunk_count",
        "content_sha256",
        "metadata_sha256",
    }
)
_REDISTRIBUTION_FIELDS = frozenset({"pdf", "extracted_text", "chunks", "index"})
_LOCAL_EVIDENCE_FIELDS = frozenset(
    {
        "chunks_artifact_sha256",
        "current_runtime_paper_count",
        "selected_paper_count",
        "corpus_manifest_present",
    }
)
_PREPARATION_FIELDS = frozenset({"execution_ready", "requirement"})
_REPLAY_AUTHORITY_FIELDS = frozenset(
    {
        "schema_version",
        "authority_id",
        "paper_set_id",
        "ordered_paper_ids",
        "metadata_snapshot_sha256",
        "metadata_fields",
        "dynamic_search_order_authoritative",
        "network_required",
        "replay_policy",
    }
)
_PROTOCOL_FIELDS = frozenset(
    {
        "schema_version",
        "protocol_version",
        "protocol_id",
        "freeze_state",
        "corpus_strategy",
        "canonical_dimensions",
        "source_pair_order",
        "case_order",
        "support_subset_question_ids",
        "subset_selection_rule",
        "post_output_change_policy",
        "live_discovery_smoke",
        "budget",
    }
)
_LIVE_SMOKE_FIELDS = frozenset({"included", "authoritative", "network_budget_requests"})
_BUDGET_FIELDS = frozenset(
    {
        "logical_case_count",
        "paired_source_run_count",
        "scheduled_dimension_run_count",
        "paper_count_per_dimension",
        "max_extraction_calls_per_dimension",
        "max_synthesis_calls_per_dimension",
        "max_repair_calls_per_dimension",
        "max_transport_retries",
        "max_logical_provider_calls",
        "max_transport_attempts",
        "paid_execution_authorized",
        "monetary_budget_usd",
    }
)
_QUESTION_ARTIFACT_FIELDS = frozenset({"reference", "hash_mode", "sha256", "question_set_id"})
_CASE_FIELDS = frozenset(
    {
        "case_schema_version",
        "case_id",
        "case_key",
        "case_kind",
        "protocol_version",
        "topic",
        "question_ids",
        "dimensions",
        "inclusion_rationale",
        "rights_posture",
        "ordered_paper_ids",
        "expected_source_ids",
        "source_pair",
        "run_budget",
    }
)
_SOURCE_FIELDS = frozenset(
    {
        "source_mode",
        "authority_id",
        "paper_set_id",
        "ordered_paper_ids",
        "expected_source_ids",
        "dynamic_search_order_authoritative",
    }
)
_RUN_BUDGET_FIELDS = frozenset(
    {
        "paired_source_runs",
        "scheduled_dimension_runs",
        "max_logical_provider_calls",
        "max_transport_attempts",
    }
)
_SUITE_FIELDS = frozenset(
    {
        "schema_version",
        "suite_id",
        "protocol",
        "question_artifact",
        "corpus_authority",
        "replay_authority",
        "cases",
    }
)


def _exact_fields(value: Mapping[str, Any], expected: frozenset[str], name: str) -> None:
    missing = expected - set(value)
    unknown = set(value) - expected
    if missing:
        raise ValueError(f"{name} is missing fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"{name} has unknown fields: {sorted(unknown)}")


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return value


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _identity(identity_type: str, value: Mapping[str, Any], *, omit: str) -> str:
    return identity_digest(
        {
            "identity_type": identity_type,
            "identity_version": IDENTITY_VERSION,
            **{key: item for key, item in value.items() if key != omit},
        }
    )


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _reject_leaks(value: Any, name: str = "$") -> None:
    if isinstance(value, str):
        if _SECRET_VALUE_RE.search(value):
            raise ValueError(f"secret-shaped value is forbidden at {name}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _reject_leaks(item, f"{name}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = re.sub(r"[^a-z0-9]+", "_", key.casefold()).strip("_")
            if normalized in _RAW_CONTENT_KEYS:
                raise ValueError(f"raw content field is forbidden at {name}: {key}")
            _reject_leaks(item, f"{name}.{key}")


def _safe_document(value: Mapping[str, Any]) -> dict[str, JSONValue]:
    safe = ensure_portable_json(value)
    if not isinstance(safe, dict):
        raise ValueError("benchmark document must be an object")
    _reject_leaks(safe)
    return safe


def _ordered_texts(value: Any, name: str, *, limit: int = 500) -> tuple[str, ...]:
    items = _list(value, name)
    normalized = tuple(
        require_non_empty(item, f"{name}[{index}]", limit=limit) for index, item in enumerate(items)
    )
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{name} contains duplicate values")
    return normalized


def _paper_id(value: Any, name: str) -> str:
    paper_id = require_non_empty(value, name, limit=160)
    if _ARXIV_ID_RE.fullmatch(paper_id) is None:
        raise ValueError(f"{name} must be an explicitly versioned arXiv identifier")
    return paper_id


def _validate_paper(value: Any, index: int) -> dict[str, JSONValue]:
    name = f"corpus_authority.papers[{index}]"
    paper = _mapping(value, name)
    _exact_fields(paper, _PAPER_FIELDS, name)
    paper_id = _paper_id(paper["paper_id"], f"{name}.paper_id")
    source_version = require_non_empty(paper["source_version"], f"{name}.source_version")
    version = _ARXIV_ID_RE.fullmatch(paper_id)
    assert version is not None
    if source_version != f"v{version.group('version')}":
        raise ValueError(f"{name}.source_version does not match paper_id")
    authors = _ordered_texts(paper["authors"], f"{name}.authors", limit=300)
    if not authors:
        raise ValueError(f"{name}.authors must not be empty")
    acquisition_url = require_non_empty(
        paper["acquisition_url"], f"{name}.acquisition_url", limit=500
    )
    if acquisition_url != f"https://arxiv.org/abs/{paper_id}":
        raise ValueError(f"{name}.acquisition_url must identify the exact arXiv version")
    license_value = paper["license_when_known"]
    if license_value is not None:
        license_value = require_non_empty(license_value, f"{name}.license_when_known", limit=300)
    normalized: dict[str, JSONValue] = {
        "paper_id": paper_id,
        "source_version": source_version,
        "title": require_non_empty(paper["title"], f"{name}.title", limit=2000),
        "authors": list(authors),
        "year": require_plain_int(paper["year"], f"{name}.year", minimum=1900),
        "acquisition_url": acquisition_url,
        "license_when_known": license_value,
        "rights_status": require_non_empty(
            paper["rights_status"], f"{name}.rights_status", limit=300
        ),
        "pdf_sha256_when_local": require_sha256(
            paper["pdf_sha256_when_local"], f"{name}.pdf_sha256_when_local"
        ),
        "chunk_count": require_plain_int(paper["chunk_count"], f"{name}.chunk_count", minimum=1),
        "content_sha256": require_sha256(paper["content_sha256"], f"{name}.content_sha256"),
        "metadata_sha256": require_sha256(paper["metadata_sha256"], f"{name}.metadata_sha256"),
    }
    metadata_identity = {
        key: normalized[key]
        for key in (
            "paper_id",
            "source_version",
            "title",
            "authors",
            "year",
            "acquisition_url",
        )
    }
    if normalized["metadata_sha256"] != _canonical_sha256(metadata_identity):
        raise ValueError(f"{name}.metadata_sha256 does not match canonical metadata")
    return normalized


def _validate_corpus_authority(value: Any) -> dict[str, JSONValue]:
    authority = _mapping(value, "corpus_authority")
    _exact_fields(authority, _CORPUS_AUTHORITY_FIELDS, "corpus_authority")
    if authority["schema_version"] != BENCHMARK_AUTHORITY_SCHEMA_VERSION:
        raise ValueError("unsupported corpus authority schema")
    papers = [
        _validate_paper(item, index)
        for index, item in enumerate(_list(authority["papers"], "corpus_authority.papers"))
    ]
    if len(papers) != 5:
        raise ValueError("corpus authority must contain exactly five papers")
    paper_ids = tuple(str(paper["paper_id"]) for paper in papers)
    if paper_ids != tuple(sorted(paper_ids)):
        raise ValueError("corpus authority papers must use canonical paper ID order")
    supplied_order = _ordered_texts(
        authority["ordered_paper_ids"], "corpus_authority.ordered_paper_ids"
    )
    if supplied_order != paper_ids:
        raise ValueError("corpus authority paper order does not match paper records")
    paper_set_identity = {
        "identity_type": "review_benchmark_paper_set",
        "identity_version": IDENTITY_VERSION,
        "papers": [
            {key: paper[key] for key in ("paper_id", "source_version", "content_sha256")}
            for paper in papers
        ],
    }
    if authority["paper_set_id"] != identity_digest(paper_set_identity):
        raise ValueError("corpus authority paper_set_id mismatch")

    redistribution = _mapping(authority["redistribution"], "corpus_authority.redistribution")
    _exact_fields(redistribution, _REDISTRIBUTION_FIELDS, "corpus_authority.redistribution")
    if set(redistribution.values()) != {"prohibited"}:
        raise ValueError("all local corpus artifact redistribution must remain prohibited")

    evidence = _mapping(authority["local_evidence"], "corpus_authority.local_evidence")
    _exact_fields(evidence, _LOCAL_EVIDENCE_FIELDS, "corpus_authority.local_evidence")
    require_sha256(
        evidence["chunks_artifact_sha256"],
        "corpus_authority.local_evidence.chunks_artifact_sha256",
    )
    if require_plain_int(
        evidence["selected_paper_count"],
        "corpus_authority.local_evidence.selected_paper_count",
        minimum=1,
    ) != len(papers):
        raise ValueError("selected_paper_count does not match authority")
    if require_plain_int(
        evidence["current_runtime_paper_count"],
        "corpus_authority.local_evidence.current_runtime_paper_count",
        minimum=len(papers),
    ) < len(papers):
        raise ValueError("current runtime paper count cannot be smaller than the subset")
    if _boolean(
        evidence["corpus_manifest_present"],
        "corpus_authority.local_evidence.corpus_manifest_present",
    ):
        raise ValueError("T01 authority must not claim that the absent manifest is present")

    preparation = _mapping(authority["preparation"], "corpus_authority.preparation")
    _exact_fields(preparation, _PREPARATION_FIELDS, "corpus_authority.preparation")
    if _boolean(preparation["execution_ready"], "corpus_authority.preparation.execution_ready"):
        raise ValueError("T01 freeze must not claim execution readiness")
    require_non_empty(
        preparation["requirement"], "corpus_authority.preparation.requirement", limit=500
    )
    require_non_empty(authority["strategy"], "corpus_authority.strategy", limit=120)
    require_non_empty(authority["rights_policy"], "corpus_authority.rights_policy", limit=300)
    require_sha256(authority["authority_id"], "corpus_authority.authority_id")
    normalized = _safe_document(authority)
    if normalized["authority_id"] != _identity(
        "review_benchmark_corpus_authority", normalized, omit="authority_id"
    ):
        raise ValueError("corpus authority identity mismatch")
    return normalized


def _validate_replay_authority(
    value: Any, corpus_authority: Mapping[str, JSONValue]
) -> dict[str, JSONValue]:
    authority = _mapping(value, "replay_authority")
    _exact_fields(authority, _REPLAY_AUTHORITY_FIELDS, "replay_authority")
    if authority["schema_version"] != BENCHMARK_AUTHORITY_SCHEMA_VERSION:
        raise ValueError("unsupported replay authority schema")
    paper_order = _ordered_texts(
        authority["ordered_paper_ids"], "replay_authority.ordered_paper_ids"
    )
    if paper_order != tuple(corpus_authority["ordered_paper_ids"]):
        raise ValueError("replay authority paper order differs from fixed authority")
    if authority["paper_set_id"] != corpus_authority["paper_set_id"]:
        raise ValueError("replay authority paper set differs from fixed authority")
    expected_fields = (
        "paper_id",
        "source_version",
        "title",
        "authors",
        "year",
        "acquisition_url",
        "metadata_sha256",
    )
    if (
        _ordered_texts(authority["metadata_fields"], "replay_authority.metadata_fields")
        != expected_fields
    ):
        raise ValueError("replay authority metadata fields are not the frozen v2 fields")
    metadata = [
        {key: paper[key] for key in expected_fields} for paper in corpus_authority["papers"]
    ]
    if authority["metadata_snapshot_sha256"] != _canonical_sha256(metadata):
        raise ValueError("replay metadata snapshot hash mismatch")
    if _boolean(
        authority["dynamic_search_order_authoritative"],
        "replay_authority.dynamic_search_order_authoritative",
    ):
        raise ValueError("dynamic search ordering cannot be benchmark truth")
    if _boolean(authority["network_required"], "replay_authority.network_required"):
        raise ValueError("the frozen replay authority must be offline")
    require_non_empty(authority["replay_policy"], "replay_authority.replay_policy", limit=300)
    require_sha256(authority["authority_id"], "replay_authority.authority_id")
    normalized = _safe_document(authority)
    if normalized["authority_id"] != _identity(
        "review_benchmark_replay_authority", normalized, omit="authority_id"
    ):
        raise ValueError("replay authority identity mismatch")
    return normalized


def _validate_relevance(
    value: Any, name: str, paper_order: tuple[str, ...]
) -> dict[str, JSONValue]:
    item = _mapping(value, name)
    _exact_fields(item, _RELEVANCE_FIELDS, name)
    paper_id = _paper_id(item["paper_id"], f"{name}.paper_id")
    label = item["label"]
    if label not in (0, 1, 2, "U"):
        raise ValueError(f"{name}.label must be 0, 1, 2, or U")
    note = item["note"]
    if note is not None:
        note = require_non_empty(note, f"{name}.note", limit=800)
    if label in (1, "U") and note is None:
        raise ValueError(f"{name}.note is required for partial or unjudged relevance")
    if paper_id not in paper_order:
        raise ValueError(f"{name}.paper_id is outside the frozen corpus")
    return {"paper_id": paper_id, "label": label, "note": note}


def _validate_question(
    value: Any, index: int, paper_order: tuple[str, ...]
) -> dict[str, JSONValue]:
    name = f"questions[{index}]"
    question = _mapping(value, name)
    _exact_fields(question, _QUESTION_FIELDS, name)
    question_id = require_non_empty(question["question_id"], f"{name}.question_id", limit=20)
    if _QUESTION_ID_RE.fullmatch(question_id) is None:
        raise ValueError(f"{name}.question_id is not a bounded v2 question ID")
    dimension = require_non_empty(question["dimension"], f"{name}.dimension", limit=40)
    if dimension not in CANONICAL_DIMENSIONS:
        raise ValueError(f"{name}.dimension is not canonical")
    source_paper_ids = _ordered_texts(question["source_paper_ids"], f"{name}.source_paper_ids")
    if (
        not source_paper_ids
        or tuple(paper_id for paper_id in paper_order if paper_id in source_paper_ids)
        != source_paper_ids
    ):
        raise ValueError(f"{name}.source_paper_ids must follow frozen paper order")
    if not set(source_paper_ids).issubset(paper_order):
        raise ValueError(f"{name}.source_paper_ids contain a foreign paper")
    relevance = [
        _validate_relevance(item, f"{name}.paper_relevance[{relevance_index}]", paper_order)
        for relevance_index, item in enumerate(
            _list(question["paper_relevance"], f"{name}.paper_relevance")
        )
    ]
    if tuple(str(item["paper_id"]) for item in relevance) != paper_order:
        raise ValueError(f"{name}.paper_relevance must cover every paper in frozen order")
    directly_relevant = tuple(str(item["paper_id"]) for item in relevance if item["label"] == 2)
    if source_paper_ids != directly_relevant:
        raise ValueError(f"{name}.source_paper_ids must equal label-2 paper IDs")
    if question["ambiguity_status"] not in {"clear", "flagged"}:
        raise ValueError(f"{name}.ambiguity_status is unsupported")
    if question["reference_audit_status"] != "audited_pre_output":
        raise ValueError(f"{name}.reference answer must be audited before output")
    normalized: dict[str, JSONValue] = {
        "question_id": question_id,
        "topic": require_non_empty(question["topic"], f"{name}.topic", limit=500),
        "dimension": dimension,
        "question": require_non_empty(question["question"], f"{name}.question", limit=2000),
        "reference_answer": require_non_empty(
            question["reference_answer"], f"{name}.reference_answer", limit=5000
        ),
        "source_paper_ids": list(source_paper_ids),
        "reference_sha256": require_sha256(
            question["reference_sha256"], f"{name}.reference_sha256"
        ),
        "ambiguity_status": question["ambiguity_status"],
        "reference_audit_status": question["reference_audit_status"],
        "paper_relevance": relevance,
    }
    reference_identity = {
        key: normalized[key]
        for key in (
            "question_id",
            "question",
            "reference_answer",
            "source_paper_ids",
        )
    }
    if normalized["reference_sha256"] != _canonical_sha256(reference_identity):
        raise ValueError(f"{name}.reference_sha256 mismatch")
    return normalized


@dataclass(frozen=True)
class BenchmarkQuestionSetV2:
    """Audited question/reference authority frozen before model output."""

    value: dict[str, JSONValue]

    SCHEMA_VERSION: ClassVar[int] = BENCHMARK_QUESTION_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> BenchmarkQuestionSetV2:
        questions = _list(value.get("questions"), "questions")
        if not questions:
            raise ValueError("questions must not be empty")
        first = _mapping(questions[0], "questions[0]")
        relevance = _list(first.get("paper_relevance"), "questions[0].paper_relevance")
        paper_order = tuple(
            _paper_id(
                _mapping(item, f"questions[0].paper_relevance[{index}]").get("paper_id"),
                f"questions[0].paper_relevance[{index}].paper_id",
            )
            for index, item in enumerate(relevance)
        )
        return cls._from_dict_with_papers(value, paper_order)

    @classmethod
    def from_bytes(
        cls, data: bytes, *, paper_order: Sequence[str] | None = None
    ) -> BenchmarkQuestionSetV2:
        value = load_strict_json_object(data)
        if paper_order is None:
            return cls.from_dict(value)
        return cls._from_dict_with_papers(value, tuple(paper_order))

    @classmethod
    def _from_dict_with_papers(
        cls, value: Mapping[str, Any], paper_order: tuple[str, ...]
    ) -> BenchmarkQuestionSetV2:
        _exact_fields(value, _QUESTION_SET_FIELDS, "benchmark question set")
        if value["schema_version"] != cls.SCHEMA_VERSION:
            raise ValueError("unsupported benchmark question schema")
        if value["protocol_version"] != BENCHMARK_PROTOCOL_VERSION:
            raise ValueError("question set protocol version mismatch")
        questions = [
            _validate_question(item, index, paper_order)
            for index, item in enumerate(_list(value["questions"], "questions"))
        ]
        if len(questions) != 10:
            raise ValueError("benchmark v2 requires exactly ten audited questions")
        question_ids = tuple(str(item["question_id"]) for item in questions)
        if question_ids != tuple(sorted(question_ids)) or len(set(question_ids)) != 10:
            raise ValueError("question IDs must be unique and lexicographically ordered")
        for dimension in CANONICAL_DIMENSIONS:
            if sum(item["dimension"] == dimension for item in questions) != 2:
                raise ValueError("benchmark v2 requires two questions per canonical dimension")
        support_subset = _ordered_texts(
            value["support_subset_question_ids"], "support_subset_question_ids"
        )
        expected_subset = tuple(
            min(str(item["question_id"]) for item in questions if item["dimension"] == dimension)
            for dimension in CANONICAL_DIMENSIONS
        )
        if support_subset != expected_subset:
            raise ValueError("support subset must select the first audited ID per dimension")
        normalized: dict[str, JSONValue] = {
            "schema_version": cls.SCHEMA_VERSION,
            "question_set_id": value["question_set_id"],
            "protocol_version": value["protocol_version"],
            "corpus_authority_id": require_sha256(
                value["corpus_authority_id"], "corpus_authority_id"
            ),
            "support_subset_question_ids": list(support_subset),
            "questions": questions,
        }
        normalized = _safe_document(normalized)
        require_sha256(normalized["question_set_id"], "question_set_id")
        if normalized["question_set_id"] != _identity(
            "review_benchmark_question_set", normalized, omit="question_set_id"
        ):
            raise ValueError("question set identity mismatch")
        return cls(value=normalized)

    @classmethod
    def from_path(
        cls, path: str | Path, *, paper_order: Sequence[str] | None = None
    ) -> BenchmarkQuestionSetV2:
        return cls.from_bytes(Path(path).read_bytes(), paper_order=paper_order)

    @property
    def question_set_id(self) -> str:
        return str(self.value["question_set_id"])

    @property
    def question_ids(self) -> tuple[str, ...]:
        return tuple(str(item["question_id"]) for item in self.value["questions"])

    @property
    def support_subset_question_ids(self) -> tuple[str, ...]:
        return tuple(str(item) for item in self.value["support_subset_question_ids"])

    def canonical_bytes(self) -> bytes:
        return canonical_json(self.value).encode("utf-8")


def _validate_protocol(value: Any, question_set: BenchmarkQuestionSetV2) -> dict[str, JSONValue]:
    protocol = _mapping(value, "protocol")
    _exact_fields(protocol, _PROTOCOL_FIELDS, "protocol")
    if protocol["schema_version"] != BENCHMARK_SUITE_SCHEMA_VERSION:
        raise ValueError("unsupported benchmark protocol schema")
    if protocol["protocol_version"] != BENCHMARK_PROTOCOL_VERSION:
        raise ValueError("benchmark protocol version mismatch")
    if tuple(protocol["canonical_dimensions"]) != CANONICAL_DIMENSIONS:
        raise ValueError("protocol canonical dimensions changed")
    if tuple(protocol["source_pair_order"]) != SOURCE_PAIR_ORDER:
        raise ValueError("protocol source pair order changed")
    case_order = _ordered_texts(protocol["case_order"], "protocol.case_order", limit=64)
    if len(case_order) != 6 or any(_CASE_KEY_RE.fullmatch(item) is None for item in case_order):
        raise ValueError("protocol must freeze six bounded case keys")
    support_subset = _ordered_texts(
        protocol["support_subset_question_ids"],
        "protocol.support_subset_question_ids",
    )
    if support_subset != question_set.support_subset_question_ids:
        raise ValueError("protocol and question-set support subsets differ")
    if protocol["freeze_state"] != "pre_output_frozen":
        raise ValueError("benchmark protocol must remain frozen before output")
    if protocol["corpus_strategy"] != "owner_selected_local_subset_v2":
        raise ValueError("unsupported benchmark corpus strategy")
    if protocol["subset_selection_rule"] != "lexicographically_first_audited_id_per_dimension":
        raise ValueError("support subset selection rule changed")
    require_non_empty(
        protocol["post_output_change_policy"], "protocol.post_output_change_policy", limit=300
    )
    smoke = _mapping(protocol["live_discovery_smoke"], "protocol.live_discovery_smoke")
    _exact_fields(smoke, _LIVE_SMOKE_FIELDS, "protocol.live_discovery_smoke")
    if _boolean(smoke["included"], "protocol.live_discovery_smoke.included"):
        raise ValueError("live discovery smoke is not included in frozen quality cases")
    if _boolean(smoke["authoritative"], "protocol.live_discovery_smoke.authoritative"):
        raise ValueError("live discovery smoke cannot be authoritative")
    if (
        require_plain_int(
            smoke["network_budget_requests"],
            "protocol.live_discovery_smoke.network_budget_requests",
        )
        != 0
    ):
        raise ValueError("T01 network budget must remain zero")
    budget = _mapping(protocol["budget"], "protocol.budget")
    _exact_fields(budget, _BUDGET_FIELDS, "protocol.budget")
    expected_ints = {
        "logical_case_count": 6,
        "paired_source_run_count": 12,
        "scheduled_dimension_run_count": 20,
        "paper_count_per_dimension": 5,
        "max_extraction_calls_per_dimension": 5,
        "max_synthesis_calls_per_dimension": 1,
        "max_repair_calls_per_dimension": 1,
        "max_transport_retries": 0,
        "max_logical_provider_calls": 140,
        "max_transport_attempts": 140,
    }
    for key, expected in expected_ints.items():
        if require_plain_int(budget[key], f"protocol.budget.{key}") != expected:
            raise ValueError(f"protocol budget {key} does not match the frozen bound")
    if _boolean(budget["paid_execution_authorized"], "protocol.budget.paid_execution_authorized"):
        raise ValueError("T01 does not authorize paid execution")
    if budget["monetary_budget_usd"] != "0":
        raise ValueError("T01 monetary budget must be zero")
    require_sha256(protocol["protocol_id"], "protocol.protocol_id")
    normalized = _safe_document(protocol)
    if normalized["protocol_id"] != _identity(
        "review_benchmark_protocol", normalized, omit="protocol_id"
    ):
        raise ValueError("benchmark protocol identity mismatch")
    return normalized


def _validate_source(
    value: Any,
    index: int,
    *,
    corpus_authority: Mapping[str, JSONValue],
    replay_authority: Mapping[str, JSONValue],
) -> dict[str, JSONValue]:
    name = f"source_pair[{index}]"
    source = _mapping(value, name)
    _exact_fields(source, _SOURCE_FIELDS, name)
    mode = source["source_mode"]
    if mode != SOURCE_PAIR_ORDER[index]:
        raise ValueError("source pair must use fixed_local then arxiv_replay order")
    expected_authority = corpus_authority if mode == "fixed_local" else replay_authority
    if source["authority_id"] != expected_authority["authority_id"]:
        raise ValueError(f"{name}.authority_id does not match its source authority")
    if source["paper_set_id"] != corpus_authority["paper_set_id"]:
        raise ValueError(f"{name}.paper_set_id differs from the frozen corpus")
    expected_papers = tuple(corpus_authority["ordered_paper_ids"])
    for field in ("ordered_paper_ids", "expected_source_ids"):
        if _ordered_texts(source[field], f"{name}.{field}") != expected_papers:
            raise ValueError(f"{name}.{field} differs from frozen paper order")
    if _boolean(
        source["dynamic_search_order_authoritative"],
        f"{name}.dynamic_search_order_authoritative",
    ):
        raise ValueError("dynamic search ordering cannot be benchmark truth")
    return _safe_document(source)


def _validate_case(
    value: Any,
    index: int,
    *,
    question_set: BenchmarkQuestionSetV2,
    corpus_authority: Mapping[str, JSONValue],
    replay_authority: Mapping[str, JSONValue],
) -> dict[str, JSONValue]:
    name = f"cases[{index}]"
    case = _mapping(value, name)
    _exact_fields(case, _CASE_FIELDS, name)
    if case["case_schema_version"] != BENCHMARK_SUITE_SCHEMA_VERSION:
        raise ValueError(f"{name} has an unsupported case schema")
    if case["protocol_version"] != BENCHMARK_PROTOCOL_VERSION:
        raise ValueError(f"{name} protocol version mismatch")
    case_key = require_non_empty(case["case_key"], f"{name}.case_key", limit=64)
    if _CASE_KEY_RE.fullmatch(case_key) is None:
        raise ValueError(f"{name}.case_key is not bounded and portable")
    dimensions = _ordered_texts(case["dimensions"], f"{name}.dimensions", limit=40)
    if dimensions != tuple(item for item in CANONICAL_DIMENSIONS if item in dimensions):
        raise ValueError(f"{name}.dimensions must use canonical order")
    question_ids = _ordered_texts(case["question_ids"], f"{name}.question_ids", limit=20)
    if not set(question_ids).issubset(question_set.question_ids):
        raise ValueError(f"{name}.question_ids contain an unknown question")
    if case["case_kind"] == "all_five":
        if dimensions != CANONICAL_DIMENSIONS or question_ids != question_set.question_ids:
            raise ValueError("all-five case must bind all dimensions and all questions")
    elif case["case_kind"] == "focused_dimension":
        if len(dimensions) != 1 or len(question_ids) != 1:
            raise ValueError("focused cases require one dimension and one question")
        question_by_id = {
            str(item["question_id"]): str(item["dimension"])
            for item in question_set.value["questions"]
        }
        if question_ids[0] not in question_set.support_subset_question_ids:
            raise ValueError("focused case must use a pre-output support-subset question")
        if question_by_id[question_ids[0]] != dimensions[0]:
            raise ValueError("focused case question and dimension differ")
    else:
        raise ValueError(f"{name}.case_kind is unsupported")
    paper_order = tuple(corpus_authority["ordered_paper_ids"])
    for field in ("ordered_paper_ids", "expected_source_ids"):
        if _ordered_texts(case[field], f"{name}.{field}") != paper_order:
            raise ValueError(f"{name}.{field} differs from frozen paper order")
    sources = _list(case["source_pair"], f"{name}.source_pair")
    if len(sources) != 2:
        raise ValueError(f"{name}.source_pair must contain exactly two source runs")
    normalized_sources = [
        _validate_source(
            item,
            source_index,
            corpus_authority=corpus_authority,
            replay_authority=replay_authority,
        )
        for source_index, item in enumerate(sources)
    ]
    run_budget = _mapping(case["run_budget"], f"{name}.run_budget")
    _exact_fields(run_budget, _RUN_BUDGET_FIELDS, f"{name}.run_budget")
    expected_dimension_runs = len(dimensions) * len(SOURCE_PAIR_ORDER)
    expected_calls = expected_dimension_runs * 7
    expected_budget = {
        "paired_source_runs": 2,
        "scheduled_dimension_runs": expected_dimension_runs,
        "max_logical_provider_calls": expected_calls,
        "max_transport_attempts": expected_calls,
    }
    for key, expected in expected_budget.items():
        if require_plain_int(run_budget[key], f"{name}.run_budget.{key}") != expected:
            raise ValueError(f"{name}.run_budget.{key} does not match the frozen bound")
    require_non_empty(case["topic"], f"{name}.topic", limit=500)
    require_non_empty(case["inclusion_rationale"], f"{name}.inclusion_rationale", limit=1000)
    require_non_empty(case["rights_posture"], f"{name}.rights_posture", limit=500)
    require_sha256(case["case_id"], f"{name}.case_id")
    normalized = _safe_document(
        {
            **case,
            "question_ids": list(question_ids),
            "dimensions": list(dimensions),
            "ordered_paper_ids": list(paper_order),
            "expected_source_ids": list(paper_order),
            "source_pair": normalized_sources,
        }
    )
    if normalized["case_id"] != _identity("review_benchmark_case", normalized, omit="case_id"):
        raise ValueError(f"{name}.case_id mismatch")
    return normalized


@dataclass(frozen=True)
class BenchmarkSuiteV2:
    """Frozen paired fixed-local and offline replay benchmark authority."""

    value: dict[str, JSONValue]
    question_set: BenchmarkQuestionSetV2

    SCHEMA_VERSION: ClassVar[int] = BENCHMARK_SUITE_SCHEMA_VERSION

    @classmethod
    def from_bytes(cls, data: bytes, *, question_bytes: bytes) -> BenchmarkSuiteV2:
        value = load_strict_json_object(data)
        _exact_fields(value, _SUITE_FIELDS, "benchmark suite")
        if value["schema_version"] != cls.SCHEMA_VERSION:
            raise ValueError("unsupported benchmark suite schema")
        corpus_authority = _validate_corpus_authority(value["corpus_authority"])
        replay_authority = _validate_replay_authority(value["replay_authority"], corpus_authority)
        question_set = BenchmarkQuestionSetV2.from_bytes(
            question_bytes, paper_order=corpus_authority["ordered_paper_ids"]
        )
        if question_set.value["corpus_authority_id"] != corpus_authority["authority_id"]:
            raise ValueError("question set is bound to a different corpus authority")
        artifact = _mapping(value["question_artifact"], "question_artifact")
        _exact_fields(artifact, _QUESTION_ARTIFACT_FIELDS, "question_artifact")
        if artifact["reference"] != "benchmark/questions_v2.json":
            raise ValueError("question artifact reference changed")
        if artifact["hash_mode"] != "canonical_json_sha256":
            raise ValueError("question artifact hash mode changed")
        if (
            require_sha256(artifact["sha256"], "question_artifact.sha256")
            != hashlib.sha256(question_set.canonical_bytes()).hexdigest()
        ):
            raise ValueError("question artifact canonical hash mismatch")
        if artifact["question_set_id"] != question_set.question_set_id:
            raise ValueError("question artifact identity mismatch")
        protocol = _validate_protocol(value["protocol"], question_set)
        cases = [
            _validate_case(
                item,
                index,
                question_set=question_set,
                corpus_authority=corpus_authority,
                replay_authority=replay_authority,
            )
            for index, item in enumerate(_list(value["cases"], "cases"))
        ]
        if len(cases) != 6:
            raise ValueError("benchmark suite must contain exactly six logical cases")
        case_keys = tuple(str(item["case_key"]) for item in cases)
        case_ids = tuple(str(item["case_id"]) for item in cases)
        if len(set(case_keys)) != 6 or len(set(case_ids)) != 6:
            raise ValueError("benchmark case keys and IDs must be unique")
        if case_keys != tuple(protocol["case_order"]):
            raise ValueError("case order differs from the frozen protocol")
        focused_dimensions = tuple(
            str(item["dimensions"][0]) for item in cases if item["case_kind"] == "focused_dimension"
        )
        if sum(item["case_kind"] == "all_five" for item in cases) != 1:
            raise ValueError("benchmark suite requires exactly one all-five case")
        if focused_dimensions != CANONICAL_DIMENSIONS:
            raise ValueError("benchmark suite requires one focused case per dimension")
        totals = {
            key: sum(int(item["run_budget"][key]) for item in cases) for key in _RUN_BUDGET_FIELDS
        }
        budget = protocol["budget"]
        expected_totals = {
            "paired_source_runs": budget["paired_source_run_count"],
            "scheduled_dimension_runs": budget["scheduled_dimension_run_count"],
            "max_logical_provider_calls": budget["max_logical_provider_calls"],
            "max_transport_attempts": budget["max_transport_attempts"],
        }
        if totals != expected_totals:
            raise ValueError("case budgets do not sum to the protocol upper bound")
        require_sha256(value["suite_id"], "suite_id")
        normalized = _safe_document(
            {
                "schema_version": cls.SCHEMA_VERSION,
                "suite_id": value["suite_id"],
                "protocol": protocol,
                "question_artifact": dict(artifact),
                "corpus_authority": corpus_authority,
                "replay_authority": replay_authority,
                "cases": cases,
            }
        )
        if normalized["suite_id"] != _identity(
            "review_benchmark_suite", normalized, omit="suite_id"
        ):
            raise ValueError("benchmark suite identity mismatch")
        return cls(value=normalized, question_set=question_set)

    @classmethod
    def from_paths(cls, cases_path: str | Path, questions_path: str | Path) -> BenchmarkSuiteV2:
        return cls.from_bytes(
            Path(cases_path).read_bytes(),
            question_bytes=Path(questions_path).read_bytes(),
        )

    @property
    def suite_id(self) -> str:
        return str(self.value["suite_id"])

    @property
    def case_ids(self) -> tuple[str, ...]:
        return tuple(str(item["case_id"]) for item in self.value["cases"])

    @property
    def ordered_paper_ids(self) -> tuple[str, ...]:
        return tuple(str(item) for item in self.value["corpus_authority"]["ordered_paper_ids"])

    def canonical_bytes(self) -> bytes:
        return canonical_json(self.value).encode("utf-8")


__all__ = [
    "BENCHMARK_AUTHORITY_SCHEMA_VERSION",
    "BENCHMARK_PROTOCOL_VERSION",
    "BENCHMARK_QUESTION_SCHEMA_VERSION",
    "BENCHMARK_SUITE_SCHEMA_VERSION",
    "SOURCE_PAIR_ORDER",
    "BenchmarkQuestionSetV2",
    "BenchmarkSuiteV2",
]
