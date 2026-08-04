"""Typed, portable worksheets for private blinded benchmark review.

The public records intentionally contain only blinded identifiers and stable
labels.  The randomization seed and the mapping back to source/case identities
belong in the explicitly private retention root and are never serialized here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Mapping

from src.evaluation.manifest import (
    JSONValue,
    canonical_evaluation_bytes,
    ensure_portable_json,
    identity_digest,
    load_strict_json_object,
    require_non_empty,
    require_sha256,
)

AUDIT_KINDS = frozenset({"citation_support", "grounding", "numerical_preservation", "human_rubric"})
JUDGMENTS = frozenset({"pass", "fail", "unjudged"})
RUBRIC_LABELS = frozenset({"strong", "adequate", "weak", "unjudged"})
_FIELDS = frozenset(
    {
        "schema_version",
        "audit_id",
        "audit_kind",
        "blinded_item_id",
        "mapping_authority_id",
        "criterion_id",
        "judgment",
        "rubric_label",
        "reason_code",
        "annotator_id",
    }
)


def _optional_text(value: Any, name: str) -> str | None:
    if value is None:
        return None
    return require_non_empty(value, name, limit=128)


@dataclass(frozen=True, slots=True)
class ManualAuditRecord:
    """One content-free manual judgment with an explicit judged denominator."""

    schema_version: int
    audit_id: str
    audit_kind: str
    blinded_item_id: str
    mapping_authority_id: str
    criterion_id: str
    judgment: str
    rubric_label: str | None
    reason_code: str | None
    annotator_id: str

    SCHEMA_VERSION: ClassVar[int] = 1

    def __post_init__(self) -> None:
        if self.schema_version != self.SCHEMA_VERSION:
            raise ValueError("unsupported manual audit schema")
        if self.audit_kind not in AUDIT_KINDS:
            raise ValueError("unsupported audit kind")
        if self.judgment not in JUDGMENTS:
            raise ValueError("unsupported audit judgment")
        blinded = require_non_empty(self.blinded_item_id, "blinded_item_id", limit=128)
        if any(token in blinded for token in ("/", "\\", ":")):
            raise ValueError("blinded_item_id must not expose a path or source mapping")
        mapping = require_sha256(self.mapping_authority_id, "mapping_authority_id")
        criterion = require_non_empty(self.criterion_id, "criterion_id", limit=128)
        annotator = require_non_empty(self.annotator_id, "annotator_id", limit=128)
        label = _optional_text(self.rubric_label, "rubric_label")
        reason = _optional_text(self.reason_code, "reason_code")
        if self.audit_kind == "human_rubric":
            if label not in RUBRIC_LABELS:
                raise ValueError("human rubric requires a supported rubric_label")
        elif label is not None:
            raise ValueError("rubric_label is reserved for human_rubric records")
        if self.judgment == "unjudged" and reason is None:
            raise ValueError("unjudged records require a stable reason_code")
        if self.judgment != "unjudged" and reason is not None:
            raise ValueError("judged records must not carry an unjudged reason")
        object.__setattr__(self, "blinded_item_id", blinded)
        object.__setattr__(self, "mapping_authority_id", mapping)
        object.__setattr__(self, "criterion_id", criterion)
        object.__setattr__(self, "annotator_id", annotator)
        object.__setattr__(self, "rubric_label", label)
        object.__setattr__(self, "reason_code", reason)
        expected = identity_digest(self.identity_fields())
        if self.audit_id != expected:
            raise ValueError("audit_id does not match the manual audit identity")
        ensure_portable_json(self.to_dict(), "ManualAuditRecord")

    def identity_fields(self) -> dict[str, JSONValue]:
        return {
            "identity_type": "manual_audit_record",
            "identity_version": 1,
            "schema_version": self.schema_version,
            "audit_kind": self.audit_kind,
            "blinded_item_id": self.blinded_item_id,
            "mapping_authority_id": self.mapping_authority_id,
            "criterion_id": self.criterion_id,
            "judgment": self.judgment,
            "rubric_label": self.rubric_label,
            "reason_code": self.reason_code,
            "annotator_id": self.annotator_id,
        }

    @classmethod
    def create(
        cls,
        *,
        audit_kind: str,
        blinded_item_id: str,
        mapping_authority_id: str,
        criterion_id: str,
        judgment: str,
        annotator_id: str,
        rubric_label: str | None = None,
        reason_code: str | None = None,
    ) -> ManualAuditRecord:
        values: dict[str, Any] = {
            "schema_version": cls.SCHEMA_VERSION,
            "audit_kind": audit_kind,
            "blinded_item_id": blinded_item_id,
            "mapping_authority_id": mapping_authority_id,
            "criterion_id": criterion_id,
            "judgment": judgment,
            "rubric_label": rubric_label,
            "reason_code": reason_code,
            "annotator_id": annotator_id,
        }
        identity = {
            "identity_type": "manual_audit_record",
            "identity_version": 1,
            **values,
        }
        return cls(audit_id=identity_digest(identity), **values)

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "audit_id": self.audit_id,
            "audit_kind": self.audit_kind,
            "blinded_item_id": self.blinded_item_id,
            "mapping_authority_id": self.mapping_authority_id,
            "criterion_id": self.criterion_id,
            "judgment": self.judgment,
            "rubric_label": self.rubric_label,
            "reason_code": self.reason_code,
            "annotator_id": self.annotator_id,
        }

    def canonical_bytes(self) -> bytes:
        return canonical_evaluation_bytes(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ManualAuditRecord:
        if set(value) != _FIELDS:
            raise ValueError("manual audit fields are invalid")
        return cls(**{key: value[key] for key in _FIELDS})

    @classmethod
    def from_json(cls, data: bytes | str) -> ManualAuditRecord:
        return cls.from_dict(load_strict_json_object(data))


def citation_support_audit(**values: Any) -> ManualAuditRecord:
    return ManualAuditRecord.create(audit_kind="citation_support", **values)


def grounding_audit(**values: Any) -> ManualAuditRecord:
    return ManualAuditRecord.create(audit_kind="grounding", **values)


def numerical_preservation_audit(**values: Any) -> ManualAuditRecord:
    return ManualAuditRecord.create(audit_kind="numerical_preservation", **values)


def blinded_human_rubric(**values: Any) -> ManualAuditRecord:
    return ManualAuditRecord.create(audit_kind="human_rubric", **values)


__all__ = [
    "AUDIT_KINDS",
    "JUDGMENTS",
    "ManualAuditRecord",
    "RUBRIC_LABELS",
    "blinded_human_rubric",
    "citation_support_audit",
    "grounding_audit",
    "numerical_preservation_audit",
]
