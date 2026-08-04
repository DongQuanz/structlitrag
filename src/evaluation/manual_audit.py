"""Blinded manual audits for the frozen benchmark-v2 baseline.

The module prepares private review units from completed Task 2 terminal/evidence
records and the exact Task 1 chunks.  It never invents judgments.  Human
judgments are recorded separately, converted to :class:`ManualAuditRecord`, and
aggregated with explicit judged/unjudged denominators.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import json
import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

from src.application.models import JSONValue, canonical_json
from src.evaluation.corpus_readiness import validate_prepared_benchmark_corpus
from src.evaluation.human_rubric import ManualAuditRecord
from src.evaluation.metrics import aggregate_manual_audits, citation_ids
from src.evaluation.records import DimensionEvidenceRecord
from src.evaluation.runner import TerminalRecord, load_accepted_suite

DEFAULT_BASELINE_ROOT = Path("data/evaluation/benchmark-v2-baseline")
DEFAULT_PRIVATE_ROOT = Path("data/evaluation/benchmark-v2")
DEFAULT_OUTPUT_ROOT = Path("data/evaluation/benchmark-v2-manual")
DEFAULT_CONFIG = Path("benchmark/manual_audit_v1.json")
DEFAULT_CASES = Path("benchmark/cases_v2.json")
DEFAULT_QUESTIONS = Path("benchmark/questions_v2.json")

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=(?:\[[^\]]+\]\s*)?[A-Z0-9])")

_SECTION_HEADINGS = {
    "Problem": "Research Problems",
    "Method": "Methods",
    "Dataset": "Datasets and Evaluation Settings",
    "Results": "Reported Results",
    "Limitations": "Limitations and Research Gaps",
}

_NUMERIC_RE = re.compile(
    r"(?<![A-Za-z])(?:[-+]?\d+(?:[.,]\d+)?(?:\s*%|\s*(?:dB|ms|s|Hz|kHz|MHz|GHz|"
    r"MW|MVAr|V|kV|A|K|°C|epochs?|parameters?|samples?))?)(?![A-Za-z])"
)


class ManualAuditError(ValueError):
    """Stable failure at the frozen manual-audit boundary."""


@dataclass(frozen=True, slots=True)
class ManualAuditConfig:
    schema_version: int
    protocol_version: str
    baseline_item_count: int
    sentence_splitter: str
    audit_kinds: dict[str, Any]

    @classmethod
    def from_path(cls, path: str | Path) -> "ManualAuditConfig":
        try:
            value = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ManualAuditError("manual audit configuration is unavailable") from exc
        expected = {
            "schema_version",
            "protocol_version",
            "baseline_item_count",
            "sentence_splitter",
            "audit_kinds",
        }
        if not isinstance(value, dict) or set(value) != expected:
            raise ManualAuditError("manual audit configuration fields are invalid")
        config = cls(**value)
        config.validate()
        return config

    def validate(self) -> None:
        if self.schema_version != 1 or self.protocol_version != "manual-audit-v1":
            raise ManualAuditError("manual audit configuration schema is unsupported")
        if self.baseline_item_count != 20:
            raise ManualAuditError("manual audit requires the 20-item frozen baseline")
        if self.sentence_splitter != "citation-aware-sentence-v1":
            raise ManualAuditError("manual audit sentence splitter is unsupported")
        if set(self.audit_kinds) != {
            "citation_support",
            "grounding",
            "numerical_preservation",
            "human_rubric",
        }:
            raise ManualAuditError("manual audit kind inventory is invalid")
        rubric = self.audit_kinds["human_rubric"]
        if not isinstance(rubric, Mapping) or rubric.get("criteria") != [
            "coherence-v1",
            "comparative-synthesis-v1",
            "academic-usefulness-v1",
        ]:
            raise ManualAuditError("manual human-rubric criteria are invalid")

    @property
    def config_id(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict()).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "protocol_version": self.protocol_version,
            "baseline_item_count": self.baseline_item_count,
            "sentence_splitter": self.sentence_splitter,
            "audit_kinds": self.audit_kinds,
        }


@dataclass(frozen=True, slots=True)
class ManualAuditContext:
    repository_root: Path
    baseline_root: Path
    private_root: Path
    output_root: Path
    config: ManualAuditConfig
    suite_id: str
    baseline_plan_id: str
    terminals: tuple[TerminalRecord, ...]
    evidence: Mapping[str, DimensionEvidenceRecord]
    chunks: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True, slots=True)
class AuditUnit:
    unit_key: str
    blind_id: str
    audit_kind: str
    criterion_id: str
    item_id: str
    case_key: str
    source_mode: str
    dimension: str
    candidate: str
    cited_paper_ids: tuple[str, ...]
    evidence: tuple[dict[str, str], ...]

    def public_dict(self) -> dict[str, JSONValue]:
        return {
            "blind_id": self.blind_id,
            "audit_kind": self.audit_kind,
            "criterion_id": self.criterion_id,
            "dimension": self.dimension,
            "candidate": self.candidate,
            "cited_paper_ids": list(self.cited_paper_ids),
            "evidence": [dict(value) for value in self.evidence],
        }

    def mapping_dict(self) -> dict[str, JSONValue]:
        return {
            "blind_id": self.blind_id,
            "unit_key": self.unit_key,
            "item_id": self.item_id,
            "case_key": self.case_key,
            "source_mode": self.source_mode,
            "dimension": self.dimension,
            "audit_kind": self.audit_kind,
            "criterion_id": self.criterion_id,
            "cited_paper_ids": list(self.cited_paper_ids),
        }


def _strict_object(path: Path, name: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManualAuditError(f"{name} is unavailable or invalid") from exc
    if not isinstance(value, dict):
        raise ManualAuditError(f"{name} must contain an object")
    return value


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _extract_raw_dimension_section(review: str, dimension: str) -> str:
    heading = _SECTION_HEADINGS.get(dimension)
    if heading is None:
        raise ManualAuditError(f"unsupported benchmark dimension: {dimension}")
    lines = review.splitlines()
    target = f"## {heading}"
    try:
        start = next(index for index, line in enumerate(lines) if line.strip() == target) + 1
    except StopIteration as exc:
        raise ManualAuditError(f"completed review is missing the {dimension} section") from exc
    end = len(lines)
    for index in range(start, len(lines)):
        if lines[index].lstrip().startswith("## "):
            end = index
            break
    section = "\n".join(lines[start:end]).strip()
    if not section:
        raise ManualAuditError(f"completed {dimension} section is empty")
    return section


def _sentences(section: str) -> tuple[str, ...]:
    normalized = " ".join(section.split())
    if not normalized:
        return ()
    return tuple(value.strip() for value in _SENTENCE_BOUNDARY_RE.split(normalized) if value.strip())


def _blind_id(seed: bytes, unit_key: str) -> str:
    return "blind-" + hmac.new(seed, unit_key.encode("utf-8"), hashlib.sha256).hexdigest()[:20]


def _load_plan_id(baseline_root: Path) -> str:
    plan = _strict_object(baseline_root / "runner-plan.json", "baseline runner plan")
    plan_id = plan.get("plan_id")
    if not isinstance(plan_id, str) or re.fullmatch(r"[0-9a-f]{64}", plan_id) is None:
        raise ManualAuditError("baseline runner plan identity is invalid")
    return plan_id


def build_manual_audit_context(
    *,
    repository_root: str | Path,
    baseline_root: str | Path,
    private_root: str | Path,
    output_root: str | Path,
    config_path: str | Path,
    cases_path: str | Path,
    questions_path: str | Path,
) -> ManualAuditContext:
    root = Path(repository_root).resolve()
    baseline = Path(baseline_root).resolve()
    private = Path(private_root).resolve()
    output = Path(output_root).resolve()
    config = ManualAuditConfig.from_path(config_path)
    suite = load_accepted_suite(cases_path, questions_path)
    prepared = validate_prepared_benchmark_corpus(suite=suite, private_root=private)

    terminal_paths = sorted(baseline.glob("runner-terminal-*.json"))
    if len(terminal_paths) != config.baseline_item_count:
        raise ManualAuditError(
            f"manual audit requires 20 baseline terminal records; found {len(terminal_paths)}"
        )
    terminals: list[TerminalRecord] = []
    evidence: dict[str, DimensionEvidenceRecord] = {}
    for path in terminal_paths:
        terminal = TerminalRecord.from_json(path.read_bytes())
        if terminal.status != "completed" or terminal.evidence_record_id is None:
            raise ManualAuditError(
                f"baseline item {terminal.item_id} is not auditable: {terminal.status}"
            )
        evidence_path = baseline / f"runner-evidence-{terminal.item_id}.json"
        record = DimensionEvidenceRecord.from_json(evidence_path.read_bytes())
        if record.record_id != terminal.evidence_record_id:
            raise ManualAuditError("terminal/evidence identity mismatch")
        if record.dimension != terminal.dimension:
            raise ManualAuditError("terminal/evidence dimension mismatch")
        terminals.append(terminal)
        evidence[terminal.item_id] = record

    try:
        chunk_values = json.loads(
            (prepared.private_root / "corpus" / "chunks.json").read_text(encoding="utf-8")
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManualAuditError("private exact-five chunks are unavailable") from exc
    if not isinstance(chunk_values, list):
        raise ManualAuditError("private exact-five chunks are invalid")
    chunks: dict[str, Mapping[str, Any]] = {}
    for value in chunk_values:
        if not isinstance(value, Mapping) or not isinstance(value.get("chunk_id"), str):
            raise ManualAuditError("private exact-five chunk record is invalid")
        chunk_id = str(value["chunk_id"])
        if chunk_id in chunks:
            raise ManualAuditError("private exact-five chunk identities are duplicated")
        chunks[chunk_id] = value

    return ManualAuditContext(
        repository_root=root,
        baseline_root=baseline,
        private_root=private,
        output_root=output,
        config=config,
        suite_id=suite.suite_id,
        baseline_plan_id=_load_plan_id(baseline),
        terminals=tuple(sorted(terminals, key=lambda value: value.item_id)),
        evidence=evidence,
        chunks=chunks,
    )


def _evidence_for_papers(
    context: ManualAuditContext,
    terminal: TerminalRecord,
    paper_ids: Sequence[str],
) -> tuple[dict[str, str], ...]:
    record = context.evidence[terminal.item_id]
    chunk_ids_by_paper = {
        str(value["paper_id"]): tuple(str(chunk) for chunk in value["source_chunk_ids"])
        for value in record.extraction
    }
    projected: list[dict[str, str]] = []
    for paper_id in paper_ids:
        for chunk_id in chunk_ids_by_paper.get(paper_id, ()):
            chunk = context.chunks.get(chunk_id)
            if chunk is None or str(chunk.get("paper_id")) != paper_id:
                raise ManualAuditError("audit evidence chunk authority is unavailable")
            text = str(chunk.get("text", "")).strip()
            if text:
                projected.append(
                    {
                        "paper_id": paper_id,
                        "chunk_id": chunk_id,
                        "text": text,
                    }
                )
    return tuple(projected)


def build_audit_units(context: ManualAuditContext, *, seed: bytes) -> tuple[AuditUnit, ...]:
    if not isinstance(seed, bytes) or len(seed) < 16:
        raise ManualAuditError("manual audit seed must contain at least 16 bytes")
    config = context.config.audit_kinds
    units: list[AuditUnit] = []

    def append(
        terminal: TerminalRecord,
        *,
        kind: str,
        criterion: str,
        ordinal: str,
        candidate: str,
        papers: Sequence[str],
        evidence: tuple[dict[str, str], ...],
    ) -> None:
        unit_key = "|".join((terminal.item_id, kind, criterion, ordinal))
        units.append(
            AuditUnit(
                unit_key=unit_key,
                blind_id=_blind_id(seed, unit_key),
                audit_kind=kind,
                criterion_id=criterion,
                item_id=terminal.item_id,
                case_key=terminal.case_key,
                source_mode=terminal.source_mode,
                dimension=terminal.dimension,
                candidate=candidate,
                cited_paper_ids=tuple(papers),
                evidence=evidence,
            )
        )

    for terminal in context.terminals:
        section = _extract_raw_dimension_section(terminal.literature_review, terminal.dimension)
        sentence_values = _sentences(section)
        for sentence_index, sentence in enumerate(sentence_values):
            papers = citation_ids(sentence)
            if not papers:
                continue
            for paper_index, paper_id in enumerate(papers):
                append(
                    terminal,
                    kind="citation_support",
                    criterion=str(config["citation_support"]["criterion_id"]),
                    ordinal=f"sentence-{sentence_index}-paper-{paper_index}",
                    candidate=sentence,
                    papers=(paper_id,),
                    evidence=_evidence_for_papers(context, terminal, (paper_id,)),
                )
            combined = _evidence_for_papers(context, terminal, papers)
            append(
                terminal,
                kind="grounding",
                criterion=str(config["grounding"]["criterion_id"]),
                ordinal=f"sentence-{sentence_index}",
                candidate=sentence,
                papers=papers,
                evidence=combined,
            )
            numerical_text = re.sub(r"\[(?:19|20)\d{2}\.\d{4,5}v\d+\]", " ", sentence)
            if _NUMERIC_RE.search(numerical_text):
                append(
                    terminal,
                    kind="numerical_preservation",
                    criterion=str(config["numerical_preservation"]["criterion_id"]),
                    ordinal=f"sentence-{sentence_index}",
                    candidate=sentence,
                    papers=papers,
                    evidence=combined,
                )
        for criterion in config["human_rubric"]["criteria"]:
            append(
                terminal,
                kind="human_rubric",
                criterion=str(criterion),
                ordinal="section",
                candidate=section,
                papers=(),
                evidence=(),
            )

    blind_ids = [value.blind_id for value in units]
    if len(set(blind_ids)) != len(blind_ids):
        raise ManualAuditError("manual audit blind identifiers collided")
    return tuple(sorted(units, key=lambda value: value.blind_id))


def manual_audit_preflight(context: ManualAuditContext) -> dict[str, JSONValue]:
    # Fixed seed is used only to count and validate unit construction.  It is
    # never retained as the real private randomization authority.
    units = build_audit_units(context, seed=b"preflight-only-seed-v1")
    counts: dict[str, int] = {}
    for unit in units:
        counts[unit.audit_kind] = counts.get(unit.audit_kind, 0) + 1
    return {
        "schema_version": 1,
        "suite_id": context.suite_id,
        "baseline_plan_id": context.baseline_plan_id,
        "config_id": context.config.config_id,
        "baseline_complete": len(context.terminals) == 20,
        "evidence_complete": len(context.evidence) == 20,
        "private_corpus_valid": True,
        "unit_count": len(units),
        "unit_counts": {key: counts[key] for key in sorted(counts)},
        "execution_ready": len(context.terminals) == 20 and len(context.evidence) == 20,
    }


def prepare_manual_audit(
    context: ManualAuditContext,
    *,
    annotator_id: str,
    seed_hex: str | None = None,
) -> dict[str, JSONValue]:
    if not annotator_id.strip() or len(annotator_id) > 128:
        raise ManualAuditError("annotator_id must be non-empty and at most 128 characters")
    try:
        seed = secrets.token_bytes(32) if seed_hex is None else bytes.fromhex(seed_hex)
    except ValueError as exc:
        raise ManualAuditError("manual audit seed must be hexadecimal") from exc
    if len(seed) < 16:
        raise ManualAuditError("manual audit seed must contain at least 16 bytes")
    units = build_audit_units(context, seed=seed)
    mapping_values = [value.mapping_dict() for value in units]
    mapping_identity = {
        "schema_version": 1,
        "suite_id": context.suite_id,
        "baseline_plan_id": context.baseline_plan_id,
        "config_id": context.config.config_id,
        "units": mapping_values,
    }
    mapping_authority_id = hashlib.sha256(
        canonical_json(mapping_identity).encode("utf-8")
    ).hexdigest()
    worksheet = {
        "schema_version": 1,
        "worksheet_id": hashlib.sha256(
            canonical_json(
                {
                    "mapping_authority_id": mapping_authority_id,
                    "annotator_id": annotator_id,
                    "unit_ids": [value.blind_id for value in units],
                }
            ).encode("utf-8")
        ).hexdigest(),
        "mapping_authority_id": mapping_authority_id,
        "annotator_id": annotator_id,
        "units": [value.public_dict() for value in units],
    }
    mapping = {
        **mapping_identity,
        "mapping_authority_id": mapping_authority_id,
        "seed_sha256": _sha256_bytes(seed),
    }
    decisions = {
        "schema_version": 1,
        "mapping_authority_id": mapping_authority_id,
        "annotator_id": annotator_id,
        "decisions": {},
    }
    context.output_root.mkdir(parents=True, exist_ok=True)
    _atomic_json(context.output_root / "audit-mapping.private.json", mapping)
    _atomic_json(context.output_root / "audit-worksheet.private.json", worksheet)
    _atomic_json(context.output_root / "audit-decisions.private.json", decisions)
    (context.output_root / "audit-seed.private.txt").write_text(seed.hex() + "\n", encoding="utf-8")
    return {
        "schema_version": 1,
        "mapping_authority_id": mapping_authority_id,
        "worksheet_id": worksheet["worksheet_id"],
        "annotator_id": annotator_id,
        "unit_count": len(units),
        "output_root": str(context.output_root),
    }


def _load_workspace(output_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    worksheet = _strict_object(
        output_root / "audit-worksheet.private.json", "manual audit worksheet"
    )
    decisions = _strict_object(
        output_root / "audit-decisions.private.json", "manual audit decisions"
    )
    if worksheet.get("mapping_authority_id") != decisions.get("mapping_authority_id"):
        raise ManualAuditError("manual audit worksheet/decision authority mismatch")
    units = worksheet.get("units")
    values = decisions.get("decisions")
    if not isinstance(units, list) or not isinstance(values, dict):
        raise ManualAuditError("manual audit workspace is invalid")
    return worksheet, decisions


def manual_audit_status(output_root: str | Path) -> dict[str, JSONValue]:
    root = Path(output_root)
    if not (root / "audit-worksheet.private.json").is_file():
        return {"schema_version": 1, "prepared": False, "completed": False}
    worksheet, decisions = _load_workspace(root)
    unit_ids = {str(value["blind_id"]) for value in worksheet["units"]}
    decision_ids = set(decisions["decisions"])
    if not decision_ids.issubset(unit_ids):
        raise ManualAuditError("manual audit decisions contain unknown blind identifiers")
    counts: dict[str, int] = {}
    judged: dict[str, int] = {}
    for unit in worksheet["units"]:
        kind = str(unit["audit_kind"])
        counts[kind] = counts.get(kind, 0) + 1
        if unit["blind_id"] in decision_ids:
            judged[kind] = judged.get(kind, 0) + 1
    return {
        "schema_version": 1,
        "prepared": True,
        "mapping_authority_id": worksheet["mapping_authority_id"],
        "unit_count": len(unit_ids),
        "decided_count": len(decision_ids),
        "pending_count": len(unit_ids - decision_ids),
        "unit_counts": {key: counts[key] for key in sorted(counts)},
        "decided_counts": {key: judged.get(key, 0) for key in sorted(counts)},
        "completed": unit_ids == decision_ids,
    }


def pending_audit_units(output_root: str | Path) -> tuple[dict[str, Any], ...]:
    worksheet, decisions = _load_workspace(Path(output_root))
    decided = set(decisions["decisions"])
    return tuple(value for value in worksheet["units"] if value["blind_id"] not in decided)


def record_manual_decision(
    output_root: str | Path,
    *,
    blind_id: str,
    judgment: str,
    rubric_label: str | None = None,
    reason_code: str | None = None,
) -> dict[str, JSONValue]:
    root = Path(output_root)
    worksheet, decisions = _load_workspace(root)
    registry = {str(value["blind_id"]): value for value in worksheet["units"]}
    unit = registry.get(blind_id)
    if unit is None:
        raise ManualAuditError("manual audit blind identifier is unknown")
    kind = str(unit["audit_kind"])
    if judgment not in {"pass", "fail", "unjudged"}:
        raise ManualAuditError("manual audit judgment must be pass, fail, or unjudged")
    if kind == "human_rubric":
        if rubric_label not in {"strong", "adequate", "weak", "unjudged"}:
            raise ManualAuditError("human rubric requires strong, adequate, weak, or unjudged")
    elif rubric_label is not None:
        raise ManualAuditError("rubric_label is reserved for human_rubric")
    if judgment == "unjudged" and not reason_code:
        raise ManualAuditError("unjudged decisions require a reason_code")
    if judgment != "unjudged" and reason_code is not None:
        raise ManualAuditError("judged decisions must not carry a reason_code")
    decisions["decisions"][blind_id] = {
        "judgment": judgment,
        "rubric_label": rubric_label,
        "reason_code": reason_code,
    }
    _atomic_json(root / "audit-decisions.private.json", decisions)
    return {
        "schema_version": 1,
        "blind_id": blind_id,
        "audit_kind": kind,
        "judgment": judgment,
        "recorded": True,
    }


def summarize_manual_audits(output_root: str | Path) -> dict[str, JSONValue]:
    root = Path(output_root)
    worksheet, decisions = _load_workspace(root)
    status = manual_audit_status(root)
    if not status["completed"]:
        raise ManualAuditError(
            f"manual audit is incomplete: {status['pending_count']} decision(s) pending"
        )
    records: list[ManualAuditRecord] = []
    for unit in worksheet["units"]:
        blind_id = str(unit["blind_id"])
        decision = decisions["decisions"][blind_id]
        records.append(
            ManualAuditRecord.create(
                audit_kind=str(unit["audit_kind"]),
                blinded_item_id=blind_id,
                mapping_authority_id=str(worksheet["mapping_authority_id"]),
                criterion_id=str(unit["criterion_id"]),
                judgment=str(decision["judgment"]),
                rubric_label=decision.get("rubric_label"),
                reason_code=decision.get("reason_code"),
                annotator_id=str(worksheet["annotator_id"]),
            )
        )
    metrics = aggregate_manual_audits(records)
    by_criterion: dict[str, dict[str, int]] = {}
    rubric_labels = {"strong": 0, "adequate": 0, "weak": 0, "unjudged": 0}
    for record in records:
        key = f"{record.audit_kind}:{record.criterion_id}"
        counts = by_criterion.setdefault(key, {"passed": 0, "failed": 0, "unjudged": 0})
        bucket = (
            "passed"
            if record.judgment == "pass"
            else "failed"
            if record.judgment == "fail"
            else "unjudged"
        )
        counts[bucket] += 1
        if record.audit_kind == "human_rubric" and record.rubric_label is not None:
            rubric_labels[record.rubric_label] += 1

    criterion_metrics: dict[str, JSONValue] = {}
    for key, counts in sorted(by_criterion.items()):
        judged = counts["passed"] + counts["failed"]
        total = judged + counts["unjudged"]
        criterion_metrics[key] = {
            **counts,
            "judged_denominator": judged,
            "total": total,
            "pass_rate": (
                None if judged == 0 else format(counts["passed"] / judged, ".6f")
            ),
        }

    summary: dict[str, JSONValue] = {
        "schema_version": 1,
        "mapping_authority_id": worksheet["mapping_authority_id"],
        "annotator_id": worksheet["annotator_id"],
        "record_count": len(records),
        "metrics": {key: value.to_dict() for key, value in sorted(metrics.items())},
        "by_criterion": criterion_metrics,
        "human_rubric_labels": rubric_labels,
    }
    _atomic_json(root / "manual-audit-records.json", [value.to_dict() for value in records])
    _atomic_json(root / "manual-audit-summary.json", summary)
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "audit_kind",
            "passed",
            "failed",
            "judged_denominator",
            "unjudged",
            "total",
            "pass_rate",
        ]
    )
    for kind, value in sorted(metrics.items()):
        row = value.to_dict()
        writer.writerow(
            [
                kind,
                row["passed"],
                row["failed"],
                row["judged_denominator"],
                row["unjudged"],
                row["total"],
                row["pass_rate"],
            ]
        )
    (root / "manual-audit-summary.csv").write_text(stream.getvalue(), encoding="utf-8")

    criterion_stream = StringIO()
    criterion_writer = csv.writer(criterion_stream, lineterminator="\n")
    criterion_writer.writerow(
        [
            "audit_kind",
            "criterion_id",
            "passed",
            "failed",
            "judged_denominator",
            "unjudged",
            "total",
            "pass_rate",
        ]
    )
    for key, row in sorted(criterion_metrics.items()):
        audit_kind, criterion_id = key.split(":", 1)
        criterion_writer.writerow(
            [
                audit_kind,
                criterion_id,
                row["passed"],
                row["failed"],
                row["judged_denominator"],
                row["unjudged"],
                row["total"],
                row["pass_rate"],
            ]
        )
    (root / "manual-audit-criteria.csv").write_text(
        criterion_stream.getvalue(), encoding="utf-8"
    )
    return summary


__all__ = [
    "DEFAULT_BASELINE_ROOT",
    "DEFAULT_CASES",
    "DEFAULT_CONFIG",
    "DEFAULT_OUTPUT_ROOT",
    "DEFAULT_PRIVATE_ROOT",
    "DEFAULT_QUESTIONS",
    "ManualAuditConfig",
    "ManualAuditContext",
    "ManualAuditError",
    "build_audit_units",
    "build_manual_audit_context",
    "manual_audit_preflight",
    "manual_audit_status",
    "pending_audit_units",
    "prepare_manual_audit",
    "record_manual_decision",
    "summarize_manual_audits",
]
