"""Stratified multi-reference BERTScore evaluation for frozen benchmark-v2 outputs.

The evaluator is import-inert. Transformer models are created only by
:func:`execute_bertscore`. Version 2 scores authoritative dimension synthesis text,
keeps broad and focused cases separate, emits explicitly named raw and rescaled
scores, and applies an explicit citation-coverage penalty for omitted papers.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from io import StringIO
from pathlib import Path
from typing import Any

from src.application.models import GenerateReviewResult, JSONValue, canonical_json
from src.evaluation.manifest import require_commit, require_sha256
from src.evaluation.runner import ExecutionReceipt, TerminalRecord

DEFAULT_BASELINE_ROOT = Path("data/evaluation/benchmark-v2-baseline")
DEFAULT_OUTPUT_ROOT = Path("data/evaluation/benchmark-v2-bertscore")
DEFAULT_CONFIG = Path("benchmark/bertscore_v2.json")
DEFAULT_CASES = Path("benchmark/cases_v2.json")
DEFAULT_QUESTIONS = Path("benchmark/questions_v2.json")
DEFAULT_REFERENCES = Path("benchmark/bertscore_references_v2.json")

_SECTION_HEADINGS = {
    "Problem": "Research Problems",
    "Method": "Methods",
    "Dataset": "Datasets and Evaluation Settings",
    "Results": "Reported Results",
    "Limitations": "Limitations and Research Gaps",
}
_BRACKET_TOKEN_RE = re.compile(r"\[([^\[\]\r\n]+)\]")
_CITATION_RE = re.compile(
    r"\[(?:\s*\d+\s*(?:[,;]\s*\d+\s*)*|[^\]\n]{0,120}(?:19|20)\d{2}[^\]\n]{0,80})\]"
)
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^\)]+\)")
_MARKDOWN_DECORATION_RE = re.compile(r"(?:\*\*|__|`)")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCTUATION_SPACE_RE = re.compile(r"\s+([,.;:!?])")
_WARNING_LINE_RE = re.compile(r"^\s*>\s*(?:Warning|Validation state):", re.IGNORECASE)


class BertScoreEvaluationError(ValueError):
    """Stable failure at the frozen BERTScore evaluation boundary."""


@dataclass(frozen=True, slots=True)
class BertScoreConfig:
    schema_version: int
    metric_version: str
    package: str
    package_version: str
    model_type: str
    num_layers: int
    language: str
    idf: bool
    rescale_with_baseline: bool
    emit_raw_scores: bool
    batch_size: int
    nthreads: int
    use_fast_tokenizer: bool
    candidate_normalization: str
    multi_reference_reduction: str
    scope_policy: str
    paper_coverage_policy: str
    benchmark_use: str
    adaptation_allowed: bool

    @classmethod
    def from_path(cls, path: str | Path) -> "BertScoreConfig":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        expected = set(cls.__dataclass_fields__)
        if not isinstance(value, dict) or set(value) != expected:
            raise BertScoreEvaluationError("BERTScore configuration fields are invalid")
        config = cls(**value)
        config.validate()
        return config

    def validate(self) -> None:
        if self.schema_version != 2:
            raise BertScoreEvaluationError("BERTScore configuration schema is unsupported")
        if self.package != "bert-score" or self.package_version != "0.3.13":
            raise BertScoreEvaluationError("BERTScore package authority is unsupported")
        if not self.metric_version or not self.model_type or self.language != "en":
            raise BertScoreEvaluationError("BERTScore model configuration is invalid")
        for name in ("num_layers", "batch_size", "nthreads"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise BertScoreEvaluationError(f"{name} must be a positive integer")
        if self.candidate_normalization != "authoritative-synthesis-citations-stripped-v2":
            raise BertScoreEvaluationError("candidate normalization authority is unsupported")
        if self.multi_reference_reduction != "max-f1":
            raise BertScoreEvaluationError("multi-reference reduction is unsupported")
        if self.scope_policy != "focused-primary-broad-diagnostic-v1":
            raise BertScoreEvaluationError("BERTScore scope policy is unsupported")
        if self.paper_coverage_policy != "observed-citation-zero-fill-v1":
            raise BertScoreEvaluationError("paper coverage policy is unsupported")
        if self.benchmark_use != "regression-evaluation-only" or self.adaptation_allowed:
            raise BertScoreEvaluationError("benchmark must remain evaluation-only")
        if not self.emit_raw_scores or not self.rescale_with_baseline:
            raise BertScoreEvaluationError("both raw and rescaled BERTScore variants are required")

    def to_dict(self) -> dict[str, JSONValue]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @property
    def config_id(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict()).encode("utf-8")).hexdigest()

    def scoring_variant(self, *, rescaled: bool) -> "BertScoreConfig":
        return replace(self, rescale_with_baseline=rescaled)


@dataclass(frozen=True, slots=True)
class ReferenceBundle:
    question_id: str
    dimension: str
    expected_paper_ids: tuple[str, ...]
    full_references: tuple[str, ...]
    full_reference_sha256: tuple[str, ...]
    paper_references: tuple[tuple[str, str], ...]
    paper_reference_sha256: tuple[tuple[str, str], ...]
    reference_bundle_sha256: str


@dataclass(frozen=True, slots=True)
class BertScoreInput:
    item_id: str
    case_key: str
    case_kind: str
    source_mode: str
    dimension: str
    question_id: str
    candidate: str
    candidate_source: str
    expected_paper_ids: tuple[str, ...]
    observed_paper_ids: tuple[str, ...]
    references: tuple[str, ...]
    paper_references: tuple[tuple[str, str], ...]
    candidate_sha256: str
    reference_bundle_sha256: str
    terminal_sha256: str


@dataclass(frozen=True, slots=True)
class BertScoreContext:
    repository_root: Path
    baseline_root: Path
    output_root: Path
    config: BertScoreConfig
    suite_id: str
    question_set_id: str
    reference_set_id: str
    baseline_plan_id: str
    software_commit: str
    benchmark_use: str
    adaptation_allowed: bool
    inputs: tuple[BertScoreInput, ...]


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _strict_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BertScoreEvaluationError(f"invalid evaluation artifact: {path.name}") from exc
    if not isinstance(value, dict):
        raise BertScoreEvaluationError(f"evaluation artifact is not an object: {path.name}")
    return value


def normalize_candidate(text: str) -> str:
    """Remove citations and Markdown decoration without changing substantive words."""

    if not isinstance(text, str):
        raise TypeError("candidate text must be a string")
    value = _MARKDOWN_LINK_RE.sub(r"\1", text)
    value = _CITATION_RE.sub(" ", value)
    value = _MARKDOWN_DECORATION_RE.sub("", value)
    value = _WHITESPACE_RE.sub(" ", value).strip()
    return _PUNCTUATION_SPACE_RE.sub(r"\1", value)


def extract_dimension_section(review: str, dimension: str) -> str:
    """Compatibility extraction that excludes rendered warning and validation lines."""

    if dimension not in _SECTION_HEADINGS:
        raise BertScoreEvaluationError(f"unsupported benchmark dimension: {dimension}")
    lines = review.splitlines()
    target = f"## {_SECTION_HEADINGS[dimension]}"
    try:
        start = next(index for index, line in enumerate(lines) if line.strip() == target) + 1
    except StopIteration as exc:
        raise BertScoreEvaluationError(
            f"completed review is missing the {dimension} section"
        ) from exc
    end = len(lines)
    for index in range(start, len(lines)):
        if lines[index].lstrip().startswith("## "):
            end = index
            break
    substantive = [
        line
        for line in lines[start:end]
        if not _WARNING_LINE_RE.match(line) and line.strip().casefold() != "unavailable."
    ]
    candidate = normalize_candidate("\n".join(substantive))
    if not candidate:
        raise BertScoreEvaluationError(f"completed {dimension} section has no substantive text")
    return candidate


def _reference_registry(
    references: Mapping[str, Any], questions: Mapping[str, Any]
) -> tuple[str, dict[str, ReferenceBundle]]:
    if references.get("schema_version") != 2:
        raise BertScoreEvaluationError("BERTScore reference schema is unsupported")
    if references.get("protocol_version") != "structlitrag-bertscore-references-v2":
        raise BertScoreEvaluationError("BERTScore reference protocol is unsupported")
    if references.get("reference_policy") != (
        "two-frozen-full-reference-variants-plus-paper-units-v1"
    ):
        raise BertScoreEvaluationError("BERTScore reference policy is unsupported")
    if references.get("reference_independence") != "not-independent-annotators":
        raise BertScoreEvaluationError("BERTScore reference independence must be explicit")
    if references.get("reference_variant_policy") != (
        "audited-reference-plus-frozen-paraphrase-v1"
    ):
        raise BertScoreEvaluationError("BERTScore reference-variant policy is unsupported")
    if references.get("question_set_id") != questions.get("question_set_id"):
        raise BertScoreEvaluationError("BERTScore references target another question set")
    if references.get("benchmark_use") != "regression-evaluation-only" or references.get(
        "adaptation_allowed"
    ) is not False:
        raise BertScoreEvaluationError("BERTScore references must be evaluation-only")
    question_values = questions.get("questions")
    if not isinstance(question_values, list):
        raise BertScoreEvaluationError("BERTScore question authority is invalid")
    question_by_id = {
        str(item.get("question_id")): item
        for item in question_values
        if isinstance(item, Mapping)
    }
    values = references.get("references")
    if not isinstance(values, list):
        raise BertScoreEvaluationError("BERTScore reference inventory is invalid")
    support_ids = tuple(str(value) for value in questions.get("support_subset_question_ids", []))
    registry: dict[str, ReferenceBundle] = {}
    for value in values:
        if not isinstance(value, Mapping):
            raise BertScoreEvaluationError("BERTScore reference bundle is invalid")
        question_id = str(value.get("question_id"))
        full_values = value.get("full_references")
        paper_values = value.get("paper_references")
        expected_papers = tuple(str(item) for item in value.get("expected_paper_ids", []))
        question = question_by_id.get(question_id)
        if question is None:
            raise BertScoreEvaluationError("BERTScore references include an unknown question")
        if str(value.get("dimension")) != str(question.get("dimension")):
            raise BertScoreEvaluationError("BERTScore reference dimension drift")
        if expected_papers != tuple(str(item) for item in question.get("source_paper_ids", [])):
            raise BertScoreEvaluationError("BERTScore expected-paper authority drift")
        if not isinstance(full_values, list) or len(full_values) != 2:
            raise BertScoreEvaluationError(
                "each BERTScore question requires two reference variants"
            )
        if not isinstance(paper_values, list) or len(paper_values) != len(expected_papers):
            raise BertScoreEvaluationError("paper reference inventory is incomplete")
        full_texts: list[str] = []
        full_hashes: list[str] = []
        for item in full_values:
            if not isinstance(item, Mapping):
                raise BertScoreEvaluationError("full reference record is invalid")
            text = str(item.get("text", "")).strip()
            digest = require_sha256(item.get("sha256"), "reference.sha256")
            if not text or _sha256_text(text) != digest:
                raise BertScoreEvaluationError("full reference hash drift")
            full_texts.append(text)
            full_hashes.append(digest)
        if full_texts[0] != str(question.get("reference_answer")):
            raise BertScoreEvaluationError("primary audited reference answer drift")
        paper_texts: list[tuple[str, str]] = []
        paper_hashes: list[tuple[str, str]] = []
        for item in paper_values:
            if not isinstance(item, Mapping):
                raise BertScoreEvaluationError("paper reference record is invalid")
            paper_id = str(item.get("paper_id"))
            text = str(item.get("text", "")).strip()
            digest = require_sha256(item.get("sha256"), "paper_reference.sha256")
            if paper_id not in expected_papers or not text or _sha256_text(text) != digest:
                raise BertScoreEvaluationError("paper reference identity drift")
            paper_texts.append((paper_id, text))
            paper_hashes.append((paper_id, digest))
        if tuple(paper_id for paper_id, _ in paper_texts) != expected_papers:
            raise BertScoreEvaluationError("paper references do not preserve expected paper order")
        bundle_digest = require_sha256(
            value.get("reference_bundle_sha256"), "reference_bundle_sha256"
        )
        bundle_identity = {
            key: value[key]
            for key in (
                "question_id",
                "dimension",
                "expected_paper_ids",
                "full_references",
                "paper_references",
            )
        }
        if _sha256_text(canonical_json(bundle_identity)) != bundle_digest:
            raise BertScoreEvaluationError("reference bundle hash drift")
        bundle = ReferenceBundle(
            question_id=question_id,
            dimension=str(value.get("dimension")),
            expected_paper_ids=expected_papers,
            full_references=tuple(full_texts),
            full_reference_sha256=tuple(full_hashes),
            paper_references=tuple(paper_texts),
            paper_reference_sha256=tuple(paper_hashes),
            reference_bundle_sha256=bundle_digest,
        )
        if question_id in registry:
            raise BertScoreEvaluationError("duplicate BERTScore reference question")
        registry[question_id] = bundle
    if tuple(registry) != support_ids:
        raise BertScoreEvaluationError("BERTScore reference set differs from support subset")
    reference_set_id = require_sha256(references.get("reference_set_id"), "reference_set_id")
    authority_identity = {
        key: value for key, value in references.items() if key != "reference_set_id"
    }
    if _sha256_text(canonical_json(authority_identity)) != reference_set_id:
        raise BertScoreEvaluationError("BERTScore reference-set hash drift")
    return reference_set_id, registry


def _question_registry(
    cases: Mapping[str, Any], questions: Mapping[str, Any]
) -> dict[tuple[str, str], tuple[dict[str, Any], str]]:
    question_values = questions.get("questions")
    case_values = cases.get("cases")
    if not isinstance(question_values, list) or not isinstance(case_values, list):
        raise BertScoreEvaluationError("frozen benchmark question/case artifacts are invalid")
    by_id = {
        str(value["question_id"]): dict(value)
        for value in question_values
        if isinstance(value, Mapping)
    }
    support_ids = {str(value) for value in questions.get("support_subset_question_ids", [])}
    if len(support_ids) != 5:
        raise BertScoreEvaluationError("frozen BERTScore support subset is invalid")
    registry: dict[tuple[str, str], tuple[dict[str, Any], str]] = {}
    for case in case_values:
        if not isinstance(case, Mapping):
            raise BertScoreEvaluationError("frozen benchmark case is invalid")
        case_key = str(case["case_key"])
        case_kind = str(case.get("case_kind"))
        if case_kind not in {"all_five", "focused_dimension"}:
            raise BertScoreEvaluationError("unsupported BERTScore case kind")
        for question_id in case["question_ids"]:
            normalized_id = str(question_id)
            question = by_id.get(normalized_id)
            if question is None:
                raise BertScoreEvaluationError("case references an unknown benchmark question")
            if normalized_id not in support_ids:
                continue
            key = (case_key, str(question["dimension"]))
            if key in registry:
                raise BertScoreEvaluationError("case/dimension has multiple support references")
            registry[key] = (question, case_kind)
    return registry


def _citation_keys(values: Any) -> tuple[str, ...]:
    if values is None:
        return ()
    if not isinstance(values, Sequence) or isinstance(values, str | bytes):
        raise BertScoreEvaluationError("observed_citations must be a sequence")
    result: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise BertScoreEvaluationError("observed citation must be text")
        matches = _BRACKET_TOKEN_RE.findall(value)
        tokens = matches or [value]
        for token in tokens:
            for part in re.split(r"[,;]", token):
                normalized = part.strip()
                if normalized and normalized not in result:
                    result.append(normalized)
    return tuple(result)


def _candidate_from_result(
    result: GenerateReviewResult, dimension: str, expected_paper_ids: tuple[str, ...]
) -> tuple[str, tuple[str, ...]]:
    outcome = next(
        (item for item in result.dimension_outcomes if item.dimension == dimension), None
    )
    if outcome is None or outcome.run_id is None:
        raise BertScoreEvaluationError("generated result has no selected dimension run")
    run = next((item for item in result.analysis_runs if item.run_id == outcome.run_id), None)
    if run is None:
        raise BertScoreEvaluationError("generated result is missing its selected analysis run")
    payload = run.sprint2_result
    synthesis = payload.get("synthesis")
    if not isinstance(synthesis, str) or not synthesis.strip():
        raise BertScoreEvaluationError("selected dimension run has no substantive synthesis")
    registry_value = payload.get("citation_registry")
    if not isinstance(registry_value, list):
        raise BertScoreEvaluationError("selected dimension citation registry is invalid")
    paper_by_key: dict[str, str] = {}
    for item in registry_value:
        if not isinstance(item, Mapping):
            raise BertScoreEvaluationError("selected dimension citation record is invalid")
        grounding_key = str(item.get("grounding_key", "")).strip()
        paper_id = str(item.get("paper_id", "")).strip()
        if not grounding_key or paper_id not in expected_paper_ids or grounding_key in paper_by_key:
            raise BertScoreEvaluationError("selected dimension citation identity is invalid")
        paper_by_key[grounding_key] = paper_id
    observed_keys = _citation_keys(payload.get("observed_citations"))
    synthesis_keys = tuple(
        dict.fromkeys(
            key
            for token in _BRACKET_TOKEN_RE.findall(synthesis)
            for key in (part.strip() for part in re.split(r"[,;]", token))
            if key in paper_by_key
        )
    )
    local_fallback = payload.get("generation_mode") == "local_fallback"
    unknown_observed = tuple(key for key in observed_keys if key not in paper_by_key)
    if unknown_observed and not local_fallback:
        raise BertScoreEvaluationError("observed citation field contains unknown grounding keys")
    if set(observed_keys) != set(synthesis_keys) and not local_fallback:
        raise BertScoreEvaluationError("observed citation field differs from synthesis citations")

    def strip_registry_citations(match: re.Match[str]) -> str:
        parts = tuple(part.strip() for part in re.split(r"[,;]", match.group(1))) if match else ()
        return " " if parts and all(part in paper_by_key for part in parts) else match.group(0)

    candidate = normalize_candidate(_BRACKET_TOKEN_RE.sub(strip_registry_citations, synthesis))
    if not candidate:
        raise BertScoreEvaluationError("selected dimension run has no substantive synthesis")
    observed_set = {paper_by_key[key] for key in synthesis_keys}
    observed_papers = tuple(paper_id for paper_id in expected_paper_ids if paper_id in observed_set)
    return candidate, observed_papers


def _candidate_from_receipt(
    baseline: Path,
    terminal: TerminalRecord,
    expected_paper_ids: tuple[str, ...],
) -> tuple[str, str, tuple[str, ...]]:
    path = baseline / f"runner-result-{terminal.item_id}.json"
    if path.is_file():
        receipt = ExecutionReceipt.from_json(path.read_bytes())
        if receipt.result is not None:
            candidate, observed = _candidate_from_result(
                receipt.result, terminal.dimension, expected_paper_ids
            )
            return candidate, "authoritative_dimension_synthesis", observed
        if receipt.fixture is not None:
            candidate = extract_dimension_section(
                receipt.fixture.literature_review, terminal.dimension
            )
            return candidate, "offline_fixture_section", ()
    candidate = extract_dimension_section(terminal.literature_review, terminal.dimension)
    return candidate, "legacy_terminal_section", ()


def load_reference_bundles(
    references_path: str | Path, questions_path: str | Path
) -> tuple[str, dict[str, ReferenceBundle], dict[str, Any]]:
    """Load and validate the evaluation-only multi-reference authority."""

    questions = _strict_object(Path(questions_path))
    references = _strict_object(Path(references_path))
    reference_set_id, registry = _reference_registry(references, questions)
    return reference_set_id, registry, references


def candidate_from_result(
    result: GenerateReviewResult, dimension: str, expected_paper_ids: Sequence[str]
) -> tuple[str, tuple[str, ...]]:
    """Return warning-free synthesis text and correctly mapped observed paper IDs."""

    return _candidate_from_result(result, dimension, tuple(expected_paper_ids))


def score_bertscore_inputs(
    inputs: Sequence[BertScoreInput],
    config: BertScoreConfig,
    scorer_factory: Callable[[BertScoreConfig], Any],
) -> tuple[list[dict[str, JSONValue]], dict[str, str]]:
    """Score validated inputs with separate raw and rescaled multi-reference passes."""

    return _score_inputs(inputs, config, scorer_factory)


def build_bertscore_context(
    *,
    repository_root: str | Path,
    baseline_root: str | Path,
    output_root: str | Path,
    config_path: str | Path,
    cases_path: str | Path,
    questions_path: str | Path,
    references_path: str | Path = DEFAULT_REFERENCES,
) -> BertScoreContext:
    root = Path(repository_root).resolve()
    baseline = Path(baseline_root).resolve()
    output = Path(output_root).resolve()
    config = BertScoreConfig.from_path(config_path)
    cases = _strict_object(Path(cases_path))
    questions = _strict_object(Path(questions_path))
    references = _strict_object(Path(references_path))
    registry = _question_registry(cases, questions)
    reference_set_id, reference_registry = _reference_registry(references, questions)

    plan = _strict_object(baseline / "runner-plan.json")
    baseline_plan_id = require_sha256(plan.get("plan_id"), "plan_id")
    if plan.get("suite_id") != cases.get("suite_id"):
        raise BertScoreEvaluationError("baseline plan is bound to another frozen suite")
    if plan.get("execution_mode") != "benchmark":
        raise BertScoreEvaluationError("baseline plan is not a benchmark execution")
    software_commit = require_commit(plan.get("accepted_commit"), "accepted_commit")
    terminal_paths = sorted(baseline.glob("runner-terminal-*.json"))
    if len(terminal_paths) != 20:
        raise BertScoreEvaluationError(
            f"frozen baseline must contain 20 terminal records; found {len(terminal_paths)}"
        )

    authority = cases.get("corpus_authority")
    if not isinstance(authority, Mapping):
        raise BertScoreEvaluationError("frozen corpus authority is invalid")
    expected_paper_ids = tuple(str(value) for value in authority["ordered_paper_ids"])
    expected_items = {
        (str(case["case_key"]), str(source["source_mode"]), str(dimension))
        for case in cases["cases"]
        for source in case["source_pair"]
        for dimension in case["dimensions"]
    }
    raw_plan_items = plan.get("items")
    if not isinstance(raw_plan_items, list) or len(raw_plan_items) != 20:
        raise BertScoreEvaluationError("baseline runner plan item inventory is invalid")
    plan_item_ids: dict[tuple[str, str, str], str] = {}
    for value in raw_plan_items:
        if not isinstance(value, Mapping):
            raise BertScoreEvaluationError("baseline runner plan item is invalid")
        key = (
            str(value.get("case_key")),
            str(value.get("source_mode")),
            str(value.get("dimension")),
        )
        if key in plan_item_ids:
            raise BertScoreEvaluationError("baseline runner plan contains duplicate items")
        plan_item_ids[key] = require_sha256(value.get("item_id"), "item_id")
    if set(plan_item_ids) != expected_items:
        raise BertScoreEvaluationError("baseline runner plan differs from the frozen suite")

    inputs: list[BertScoreInput] = []
    observed_items: set[tuple[str, str, str]] = set()
    for path in terminal_paths:
        raw = path.read_bytes()
        terminal = TerminalRecord.from_json(raw)
        if terminal.status != "completed":
            raise BertScoreEvaluationError(
                f"baseline item {terminal.item_id} is not completed: {terminal.status}"
            )
        logical_item = (terminal.case_key, terminal.source_mode, terminal.dimension)
        if logical_item not in expected_items or logical_item in observed_items:
            raise BertScoreEvaluationError(
                "baseline terminal inventory differs from the frozen plan"
            )
        if plan_item_ids[logical_item] != terminal.item_id:
            raise BertScoreEvaluationError("baseline terminal item identity differs from its plan")
        observed_items.add(logical_item)
        if (
            terminal.selected_paper_ids != expected_paper_ids
            or terminal.expected_paper_ids != expected_paper_ids
        ):
            raise BertScoreEvaluationError("baseline terminal paper authority drift")
        registered = registry.get((terminal.case_key, terminal.dimension))
        if registered is None:
            raise BertScoreEvaluationError("terminal item has no frozen reference answer")
        question, case_kind = registered
        bundle = reference_registry.get(str(question["question_id"]))
        if bundle is None or bundle.dimension != terminal.dimension:
            raise BertScoreEvaluationError("terminal reference bundle is unavailable")
        if bundle.expected_paper_ids != expected_paper_ids:
            raise BertScoreEvaluationError("reference paper authority drift")
        candidate, candidate_source, observed_papers = _candidate_from_receipt(
            baseline, terminal, expected_paper_ids
        )
        inputs.append(
            BertScoreInput(
                item_id=terminal.item_id,
                case_key=terminal.case_key,
                case_kind=case_kind,
                source_mode=terminal.source_mode,
                dimension=terminal.dimension,
                question_id=bundle.question_id,
                candidate=candidate,
                candidate_source=candidate_source,
                expected_paper_ids=expected_paper_ids,
                observed_paper_ids=observed_papers,
                references=bundle.full_references,
                paper_references=bundle.paper_references,
                candidate_sha256=_sha256_text(candidate),
                reference_bundle_sha256=bundle.reference_bundle_sha256,
                terminal_sha256=hashlib.sha256(raw).hexdigest(),
            )
        )

    if len({value.item_id for value in inputs}) != 20 or observed_items != expected_items:
        raise BertScoreEvaluationError("baseline terminal inventory is incomplete or duplicated")
    return BertScoreContext(
        repository_root=root,
        baseline_root=baseline,
        output_root=output,
        config=config,
        suite_id=str(cases["suite_id"]),
        question_set_id=str(questions["question_set_id"]),
        reference_set_id=reference_set_id,
        baseline_plan_id=baseline_plan_id,
        software_commit=software_commit,
        benchmark_use=str(references["benchmark_use"]),
        adaptation_allowed=bool(references["adaptation_allowed"]),
        inputs=tuple(sorted(inputs, key=lambda value: value.item_id)),
    )


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def bertscore_preflight(context: BertScoreContext) -> dict[str, JSONValue]:
    package_version = _package_version(context.config.package)
    torch_ready = importlib.util.find_spec("torch") is not None
    transformers_ready = importlib.util.find_spec("transformers") is not None
    metric_ready = importlib.util.find_spec("bert_score") is not None
    package_matches = package_version == context.config.package_version
    source_counts: dict[str, int] = defaultdict(int)
    for value in context.inputs:
        source_counts[value.candidate_source] += 1
    return {
        "schema_version": 2,
        "suite_id": context.suite_id,
        "question_set_id": context.question_set_id,
        "reference_set_id": context.reference_set_id,
        "baseline_plan_id": context.baseline_plan_id,
        "software_commit": context.software_commit,
        "config_id": context.config.config_id,
        "item_count": len(context.inputs),
        "focused_item_count": sum(
            value.case_kind == "focused_dimension" for value in context.inputs
        ),
        "broad_item_count": sum(value.case_kind == "all_five" for value in context.inputs),
        "reference_question_count": len({value.question_id for value in context.inputs}),
        "full_reference_count": sum(len(value.references) for value in context.inputs),
        "candidate_source_counts": dict(sorted(source_counts.items())),
        "benchmark_use": context.benchmark_use,
        "adaptation_allowed": context.adaptation_allowed,
        "baseline_complete": len(context.inputs) == 20,
        "bert_score_installed": metric_ready,
        "bert_score_version": package_version,
        "package_version_matches": package_matches,
        "torch_installed": torch_ready,
        "transformers_installed": transformers_ready,
        "execution_ready": all(
            (
                metric_ready,
                package_matches,
                torch_ready,
                transformers_ready,
                len(context.inputs) == 20,
            )
        ),
    }


def _float_values(values: Any, expected: int) -> list[float]:
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "tolist"):
        values = values.tolist()
    result = [float(value) for value in values]
    if len(result) != expected:
        raise BertScoreEvaluationError("BERTScore output count differs from input count")
    return result


def _decimal(value: float | Decimal) -> str:
    return format(Decimal(str(value)), ".8f")


def _mean(values: Sequence[float]) -> str:
    if not values:
        raise BertScoreEvaluationError("cannot aggregate an empty BERTScore group")
    return _decimal(sum(values) / len(values))


def _score_variant(
    config: BertScoreConfig,
    candidates: Sequence[str],
    references: Sequence[str],
    *,
    rescaled: bool,
    scorer_factory: Callable[[BertScoreConfig], Any],
) -> tuple[list[float], list[float], list[float], str]:
    scorer = scorer_factory(config.scoring_variant(rescaled=rescaled))
    p_values, r_values, f_values = scorer.score(list(candidates), list(references))
    expected = len(candidates)
    return (
        _float_values(p_values, expected),
        _float_values(r_values, expected),
        _float_values(f_values, expected),
        str(getattr(scorer, "hash", "unavailable")),
    )


def _score_inputs(
    inputs: Sequence[BertScoreInput],
    config: BertScoreConfig,
    scorer_factory: Callable[[BertScoreConfig], Any],
) -> tuple[list[dict[str, JSONValue]], dict[str, str]]:
    full_candidates: list[str] = []
    full_references: list[str] = []
    full_slices: list[tuple[int, int]] = []
    paper_candidates: list[str] = []
    paper_references: list[str] = []
    paper_slices: list[tuple[int, int]] = []
    for value in inputs:
        start = len(full_candidates)
        full_candidates.extend([value.candidate] * len(value.references))
        full_references.extend(value.references)
        full_slices.append((start, len(full_candidates)))
        paper_start = len(paper_candidates)
        paper_candidates.extend([value.candidate] * len(value.paper_references))
        paper_references.extend(text for _, text in value.paper_references)
        paper_slices.append((paper_start, len(paper_candidates)))
    candidates = [*full_candidates, *paper_candidates]
    references = [*full_references, *paper_references]
    raw_p, raw_r, raw_f, raw_hash = _score_variant(
        config, candidates, references, rescaled=False, scorer_factory=scorer_factory
    )
    res_p, res_r, res_f, rescaled_hash = _score_variant(
        config, candidates, references, rescaled=True, scorer_factory=scorer_factory
    )
    paper_offset = len(full_candidates)
    items: list[dict[str, JSONValue]] = []
    for value, full_slice, paper_slice in zip(inputs, full_slices, paper_slices, strict=True):
        full_start, full_end = full_slice
        raw_best = max(range(full_start, full_end), key=lambda index: raw_f[index])
        res_best = max(range(full_start, full_end), key=lambda index: res_f[index])
        paper_start, paper_end = paper_slice
        raw_paper_f1 = raw_f[paper_offset + paper_start : paper_offset + paper_end]
        res_paper_f1 = res_f[paper_offset + paper_start : paper_offset + paper_end]
        observed = set(value.observed_paper_ids)
        raw_adjusted = [
            score if paper_id in observed else 0.0
            for (paper_id, _), score in zip(value.paper_references, raw_paper_f1, strict=True)
        ]
        res_adjusted = [
            score if paper_id in observed else 0.0
            for (paper_id, _), score in zip(value.paper_references, res_paper_f1, strict=True)
        ]
        expected_count = len(value.expected_paper_ids)
        coverage = len(value.observed_paper_ids) / expected_count
        items.append(
            {
                "schema_version": 2,
                "item_id": value.item_id,
                "case_key": value.case_key,
                "case_kind": value.case_kind,
                "source_mode": value.source_mode,
                "dimension": value.dimension,
                "question_id": value.question_id,
                "candidate_source": value.candidate_source,
                "candidate_sha256": value.candidate_sha256,
                "reference_bundle_sha256": value.reference_bundle_sha256,
                "terminal_sha256": value.terminal_sha256,
                "expected_paper_ids": list(value.expected_paper_ids),
                "observed_paper_ids": list(value.observed_paper_ids),
                "omitted_paper_ids": [
                    paper_id
                    for paper_id in value.expected_paper_ids
                    if paper_id not in value.observed_paper_ids
                ],
                "paper_citation_coverage": _decimal(coverage),
                "raw_reference_index": raw_best - full_start,
                "raw_precision": _decimal(raw_p[raw_best]),
                "raw_recall": _decimal(raw_r[raw_best]),
                "raw_f1": _decimal(raw_f[raw_best]),
                "rescaled_reference_index": res_best - full_start,
                "rescaled_precision": _decimal(res_p[res_best]),
                "rescaled_recall": _decimal(res_r[res_best]),
                "rescaled_f1": _decimal(res_f[res_best]),
                "paper_reference_raw_f1_mean": _mean(raw_paper_f1),
                "paper_reference_rescaled_f1_mean": _mean(res_paper_f1),
                "coverage_adjusted_raw_f1": _mean(raw_adjusted),
                "coverage_adjusted_rescaled_f1": _mean(res_adjusted),
            }
        )
    return items, {"raw": raw_hash, "rescaled": rescaled_hash}


def _aggregate(items: Sequence[Mapping[str, Any]]) -> dict[str, JSONValue]:
    if not items:
        raise BertScoreEvaluationError("cannot aggregate an empty BERTScore group")
    result: dict[str, JSONValue] = {"item_count": len(items)}
    for prefix in ("raw", "rescaled"):
        for metric in ("precision", "recall", "f1"):
            key = f"{prefix}_{metric}"
            values = [float(value[key]) for value in items]
            result[f"{key}_mean"] = _mean(values)
            if metric == "f1":
                result[f"{key}_min"] = _decimal(min(values))
                result[f"{key}_max"] = _decimal(max(values))
    aggregate_names = {
        "paper_citation_coverage": "paper_citation_coverage_mean",
        "paper_reference_raw_f1_mean": "paper_reference_raw_f1_macro_mean",
        "paper_reference_rescaled_f1_mean": "paper_reference_rescaled_f1_macro_mean",
        "coverage_adjusted_raw_f1": "coverage_adjusted_raw_f1_mean",
        "coverage_adjusted_rescaled_f1": "coverage_adjusted_rescaled_f1_mean",
    }
    for item_key, aggregate_key in aggregate_names.items():
        result[aggregate_key] = _mean([float(value[item_key]) for value in items])
    result["omitted_paper_total"] = sum(len(value["omitted_paper_ids"]) for value in items)
    return result


def _group_aggregate(
    items: Sequence[Mapping[str, Any]], field: str
) -> dict[str, dict[str, JSONValue]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for item in items:
        groups[str(item[field])].append(item)
    return {key: _aggregate(values) for key, values in sorted(groups.items())}


def _source_pair_delta(items: Sequence[Mapping[str, Any]]) -> dict[str, JSONValue]:
    deltas: list[float] = []
    pairs: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for item in items:
        pairs[(str(item["case_key"]), str(item["dimension"]))][
            str(item["source_mode"])
        ] = item
    for pair in pairs.values():
        fixed = pair.get("fixed_local")
        replay = pair.get("arxiv_replay")
        if fixed is not None and replay is not None:
            deltas.append(
                abs(
                    float(fixed["coverage_adjusted_rescaled_f1"])
                    - float(replay["coverage_adjusted_rescaled_f1"])
                )
            )
    return {
        "pair_count": len(deltas),
        "mean": _mean(deltas) if deltas else None,
        "max": _decimal(max(deltas)) if deltas else None,
    }


def _summary(items: Sequence[Mapping[str, Any]]) -> dict[str, JSONValue]:
    focused = [value for value in items if value["case_kind"] == "focused_dimension"]
    broad = [value for value in items if value["case_kind"] == "all_five"]
    if len(focused) != 10 or len(broad) != 10:
        raise BertScoreEvaluationError("BERTScore scope inventory is incomplete")
    return {
        "schema_version": 2,
        "metric": "bertscore_secondary_v2",
        "primary_scope": "focused_dimension",
        "primary": _aggregate(focused),
        "diagnostic_broad": _aggregate(broad),
        "focused_by_dimension": _group_aggregate(focused, "dimension"),
        "focused_by_source_mode": _group_aggregate(focused, "source_mode"),
        "diagnostic_broad_by_dimension": _group_aggregate(broad, "dimension"),
        "diagnostic_broad_by_source_mode": _group_aggregate(broad, "source_mode"),
        "by_case": _group_aggregate(items, "case_key"),
        "source_pair_coverage_adjusted_rescaled_f1_absolute_delta": {
            "focused_dimension": _source_pair_delta(focused),
            "all_five": _source_pair_delta(broad),
        },
        "interpretation": (
            "Focused cases are the primary semantic-similarity result; the broad all-five case "
            "and every broad breakdown are reported separately as diagnostics. No aggregate "
            "combines broad and focused cases. Raw and baseline-rescaled BERTScore are named "
            "separately. Two frozen reference variants reduce wording sensitivity, but they are "
            "not independent annotator references. Coverage-adjusted scores zero-fill expected "
            "papers that are not present in the validated observed-citation field. This benchmark "
            "is regression-evaluation-only and must not be used for prompt, model, or policy "
            "adaptation."
        ),
    }


def _write_json(path: Path, value: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(value) + "\n", encoding="utf-8")


def _write_csv(path: Path, items: Sequence[Mapping[str, Any]]) -> None:
    output = StringIO(newline="")
    fields = tuple(items[0]) if items else ()
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for item in items:
        writer.writerow(
            {
                field: canonical_json(item[field])
                if isinstance(item[field], (list, dict))
                else item[field]
                for field in fields
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(output.getvalue(), encoding="utf-8")


def execute_bertscore(
    context: BertScoreContext,
    *,
    scorer_factory: Callable[[BertScoreConfig], Any] | None = None,
    offline: bool = False,
) -> dict[str, JSONValue]:
    preflight = bertscore_preflight(context)
    if scorer_factory is None and not preflight["execution_ready"]:
        raise BertScoreEvaluationError("BERTScore preflight is not execution-ready")
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if scorer_factory is None:
        from bert_score import BERTScorer  # type: ignore[import-not-found]

        def scorer_factory(config: BertScoreConfig) -> Any:
            return BERTScorer(
                model_type=config.model_type,
                num_layers=config.num_layers,
                batch_size=config.batch_size,
                nthreads=config.nthreads,
                all_layers=False,
                idf=config.idf,
                lang=config.language,
                rescale_with_baseline=config.rescale_with_baseline,
                use_fast_tokenizer=config.use_fast_tokenizer,
            )

    items, scorer_hashes = _score_inputs(context.inputs, context.config, scorer_factory)
    summary = _summary(items)
    environment: dict[str, JSONValue] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "bert_score": _package_version("bert-score"),
        "torch": _package_version("torch"),
        "transformers": _package_version("transformers"),
        "scorer_hashes": scorer_hashes,
        "offline": offline,
    }
    manifest_without_id: dict[str, JSONValue] = {
        "schema_version": 2,
        "metric": "bertscore_secondary_v2",
        "suite_id": context.suite_id,
        "question_set_id": context.question_set_id,
        "reference_set_id": context.reference_set_id,
        "baseline_plan_id": context.baseline_plan_id,
        "software_commit": context.software_commit,
        "config_id": context.config.config_id,
        "config": context.config.to_dict(),
        "benchmark_use": context.benchmark_use,
        "adaptation_allowed": context.adaptation_allowed,
        "environment": environment,
        "item_count": len(items),
        "reference_question_ids": sorted({value.question_id for value in context.inputs}),
        "input_terminal_sha256": [value.terminal_sha256 for value in context.inputs],
        "items_sha256": hashlib.sha256(canonical_json(items).encode("utf-8")).hexdigest(),
        "summary_sha256": hashlib.sha256(canonical_json(summary).encode("utf-8")).hexdigest(),
    }
    evaluation_id = hashlib.sha256(canonical_json(manifest_without_id).encode("utf-8")).hexdigest()
    manifest = {**manifest_without_id, "evaluation_id": evaluation_id}
    _write_json(context.output_root / "bertscore-items.json", items)
    _write_json(context.output_root / "bertscore-summary.json", summary)
    _write_json(context.output_root / "bertscore-manifest.json", manifest)
    _write_csv(context.output_root / "bertscore-items.csv", items)
    return {
        "schema_version": 2,
        "evaluation_id": evaluation_id,
        "output_root": str(context.output_root),
        "item_count": len(items),
        "primary": summary["primary"],
        "diagnostic_broad": summary["diagnostic_broad"],
        "scorer_hashes": scorer_hashes,
    }


def bertscore_status(output_root: str | Path) -> dict[str, JSONValue]:
    root = Path(output_root)
    required = (
        "bertscore-items.json",
        "bertscore-summary.json",
        "bertscore-manifest.json",
        "bertscore-items.csv",
    )
    present = {name: (root / name).is_file() for name in required}
    result: dict[str, JSONValue] = {
        "schema_version": 2,
        "output_root": str(root),
        "artifacts": present,
        "completed": False,
    }
    if not all(present.values()):
        return result
    try:
        manifest = _strict_object(root / "bertscore-manifest.json")
        summary = _strict_object(root / "bertscore-summary.json")
    except BertScoreEvaluationError:
        result["diagnostic_code"] = "invalid_bertscore_artifacts"
        return result
    primary = summary.get("primary")
    diagnostic = summary.get("diagnostic_broad")
    completed = bool(
        manifest.get("schema_version") == 2
        and manifest.get("metric") == "bertscore_secondary_v2"
        and manifest.get("adaptation_allowed") is False
        and manifest.get("item_count") == 20
        and isinstance(primary, Mapping)
        and primary.get("item_count") == 10
        and isinstance(diagnostic, Mapping)
        and diagnostic.get("item_count") == 10
        and summary.get("primary_scope") == "focused_dimension"
    )
    result.update(
        {
            "completed": completed,
            "evaluation_id": manifest.get("evaluation_id"),
            "item_count": manifest.get("item_count"),
            "metric": manifest.get("metric"),
            "diagnostic_code": None if completed else "legacy_or_incomplete_bertscore_v2",
        }
    )
    return result


__all__ = [
    "BertScoreConfig",
    "BertScoreContext",
    "BertScoreEvaluationError",
    "BertScoreInput",
    "ReferenceBundle",
    "DEFAULT_BASELINE_ROOT",
    "DEFAULT_CASES",
    "DEFAULT_CONFIG",
    "DEFAULT_OUTPUT_ROOT",
    "DEFAULT_QUESTIONS",
    "DEFAULT_REFERENCES",
    "bertscore_preflight",
    "bertscore_status",
    "build_bertscore_context",
    "candidate_from_result",
    "execute_bertscore",
    "extract_dimension_section",
    "load_reference_bundles",
    "normalize_candidate",
    "score_bertscore_inputs",
]
