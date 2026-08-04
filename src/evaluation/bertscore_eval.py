"""BERTScore evaluation for completed frozen benchmark-v2 terminal records.

This module is import-inert: importing it never loads a transformer model. The model is created
only by :func:`execute_bertscore` after the frozen baseline and configuration pass preflight.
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
from dataclasses import dataclass
from decimal import Decimal
from io import StringIO
from pathlib import Path
from typing import Any

from src.application.models import JSONValue, canonical_json
from src.evaluation.manifest import require_commit, require_sha256
from src.evaluation.runner import TerminalRecord

DEFAULT_BASELINE_ROOT = Path("data/evaluation/benchmark-v2-baseline")
DEFAULT_OUTPUT_ROOT = Path("data/evaluation/benchmark-v2-bertscore")
DEFAULT_CONFIG = Path("benchmark/bertscore_v1.json")
DEFAULT_CASES = Path("benchmark/cases_v2.json")
DEFAULT_QUESTIONS = Path("benchmark/questions_v2.json")

_SECTION_HEADINGS = {
    "Problem": "Research Problems",
    "Method": "Methods",
    "Dataset": "Datasets and Evaluation Settings",
    "Results": "Reported Results",
    "Limitations": "Limitations and Research Gaps",
}
_CITATION_RE = re.compile(
    r"\[(?:\s*\d+\s*(?:[,;]\s*\d+\s*)*|[^\]\n]{0,120}(?:19|20)\d{2}[^\]\n]{0,80})\]"
)
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^\)]+\)")
_MARKDOWN_DECORATION_RE = re.compile(r"(?:\*\*|__|`)")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCTUATION_SPACE_RE = re.compile(r"\s+([,.;:!?])")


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
    batch_size: int
    nthreads: int
    use_fast_tokenizer: bool
    candidate_normalization: str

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
        if self.schema_version != 1:
            raise BertScoreEvaluationError("BERTScore configuration schema is unsupported")
        if self.package != "bert-score" or self.package_version != "0.3.13":
            raise BertScoreEvaluationError("BERTScore package authority is unsupported")
        if not self.metric_version or not self.model_type or self.language != "en":
            raise BertScoreEvaluationError("BERTScore model configuration is invalid")
        for name in ("num_layers", "batch_size", "nthreads"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise BertScoreEvaluationError(f"{name} must be a positive integer")
        if self.candidate_normalization != "dimension-section-citations-stripped-v1":
            raise BertScoreEvaluationError("candidate normalization authority is unsupported")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
        }

    @property
    def config_id(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict()).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class BertScoreInput:
    item_id: str
    case_key: str
    source_mode: str
    dimension: str
    question_id: str
    candidate: str
    reference: str
    candidate_sha256: str
    reference_sha256: str
    terminal_sha256: str


@dataclass(frozen=True, slots=True)
class BertScoreContext:
    repository_root: Path
    baseline_root: Path
    output_root: Path
    config: BertScoreConfig
    suite_id: str
    question_set_id: str
    baseline_plan_id: str
    software_commit: str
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
    """Normalize one dimension section without changing its substantive words."""

    if not isinstance(text, str):
        raise TypeError("candidate text must be a string")
    value = _MARKDOWN_LINK_RE.sub(r"\1", text)
    value = _CITATION_RE.sub(" ", value)
    value = _MARKDOWN_DECORATION_RE.sub("", value)
    value = _WHITESPACE_RE.sub(" ", value).strip()
    return _PUNCTUATION_SPACE_RE.sub(r"\1", value)


def extract_dimension_section(review: str, dimension: str) -> str:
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
    candidate = normalize_candidate("\n".join(lines[start:end]))
    if not candidate:
        raise BertScoreEvaluationError(f"completed {dimension} section is empty")
    return candidate


def _question_registry(
    cases: Mapping[str, Any],
    questions: Mapping[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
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
    registry: dict[tuple[str, str], dict[str, Any]] = {}
    for case in case_values:
        if not isinstance(case, Mapping):
            raise BertScoreEvaluationError("frozen benchmark case is invalid")
        case_key = str(case["case_key"])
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
            registry[key] = question
    return registry


def build_bertscore_context(
    *,
    repository_root: str | Path,
    baseline_root: str | Path,
    output_root: str | Path,
    config_path: str | Path,
    cases_path: str | Path,
    questions_path: str | Path,
) -> BertScoreContext:
    root = Path(repository_root).resolve()
    baseline = Path(baseline_root).resolve()
    output = Path(output_root).resolve()
    config = BertScoreConfig.from_path(config_path)
    cases = _strict_object(Path(cases_path))
    questions = _strict_object(Path(questions_path))
    registry = _question_registry(cases, questions)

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
            raise BertScoreEvaluationError("baseline terminal inventory differs from the frozen plan")
        if plan_item_ids[logical_item] != terminal.item_id:
            raise BertScoreEvaluationError("baseline terminal item identity differs from its plan")
        observed_items.add(logical_item)
        if (
            terminal.selected_paper_ids != expected_paper_ids
            or terminal.expected_paper_ids != expected_paper_ids
        ):
            raise BertScoreEvaluationError("baseline terminal paper authority drift")
        question = registry.get((terminal.case_key, terminal.dimension))
        if question is None:
            raise BertScoreEvaluationError("terminal item has no frozen reference answer")
        reference = str(question["reference_answer"]).strip()
        reference_identity = {
            key: question[key]
            for key in (
                "question_id",
                "question",
                "reference_answer",
                "source_paper_ids",
            )
        }
        reference_sha256 = hashlib.sha256(
            canonical_json(reference_identity).encode("utf-8")
        ).hexdigest()
        if reference_sha256 != question["reference_sha256"]:
            raise BertScoreEvaluationError("reference answer hash drift")
        candidate = extract_dimension_section(terminal.literature_review, terminal.dimension)
        inputs.append(
            BertScoreInput(
                item_id=terminal.item_id,
                case_key=terminal.case_key,
                source_mode=terminal.source_mode,
                dimension=terminal.dimension,
                question_id=str(question["question_id"]),
                candidate=candidate,
                reference=reference,
                candidate_sha256=_sha256_text(candidate),
                reference_sha256=reference_sha256,
                terminal_sha256=hashlib.sha256(raw).hexdigest(),
            )
        )

    item_ids = [value.item_id for value in inputs]
    if len(set(item_ids)) != 20:
        raise BertScoreEvaluationError("frozen baseline contains duplicate item identities")
    if observed_items != expected_items:
        raise BertScoreEvaluationError("baseline terminal inventory is incomplete")
    return BertScoreContext(
        repository_root=root,
        baseline_root=baseline,
        output_root=output,
        config=config,
        suite_id=str(cases["suite_id"]),
        question_set_id=str(questions["question_set_id"]),
        baseline_plan_id=baseline_plan_id,
        software_commit=software_commit,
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
    return {
        "schema_version": 1,
        "suite_id": context.suite_id,
        "question_set_id": context.question_set_id,
        "baseline_plan_id": context.baseline_plan_id,
        "software_commit": context.software_commit,
        "config_id": context.config.config_id,
        "item_count": len(context.inputs),
        "reference_question_count": len(
            {value.question_id for value in context.inputs}
        ),
        "baseline_complete": len(context.inputs) == 20,
        "bert_score_installed": metric_ready,
        "bert_score_version": package_version,
        "package_version_matches": package_matches,
        "torch_installed": torch_ready,
        "transformers_installed": transformers_ready,
        "execution_ready": all(
            (metric_ready, package_matches, torch_ready, transformers_ready, len(context.inputs) == 20)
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


def _decimal(value: float) -> str:
    return format(Decimal(str(value)), ".8f")


def _mean(values: Sequence[float]) -> str:
    if not values:
        raise BertScoreEvaluationError("cannot aggregate an empty BERTScore group")
    return _decimal(sum(values) / len(values))


def _aggregate(items: Sequence[Mapping[str, Any]]) -> dict[str, JSONValue]:
    precision = [float(value["precision"]) for value in items]
    recall = [float(value["recall"]) for value in items]
    f1 = [float(value["f1"]) for value in items]
    return {
        "item_count": len(items),
        "precision_mean": _mean(precision),
        "recall_mean": _mean(recall),
        "f1_mean": _mean(f1),
        "f1_min": _decimal(min(f1)),
        "f1_max": _decimal(max(f1)),
    }


def _summary(items: Sequence[Mapping[str, Any]]) -> dict[str, JSONValue]:
    groups: dict[str, dict[str, list[Mapping[str, Any]]]] = {
        "by_dimension": defaultdict(list),
        "by_source_mode": defaultdict(list),
        "by_case": defaultdict(list),
    }
    for item in items:
        groups["by_dimension"][str(item["dimension"])].append(item)
        groups["by_source_mode"][str(item["source_mode"])].append(item)
        groups["by_case"][str(item["case_key"])].append(item)

    pair_deltas: list[float] = []
    pairs: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for item in items:
        pairs[(str(item["case_key"]), str(item["dimension"]))][
            str(item["source_mode"])
        ] = item
    for pair in pairs.values():
        fixed = pair.get("fixed_local")
        replay = pair.get("arxiv_replay")
        if fixed is not None and replay is not None:
            pair_deltas.append(abs(float(fixed["f1"]) - float(replay["f1"])))

    return {
        "schema_version": 1,
        "metric": "bertscore_secondary",
        "overall": _aggregate(items),
        **{
            group_name: {
                key: _aggregate(values)
                for key, values in sorted(group_values.items())
            }
            for group_name, group_values in groups.items()
        },
        "source_pair_f1_absolute_delta": {
            "pair_count": len(pair_deltas),
            "mean": _mean(pair_deltas) if pair_deltas else None,
            "max": _decimal(max(pair_deltas)) if pair_deltas else None,
        },
        "interpretation": (
            "Secondary semantic-similarity metric only; it does not establish citation support, "
            "grounding, numerical preservation, or factual correctness."
        ),
    }


def _write_json(path: Path, value: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(value) + "\n", encoding="utf-8")


def _write_csv(path: Path, items: Sequence[Mapping[str, Any]]) -> None:
    output = StringIO(newline="")
    fields = (
        "item_id",
        "case_key",
        "source_mode",
        "dimension",
        "question_id",
        "precision",
        "recall",
        "f1",
        "candidate_sha256",
        "reference_sha256",
        "terminal_sha256",
    )
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for item in items:
        writer.writerow({field: item[field] for field in fields})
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

    scorer = scorer_factory(context.config)
    precision_raw, recall_raw, f1_raw = scorer.score(
        [value.candidate for value in context.inputs],
        [value.reference for value in context.inputs],
    )
    precision = _float_values(precision_raw, len(context.inputs))
    recall = _float_values(recall_raw, len(context.inputs))
    f1 = _float_values(f1_raw, len(context.inputs))

    items: list[dict[str, JSONValue]] = []
    for value, p_score, r_score, f_score in zip(
        context.inputs, precision, recall, f1, strict=True
    ):
        items.append(
            {
                "schema_version": 1,
                "item_id": value.item_id,
                "case_key": value.case_key,
                "source_mode": value.source_mode,
                "dimension": value.dimension,
                "question_id": value.question_id,
                "candidate_sha256": value.candidate_sha256,
                "reference_sha256": value.reference_sha256,
                "terminal_sha256": value.terminal_sha256,
                "precision": _decimal(p_score),
                "recall": _decimal(r_score),
                "f1": _decimal(f_score),
            }
        )

    summary = _summary(items)
    scorer_hash = str(getattr(scorer, "hash", "unavailable"))
    environment: dict[str, JSONValue] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "bert_score": _package_version("bert-score"),
        "torch": _package_version("torch"),
        "transformers": _package_version("transformers"),
        "scorer_hash": scorer_hash,
        "offline": offline,
    }
    manifest_without_id: dict[str, JSONValue] = {
        "schema_version": 1,
        "metric": "bertscore_secondary",
        "suite_id": context.suite_id,
        "question_set_id": context.question_set_id,
        "baseline_plan_id": context.baseline_plan_id,
        "software_commit": context.software_commit,
        "config_id": context.config.config_id,
        "config": context.config.to_dict(),
        "environment": environment,
        "item_count": len(items),
        "reference_question_ids": sorted(
            {value.question_id for value in context.inputs}
        ),
        "input_terminal_sha256": [value.terminal_sha256 for value in context.inputs],
        "items_sha256": hashlib.sha256(canonical_json(items).encode("utf-8")).hexdigest(),
        "summary_sha256": hashlib.sha256(canonical_json(summary).encode("utf-8")).hexdigest(),
    }
    evaluation_id = hashlib.sha256(
        canonical_json(manifest_without_id).encode("utf-8")
    ).hexdigest()
    manifest = {**manifest_without_id, "evaluation_id": evaluation_id}

    _write_json(context.output_root / "bertscore-items.json", items)
    _write_json(context.output_root / "bertscore-summary.json", summary)
    _write_json(context.output_root / "bertscore-manifest.json", manifest)
    _write_csv(context.output_root / "bertscore-items.csv", items)
    return {
        "schema_version": 1,
        "evaluation_id": evaluation_id,
        "output_root": str(context.output_root),
        "item_count": len(items),
        "overall": summary["overall"],
        "scorer_hash": scorer_hash,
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
        "schema_version": 1,
        "output_root": str(root),
        "artifacts": present,
        "completed": all(present.values()),
    }
    if result["completed"]:
        manifest = _strict_object(root / "bertscore-manifest.json")
        result["evaluation_id"] = manifest.get("evaluation_id")
        result["item_count"] = manifest.get("item_count")
    return result


__all__ = [
    "BertScoreConfig",
    "BertScoreContext",
    "BertScoreEvaluationError",
    "DEFAULT_BASELINE_ROOT",
    "DEFAULT_CASES",
    "DEFAULT_CONFIG",
    "DEFAULT_OUTPUT_ROOT",
    "DEFAULT_QUESTIONS",
    "bertscore_preflight",
    "bertscore_status",
    "build_bertscore_context",
    "execute_bertscore",
    "extract_dimension_section",
    "normalize_candidate",
]
