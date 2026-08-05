"""Selected end-to-end ablation over the frozen benchmark-v2 support subset.

The selection is derived from the completed retrieval-only Task 5 result. Exactly
three configurations are evaluated: the product baseline, the strongest
non-baseline retrieval configuration, and one deliberately weak configuration.
Each configuration runs the five pre-output-frozen support questions, one per
canonical dimension, through retrieval, extraction, and synthesis.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from src.application.client_policy import EVALUATION_CLIENT_POLICY
from src.application.index_manifest import (
    IndexBuildConfig,
    IndexManifest,
    build_corpus_manifest,
)
from src.application.models import (
    GenerateReviewRequest,
    JSONValue,
    ReviewAnalysisPolicy,
    ReviewIndexPolicy,
    ReviewModelIdentity,
    ReviewPromptHashes,
    ReviewSourceMode,
    SelectedPaperIdentity,
    canonical_json,
    canonical_records_digest,
    identity_digest,
)
from src.evaluation.baseline import (
    BaselineReservationPolicy,
    provider_usage_evidence,
)
from src.evaluation.bertscore_eval import (
    BertScoreConfig,
    BertScoreInput,
    candidate_from_result,
    load_reference_bundles,
    score_bertscore_inputs,
)
from src.evaluation.corpus_readiness import validate_prepared_benchmark_corpus
from src.evaluation.manifest import require_sha256
from src.evaluation.records import PricingPolicy, UsageRecord
from src.evaluation.retrieval_ablation import (
    RetrievalAblationPlan,
    RetrievalConfiguration,
)
from src.evaluation.runner import ExecutionReceipt, load_accepted_suite

ACTIVE_REFERENCE_SCHEMA_VERSION = 1
DEFAULT_PRIVATE_ROOT = Path("data/evaluation/benchmark-v2")
DEFAULT_RETRIEVAL_ROOT = Path("data/evaluation/benchmark-v2-retrieval-ablation")
DEFAULT_OUTPUT_ROOT = Path("data/evaluation/benchmark-v2-end-to-end-ablation")
DEFAULT_PLAN = Path("benchmark/end_to_end_ablation_v2.json")
DEFAULT_RETRIEVAL_PLAN = Path("benchmark/retrieval_ablation_v2.json")
DEFAULT_CASES = Path("benchmark/cases_v2.json")
DEFAULT_QUESTIONS = Path("benchmark/questions_v2.json")
DEFAULT_BERTSCORE_CONFIG = Path("benchmark/bertscore_v2.json")
DEFAULT_BERTSCORE_REFERENCES = Path("benchmark/bertscore_references_v2.json")
_REQUIRED_RUNTIME_MODULES = ("anthropic", "faiss", "sentence_transformers", "tiktoken")
_END_TO_END_METRICS_V2 = (
    "completion_rate",
    "successful_outcome_rate",
    "degraded_outcome_rate",
    "citation_validation_rate",
    "contract_compliance_rate",
    "input_tokens",
    "output_tokens",
    "monetary_cost_usd",
    "elapsed_ms",
    "bertscore_raw_precision",
    "bertscore_raw_recall",
    "bertscore_raw_f1",
    "bertscore_rescaled_precision",
    "bertscore_rescaled_recall",
    "bertscore_rescaled_f1",
    "paper_citation_coverage",
    "coverage_adjusted_raw_f1",
    "coverage_adjusted_rescaled_f1",
)


class EndToEndAblationError(ValueError):
    """Stable failure at the selected end-to-end ablation boundary."""


@dataclass(frozen=True, slots=True)
class EndToEndAblationPlan:
    schema_version: int
    plan_id: str
    protocol_version: str
    retrieval_plan_id: str
    question_set_id: str
    paper_set_id: str
    bertscore_config_id: str
    bertscore_reference_set_id: str
    support_subset_question_ids: tuple[str, ...]
    source_mode: str
    baseline_configuration: str
    selected_configuration_count: int
    selection_metric_order: tuple[str, ...]
    search_k: int
    max_logical_calls_per_item: int
    max_transport_attempts_per_item: int
    metrics: tuple[str, ...]

    @classmethod
    def from_path(cls, path: str | Path) -> "EndToEndAblationPlan":
        try:
            value = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EndToEndAblationError("end-to-end ablation plan is unavailable") from exc
        expected = set(cls.__dataclass_fields__)
        if not isinstance(value, dict) or set(value) != expected:
            raise EndToEndAblationError("end-to-end ablation plan fields are invalid")
        plan = cls(
            **{
                **value,
                "support_subset_question_ids": tuple(value["support_subset_question_ids"]),
                "selection_metric_order": tuple(value["selection_metric_order"]),
                "metrics": tuple(value["metrics"]),
            }
        )
        plan.validate()
        return plan

    def identity_fields(self) -> dict[str, JSONValue]:
        value = self.to_dict()
        value.pop("plan_id")
        return {
            "identity_type": "end_to_end_ablation_plan",
            "identity_version": 1,
            **value,
        }

    def validate(self) -> None:
        if self.schema_version != 2 or self.protocol_version != "end-to-end-ablation-v2":
            raise EndToEndAblationError("end-to-end ablation protocol is unsupported")
        if self.plan_id != identity_digest(self.identity_fields()):
            raise EndToEndAblationError("end-to-end ablation plan identity mismatch")
        if self.source_mode != "fixed_local" or self.selected_configuration_count != 3:
            raise EndToEndAblationError("end-to-end ablation selection policy is invalid")
        if len(self.support_subset_question_ids) != 5:
            raise EndToEndAblationError("end-to-end support subset must contain five questions")
        if len(set(self.support_subset_question_ids)) != 5:
            raise EndToEndAblationError("end-to-end support subset contains duplicates")
        if self.search_k != 50:
            raise EndToEndAblationError("end-to-end search_k differs from the product policy")
        if self.max_logical_calls_per_item != 7 or self.max_transport_attempts_per_item != 7:
            raise EndToEndAblationError("end-to-end reservation policy is unsupported")
        if self.metrics != _END_TO_END_METRICS_V2:
            raise EndToEndAblationError("end-to-end metric authority is unsupported")
        require_sha256(self.bertscore_config_id, "bertscore_config_id")
        require_sha256(self.bertscore_reference_set_id, "bertscore_reference_set_id")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "plan_id": self.plan_id,
            "protocol_version": self.protocol_version,
            "retrieval_plan_id": self.retrieval_plan_id,
            "question_set_id": self.question_set_id,
            "paper_set_id": self.paper_set_id,
            "bertscore_config_id": self.bertscore_config_id,
            "bertscore_reference_set_id": self.bertscore_reference_set_id,
            "support_subset_question_ids": list(self.support_subset_question_ids),
            "source_mode": self.source_mode,
            "baseline_configuration": self.baseline_configuration,
            "selected_configuration_count": self.selected_configuration_count,
            "selection_metric_order": list(self.selection_metric_order),
            "search_k": self.search_k,
            "max_logical_calls_per_item": self.max_logical_calls_per_item,
            "max_transport_attempts_per_item": self.max_transport_attempts_per_item,
            "metrics": list(self.metrics),
        }


@dataclass(frozen=True, slots=True)
class SelectedConfiguration:
    role: str
    configuration: RetrievalConfiguration
    retrieval_metrics: dict[str, float]

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "role": self.role,
            "config_key": self.configuration.key,
            "config_id": self.configuration.config_id,
            "materialization_id": self.configuration.materialization_id,
            "configuration": self.configuration.to_dict(),
            "retrieval_metrics": {
                key: format(Decimal(str(value)), ".8f")
                for key, value in sorted(self.retrieval_metrics.items())
            },
        }


@dataclass(frozen=True, slots=True)
class EndToEndAblationContext:
    repository_root: Path
    private_root: Path
    retrieval_root: Path
    output_root: Path
    software_commit: str
    plan: EndToEndAblationPlan
    retrieval_plan: RetrievalAblationPlan
    pricing_policy: PricingPolicy
    prepared: Any
    questions_path: Path
    questions: tuple[dict[str, Any], ...]
    selected: tuple[SelectedConfiguration, ...]

    @property
    def item_count(self) -> int:
        return len(self.questions) * len(self.selected)


def _strict_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EndToEndAblationError(f"invalid evaluation artifact: {path.name}") from exc
    if not isinstance(value, dict):
        raise EndToEndAblationError(f"evaluation artifact is not an object: {path.name}")
    return value


def _current_commit(root: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD^{commit}"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _atomic_json(path: Path, value: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(canonical_json(value) + "\n", encoding="utf-8")
    temporary.replace(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _score_tuple(summary: Mapping[str, Any], order: Sequence[str]) -> tuple[float, ...]:
    overall = summary.get("overall")
    if not isinstance(overall, Mapping):
        raise EndToEndAblationError("retrieval summary metrics are unavailable")
    try:
        return tuple(float(overall[name]) for name in order)
    except (KeyError, TypeError, ValueError) as exc:
        raise EndToEndAblationError("retrieval summary metric is invalid") from exc


def _select_configurations(
    *,
    plan: EndToEndAblationPlan,
    retrieval_plan: RetrievalAblationPlan,
    retrieval_summary: Mapping[str, Any],
) -> tuple[SelectedConfiguration, ...]:
    raw = retrieval_summary.get("configurations")
    if not isinstance(raw, list):
        raise EndToEndAblationError("retrieval ablation summary is incomplete")
    summary_by_key = {
        str(item.get("config_key")): item for item in raw if isinstance(item, Mapping)
    }
    config_by_key = {item.key: item for item in retrieval_plan.configurations}
    if set(summary_by_key) != set(config_by_key):
        raise EndToEndAblationError("retrieval configurations differ from the frozen plan")
    baseline_key = plan.baseline_configuration
    if baseline_key not in summary_by_key:
        raise EndToEndAblationError("retrieval baseline is unavailable")
    candidates = [key for key in sorted(config_by_key) if key != baseline_key]
    ranked = sorted(
        candidates,
        key=lambda key: (
            tuple(
                -value for value in _score_tuple(summary_by_key[key], plan.selection_metric_order)
            ),
            key,
        ),
    )
    best_key = ranked[0]
    weak_candidates = [key for key in candidates if key != best_key]
    weak_key = sorted(
        weak_candidates,
        key=lambda key: (_score_tuple(summary_by_key[key], plan.selection_metric_order), key),
    )[0]
    roles = (("baseline", baseline_key), ("best_retrieval", best_key), ("weak_retrieval", weak_key))
    selected: list[SelectedConfiguration] = []
    for role, key in roles:
        overall = summary_by_key[key]["overall"]
        selected.append(
            SelectedConfiguration(
                role=role,
                configuration=config_by_key[key],
                retrieval_metrics={
                    name: float(overall[name]) for name in plan.selection_metric_order
                },
            )
        )
    return tuple(selected)


def build_end_to_end_ablation_context(
    *,
    repository_root: str | Path,
    private_root: str | Path,
    retrieval_root: str | Path,
    output_root: str | Path,
    plan_path: str | Path,
    retrieval_plan_path: str | Path,
    cases_path: str | Path,
    questions_path: str | Path,
    pricing_policy: PricingPolicy,
) -> EndToEndAblationContext:
    root = Path(repository_root).resolve()
    private = Path(private_root).resolve()
    retrieval = Path(retrieval_root).resolve()
    output = Path(output_root).resolve()
    plan = EndToEndAblationPlan.from_path(plan_path)
    retrieval_plan = RetrievalAblationPlan.from_path(retrieval_plan_path)
    if plan.retrieval_plan_id != retrieval_plan.plan_id:
        raise EndToEndAblationError("Task 6 is bound to another retrieval ablation plan")
    suite = load_accepted_suite(cases_path, questions_path)
    if plan.question_set_id != suite.question_set.question_set_id:
        raise EndToEndAblationError("Task 6 question authority differs from benchmark v2")
    if plan.paper_set_id != str(suite.value["corpus_authority"]["paper_set_id"]):
        raise EndToEndAblationError("Task 6 paper authority differs from benchmark v2")
    prepared = validate_prepared_benchmark_corpus(suite=suite, private_root=private)
    retrieval_manifest = _strict_object(retrieval / "retrieval-ablation-manifest.json")
    retrieval_summary = _strict_object(retrieval / "retrieval-ablation-summary.json")
    if (
        retrieval_manifest.get("completed") is not True
        or retrieval_manifest.get("item_count") != 80
    ):
        raise EndToEndAblationError("Task 5 retrieval ablation is not complete")
    if retrieval_manifest.get("plan_id") != retrieval_plan.plan_id:
        raise EndToEndAblationError("Task 5 output belongs to another retrieval plan")
    if retrieval_manifest.get("local_readiness_id") != prepared.receipt["readiness_id"]:
        raise EndToEndAblationError("Task 5 output belongs to another Task 1 materialization")
    selected = _select_configurations(
        plan=plan,
        retrieval_plan=retrieval_plan,
        retrieval_summary=retrieval_summary,
    )
    questions_value = _strict_object(Path(questions_path))
    registry = {
        str(item["question_id"]): dict(item)
        for item in questions_value.get("questions", [])
        if isinstance(item, Mapping)
    }
    questions = tuple(registry[item_id] for item_id in plan.support_subset_question_ids)
    if tuple(str(item["dimension"]) for item in questions) != (
        "Problem",
        "Method",
        "Dataset",
        "Results",
        "Limitations",
    ):
        raise EndToEndAblationError("Task 6 support subset does not cover canonical dimensions")
    for item in selected:
        material_root = (
            retrieval / "private-materializations" / item.configuration.materialization_id
        )
        required = ("chunks.json", "metadata.json", "index.faiss", "manifest.json")
        if not all((material_root / name).is_file() for name in required):
            raise EndToEndAblationError(
                f"Task 5 materialization is unavailable for {item.configuration.key}"
            )
    return EndToEndAblationContext(
        repository_root=root,
        private_root=private,
        retrieval_root=retrieval,
        output_root=output,
        software_commit=_current_commit(root),
        plan=plan,
        retrieval_plan=retrieval_plan,
        pricing_policy=pricing_policy,
        prepared=prepared,
        questions_path=Path(questions_path).resolve(),
        questions=questions,
        selected=selected,
    )


def end_to_end_ablation_preflight(context: EndToEndAblationContext) -> dict[str, JSONValue]:
    dependencies = {
        name: importlib.util.find_spec(name) is not None for name in _REQUIRED_RUNTIME_MODULES
    }
    api_key_ready = bool(os.getenv("ANTHROPIC_API_KEY", "").strip())
    return {
        "schema_version": 1,
        "software_commit": context.software_commit,
        "plan_id": context.plan.plan_id,
        "retrieval_plan_id": context.retrieval_plan.plan_id,
        "local_readiness_id": context.prepared.receipt["readiness_id"],
        "question_count": len(context.questions),
        "configuration_count": len(context.selected),
        "item_count": context.item_count,
        "maximum_logical_provider_calls": (
            context.item_count * context.plan.max_logical_calls_per_item
        ),
        "selected_configurations": [item.to_dict() for item in context.selected],
        "dependencies": dependencies,
        "api_key_configured": api_key_ready,
        "execution_ready": all(dependencies.values()) and api_key_ready,
    }


def _materialization_source(
    context: EndToEndAblationContext,
    config: RetrievalConfiguration,
) -> Path:
    return context.retrieval_root / "private-materializations" / config.materialization_id


def _workspace_root(context: EndToEndAblationContext, config: RetrievalConfiguration) -> Path:
    return context.output_root / "private-workspaces" / config.key


def _prepare_workspace(
    context: EndToEndAblationContext,
    config: RetrievalConfiguration,
) -> dict[str, Any]:
    from src.application.index_service import GENERATIONS_DIRECTORY

    target = _workspace_root(context, config)
    marker = target / "workspace.json"
    if marker.is_file():
        value = _strict_object(marker)
        expected = {
            "schema_version": 1,
            "plan_id": context.plan.plan_id,
            "local_readiness_id": context.prepared.receipt["readiness_id"],
            "config_key": config.key,
            "config_id": config.config_id,
            "materialization_id": config.materialization_id,
        }
        if any(value.get(key) != observed for key, observed in expected.items()):
            raise EndToEndAblationError("cached Task 6 workspace authority drift")
        required = (
            target / "corpus" / "manifest.json",
            target / "corpus" / "chunks.json",
            target / "index" / "active.json",
        )
        if not all(path.is_file() for path in required):
            raise EndToEndAblationError("cached Task 6 workspace is incomplete")
        return value
    source = _materialization_source(context, config)
    chunks = json.loads((source / "chunks.json").read_text(encoding="utf-8"))
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    if (
        not isinstance(chunks, list)
        or not isinstance(metadata, list)
        or len(chunks) != len(metadata)
    ):
        raise EndToEndAblationError("Task 5 materialization payload is invalid")
    base = context.prepared.corpus_manifest
    chunking = {
        "implementation_version": "chunker-v1",
        "tokenizer_id": "cl100k_base",
        "chunk_size": config.chunk_size,
        "overlap": config.overlap,
    }
    corpus = build_corpus_manifest(
        name=f"StructLitRAG Task 6 {config.key}",
        created_at=base.created_at,
        papers=[dict(item) for item in base.papers],
        parser=dict(base.parser),
        chunking=chunking,
        chunks=[dict(item) for item in chunks],
        redistribution_policy=str(base.extensions.get("redistribution_policy", "local-only")),
    )
    config_value = IndexBuildConfig(
        provider=config.embedding.provider,
        model=config.embedding.model,
        revision=config.embedding.revision,
        dimension=config.embedding.dimension,
        normalized=config.embedding.normalized,
        index_type="IndexFlatIP",
        metadata_schema_version=1,
    )
    index_manifest = IndexManifest.create(
        corpus=corpus,
        config=config_value,
        created_at=base.created_at,
        chunk_count=len(chunks),
        metadata_digest=canonical_records_digest([dict(item) for item in metadata], "chunk_id"),
        index_sha256=_sha256_file(source / "index.faiss"),
        metadata_sha256=_sha256_file(source / "metadata.json"),
        extensions={
            "end_to_end_ablation_plan_id": context.plan.plan_id,
            "retrieval_materialization_id": config.materialization_id,
        },
    )
    generation = f"{index_manifest.index_id[:16]}-e2e-{config.key}"
    staging = target.with_name(f".{target.name}.staging")
    if staging.exists():
        shutil.rmtree(staging)
    generation_root = staging / "index" / GENERATIONS_DIRECTORY / generation
    generation_root.mkdir(parents=True, exist_ok=True)
    (staging / "corpus").mkdir(parents=True, exist_ok=True)
    (staging / "corpus" / "manifest.json").write_text(corpus.to_json() + "\n", encoding="utf-8")
    (staging / "corpus" / "chunks.json").write_text(canonical_json(chunks) + "\n", encoding="utf-8")
    shutil.copyfile(source / "index.faiss", generation_root / "index.faiss")
    shutil.copyfile(source / "metadata.json", generation_root / "metadata.json")
    (generation_root / "manifest.json").write_text(
        index_manifest.to_json() + "\n", encoding="utf-8"
    )
    active = {
        "schema_version": ACTIVE_REFERENCE_SCHEMA_VERSION,
        "generation": generation,
        "index_id": index_manifest.index_id,
    }
    (staging / "index" / "active.json").write_text(canonical_json(active) + "\n", encoding="utf-8")
    workspace = {
        "schema_version": 1,
        "plan_id": context.plan.plan_id,
        "local_readiness_id": context.prepared.receipt["readiness_id"],
        "config_key": config.key,
        "config_id": config.config_id,
        "materialization_id": config.materialization_id,
        "corpus_id": corpus.corpus_id,
        "index_id": index_manifest.index_id,
        "generation": generation,
        "chunk_count": len(chunks),
        "corpus_manifest": corpus.to_dict(),
    }
    (staging / "workspace.json").write_text(canonical_json(workspace) + "\n", encoding="utf-8")
    if target.exists():
        shutil.rmtree(target)
    staging.replace(target)
    return workspace


@dataclass(slots=True)
class _WorkspaceAdapter:
    source_mode: ReviewSourceMode
    root: Path
    selected_papers: tuple[SelectedPaperIdentity, ...]

    def prepare(self, request: GenerateReviewRequest) -> Any:
        from src.application.models import CorpusManifest
        from src.application.review_generation import PreparedReviewSource

        if request.source_mode is not self.source_mode:
            raise EndToEndAblationError("Task 6 source adapter mode mismatch")
        if request.selected_papers != self.selected_papers:
            raise EndToEndAblationError("Task 6 selected paper authority mismatch")
        corpus = CorpusManifest.from_json(
            (self.root / "corpus" / "manifest.json").read_text(encoding="utf-8")
        )
        chunks = json.loads((self.root / "corpus" / "chunks.json").read_text(encoding="utf-8"))
        return PreparedReviewSource(
            source_mode=self.source_mode,
            selected_papers=self.selected_papers,
            corpus_manifest=corpus,
            chunks=tuple(dict(item) for item in chunks),
            chunks_path=self.root / "corpus" / "chunks.json",
            index_root=self.root / "index",
            index_created_at=corpus.created_at,
        )


def _policy_contracts() -> tuple[dict[str, str], dict[str, dict[str, str]], dict[str, str]]:
    import unicodedata

    from src.synthesis.synthesizer import (
        HAIKU_EXTRACTION_PROMPT_TEMPLATE,
        HAIKU_MODEL,
        REPAIR_PROMPT_TEMPLATE,
        SONNET_MODEL,
        SYNTHESIS_PROMPT_TEMPLATE,
        SYSTEM_PROMPT,
    )

    def digest(value: str) -> str:
        return hashlib.sha256(unicodedata.normalize("NFC", value).encode("utf-8")).hexdigest()

    return (
        {
            "retrieval": "dimension-retrieval-v1",
            "extraction": "haiku-extraction-v1",
            "synthesis": "sonnet-synthesis-v1",
        },
        {
            "extraction": {"id": HAIKU_MODEL, "revision": HAIKU_MODEL},
            "synthesis": {"id": SONNET_MODEL, "revision": SONNET_MODEL},
            "repair": {"id": SONNET_MODEL, "revision": SONNET_MODEL},
        },
        {
            "extraction": digest(HAIKU_EXTRACTION_PROMPT_TEMPLATE),
            "synthesis": digest(f"{SYSTEM_PROMPT}\n{SYNTHESIS_PROMPT_TEMPLATE}"),
            "repair": digest(f"{SYSTEM_PROMPT}\n{REPAIR_PROMPT_TEMPLATE}"),
        },
    )


def _request(
    context: EndToEndAblationContext,
    selected: SelectedConfiguration,
    question: Mapping[str, Any],
) -> GenerateReviewRequest:
    policy_versions, models, prompt_hashes = _policy_contracts()
    config = selected.configuration
    papers = tuple(
        SelectedPaperIdentity.create(
            paper_id=str(value["paper_id"]),
            source_version=str(value["source_version"]),
        )
        for value in context.prepared.corpus_manifest.papers
    )
    return GenerateReviewRequest.create(
        source_mode="fixed_local",
        topic=str(question["topic"]),
        selected_papers=papers,
        dimensions=(str(question["dimension"]),),
        index_policy=ReviewIndexPolicy.create(
            provider=config.embedding.provider,
            model=config.embedding.model,
            revision=config.embedding.revision,
            dimension=config.embedding.dimension,
            normalized=config.embedding.normalized,
            index_type="IndexFlatIP",
            metadata_schema_version=1,
        ),
        analysis_policy=ReviewAnalysisPolicy.create(
            software_commit=context.software_commit,
            top_k=config.top_k,
            search_k=context.plan.search_k,
            retrieval_policy_version=policy_versions["retrieval"],
            extraction_policy_version=policy_versions["extraction"],
            synthesis_policy_version=policy_versions["synthesis"],
            client_policy_id=EVALUATION_CLIENT_POLICY.policy_id,
            haiku_model=ReviewModelIdentity(**models["extraction"]),
            sonnet_model=ReviewModelIdentity(**models["synthesis"]),
            prompt_hashes=ReviewPromptHashes(**prompt_hashes),
        ),
    )


def _item_id(
    context: EndToEndAblationContext,
    selected: SelectedConfiguration,
    question: Mapping[str, Any],
) -> str:
    return identity_digest(
        {
            "identity_type": "end_to_end_ablation_item",
            "identity_version": 1,
            "plan_id": context.plan.plan_id,
            "software_commit": context.software_commit,
            "config_id": selected.configuration.config_id,
            "question_id": str(question["question_id"]),
        }
    )


def _paths(context: EndToEndAblationContext, item_id: str) -> dict[str, Path]:
    root = context.output_root / "items"
    return {
        "reservation": root / f"reservation-{item_id}.json",
        "receipt": root / f"receipt-{item_id}.json",
        "terminal": root / f"terminal-{item_id}.json",
        "failure": root / f"failure-{item_id}.json",
    }


def _terminal_from_receipt(
    *,
    context: EndToEndAblationContext,
    selected: SelectedConfiguration,
    question: Mapping[str, Any],
    receipt: ExecutionReceipt,
) -> dict[str, JSONValue]:
    result = receipt.result
    if result is None:
        raise EndToEndAblationError("Task 6 operational receipt is missing its result")
    outcome = result.dimension_outcomes[0]
    status = "completed"
    if receipt.usage.status == "not_executed":
        status = "failed"
    elif receipt.usage.status == "unavailable":
        status = "usage_unavailable"
    candidate, _observed_papers = candidate_from_result(
        result,
        str(question["dimension"]),
        tuple(paper.paper_id for paper in result.request.selected_papers),
    )
    run = result.analysis_runs[0] if result.analysis_runs else None
    synthesis = run.sprint2_result if run is not None else {}
    citation = synthesis.get("citation_validation", {}) if isinstance(synthesis, Mapping) else {}
    return {
        "schema_version": 1,
        "item_id": _item_id(context, selected, question),
        "plan_id": context.plan.plan_id,
        "software_commit": context.software_commit,
        "config_role": selected.role,
        "config_key": selected.configuration.key,
        "config_id": selected.configuration.config_id,
        "question_id": str(question["question_id"]),
        "dimension": str(question["dimension"]),
        "status": status,
        "outcome": outcome.status.value,
        "diagnostic_code": receipt.diagnostic_code,
        "result_id": result.result_id,
        "candidate_sha256": hashlib.sha256(candidate.encode("utf-8")).hexdigest(),
        "reference_sha256": str(question["reference_sha256"]),
        "contract_compliant": (
            bool(synthesis.get("contract_compliant", False))
            if isinstance(synthesis, Mapping)
            else False
        ),
        "citations_validated": (
            citation.get("status") == "validated" if isinstance(citation, Mapping) else False
        ),
        "usage": receipt.usage.to_dict(),
    }


def _summarize(terminals: Sequence[Mapping[str, Any]]) -> dict[str, JSONValue]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for terminal in terminals:
        grouped[str(terminal["config_key"])].append(terminal)
    configs: list[dict[str, JSONValue]] = []
    for key, values in sorted(grouped.items()):
        completed = [item for item in values if item["status"] == "completed"]
        costs = [
            Decimal(str(item["usage"]["monetary_cost"]))
            for item in completed
            if item["usage"].get("monetary_cost") is not None
        ]
        configs.append(
            {
                "config_key": key,
                "item_count": len(values),
                "completed_count": len(completed),
                "completion_rate": format(Decimal(len(completed)) / Decimal(len(values)), ".8f"),
                "successful_outcome_rate": format(
                    Decimal(sum(item["outcome"] == "success" for item in completed))
                    / Decimal(len(values)),
                    ".8f",
                ),
                "degraded_outcome_rate": format(
                    Decimal(sum(item["outcome"] == "degraded" for item in completed))
                    / Decimal(len(values)),
                    ".8f",
                ),
                "citation_validation_rate": format(
                    Decimal(sum(bool(item["citations_validated"]) for item in completed))
                    / Decimal(len(values)),
                    ".8f",
                ),
                "contract_compliance_rate": format(
                    Decimal(sum(bool(item["contract_compliant"]) for item in completed))
                    / Decimal(len(values)),
                    ".8f",
                ),
                "input_tokens": sum(
                    int(item["usage"].get("input_tokens") or 0) for item in completed
                ),
                "output_tokens": sum(
                    int(item["usage"].get("output_tokens") or 0) for item in completed
                ),
                "elapsed_ms": sum(int(item["usage"].get("elapsed_ms") or 0) for item in completed),
                "monetary_cost_usd": format(sum(costs, Decimal("0")), "f"),
            }
        )
    completed = len(terminals) == 15 and all(item["status"] == "completed" for item in terminals)
    plan_ids = {str(item["plan_id"]) for item in terminals if isinstance(item.get("plan_id"), str)}
    return {
        "schema_version": 1,
        "plan_id": next(iter(plan_ids)) if len(plan_ids) == 1 else None,
        "item_count": len(terminals),
        "configuration_count": len(grouped),
        "generation_completed": completed,
        "configurations": configs,
    }


def execute_end_to_end_ablation(
    context: EndToEndAblationContext,
    *,
    authorized: bool,
) -> dict[str, JSONValue]:
    if not authorized:
        raise PermissionError("Task 6 provider execution requires explicit authorization")
    preflight = end_to_end_ablation_preflight(context)
    if not preflight["execution_ready"]:
        raise EndToEndAblationError("Task 6 preflight is not execution-ready")
    from src.application.review_generation import ReviewGenerationService

    context.output_root.mkdir(parents=True, exist_ok=True)
    _atomic_json(context.output_root / "end-to-end-plan.json", context.plan.to_dict())
    _atomic_json(
        context.output_root / "end-to-end-selection.json",
        {
            "schema_version": 1,
            "plan_id": context.plan.plan_id,
            "software_commit": context.software_commit,
            "selected_configurations": [item.to_dict() for item in context.selected],
        },
    )
    reservation = BaselineReservationPolicy().reservation(context.pricing_policy)
    terminals: list[dict[str, Any]] = []
    stop_remaining = False
    for selected in context.selected:
        _prepare_workspace(context, selected.configuration)
        root = _workspace_root(context, selected.configuration)
        papers = tuple(
            SelectedPaperIdentity.create(
                paper_id=str(value["paper_id"]),
                source_version=str(value["source_version"]),
            )
            for value in context.prepared.corpus_manifest.papers
        )
        adapters = {
            ReviewSourceMode.FIXED_LOCAL: _WorkspaceAdapter(
                ReviewSourceMode.FIXED_LOCAL, root, papers
            ),
            ReviewSourceMode.ARXIV: _WorkspaceAdapter(ReviewSourceMode.ARXIV, root, papers),
        }
        service = ReviewGenerationService(adapters)
        for question in context.questions:
            item_id = _item_id(context, selected, question)
            paths = _paths(context, item_id)
            if paths["terminal"].is_file():
                terminal = _strict_object(paths["terminal"])
                terminals.append(terminal)
                if terminal.get("status") != "completed":
                    stop_remaining = True
                continue
            if stop_remaining:
                terminal = {
                    "schema_version": 1,
                    "item_id": item_id,
                    "plan_id": context.plan.plan_id,
                    "software_commit": context.software_commit,
                    "config_role": selected.role,
                    "config_key": selected.configuration.key,
                    "config_id": selected.configuration.config_id,
                    "question_id": str(question["question_id"]),
                    "dimension": str(question["dimension"]),
                    "status": "not_executed",
                    "outcome": "not_executed",
                    "diagnostic_code": "prior_stop_boundary",
                    "result_id": None,
                    "candidate_sha256": None,
                    "reference_sha256": str(question["reference_sha256"]),
                    "contract_compliant": False,
                    "citations_validated": False,
                    "usage": UsageRecord.not_executed().to_dict(),
                }
                _atomic_json(paths["terminal"], terminal)
                terminals.append(terminal)
                continue
            if paths["receipt"].is_file():
                receipt = ExecutionReceipt.from_json(paths["receipt"].read_bytes())
                terminal = _terminal_from_receipt(
                    context=context,
                    selected=selected,
                    question=question,
                    receipt=receipt,
                )
                _atomic_json(paths["terminal"], terminal)
                terminals.append(terminal)
                if terminal["status"] != "completed":
                    stop_remaining = True
                continue
            if paths["reservation"].is_file():
                terminal = {
                    "schema_version": 1,
                    "item_id": item_id,
                    "plan_id": context.plan.plan_id,
                    "software_commit": context.software_commit,
                    "config_role": selected.role,
                    "config_key": selected.configuration.key,
                    "config_id": selected.configuration.config_id,
                    "question_id": str(question["question_id"]),
                    "dimension": str(question["dimension"]),
                    "status": "stopped_unknown_execution",
                    "outcome": "unknown",
                    "diagnostic_code": "reservation_without_retained_result",
                    "result_id": None,
                    "candidate_sha256": None,
                    "reference_sha256": str(question["reference_sha256"]),
                    "contract_compliant": False,
                    "citations_validated": False,
                    "usage": UsageRecord.unavailable(
                        logical_provider_calls=reservation.logical_calls,
                        transport_attempts=reservation.transport_attempts,
                    ).to_dict(),
                }
                _atomic_json(paths["terminal"], terminal)
                terminals.append(terminal)
                stop_remaining = True
                continue
            _atomic_json(
                paths["reservation"],
                {
                    "schema_version": 1,
                    "item_id": item_id,
                    "plan_id": context.plan.plan_id,
                    "reservation": reservation.to_dict(),
                },
            )
            request = _request(context, selected, question)
            try:
                result = service.generate(request, client_policy=EVALUATION_CLIENT_POLICY)
                usage, diagnostic_code = provider_usage_evidence(result, context.pricing_policy)
                receipt = ExecutionReceipt(
                    result=result,
                    fixture=None,
                    usage=usage,
                    diagnostic_code=diagnostic_code,
                )
                paths["receipt"].parent.mkdir(parents=True, exist_ok=True)
                paths["receipt"].write_bytes(receipt.canonical_bytes())
            except Exception as exc:
                _atomic_json(
                    paths["failure"],
                    {
                        "schema_version": 1,
                        "item_id": item_id,
                        "exception_type": type(exc).__name__,
                        "safe_message": type(exc).__name__,
                    },
                )
                terminal = {
                    "schema_version": 1,
                    "item_id": item_id,
                    "plan_id": context.plan.plan_id,
                    "software_commit": context.software_commit,
                    "config_role": selected.role,
                    "config_key": selected.configuration.key,
                    "config_id": selected.configuration.config_id,
                    "question_id": str(question["question_id"]),
                    "dimension": str(question["dimension"]),
                    "status": "stopped_unknown_execution",
                    "outcome": "failed",
                    "diagnostic_code": "execution_failed_before_retained_receipt",
                    "result_id": None,
                    "candidate_sha256": None,
                    "reference_sha256": str(question["reference_sha256"]),
                    "contract_compliant": False,
                    "citations_validated": False,
                    "usage": UsageRecord.unavailable(
                        logical_provider_calls=reservation.logical_calls,
                        transport_attempts=reservation.transport_attempts,
                    ).to_dict(),
                }
            else:
                terminal = _terminal_from_receipt(
                    context=context,
                    selected=selected,
                    question=question,
                    receipt=receipt,
                )
            _atomic_json(paths["terminal"], terminal)
            terminals.append(terminal)
            if terminal["status"] != "completed":
                stop_remaining = True
    summary = _summarize(terminals)
    summary["plan_id"] = context.plan.plan_id
    summary["software_commit"] = context.software_commit
    _atomic_json(context.output_root / "end-to-end-summary.json", summary)
    return summary


def end_to_end_ablation_status(output_root: str | Path) -> dict[str, JSONValue]:
    root = Path(output_root)
    terminals = [_strict_object(path) for path in sorted((root / "items").glob("terminal-*.json"))]
    summary = _summarize(terminals)
    summary["output_root"] = str(root)
    score_path = root / "end-to-end-bertscore-summary.json"
    score_completed = False
    score_diagnostic_code: str | None = None
    if score_path.is_file():
        try:
            score = _strict_object(score_path)
            score_completed = (
                score.get("schema_version") == 2
                and score.get("metric") == "bertscore_secondary_v2"
                and score.get("adaptation_allowed") is False
                and score.get("item_count") == 15
                and score.get("plan_id") == summary.get("plan_id")
                and isinstance(score.get("config_id"), str)
                and isinstance(score.get("reference_set_id"), str)
            )
            if not score_completed:
                score_diagnostic_code = "legacy_or_incompatible_bertscore_summary"
        except (EndToEndAblationError, OSError, UnicodeDecodeError, json.JSONDecodeError):
            score_diagnostic_code = "invalid_bertscore_summary"
    summary["bertscore_completed"] = score_completed
    summary["bertscore_diagnostic_code"] = score_diagnostic_code
    return summary


def diagnose_end_to_end_ablation(output_root: str | Path) -> dict[str, JSONValue]:
    root = Path(output_root)
    terminals = [_strict_object(path) for path in sorted((root / "items").glob("terminal-*.json"))]
    first = next((item for item in terminals if item.get("status") != "completed"), None)
    return {
        "schema_version": 1,
        "output_root": str(root),
        "terminal_count": len(terminals),
        "completed_count": sum(item.get("status") == "completed" for item in terminals),
        "first_blocking_item": first,
        "recoverable_without_completed_item_replay": not any(
            item.get("status") == "completed" for item in terminals
        ),
    }


def recover_end_to_end_ablation(
    output_root: str | Path,
    *,
    acknowledge_possible_charge: bool,
) -> dict[str, JSONValue]:
    if not acknowledge_possible_charge:
        raise PermissionError("Task 6 recovery requires acknowledgement of a possible charge")
    root = Path(output_root).resolve()
    if not root.exists():
        return {"schema_version": 1, "recovered": False, "reason": "output_root_missing"}
    diagnosis = diagnose_end_to_end_ablation(root)
    if diagnosis["recoverable_without_completed_item_replay"] is not True:
        raise EndToEndAblationError(
            "automatic Task 6 recovery is restricted to zero completed items"
        )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive = root.with_name(f"{root.name}-quarantine-{timestamp}")
    count = 1
    while archive.exists():
        archive = root.with_name(f"{root.name}-quarantine-{timestamp}-{count}")
        count += 1
    root.rename(archive)
    return {
        "schema_version": 1,
        "recovered": True,
        "archived_output_root": str(archive),
        "new_output_root": str(root),
    }


def _score_mean(values: Sequence[Mapping[str, Any]], key: str) -> str:
    return format(
        sum(Decimal(str(item[key])) for item in values) / Decimal(len(values)),
        ".8f",
    )


def score_end_to_end_ablation(
    context: EndToEndAblationContext,
    *,
    config_path: str | Path,
    references_path: str | Path = DEFAULT_BERTSCORE_REFERENCES,
    scorer_factory: Callable[[BertScoreConfig], Any] | None = None,
    offline: bool = False,
) -> dict[str, JSONValue]:
    status = end_to_end_ablation_status(context.output_root)
    if status["generation_completed"] is not True:
        raise EndToEndAblationError("Task 6 generation must complete before BERTScore")
    config = BertScoreConfig.from_path(config_path)
    reference_set_id, reference_registry, reference_authority = load_reference_bundles(
        references_path, context.questions_path
    )
    if reference_authority["adaptation_allowed"] is not False:
        raise EndToEndAblationError("Task 6 references must remain evaluation-only")
    if config.config_id != context.plan.bertscore_config_id:
        raise EndToEndAblationError("Task 6 BERTScore config differs from the frozen plan")
    if reference_authority["reference_set_id"] != context.plan.bertscore_reference_set_id:
        raise EndToEndAblationError("Task 6 references differ from the frozen plan")
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if scorer_factory is None:
        if importlib.util.find_spec("bert_score") is None:
            raise EndToEndAblationError("bert-score is not installed")
        from bert_score import BERTScorer  # type: ignore[import-not-found]

        def scorer_factory(value: BertScoreConfig) -> Any:
            return BERTScorer(
                model_type=value.model_type,
                num_layers=value.num_layers,
                batch_size=value.batch_size,
                nthreads=value.nthreads,
                all_layers=False,
                idf=value.idf,
                lang=value.language,
                rescale_with_baseline=value.rescale_with_baseline,
                use_fast_tokenizer=value.use_fast_tokenizer,
            )

    question_by_id = {str(item["question_id"]): item for item in context.questions}
    inputs: list[BertScoreInput] = []
    config_by_item: dict[str, str] = {}
    for terminal_path in sorted((context.output_root / "items").glob("terminal-*.json")):
        terminal_raw = terminal_path.read_bytes()
        terminal = _strict_object(terminal_path)
        receipt_path = (
            context.output_root / "items" / terminal_path.name.replace("terminal-", "receipt-")
        )
        receipt = ExecutionReceipt.from_json(receipt_path.read_bytes())
        if receipt.result is None:
            raise EndToEndAblationError("Task 6 BERTScore receipt has no generated result")
        question_id = str(terminal["question_id"])
        question = question_by_id[question_id]
        bundle = reference_registry.get(question_id)
        if bundle is None:
            raise EndToEndAblationError("Task 6 question has no multi-reference bundle")
        candidate, observed_papers = candidate_from_result(
            receipt.result, str(question["dimension"]), bundle.expected_paper_ids
        )
        item_id = str(terminal["item_id"])
        config_key = str(terminal["config_key"])
        config_by_item[item_id] = config_key
        inputs.append(
            BertScoreInput(
                item_id=item_id,
                case_key=config_key,
                case_kind="focused_dimension",
                source_mode="fixed_local",
                dimension=str(question["dimension"]),
                question_id=question_id,
                candidate=candidate,
                candidate_source="authoritative_dimension_synthesis",
                expected_paper_ids=bundle.expected_paper_ids,
                observed_paper_ids=observed_papers,
                references=bundle.full_references,
                paper_references=bundle.paper_references,
                candidate_sha256=hashlib.sha256(candidate.encode("utf-8")).hexdigest(),
                reference_bundle_sha256=bundle.reference_bundle_sha256,
                terminal_sha256=hashlib.sha256(terminal_raw).hexdigest(),
            )
        )
    scored, scorer_hashes = score_bertscore_inputs(inputs, config, scorer_factory)
    items: list[dict[str, JSONValue]] = []
    for item in scored:
        copied = dict(item)
        copied["config_key"] = config_by_item[str(item["item_id"])]
        items.append(copied)
    grouped: dict[str, list[dict[str, JSONValue]]] = defaultdict(list)
    for item in items:
        grouped[str(item["config_key"])].append(item)
    summaries: list[dict[str, JSONValue]] = []
    score_keys = {
        "raw_precision": "raw_precision_mean",
        "raw_recall": "raw_recall_mean",
        "raw_f1": "raw_f1_mean",
        "rescaled_precision": "rescaled_precision_mean",
        "rescaled_recall": "rescaled_recall_mean",
        "rescaled_f1": "rescaled_f1_mean",
        "paper_citation_coverage": "paper_citation_coverage_mean",
        "paper_reference_raw_f1_mean": "paper_reference_raw_f1_macro_mean",
        "paper_reference_rescaled_f1_mean": "paper_reference_rescaled_f1_macro_mean",
        "coverage_adjusted_raw_f1": "coverage_adjusted_raw_f1_mean",
        "coverage_adjusted_rescaled_f1": "coverage_adjusted_rescaled_f1_mean",
    }
    for key, values in sorted(grouped.items()):
        summary: dict[str, JSONValue] = {
            "config_key": key,
            "item_count": len(values),
            "omitted_paper_total": sum(len(item["omitted_paper_ids"]) for item in values),
        }
        for item_key, aggregate_key in score_keys.items():
            summary[aggregate_key] = _score_mean(values, item_key)
        summaries.append(summary)
    result = {
        "schema_version": 2,
        "plan_id": context.plan.plan_id,
        "software_commit": context.software_commit,
        "metric": "bertscore_secondary_v2",
        "config_id": config.config_id,
        "reference_set_id": reference_set_id,
        "benchmark_use": "regression-evaluation-only",
        "adaptation_allowed": False,
        "item_count": len(items),
        "configurations": summaries,
        "scorer_hashes": scorer_hashes,
        "interpretation": (
            "Raw and baseline-rescaled scores are reported separately. Multi-reference scores "
            "use max-F1 reduction, and coverage-adjusted scores zero-fill papers absent from "
            "validated observed citations. The benchmark is evaluation-only."
        ),
    }
    _atomic_json(context.output_root / "end-to-end-bertscore-items.json", items)
    _atomic_json(context.output_root / "end-to-end-bertscore-summary.json", result)
    return result


__all__ = [
    "DEFAULT_BERTSCORE_CONFIG",
    "DEFAULT_BERTSCORE_REFERENCES",
    "DEFAULT_CASES",
    "DEFAULT_OUTPUT_ROOT",
    "DEFAULT_PLAN",
    "DEFAULT_PRIVATE_ROOT",
    "DEFAULT_QUESTIONS",
    "DEFAULT_RETRIEVAL_PLAN",
    "DEFAULT_RETRIEVAL_ROOT",
    "EndToEndAblationContext",
    "EndToEndAblationError",
    "EndToEndAblationPlan",
    "SelectedConfiguration",
    "build_end_to_end_ablation_context",
    "diagnose_end_to_end_ablation",
    "end_to_end_ablation_preflight",
    "end_to_end_ablation_status",
    "execute_end_to_end_ablation",
    "recover_end_to_end_ablation",
    "score_end_to_end_ablation",
]
