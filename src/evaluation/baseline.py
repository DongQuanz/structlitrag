"""Operational preparation and execution of the frozen review benchmark v2 baseline.

Importing this module is passive. Provider construction and model calls occur only through
:func:`execute_frozen_baseline` after explicit authorization and preflight validation.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

from src.application.client_policy import EVALUATION_CLIENT_POLICY
from src.application.index_manifest import load_corpus_manifest
from src.application.models import (
    GenerateReviewRequest,
    ReviewAnalysisPolicy,
    ReviewIndexPolicy,
    ReviewModelIdentity,
    ReviewPromptHashes,
    ReviewSourceMode,
    SelectedPaperIdentity,
)
from src.evaluation.corpus_readiness import validate_prepared_benchmark_corpus
from src.evaluation.manifest import EnvironmentFingerprint, EvaluationManifest, JSONValue
from src.evaluation.records import PricingPolicy, UsageRecord
from src.evaluation.runner import (
    BenchmarkRunner,
    BudgetLimits,
    ExecutionReceipt,
    Reservation,
    RunnerPlan,
    ScheduledDimension,
    TerminalRecord,
    load_accepted_suite,
)

CANONICAL_CASES = Path("benchmark/cases_v2.json")
CANONICAL_QUESTIONS = Path("benchmark/questions_v2.json")
DEFAULT_PRIVATE_ROOT = Path("data/evaluation/benchmark-v2")
DEFAULT_OUTPUT_ROOT = Path("data/evaluation/benchmark-v2-baseline")
_REQUIRED_RUNTIME_MODULES = (
    "anthropic",
    "faiss",
    "sentence_transformers",
    "tiktoken",
)


@dataclass(frozen=True, slots=True)
class BaselineReservationPolicy:
    """Conservative per-dimension reservation used before any provider call."""

    logical_calls: int = 7
    transport_attempts: int = 7
    input_tokens: int = 150_000
    output_tokens: int = 20_000
    elapsed_ms: int = 420_000

    def reservation(self, pricing: PricingPolicy) -> Reservation:
        return Reservation(
            logical_calls=self.logical_calls,
            transport_attempts=self.transport_attempts,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            elapsed_ms=self.elapsed_ms,
            cost_usd=pricing.compute_cost(
                input_tokens=self.input_tokens,
                output_tokens=self.output_tokens,
            ),
        )


@dataclass(frozen=True, slots=True)
class FrozenBaselineContext:
    software_commit: str
    private_root: Path
    output_root: Path
    pricing_policy: PricingPolicy
    reservation_policy: BaselineReservationPolicy
    manifests_by_pair: Mapping[tuple[str, str], EvaluationManifest]
    manifests_by_id: Mapping[str, EvaluationManifest]
    plan: RunnerPlan


def current_commit(repository_root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD^{commit}"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def load_pricing_policy(path: str | Path) -> PricingPolicy:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {"currency", "unit_tokens", "input_rate", "output_rate"}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError("pricing file must contain currency, unit_tokens, input_rate, output_rate")
    return PricingPolicy.create(
        currency=value["currency"],
        unit_tokens=value["unit_tokens"],
        input_rate=value["input_rate"],
        output_rate=value["output_rate"],
    )


def _environment() -> EnvironmentFingerprint:
    from src.application.index_manifest import INDEX_MANIFEST_SCHEMA_VERSION
    from src.application.models import (
        ANALYSIS_RUN_SCHEMA_VERSION,
        CORPUS_MANIFEST_SCHEMA_VERSION,
    )
    from src.evaluation.manifest import EVALUATION_MANIFEST_SCHEMA_VERSION

    return EnvironmentFingerprint.from_current(
        package_names=("anthropic", "faiss-cpu", "sentence-transformers", "tiktoken"),
        application_versions={
            "analysis_run_schema": ANALYSIS_RUN_SCHEMA_VERSION,
            "corpus_manifest_schema": CORPUS_MANIFEST_SCHEMA_VERSION,
            "evaluation_manifest_schema": EVALUATION_MANIFEST_SCHEMA_VERSION,
            "index_manifest_schema": INDEX_MANIFEST_SCHEMA_VERSION,
            "workspace_schema": 1,
        },
    )


def _policy_contracts() -> tuple[dict[str, str], dict[str, dict[str, str]], dict[str, str]]:
    import hashlib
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
        normalized = unicodedata.normalize("NFC", value)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    policy_versions = {
        "retrieval": "dimension-retrieval-v1",
        "extraction": "haiku-extraction-v1",
        "synthesis": "sonnet-synthesis-v1",
    }
    models = {
        "extraction": {"id": HAIKU_MODEL, "revision": HAIKU_MODEL},
        "synthesis": {"id": SONNET_MODEL, "revision": SONNET_MODEL},
        "repair": {"id": SONNET_MODEL, "revision": SONNET_MODEL},
    }
    prompt_hashes = {
        "extraction": digest(HAIKU_EXTRACTION_PROMPT_TEMPLATE),
        "synthesis": digest(f"{SYSTEM_PROMPT}\n{SYNTHESIS_PROMPT_TEMPLATE}"),
        "repair": digest(f"{SYSTEM_PROMPT}\n{REPAIR_PROMPT_TEMPLATE}"),
    }
    return policy_versions, models, prompt_hashes


def build_frozen_baseline_context(
    *,
    repository_root: str | Path,
    private_root: str | Path,
    output_root: str | Path,
    pricing_policy: PricingPolicy,
    reservation_policy: BaselineReservationPolicy | None = None,
) -> FrozenBaselineContext:
    root = Path(repository_root).resolve()
    private = Path(private_root).resolve()
    output = Path(output_root).resolve()
    suite = load_accepted_suite(root / CANONICAL_CASES, root / CANONICAL_QUESTIONS)
    prepared = validate_prepared_benchmark_corpus(suite=suite, private_root=private)
    commit = current_commit(root)
    policy_versions, models, prompt_hashes = _policy_contracts()
    environment = _environment()
    papers = tuple(dict(value) for value in prepared.corpus_manifest.papers)

    by_pair: dict[tuple[str, str], EvaluationManifest] = {}
    by_id: dict[str, EvaluationManifest] = {}
    for case in suite.value["cases"]:
        for source in case["source_pair"]:
            source_mode = str(source["source_mode"])
            manifest = EvaluationManifest.create(
                software_commit=commit,
                case_label=str(case["case_key"]),
                topic=str(case["topic"]),
                source_mode=("fixed_local" if source_mode == "fixed_local" else "topic_selected"),
                selected_papers=papers,
                corpus_manifest=prepared.corpus_manifest,
                index_manifest=prepared.index_manifest,
                index_generation=prepared.generation,
                dimensions=tuple(str(value) for value in case["dimensions"]),
                policy_versions=policy_versions,
                models=models,
                prompt_hashes=prompt_hashes,
                client_policy=EVALUATION_CLIENT_POLICY,
                execution_mode="benchmark",
                environment=environment,
                expected_artifact_roles=(
                    "runner_terminal",
                    "analysis_run",
                    "dimension_evidence",
                ),
                pricing_policy_id=pricing_policy.policy_id,
            )
            by_pair[(str(case["case_key"]), source_mode)] = manifest
            by_id[manifest.manifest_id] = manifest

    per_item = (reservation_policy or BaselineReservationPolicy()).reservation(pricing_policy)
    item_count = 20
    budget = BudgetLimits(
        max_logical_calls=per_item.logical_calls * item_count,
        max_transport_attempts=per_item.transport_attempts * item_count,
        max_input_tokens=per_item.input_tokens * item_count,
        max_output_tokens=per_item.output_tokens * item_count,
        max_elapsed_ms=per_item.elapsed_ms * item_count,
        max_cost_usd=format(Decimal(per_item.cost_usd) * item_count, "f"),
    )
    plan = RunnerPlan.create(
        suite=suite,
        manifests=by_pair,
        execution_mode="benchmark",
        budget=budget,
        evaluated_commit=commit,
    )
    return FrozenBaselineContext(
        software_commit=commit,
        private_root=private,
        output_root=output,
        pricing_policy=pricing_policy,
        reservation_policy=reservation_policy or BaselineReservationPolicy(),
        manifests_by_pair=by_pair,
        manifests_by_id=by_id,
        plan=plan,
    )


def baseline_preflight(context: FrozenBaselineContext) -> dict[str, JSONValue]:
    dependencies = {
        name: importlib.util.find_spec(name) is not None for name in _REQUIRED_RUNTIME_MODULES
    }
    api_key_ready = bool(os.getenv("ANTHROPIC_API_KEY", "").strip())

    # Exercise every frozen request and both prepared source boundaries without
    # constructing a provider client or making a network call.
    for item in context.plan.items:
        manifest = context.manifests_by_id[item.manifest_id]
        request = _request(item, manifest)
        _PreparedSourceAdapter(request.source_mode, context.private_root).prepare(request)

    representative = next(iter(context.manifests_by_id.values()))
    embedding = representative.index["embedding"]
    return {
        "schema_version": 1,
        "software_commit": context.software_commit,
        "suite_id": context.plan.suite_id,
        "plan_id": context.plan.plan_id,
        "pricing_policy_id": context.pricing_policy.policy_id,
        "manifest_count": len(context.manifests_by_id),
        "scheduled_dimension_count": len(context.plan.items),
        "source_run_count": len(context.manifests_by_pair),
        "request_boundary_count": len(context.plan.items),
        "source_adapters_valid": True,
        "private_corpus_valid": True,
        "embedding_id": str(embedding["id"]),
        "embedding_revision": str(embedding["revision"]),
        "dependencies": dependencies,
        "api_key_configured": api_key_ready,
        "execution_ready": all(dependencies.values()) and api_key_ready,
    }


def _request(item: ScheduledDimension, manifest: EvaluationManifest) -> GenerateReviewRequest:
    embedding = manifest.index["embedding"]
    index_policy = ReviewIndexPolicy.create(
        provider=str(embedding["id"]).split(":", 1)[0],
        model=str(embedding["id"]).split(":", 1)[1],
        revision=str(embedding["revision"]),
        dimension=int(manifest.index["vector_dimension"]),
        normalized=True,
        index_type="IndexFlatIP",
        metadata_schema_version=1,
    )
    analysis_policy = ReviewAnalysisPolicy.create(
        software_commit=manifest.software_commit,
        top_k=5,
        search_k=50,
        retrieval_policy_version=manifest.policy_versions["retrieval"],
        extraction_policy_version=manifest.policy_versions["extraction"],
        synthesis_policy_version=manifest.policy_versions["synthesis"],
        client_policy_id=manifest.client_policy["policy_id"],
        haiku_model=ReviewModelIdentity(**manifest.models["extraction"]),
        sonnet_model=ReviewModelIdentity(**manifest.models["synthesis"]),
        prompt_hashes=ReviewPromptHashes(**manifest.prompt_hashes),
    )
    papers = tuple(
        SelectedPaperIdentity.create(
            paper_id=str(value["paper_id"]),
            source_version=str(value["source_version"]),
        )
        for value in manifest.selected_papers
    )
    return GenerateReviewRequest.create(
        source_mode=item.request_source_mode,
        topic=item.topic,
        selected_papers=papers,
        dimensions=(item.dimension,),
        index_policy=index_policy,
        analysis_policy=analysis_policy,
    )


@dataclass(slots=True)
class _PreparedSourceAdapter:
    source_mode: ReviewSourceMode
    private_root: Path

    def prepare(self, request: GenerateReviewRequest) -> Any:
        from src.application.review_generation import PreparedReviewSource

        if request.source_mode is not self.source_mode:
            raise ValueError("prepared benchmark adapter source mode mismatch")
        corpus_path = self.private_root / "corpus" / "manifest.json"
        chunks_path = self.private_root / "corpus" / "chunks.json"
        corpus = load_corpus_manifest(corpus_path)
        chunks_value = json.loads(chunks_path.read_text(encoding="utf-8"))
        selected = tuple(
            sorted(
                (
                    SelectedPaperIdentity.create(
                        paper_id=str(value["paper_id"]),
                        source_version=str(value["source_version"]),
                    )
                    for value in corpus.papers
                ),
                key=lambda value: (value.paper_id, value.source_version),
            )
        )
        if request.selected_papers != selected:
            raise ValueError("benchmark request differs from exact-five prepared corpus")
        return PreparedReviewSource(
            source_mode=self.source_mode,
            selected_papers=selected,
            corpus_manifest=corpus,
            chunks=tuple(chunks_value),
            chunks_path=chunks_path,
            index_root=self.private_root / "index",
            index_created_at=corpus.created_at,
        )


def _usage(result: Any, pricing: PricingPolicy) -> UsageRecord:
    calls = 0
    input_tokens = 0
    output_tokens = 0
    elapsed_ms = 0
    for run in result.analysis_runs:
        elapsed_ms += int(run.latency_ms or 0)
        model_calls = run.usage.get("model_calls", [])
        if not isinstance(model_calls, list):
            raise ValueError("analysis usage does not contain model_calls")
        for call in model_calls:
            if not isinstance(call, Mapping):
                raise ValueError("analysis model-call usage is invalid")
            calls += 1
            input_tokens += sum(
                int(call.get(name, 0) or 0)
                for name in (
                    "input_tokens",
                    "cache_creation_input_tokens",
                    "cache_read_input_tokens",
                )
            )
            output_tokens += int(call.get("output_tokens", 0) or 0)
    if calls < 1 or input_tokens < 1 or output_tokens < 1:
        raise ValueError("provider usage evidence is incomplete")
    return UsageRecord.measured(
        status="conservatively_computed",
        logical_provider_calls=calls,
        transport_attempts=calls,
        successful_attempts=calls,
        failed_attempts=0,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        elapsed_ms=elapsed_ms,
        pricing_policy=pricing,
    )


@dataclass(slots=True)
class _OperationalBoundary:
    context: FrozenBaselineContext

    def execute(self, request: GenerateReviewRequest) -> ExecutionReceipt:
        from src.application.review_generation import ReviewGenerationService

        adapters = {
            ReviewSourceMode.FIXED_LOCAL: _PreparedSourceAdapter(
                ReviewSourceMode.FIXED_LOCAL, self.context.private_root
            ),
            ReviewSourceMode.ARXIV: _PreparedSourceAdapter(
                ReviewSourceMode.ARXIV, self.context.private_root
            ),
        }
        result = ReviewGenerationService(adapters).generate(
            request,
            client_policy=EVALUATION_CLIENT_POLICY,
        )
        return ExecutionReceipt(
            result=result,
            fixture=None,
            usage=_usage(result, self.context.pricing_policy),
        )


def execute_frozen_baseline(
    context: FrozenBaselineContext,
    *,
    authorized: bool,
) -> tuple[TerminalRecord, ...]:
    if not authorized:
        raise PermissionError("provider execution requires explicit authorization")
    preflight = baseline_preflight(context)
    if not preflight["execution_ready"]:
        raise RuntimeError("baseline preflight is not execution-ready")
    reservation = context.reservation_policy.reservation(context.pricing_policy)
    runner = BenchmarkRunner(
        output_root=context.output_root,
        plan=context.plan,
        manifests=context.manifests_by_id,
    )
    return runner.run(
        request_factory=_request,
        reservation_factory=lambda _item: reservation,
        executor=_OperationalBoundary(context),
    )


def terminal_summary(records: tuple[TerminalRecord, ...]) -> dict[str, JSONValue]:
    statuses: dict[str, int] = {}
    for record in records:
        statuses[record.status] = statuses.get(record.status, 0) + 1
    return {
        "schema_version": 1,
        "item_count": len(records),
        "status_counts": statuses,
        "completed": all(record.status == "completed" for record in records),
    }


__all__ = [
    "BaselineReservationPolicy",
    "DEFAULT_OUTPUT_ROOT",
    "DEFAULT_PRIVATE_ROOT",
    "FrozenBaselineContext",
    "baseline_preflight",
    "build_frozen_baseline_context",
    "current_commit",
    "execute_frozen_baseline",
    "load_pricing_policy",
    "terminal_summary",
]
