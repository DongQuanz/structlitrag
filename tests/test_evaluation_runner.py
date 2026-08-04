from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from src.application.client_policy import EVALUATION_CLIENT_POLICY
from src.application.index_manifest import IndexBuildConfig, IndexManifest
from src.application.models import (
    CorpusManifest,
    GenerateReviewRequest,
    ReviewAnalysisPolicy,
    ReviewIndexPolicy,
    ReviewModelIdentity,
    ReviewPromptHashes,
    SelectedPaperIdentity,
    identity_digest,
)
from src.evaluation.manifest import EnvironmentFingerprint, EvaluationManifest
from src.evaluation.records import UsageRecord
from src.evaluation.runner import (
    ACCEPTED_PROTOCOL_ID,
    ACCEPTED_SUITE_ID,
    ACCEPTED_T02_COMMIT,
    BenchmarkRunner,
    BudgetLimits,
    ExecutionReceipt,
    OfflineReviewFixture,
    Reservation,
    RunnerInterrupted,
    RunnerPlan,
    load_accepted_suite,
)

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "benchmark" / "cases_v2.json"
QUESTIONS = ROOT / "benchmark" / "questions_v2.json"


def _paper_records(suite) -> list[dict[str, Any]]:
    records = []
    for value in suite.value["corpus_authority"]["papers"]:
        records.append(
            {
                "paper_id": value["paper_id"],
                "source": "arxiv",
                "source_version": value["source_version"],
                "title": value["title"],
                "authors": list(value["authors"]),
                "year": value["year"],
                "acquisition_url": value["acquisition_url"],
                "license_when_known": value["license_when_known"],
                "rights_status": value["rights_status"],
                "pdf_sha256_when_local": value["pdf_sha256_when_local"],
                "content_sha256": value["content_sha256"],
            }
        )
    return records


def _manifests(
    suite,
    *,
    software_commit: str = ACCEPTED_T02_COMMIT,
) -> tuple[dict[tuple[str, str], EvaluationManifest], dict[str, EvaluationManifest]]:
    papers = _paper_records(suite)
    chunks_digest = identity_digest(
        {
            "identity_type": "t02_offline_chunks",
            "identity_version": 1,
            "paper_ids": [paper["paper_id"] for paper in papers],
        }
    )
    corpus = CorpusManifest.create(
        name="T02 deterministic offline fixture",
        created_at="2026-08-03T00:00:00Z",
        papers=papers,
        parser={"implementation_version": "fixture-v1", "config": {"offline": True}},
        chunking={
            "implementation_version": "fixture-v1",
            "tokenizer_id": "fixture-tokenizer-v1",
            "chunk_size": 512,
            "overlap": 64,
        },
        chunks_digest=chunks_digest,
        extensions={"execution": "not_executed"},
    )
    index = IndexManifest.create(
        corpus=corpus,
        config=IndexBuildConfig(
            provider="fixture-local",
            model="fixture-embedding",
            revision="v1",
            dimension=8,
            normalized=True,
            index_type="FixtureIndex",
            metadata_schema_version=1,
        ),
        created_at="2026-08-03T00:00:00Z",
        chunk_count=1,
        metadata_digest="3" * 64,
        index_sha256="4" * 64,
        metadata_sha256="5" * 64,
        extensions={"execution": "not_executed"},
    )
    environment = EnvironmentFingerprint.from_current(
        package_names=(),
        application_versions={
            "analysis_run_schema": 1,
            "corpus_manifest_schema": 1,
            "evaluation_manifest_schema": 1,
            "index_manifest_schema": 1,
            "workspace_schema": 1,
        },
    )
    prompt_hashes = {
        stage: identity_digest(
            {"identity_type": "t02_fixture_prompt", "identity_version": 1, "stage": stage}
        )
        for stage in ("extraction", "synthesis", "repair")
    }
    by_pair: dict[tuple[str, str], EvaluationManifest] = {}
    by_id: dict[str, EvaluationManifest] = {}
    for case in suite.value["cases"]:
        for source in case["source_pair"]:
            source_mode = source["source_mode"]
            manifest = EvaluationManifest.create(
                software_commit=software_commit,
                case_label=case["case_key"],
                topic=case["topic"],
                source_mode=("fixed_local" if source_mode == "fixed_local" else "topic_selected"),
                selected_papers=papers,
                corpus_manifest=corpus,
                index_manifest=index,
                index_generation="fixture-generation-v1",
                dimensions=case["dimensions"],
                policy_versions={
                    "retrieval": "retrieval-v1",
                    "extraction": "extraction-v1",
                    "synthesis": "synthesis-v1",
                },
                models={
                    "extraction": {"id": "fixture-haiku", "revision": "v1"},
                    "synthesis": {"id": "fixture-sonnet", "revision": "v1"},
                    "repair": {"id": "fixture-sonnet", "revision": "v1"},
                },
                prompt_hashes=prompt_hashes,
                client_policy=EVALUATION_CLIENT_POLICY,
                execution_mode="dry_run",
                environment=environment,
                expected_artifact_roles=("runner_terminal",),
            )
            by_pair[(case["case_key"], source_mode)] = manifest
            by_id[manifest.manifest_id] = manifest
    return by_pair, by_id


def _plan(*, max_calls: int = 0, evaluated_commit: str = ACCEPTED_T02_COMMIT):
    suite = load_accepted_suite(CASES, QUESTIONS)
    by_pair, by_id = _manifests(suite, software_commit=evaluated_commit)
    plan = RunnerPlan.create(
        suite=suite,
        manifests=by_pair,
        execution_mode="dry_run",
        budget=BudgetLimits(max_calls, max_calls, 0, 0, 0, "0"),
        evaluated_commit=evaluated_commit,
    )
    return suite, plan, by_id


def _request(item, manifest) -> GenerateReviewRequest:
    index = ReviewIndexPolicy.create(
        provider="fixture-local",
        model="fixture-embedding",
        revision="v1",
        dimension=8,
        normalized=True,
        index_type="FixtureIndex",
        metadata_schema_version=1,
    )
    prompts = ReviewPromptHashes(**manifest.prompt_hashes)
    analysis = ReviewAnalysisPolicy.create(
        software_commit=manifest.software_commit,
        top_k=5,
        search_k=5,
        retrieval_policy_version=manifest.policy_versions["retrieval"],
        extraction_policy_version=manifest.policy_versions["extraction"],
        synthesis_policy_version=manifest.policy_versions["synthesis"],
        client_policy_id=manifest.client_policy["policy_id"],
        haiku_model=ReviewModelIdentity(**manifest.models["extraction"]),
        sonnet_model=ReviewModelIdentity(**manifest.models["synthesis"]),
        prompt_hashes=prompts,
    )
    papers = [
        SelectedPaperIdentity.create(
            paper_id=paper["paper_id"], source_version=paper["source_version"]
        )
        for paper in manifest.selected_papers
    ]
    return GenerateReviewRequest.create(
        source_mode=item.request_source_mode,
        topic=item.topic,
        selected_papers=papers,
        dimensions=(item.dimension,),
        index_policy=index,
        analysis_policy=analysis,
    )


class _FixtureBoundary:
    def __init__(self) -> None:
        self.invocations = 0

    def execute(self, request: GenerateReviewRequest) -> ExecutionReceipt:
        self.invocations += 1
        headings = {
            "Problem": "Research Problems",
            "Method": "Methods",
            "Dataset": "Datasets and Evaluation Settings",
            "Results": "Reported Results",
            "Limitations": "Limitations and Research Gaps",
        }
        fixture = OfflineReviewFixture.create(
            request=request,
            outcome="success",
            literature_review=(
                f"## {headings[request.dimensions[0]]}\n\nOffline fixture "
                f"[{request.selected_papers[0].paper_id}]\n"
            ),
        )
        return ExecutionReceipt(result=None, fixture=fixture, usage=UsageRecord.not_executed())


class _FailingBoundary:
    def __init__(self) -> None:
        self.invocations = 0

    def execute(self, request: GenerateReviewRequest) -> ExecutionReceipt:
        self.invocations += 1
        raise RuntimeError("private provider detail must not be retained")


class _UnavailableUsageBoundary(_FixtureBoundary):
    def execute(self, request: GenerateReviewRequest) -> ExecutionReceipt:
        receipt = super().execute(request)
        return ExecutionReceipt(
            result=None,
            fixture=receipt.fixture,
            usage=UsageRecord(
                schema_version=UsageRecord.SCHEMA_VERSION,
                status="unavailable",
                logical_provider_calls=1,
                transport_attempts=1,
                successful_attempts=None,
                failed_attempts=None,
                input_tokens=None,
                output_tokens=None,
                total_tokens=None,
                elapsed_ms=None,
                monetary_cost=None,
                currency=None,
                pricing_policy_id=None,
            ),
        )


def test_exact_accepted_suite_and_plan_schedule_all_frozen_cases() -> None:
    suite, plan, _ = _plan()
    assert suite.suite_id == ACCEPTED_SUITE_ID
    assert suite.value["protocol"]["protocol_id"] == ACCEPTED_PROTOCOL_ID
    assert len(suite.case_ids) == 6
    assert len(plan.items) == 20
    assert len({(item.case_key, item.source_mode) for item in plan.items}) == 12
    assert plan.accepted_commit == ACCEPTED_T02_COMMIT


def test_current_head_binds_plan_manifests_and_request_policy_to_one_exact_commit() -> None:
    current_head = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD^{commit}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    _, plan, manifests = _plan(evaluated_commit=current_head)

    assert plan.accepted_commit == current_head
    assert {manifest.software_commit for manifest in manifests.values()} == {current_head}
    for item in plan.items:
        request = _request(item, manifests[item.manifest_id])
        assert request.analysis_policy.software_commit == current_head


def test_dry_run_closes_all_twenty_items_with_zero_operational_usage(tmp_path: Path) -> None:
    _, plan, manifests = _plan()
    boundary = _FixtureBoundary()
    runner = BenchmarkRunner(output_root=tmp_path.resolve(), plan=plan, manifests=manifests)
    records = runner.run(
        request_factory=_request,
        reservation_factory=lambda _: Reservation.zero(),
        executor=boundary,
    )
    assert len(records) == 20
    assert boundary.invocations == 20
    assert {record.status for record in records} == {"completed"}
    assert {record.usage.status for record in records} == {"not_executed"}
    assert (tmp_path / "runner-inventory.json").is_file()


@pytest.mark.parametrize(
    ("boundary_name", "expected_invocations", "expected_first"),
    [
        ("after_plan", 20, "completed"),
        ("after_reservation", 0, "stopped_unknown_execution"),
        ("after_result", 20, "completed"),
        ("after_terminal", 20, "completed"),
    ],
)
def test_resume_at_every_atomic_boundary_never_duplicates_delivery(
    tmp_path: Path,
    boundary_name: str,
    expected_invocations: int,
    expected_first: str,
) -> None:
    _, plan, manifests = _plan()
    boundary = _FixtureBoundary()
    runner = BenchmarkRunner(output_root=tmp_path.resolve(), plan=plan, manifests=manifests)
    with pytest.raises(RunnerInterrupted, match=boundary_name):
        runner.run(
            request_factory=_request,
            reservation_factory=lambda _: Reservation.zero(),
            executor=boundary,
            interrupt_after=boundary_name,
        )
    records = runner.run(
        request_factory=_request,
        reservation_factory=lambda _: Reservation.zero(),
        executor=boundary,
    )
    assert len(records) == 20
    assert records[0].status == expected_first
    assert boundary.invocations == expected_invocations


def test_reconcile_finalizes_retained_result_without_new_delivery(tmp_path: Path) -> None:
    _, plan, manifests = _plan()
    boundary = _FixtureBoundary()
    runner = BenchmarkRunner(output_root=tmp_path.resolve(), plan=plan, manifests=manifests)

    with pytest.raises(RunnerInterrupted, match="after_result"):
        runner.run(
            request_factory=_request,
            reservation_factory=lambda _: Reservation.zero(),
            executor=boundary,
            interrupt_after="after_result",
        )

    reconciled = runner.reconcile_retained_results()
    assert len(reconciled) == 1
    assert reconciled[0].status == "completed"
    assert boundary.invocations == 1

    completed = runner.run(
        request_factory=_request,
        reservation_factory=lambda _: Reservation.zero(),
        executor=boundary,
    )
    assert len(completed) == 20
    assert {record.status for record in completed} == {"completed"}
    assert boundary.invocations == 20


def test_incompatible_resume_and_idempotent_replay(tmp_path: Path) -> None:
    _, plan, manifests = _plan()
    boundary = _FixtureBoundary()
    runner = BenchmarkRunner(output_root=tmp_path.resolve(), plan=plan, manifests=manifests)
    first = runner.run(
        request_factory=_request,
        reservation_factory=lambda _: Reservation.zero(),
        executor=boundary,
    )
    second_boundary = _FixtureBoundary()
    second = runner.run(
        request_factory=_request,
        reservation_factory=lambda _: Reservation.zero(),
        executor=second_boundary,
    )
    assert first == second
    assert second_boundary.invocations == 0

    suite = load_accepted_suite(CASES, QUESTIONS)
    by_pair, _ = _manifests(suite)
    incompatible = RunnerPlan.create(
        suite=suite,
        manifests=by_pair,
        execution_mode="dry_run",
        budget=BudgetLimits(1, 1, 0, 0, 0, "0"),
    )
    other = BenchmarkRunner(output_root=tmp_path.resolve(), plan=incompatible, manifests=manifests)
    with pytest.raises(ValueError, match="incompatible resume plan"):
        other.run(
            request_factory=_request,
            reservation_factory=lambda _: Reservation.zero(),
            executor=second_boundary,
        )


def test_budget_is_reserved_before_boundary_and_stops_remaining_items(tmp_path: Path) -> None:
    _, plan, manifests = _plan()
    boundary = _FixtureBoundary()
    records = BenchmarkRunner(output_root=tmp_path.resolve(), plan=plan, manifests=manifests).run(
        request_factory=_request,
        reservation_factory=lambda _: Reservation(1, 1, 0, 0, 0, "0"),
        executor=boundary,
    )
    assert records[0].status == "budget_stopped"
    assert {record.status for record in records[1:]} == {"not_executed"}
    assert boundary.invocations == 0


def test_failed_delivery_and_unavailable_usage_close_with_safe_terminal_records(
    tmp_path: Path,
) -> None:
    _, plan, manifests = _plan(max_calls=20)
    failed_root = (tmp_path / "failed").resolve()
    failed = _FailingBoundary()
    failed_records = BenchmarkRunner(output_root=failed_root, plan=plan, manifests=manifests).run(
        request_factory=_request,
        reservation_factory=lambda _: Reservation.zero(),
        executor=failed,
    )
    assert {record.status for record in failed_records} == {"failed"}
    assert {record.diagnostic_code for record in failed_records} == {
        "offline_execution_boundary_failed"
    }
    assert "private provider detail" not in "".join(
        path.read_text(encoding="utf-8") for path in failed_root.glob("*.json")
    )

    unavailable_root = (tmp_path / "unavailable").resolve()
    unavailable = _UnavailableUsageBoundary()
    unavailable_records = BenchmarkRunner(
        output_root=unavailable_root, plan=plan, manifests=manifests
    ).run(
        request_factory=_request,
        reservation_factory=lambda _: Reservation(1, 1, 0, 0, 0, "0"),
        executor=unavailable,
    )
    assert unavailable_records[0].status == "usage_unavailable"
    assert unavailable_records[0].diagnostic_code == "usage_unavailable"
    assert {record.status for record in unavailable_records[1:]} == {"not_executed"}
    assert {record.diagnostic_code for record in unavailable_records[1:]} == {
        "prior_stop_boundary"
    }


def test_selected_paper_leakage_and_relative_private_root_fail_closed(tmp_path: Path) -> None:
    _, plan, manifests = _plan()
    with pytest.raises(ValueError, match="explicit absolute"):
        BenchmarkRunner(output_root="relative", plan=plan, manifests=manifests)

    def leaking_request(item, manifest):
        request = _request(item, manifest)
        return GenerateReviewRequest.create(
            source_mode=request.source_mode,
            topic=request.topic,
            selected_papers=request.selected_papers[:-1],
            dimensions=request.dimensions,
            index_policy=request.index_policy,
            analysis_policy=request.analysis_policy,
        )

    runner = BenchmarkRunner(output_root=tmp_path.resolve(), plan=plan, manifests=manifests)
    with pytest.raises(ValueError, match="selected-paper leakage"):
        runner.run(
            request_factory=leaking_request,
            reservation_factory=lambda _: Reservation.zero(),
            executor=_FixtureBoundary(),
        )


def test_pricing_drift_and_private_payload_are_rejected() -> None:
    suite = load_accepted_suite(CASES, QUESTIONS)
    by_pair, _ = _manifests(suite)
    key = next(iter(by_pair))
    by_pair[key] = by_pair[key].with_normative_changes(pricing_policy_id="9" * 64)
    with pytest.raises(ValueError, match="pricing policy drift"):
        RunnerPlan.create(
            suite=suite,
            manifests=by_pair,
            execution_mode="dry_run",
            budget=BudgetLimits(0, 0, 0, 0, 0, "0"),
        )

    _, _, manifests = _plan()
    manifest = next(iter(manifests.values()))
    item = _plan()[1].items[0]
    request = _request(item, manifest)
    with pytest.raises(ValueError):
        OfflineReviewFixture.create(
            request=request,
            outcome="success",
            literature_review=("api" + "_key=" + "sk" + "-proj-" + "1" * 24),
        )


def test_default_gradio_source_does_not_import_or_expose_evaluation_runner() -> None:
    source = "\n".join(
        path.read_text(encoding="utf-8") for path in sorted((ROOT / "app").rglob("*.py"))
    )
    assert "src.evaluation" not in source
    assert "BenchmarkRunner" not in source


def test_local_receipt_serialization_failure_closes_without_uncaught_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, plan, manifests = _plan()
    boundary = _FixtureBoundary()

    def fail_serialization(self: ExecutionReceipt) -> bytes:
        raise ValueError("floating-point values are forbidden")

    monkeypatch.setattr(ExecutionReceipt, "canonical_bytes", fail_serialization)
    records = BenchmarkRunner(
        output_root=tmp_path.resolve(),
        plan=plan,
        manifests=manifests,
    ).run(
        request_factory=_request,
        reservation_factory=lambda _: Reservation.zero(),
        executor=boundary,
    )

    assert records[0].status == "failed"
    assert records[0].diagnostic_code == "local_receipt_serialization_failed"
    assert {record.status for record in records[1:]} == {"not_executed"}
    failure = (tmp_path / f"runner-failure-{records[0].item_id}.json").read_text(
        encoding="utf-8"
    )
    assert "local_receipt_serialization" in failure
