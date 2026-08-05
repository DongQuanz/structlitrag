"""Offline tests for deterministic, privacy-safe evaluation identities."""

from __future__ import annotations

import copy

import pytest

from src.application.models import identity_digest
from src.evaluation.dry_run import build_synthetic_dry_run_manifest
from src.evaluation.manifest import EnvironmentFingerprint, EvaluationManifest
from src.evaluation.records import PricingPolicy, UsageRecord
from src.evaluation.retention import validate_resume_compatibility

COMMIT = "d0c5ad3e99c7f4d5bb82190f41df48a1f5d319ef"


def manifest() -> EvaluationManifest:
    return build_synthetic_dry_run_manifest(software_commit=COMMIT)


def test_manifest_is_byte_deterministic_and_normalizes_nonnormative_order() -> None:
    first = manifest()
    second_value = copy.deepcopy(first.to_dict())
    second_value["selected_papers"].reverse()
    second_value["dimensions"].reverse()
    second_value["expected_artifact_roles"].reverse()
    second_value["policy_versions"] = dict(reversed(second_value["policy_versions"].items()))
    second = EvaluationManifest.from_dict(second_value)

    assert second.manifest_id == first.manifest_id
    assert second.canonical_bytes() == first.canonical_bytes()
    assert second.dimensions == ("Problem", "Method", "Dataset", "Results", "Limitations")


def test_manifest_rejects_duplicate_papers_dimensions_and_unsupported_source() -> None:
    original = manifest().to_dict()
    duplicate_papers = copy.deepcopy(original)
    duplicate_papers["selected_papers"].append(duplicate_papers["selected_papers"][0])
    with pytest.raises(ValueError, match="duplicate selected paper"):
        EvaluationManifest.from_dict(duplicate_papers)

    duplicate_dimensions = copy.deepcopy(original)
    duplicate_dimensions["dimensions"].append("Problem")
    with pytest.raises(ValueError, match="duplicate selected dimensions"):
        EvaluationManifest.from_dict(duplicate_dimensions)

    unsupported_source = copy.deepcopy(original)
    unsupported_source["source_mode"] = "live_magic"
    with pytest.raises(ValueError, match="unsupported source_mode"):
        EvaluationManifest.from_dict(unsupported_source)


def test_manifest_rejects_unknown_top_level_field_and_noncanonical_json() -> None:
    value = manifest().to_dict()
    value["created_at"] = "2026-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="unknown fields"):
        EvaluationManifest.from_dict(value)

    pretty = manifest().to_json().replace(",", ", ", 1)
    with pytest.raises(ValueError, match="canonical JSON"):
        EvaluationManifest.from_json(pretty)


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("software_commit", "a" * 40),
        ("source_mode", "topic_selected"),
        ("dimensions", ["Problem", "Method"]),
        ("pricing_policy_id", "a" * 64),
    ],
)
def test_normative_manifest_changes_change_identity_and_block_resume(
    field: str, changed: object
) -> None:
    original = manifest()
    candidate = original.with_normative_changes(**{field: changed})

    assert candidate.manifest_id != original.manifest_id
    with pytest.raises(ValueError, match=f"resume_incompatible:{field}"):
        validate_resume_compatibility(original, candidate)


def test_paper_corpus_index_model_prompt_and_provider_changes_block_resume() -> None:
    original = manifest()
    values: list[tuple[str, object]] = []

    papers = copy.deepcopy(original.to_dict()["selected_papers"])
    papers[0]["source_version"] = "v2"
    values.append(("selected_papers", papers))

    corpus = copy.deepcopy(original.corpus)
    index = copy.deepcopy(original.index)
    corpus["corpus_id"] = "a" * 64
    index["corpus_id"] = "a" * 64
    values.append(("corpus", corpus))

    changed_index = copy.deepcopy(original.index)
    changed_index["generation"] = "generation-v2"
    values.append(("index", changed_index))

    models = copy.deepcopy(original.models)
    models["synthesis"]["revision"] = "v2"
    values.append(("models", models))

    prompts = copy.deepcopy(original.prompt_hashes)
    prompts["repair"] = "b" * 64
    values.append(("prompt_hashes", prompts))

    provider = copy.deepcopy(original.client_policy)
    provider["mode"] = "interactive"
    provider["max_transport_retries"] = 1
    provider["policy_id"] = identity_digest(
        {
            "identity_type": "client_policy",
            "identity_version": 1,
            "timeout_seconds": provider["timeout_seconds"],
            "max_transport_retries": provider["max_transport_retries"],
            "repair_attempt_limit": provider["repair_attempt_limit"],
            "mode": provider["mode"],
        }
    )
    values.append(("client_policy", provider))

    for field, changed in values:
        changes = {field: changed}
        if field == "corpus":
            changes["index"] = index
        candidate = original.with_normative_changes(**changes)
        assert candidate.manifest_id != original.manifest_id
        with pytest.raises(ValueError, match=f"resume_incompatible:{field}"):
            validate_resume_compatibility(original, candidate)


def test_environment_fingerprint_is_deterministic_and_private_fields_are_rejected() -> None:
    first = EnvironmentFingerprint.create(
        python={"implementation": "CPython", "version": "3.11.9"},
        platform={"os_family": "Linux", "machine": "x86_64"},
        packages=[{"name": "zeta", "version": "2"}, {"name": "alpha", "version": "1"}],
        application_versions={"workspace": 1, "analysis": 1},
    )
    second = EnvironmentFingerprint.create(
        python={"version": "3.11.9", "implementation": "CPython"},
        platform={"machine": "x86_64", "os_family": "Linux"},
        packages=[{"version": "1", "name": "alpha"}, {"version": "2", "name": "zeta"}],
        application_versions={"analysis": 1, "workspace": 1},
    )
    assert first == second
    assert "/home/" not in str(first.to_dict())

    bad = first.to_dict()
    bad["platform"]["hostname"] = "private-host"
    with pytest.raises(ValueError, match="platform fingerprint fields"):
        EnvironmentFingerprint.from_dict(bad)

    bad = first.to_dict()
    bad["packages"][0]["version"] = "/home/private/editable"
    with pytest.raises(ValueError, match="paths are forbidden"):
        EnvironmentFingerprint.from_dict(bad)


def test_dry_run_usage_uses_nulls_instead_of_measured_zero_placeholders() -> None:
    usage = UsageRecord.not_executed()
    assert usage.status == "not_executed"
    assert usage.total_tokens is None
    assert usage.monetary_cost is None

    value = usage.to_dict()
    value["logical_provider_calls"] = 0
    with pytest.raises(ValueError, match="null metrics"):
        UsageRecord.from_dict(value)


def test_observed_and_computed_usage_are_consistent_and_version_pricing() -> None:
    observed = UsageRecord.measured(
        status="observed",
        logical_provider_calls=2,
        transport_attempts=3,
        successful_attempts=2,
        failed_attempts=1,
        input_tokens=1000,
        output_tokens=250,
        elapsed_ms=1500,
        monetary_cost="0.0125",
        currency="usd",
    )
    assert observed.total_tokens == 1250
    assert observed.currency == "USD"

    pricing = PricingPolicy.create(
        currency="USD",
        unit_tokens=1_000_000,
        input_rate="3.00",
        output_rate="15.00",
    )
    computed = UsageRecord.measured(
        status="conservatively_computed",
        logical_provider_calls=1,
        transport_attempts=1,
        successful_attempts=1,
        failed_attempts=0,
        input_tokens=1000,
        output_tokens=100,
        elapsed_ms=500,
        pricing_policy=pricing,
    )
    assert computed.pricing_policy_id == pricing.policy_id
    assert computed.monetary_cost == pricing.compute_cost(input_tokens=1000, output_tokens=100)


@pytest.mark.parametrize(
    "change",
    [
        {"input_tokens": -1},
        {"total_tokens": 99},
        {"monetary_cost": "0"},
        {"monetary_cost": "NaN"},
        {"monetary_cost": "Infinity"},
    ],
)
def test_invalid_or_placeholder_measured_usage_is_rejected(change: dict[str, object]) -> None:
    value = UsageRecord.measured(
        status="observed",
        logical_provider_calls=1,
        transport_attempts=1,
        successful_attempts=1,
        failed_attempts=0,
        input_tokens=10,
        output_tokens=5,
        elapsed_ms=1,
        monetary_cost="0.1",
        currency="USD",
    ).to_dict()
    value.update(change)
    with pytest.raises(ValueError):
        UsageRecord.from_dict(value)


def test_computed_usage_requires_pricing_policy() -> None:
    with pytest.raises(ValueError, match="requires a frozen pricing policy"):
        UsageRecord.measured(
            status="conservatively_computed",
            logical_provider_calls=1,
            transport_attempts=1,
            successful_attempts=1,
            failed_attempts=0,
            input_tokens=10,
            output_tokens=5,
            elapsed_ms=1,
        )
