"""Offline contract tests for the frozen paired review benchmark v2."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from src.application.models import canonical_json
from src.evaluation.benchmark_cases import (
    BENCHMARK_PROTOCOL_VERSION,
    BenchmarkQuestionSetV2,
    BenchmarkSuiteV2,
)

ROOT = Path(__file__).parents[1]
CASES_PATH = ROOT / "benchmark" / "cases_v2.json"
QUESTIONS_PATH = ROOT / "benchmark" / "questions_v2.json"
LEGACY_QUESTIONS_PATH = ROOT / "benchmark" / "questions.json"
LEGACY_QUESTIONS_CANONICAL_SHA256 = (
    "9e966bab03bcc6e6f51145cec94ab16660e6e410fe5c3ef4ad4cfddaf00690a3"
)
PAPER_IDS = (
    "1809.04281v3",
    "2002.00741v1",
    "2206.03003v2",
    "2209.15001v3",
    "2309.01692v1",
)


def suite() -> BenchmarkSuiteV2:
    return BenchmarkSuiteV2.from_paths(CASES_PATH, QUESTIONS_PATH)


def case_value() -> dict[str, Any]:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


def question_value() -> dict[str, Any]:
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


def encoded(value: dict[str, Any]) -> bytes:
    return json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"


def load_values(cases: dict[str, Any], questions: dict[str, Any] | None = None) -> BenchmarkSuiteV2:
    question_bytes = QUESTIONS_PATH.read_bytes() if questions is None else encoded(questions)
    if questions is not None:
        cases = copy.deepcopy(cases)
        cases["question_artifact"]["sha256"] = hashlib.sha256(question_bytes).hexdigest()
    return BenchmarkSuiteV2.from_bytes(
        encoded(cases),
        question_bytes=question_bytes,
    )


def test_frozen_suite_loads_with_exact_inventory_pairing_and_budget() -> None:
    frozen = suite()

    assert frozen.suite_id == "9f003d616556c23b2aab295f5c6247e91f7128506ea57f8e4b539a0d73c98eeb"
    assert frozen.ordered_paper_ids == PAPER_IDS
    assert len(frozen.case_ids) == 6
    assert len(frozen.question_set.question_ids) == 10
    assert frozen.question_set.support_subset_question_ids == (
        "RBV2-Q001",
        "RBV2-Q003",
        "RBV2-Q005",
        "RBV2-Q007",
        "RBV2-Q009",
    )

    protocol = frozen.value["protocol"]
    assert protocol["protocol_version"] == BENCHMARK_PROTOCOL_VERSION
    assert protocol["budget"] == {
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
        "paid_execution_authorized": False,
        "monetary_budget_usd": "0",
    }
    assert protocol["live_discovery_smoke"] == {
        "included": False,
        "authoritative": False,
        "network_budget_requests": 0,
    }

    for item in frozen.value["cases"]:
        assert [source["source_mode"] for source in item["source_pair"]] == [
            "fixed_local",
            "arxiv_replay",
        ]
        assert all(
            tuple(source["ordered_paper_ids"]) == PAPER_IDS for source in item["source_pair"]
        )
        assert all(
            tuple(source["expected_source_ids"]) == PAPER_IDS for source in item["source_pair"]
        )
        assert len({source["paper_set_id"] for source in item["source_pair"]}) == 1
        assert not any(
            source["dynamic_search_order_authoritative"] for source in item["source_pair"]
        )


def test_question_authority_covers_two_items_per_dimension_and_every_paper() -> None:
    frozen = suite()
    questions = frozen.question_set.value["questions"]

    for dimension in ("Problem", "Method", "Dataset", "Results", "Limitations"):
        assert sum(item["dimension"] == dimension for item in questions) == 2
    for item in questions:
        assert tuple(label["paper_id"] for label in item["paper_relevance"]) == PAPER_IDS
        assert item["reference_audit_status"] == "audited_pre_output"
        assert item["ambiguity_status"] == "clear"
        assert tuple(item["source_paper_ids"]) == tuple(
            label["paper_id"] for label in item["paper_relevance"] if label["label"] == 2
        )


def test_question_artifact_hash_and_legacy_v1_are_frozen_independently() -> None:
    cases = case_value()
    question_bytes = QUESTIONS_PATH.read_bytes()
    legacy_questions = json.loads(LEGACY_QUESTIONS_PATH.read_text(encoding="utf-8"))

    questions = BenchmarkQuestionSetV2.from_bytes(question_bytes)
    assert (
        cases["question_artifact"]["sha256"]
        == hashlib.sha256(questions.canonical_bytes()).hexdigest()
    )
    assert (
        hashlib.sha256(canonical_json(legacy_questions).encode("utf-8")).hexdigest()
        == LEGACY_QUESTIONS_CANONICAL_SHA256
    )
    assert not set(PAPER_IDS) & {
        paper_id for question in legacy_questions for paper_id in question["source_papers"]
    }
    assert "2605." not in CASES_PATH.read_text(encoding="utf-8")
    assert "2605." not in QUESTIONS_PATH.read_text(encoding="utf-8")


def test_question_set_standalone_loader_is_strict_and_deterministic() -> None:
    questions = BenchmarkQuestionSetV2.from_path(QUESTIONS_PATH)
    reparsed = BenchmarkQuestionSetV2.from_bytes(questions.canonical_bytes())

    assert reparsed == questions
    assert reparsed.question_set_id == questions.question_set_id


def test_duplicate_case_ids_and_keys_are_rejected() -> None:
    value = case_value()
    value["cases"][1] = copy.deepcopy(value["cases"][0])

    with pytest.raises(ValueError, match="keys and IDs must be unique"):
        load_values(value)


def test_unversioned_paper_id_is_rejected_before_identity_use() -> None:
    value = case_value()
    value["corpus_authority"]["papers"][0]["paper_id"] = "1809.04281"

    with pytest.raises(ValueError, match="explicitly versioned arXiv"):
        load_values(value)


def test_mixed_source_authority_is_rejected() -> None:
    value = case_value()
    value["cases"][0]["source_pair"][1]["authority_id"] = value["corpus_authority"]["authority_id"]

    with pytest.raises(ValueError, match="does not match its source authority"):
        load_values(value)


@pytest.mark.parametrize("field", ["ordered_paper_ids", "expected_source_ids"])
def test_changed_paired_paper_identity_or_order_is_rejected(field: str) -> None:
    value = case_value()
    value["cases"][2]["source_pair"][1][field].reverse()

    with pytest.raises(ValueError, match="differs from frozen paper order"):
        load_values(value)


def test_changed_source_pair_order_is_rejected() -> None:
    value = case_value()
    value["cases"][0]["source_pair"].reverse()

    with pytest.raises(ValueError, match="fixed_local then arxiv_replay"):
        load_values(value)


@pytest.mark.parametrize("dimension", ["Impact", "problem", ""])
def test_noncanonical_dimensions_are_rejected(dimension: str) -> None:
    value = case_value()
    value["cases"][1]["dimensions"] = [dimension]

    with pytest.raises(ValueError, match="dimensions"):
        load_values(value)


@pytest.mark.parametrize(
    ("field", "unsafe", "expected"),
    [
        (
            "inclusion_rationale",
            "C:" + "\\Users\\private\\paper.txt",
            "private paths",
        ),
        ("rights_posture", "api" + "_key=super-secret-value", "secret-shaped"),
    ],
)
def test_paths_and_secret_shaped_values_are_rejected(
    field: str, unsafe: str, expected: str
) -> None:
    value = case_value()
    value["cases"][0][field] = unsafe

    with pytest.raises(ValueError, match=expected):
        load_values(value)


@pytest.mark.parametrize("raw_field", ["paper_text", "chunk_text", "model_output"])
def test_raw_text_and_generated_output_fields_are_rejected(raw_field: str) -> None:
    value = case_value()
    value["corpus_authority"]["papers"][0][raw_field] = "forbidden content"

    with pytest.raises(ValueError, match="unknown fields"):
        load_values(value)


def test_question_file_hash_drift_is_rejected() -> None:
    questions = QUESTIONS_PATH.read_bytes().replace(
        b"Attention design trade-offs", b"Attention-design trade-offs", 1
    )

    with pytest.raises(ValueError, match="question set identity mismatch"):
        BenchmarkSuiteV2.from_bytes(CASES_PATH.read_bytes(), question_bytes=questions)


def test_question_artifact_identity_ignores_nonsemantic_json_whitespace() -> None:
    questions = QUESTIONS_PATH.read_bytes().replace(
        b'"schema_version": 2', b'"schema_version":  2', 1
    )

    assert (
        BenchmarkSuiteV2.from_bytes(CASES_PATH.read_bytes(), question_bytes=questions).suite_id
        == suite().suite_id
    )


def test_case_hash_drift_is_rejected() -> None:
    value = case_value()
    value["cases"][0]["inclusion_rationale"] += " Changed after freeze."

    with pytest.raises(ValueError, match="case_id mismatch"):
        load_values(value)


def test_protocol_hash_and_budget_drift_are_rejected() -> None:
    value = case_value()
    value["protocol"]["budget"]["max_logical_provider_calls"] = 141

    with pytest.raises(ValueError, match="frozen bound"):
        load_values(value)


def test_post_output_support_subset_cannot_be_changed_in_place() -> None:
    questions = question_value()
    questions["support_subset_question_ids"][0] = "RBV2-Q002"

    with pytest.raises(ValueError, match="first audited ID per dimension"):
        load_values(case_value(), questions)


def test_duplicate_json_keys_are_rejected() -> None:
    duplicate = (
        CASES_PATH.read_text(encoding="utf-8")
        .replace(
            '{\n  "schema_version": 2,',
            '{\n  "schema_version": 2,\n  "schema_version": 2,',
            1,
        )
        .encode("utf-8")
    )

    with pytest.raises(ValueError, match="duplicate JSON key"):
        BenchmarkSuiteV2.from_bytes(duplicate, question_bytes=QUESTIONS_PATH.read_bytes())


def test_t01_authority_truthfully_requires_later_private_preparation() -> None:
    frozen = suite()
    authority = frozen.value["corpus_authority"]

    assert authority["local_evidence"]["current_runtime_paper_count"] == 10
    assert authority["local_evidence"]["selected_paper_count"] == 5
    assert authority["local_evidence"]["corpus_manifest_present"] is False
    assert authority["preparation"]["execution_ready"] is False
    assert set(authority["redistribution"].values()) == {"prohibited"}
    assert frozen.value["replay_authority"]["network_required"] is False
