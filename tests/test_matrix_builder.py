from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from src.application.models import AnalysisRun, identity_digest
from src.output import (
    CANONICAL_DIMENSIONS,
    LITERATURE_MATRIX_SCHEMA_VERSION,
    build_literature_matrix,
    to_display_rows,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "application"
TOPIC = "attention mechanism transformer"
CORPUS_ID = "a" * 64
INDEX_ID = "b" * 64
OTHER_CORPUS_ID = "c" * 64
OTHER_INDEX_ID = "d" * 64
SOFTWARE_COMMIT = "83b1995400f304c29b9e3cb4a47bcb241890635b"
CLIENT_POLICY_ID = identity_digest(
    {
        "identity_type": "client_policy",
        "identity_version": 1,
        "timeout_seconds": "60",
        "max_transport_retries": 0,
        "repair_attempt_limit": 1,
        "mode": "evaluation",
    }
)
PROMPT_HASHES = {
    "extraction": identity_digest(
        {"identity_type": "prompt", "identity_version": 1, "text": "extract"}
    ),
    "synthesis": identity_digest(
        {"identity_type": "prompt", "identity_version": 1, "text": "synthesize"}
    ),
    "repair": identity_digest({"identity_type": "prompt", "identity_version": 1, "text": "repair"}),
}
HAIKU_MODEL = {"id": "claude-haiku-test", "revision": "2026-01-01"}
SONNET_MODEL = {"id": "claude-sonnet-test", "revision": "2026-01-02"}

CROSS_PAPER_SYNTHESIS = "Both synthetic records report explicit attention mechanisms."

EMPTY_MATRIX = {
    "schema_version": 1,
    "topic": "",
    "corpus_id": "",
    "index_id": "",
    "dimensions_present": [],
    "rows": [],
}
NOT_RUN_CELL = {
    "text": None,
    "evidence_status": "not_run",
    "run_status": None,
    "extraction_status": None,
    "generation_mode": None,
    "fallback_reason": None,
    "error_type": None,
}


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _sprint2_result(
    *,
    dimension: str = "Method",
    paper_summaries: dict[str, Any] | None = None,
    status: str = "success",
    topic: str = TOPIC,
    synthesis: str = CROSS_PAPER_SYNTHESIS,
) -> dict[str, Any]:
    summaries = copy.deepcopy(paper_summaries or {})
    return {
        "topic": topic,
        "dimension": dimension,
        "top_k": 5,
        "n_papers": len(summaries),
        "paper_summaries": summaries,
        "synthesis": synthesis,
        "status": status,
    }


def _run(
    result: dict[str, Any],
    *,
    corpus_id: str = CORPUS_ID,
    index_id: str = INDEX_ID,
) -> AnalysisRun:
    return AnalysisRun.from_sprint2_result(
        result,
        corpus_id=corpus_id,
        index_id=index_id,
        software_commit=SOFTWARE_COMMIT,
        started_at="2026-07-28T01:00:00Z",
        completed_at="2026-07-28T01:00:03Z",
        haiku_model=HAIKU_MODEL,
        sonnet_model=SONNET_MODEL,
        prompt_hashes=PROMPT_HASHES,
        client_policy_id=CLIENT_POLICY_ID,
        retrieval_policy_version="dimension-retrieval-v1",
        extraction_policy_version="haiku-extraction-v1",
        synthesis_policy_version="sonnet-synthesis-v1",
    )


def _fixture_run(name: str, *, dimension: str | None = None) -> AnalysisRun:
    result = _load_fixture(name)
    if dimension is not None:
        result["dimension"] = dimension
    return _run(result)


def _paper(
    *,
    summary: str = "The paper applies self-attention to sequence modeling.",
    title: str | None = "Synthetic Attention Study",
    authors: Any = "A. Smith",
    year: Any = 2018,
    **overrides: Any,
) -> dict[str, Any]:
    paper: dict[str, Any] = {
        "summary": summary,
        "title": title,
        "authors": authors,
        "year": year,
        "evidence_status": "usable",
    }
    paper.update(overrides)
    return paper


def test_empty_input_returns_the_exact_empty_versioned_matrix() -> None:
    assert build_literature_matrix([]) == EMPTY_MATRIX
    assert build_literature_matrix(iter([])) == EMPTY_MATRIX
    assert LITERATURE_MATRIX_SCHEMA_VERSION == 1


def test_one_method_run_creates_all_five_canonical_cells() -> None:
    matrix = build_literature_matrix([_fixture_run("success")])

    assert matrix["schema_version"] == LITERATURE_MATRIX_SCHEMA_VERSION
    assert matrix["topic"] == TOPIC
    assert matrix["corpus_id"] == CORPUS_ID
    assert matrix["index_id"] == INDEX_ID
    assert matrix["dimensions_present"] == ["Method"]
    assert len(matrix["rows"]) == 2

    row = matrix["rows"][0]
    assert row["paper_id"] == "1809.04281v3"
    assert row["title"] == "Synthetic Attention Study"
    assert row["authors"] == "A. Smith"
    assert row["year"] == 2018
    assert tuple(row["dimensions"]) == CANONICAL_DIMENSIONS
    assert row["dimensions"]["Method"] == {
        "text": "The paper applies self-attention to sequence modeling.",
        "evidence_status": "usable",
        "run_status": "success",
        "extraction_status": "success",
        "generation_mode": "claude_haiku",
        "fallback_reason": None,
        "error_type": None,
    }
    for dimension in ("Problem", "Dataset", "Results", "Limitations"):
        assert row["dimensions"][dimension] == NOT_RUN_CELL


def test_multiple_dimensions_merge_summaries_for_the_same_paper() -> None:
    method = _run(
        _sprint2_result(
            dimension="Method",
            paper_summaries={"1809.04281v3": _paper(summary="A self-attention encoder.")},
        )
    )
    dataset = _run(
        _sprint2_result(
            dimension="Dataset",
            paper_summaries={"1809.04281v3": _paper(summary="Evaluated on a synthetic corpus.")},
        )
    )

    matrix = build_literature_matrix([method, dataset])

    assert matrix["dimensions_present"] == ["Method", "Dataset"]
    assert len(matrix["rows"]) == 1
    dimensions = matrix["rows"][0]["dimensions"]
    assert dimensions["Method"]["text"] == "A self-attention encoder."
    assert dimensions["Dataset"]["text"] == "Evaluated on a synthetic corpus."
    assert dimensions["Problem"] == NOT_RUN_CELL


def test_rows_and_dimensions_present_are_deterministically_ordered() -> None:
    method = _run(
        _sprint2_result(
            dimension="Method",
            paper_summaries={
                "2002.00741v1": _paper(title="Synthetic Temporal Study", authors="B. Lee"),
                "1809.04281v3": _paper(),
            },
        )
    )
    limitations = _run(
        _sprint2_result(
            dimension="Limitations",
            paper_summaries={"0704.00001v1": _paper(title="Synthetic Early Study")},
        )
    )
    problem = _run(
        _sprint2_result(
            dimension="Problem",
            paper_summaries={"1809.04281v3": _paper()},
        )
    )

    matrix = build_literature_matrix([method, limitations, problem])
    reordered = build_literature_matrix([problem, method, limitations])

    assert [row["paper_id"] for row in matrix["rows"]] == [
        "0704.00001v1",
        "1809.04281v3",
        "2002.00741v1",
    ]
    assert matrix["dimensions_present"] == ["Problem", "Method", "Limitations"]
    assert reordered == matrix


def test_unavailable_evidence_remains_distinct_from_not_run_evidence() -> None:
    matrix = build_literature_matrix(
        [_fixture_run("success"), _fixture_run("unavailable_evidence")]
    )

    dimensions = matrix["rows"][0]["dimensions"]

    assert dimensions["Results"] == {
        "text": None,
        "evidence_status": "unavailable",
        "run_status": "failed",
        "extraction_status": "success",
        "generation_mode": "claude_haiku",
        "fallback_reason": None,
        "error_type": None,
    }
    assert dimensions["Dataset"] == NOT_RUN_CELL
    assert dimensions["Method"]["evidence_status"] == "usable"


def test_partial_and_degraded_provenance_is_preserved() -> None:
    matrix = build_literature_matrix(
        [_fixture_run("partial"), _fixture_run("degraded", dimension="Dataset")]
    )

    dimensions = matrix["rows"][0]["dimensions"]

    assert dimensions["Method"] == {
        "text": "Retrieved context records a self-attention mechanism.",
        "evidence_status": "usable",
        "run_status": "partial",
        "extraction_status": "degraded",
        "generation_mode": "local_fallback",
        "fallback_reason": "extraction_failure",
        "error_type": "OSError",
    }
    assert dimensions["Dataset"]["run_status"] == "degraded"
    assert dimensions["Dataset"]["evidence_status"] == "usable"
    assert dimensions["Dataset"]["extraction_status"] is None


def test_missing_evidence_status_is_inferred_without_inventing_evidence() -> None:
    method = _run(
        _sprint2_result(
            dimension="Method",
            paper_summaries={
                "1809.04281v3": _paper(summary="N/A", evidence_status=None),
                "2002.00741v1": _paper(
                    summary="  'Insufficient evidence for this dimension.'  ",
                    title="Synthetic Temporal Study",
                    authors="B. Lee",
                    year=2020,
                    evidence_status=None,
                ),
                "3003.00002v1": _paper(
                    summary="Not applicable here",
                    title="Synthetic Third Study",
                    authors="C. Doe",
                    year=2021,
                    evidence_status=None,
                ),
                "4004.00003v1": _paper(
                    summary="A real extracted method sentence.",
                    title="Synthetic Fourth Study",
                    authors="D. Roe",
                    year=2022,
                    evidence_status=None,
                ),
            },
        )
    )

    rows = {row["paper_id"]: row for row in build_literature_matrix([method])["rows"]}

    for paper_id in ("1809.04281v3", "2002.00741v1", "3003.00002v1"):
        cell = rows[paper_id]["dimensions"]["Method"]
        assert cell["evidence_status"] == "unavailable"
        assert cell["text"] is None
    usable = rows["4004.00003v1"]["dimensions"]["Method"]
    assert usable["evidence_status"] == "usable"
    assert usable["text"] == "A real extracted method sentence."


def test_cross_paper_synthesis_never_enters_a_per_paper_cell() -> None:
    matrix = build_literature_matrix([_fixture_run("success")])

    serialized = json.dumps(matrix, ensure_ascii=False)

    assert _load_fixture("success")["synthesis"] not in serialized
    assert "synthesis" not in matrix


def test_duplicate_dimension_raises_value_error() -> None:
    first = _fixture_run("success")
    second = _fixture_run("success")

    with pytest.raises(ValueError, match="duplicate analysis run for dimension 'Method'"):
        build_literature_matrix([first, second])


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("dimension", "Results", "sprint2_result.dimension does not match"),
        ("topic", "graph neural networks", "sprint2_result.topic does not match"),
        ("status", [], "unsupported sprint2_result.status"),
    ],
)
def test_builder_revalidates_mutated_nested_sprint2_contract(
    field: str,
    value: Any,
    message: str,
) -> None:
    run = _fixture_run("success")
    run.sprint2_result[field] = value

    with pytest.raises(ValueError, match=message):
        build_literature_matrix([run])


def test_builder_rejects_non_string_declared_evidence_status() -> None:
    run = _fixture_run("success")
    run.sprint2_result["paper_summaries"]["1809.04281v3"]["evidence_status"] = []

    with pytest.raises(ValueError, match="invalid evidence_status"):
        build_literature_matrix([run])


def test_mixed_topic_raises_value_error() -> None:
    method = _fixture_run("success")
    other = _run(
        _sprint2_result(
            dimension="Results",
            topic="graph neural networks",
            paper_summaries={"1809.04281v3": _paper()},
        )
    )

    with pytest.raises(ValueError, match="conflicting request.topic"):
        build_literature_matrix([method, other])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"corpus_id": OTHER_CORPUS_ID}, "conflicting corpus_id"),
        ({"index_id": OTHER_INDEX_ID}, "conflicting index_id"),
    ],
)
def test_mixed_corpus_or_index_identity_raises_value_error(
    kwargs: dict[str, str],
    message: str,
) -> None:
    method = _fixture_run("success")
    other = _run(
        _sprint2_result(dimension="Results", paper_summaries={"1809.04281v3": _paper()}),
        **kwargs,
    )

    with pytest.raises(ValueError, match=message):
        build_literature_matrix([method, other])


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"title": "A Different Title"}, "conflicting title"),
        ({"authors": "Z. Other"}, "conflicting authors"),
        ({"authors": ["A. Smith", "Z. Other"]}, "conflicting authors"),
        ({"year": 1999}, "conflicting year"),
        ({"year": "1999"}, "conflicting year"),
    ],
)
def test_conflicting_paper_metadata_raises_value_error(
    overrides: dict[str, Any],
    message: str,
) -> None:
    method = _run(_sprint2_result(dimension="Method", paper_summaries={"1809.04281v3": _paper()}))
    results = _run(
        _sprint2_result(
            dimension="Results",
            paper_summaries={"1809.04281v3": _paper(**overrides)},
        )
    )

    with pytest.raises(ValueError, match=message):
        build_literature_matrix([method, results])


@pytest.mark.parametrize(
    ("overrides", "expected_authors", "expected_year"),
    [
        ({"authors": ["A. Smith"], "year": "2018"}, "A. Smith", 2018),
        ({"authors": "  A. Smith  ", "year": 2018}, "A. Smith", 2018),
        ({"title": "  Synthetic Attention Study  "}, "A. Smith", 2018),
    ],
)
def test_equivalent_author_and_year_representations_do_not_raise(
    overrides: dict[str, Any],
    expected_authors: Any,
    expected_year: Any,
) -> None:
    method = _run(_sprint2_result(dimension="Method", paper_summaries={"1809.04281v3": _paper()}))
    results = _run(
        _sprint2_result(
            dimension="Results",
            paper_summaries={"1809.04281v3": _paper(**overrides)},
        )
    )

    row = build_literature_matrix([method, results])["rows"][0]

    assert row["title"] == "Synthetic Attention Study"
    assert row["authors"] == expected_authors
    assert row["year"] == expected_year


@pytest.mark.parametrize(
    "paper",
    [
        {"title": "Synthetic Attention Study", "authors": "A. Smith", "year": 2018},
        {
            "summary": "   ",
            "title": "Synthetic Attention Study",
            "authors": "A. Smith",
            "year": 2018,
        },
        {
            "summary": "",
            "title": "Synthetic Attention Study",
            "authors": "A. Smith",
            "year": 2018,
            "evidence_status": "usable",
        },
        {
            "title": "Synthetic Attention Study",
            "authors": "A. Smith",
            "year": 2018,
            "evidence_status": "usable",
        },
    ],
)
def test_missing_or_empty_usable_summary_raises_value_error(paper: dict[str, Any]) -> None:
    run = _run(_sprint2_result(dimension="Method", paper_summaries={"1809.04281v3": paper}))

    with pytest.raises(ValueError, match="1809.04281v3"):
        build_literature_matrix([run])


def test_to_display_rows_produces_exact_flat_columns_and_labels() -> None:
    matrix = build_literature_matrix(
        [_fixture_run("success"), _fixture_run("unavailable_evidence")]
    )

    display_rows = to_display_rows(matrix)

    assert list(display_rows[0]) == [
        "paper_id",
        "title",
        "authors",
        "year",
        "Problem",
        "Method",
        "Dataset",
        "Results",
        "Limitations",
    ]
    assert display_rows[0] == {
        "paper_id": "1809.04281v3",
        "title": "Synthetic Attention Study",
        "authors": "A. Smith",
        "year": 2018,
        "Problem": "Not run",
        "Method": "The paper applies self-attention to sequence modeling.",
        "Dataset": "Not run",
        "Results": "Evidence unavailable",
        "Limitations": "Not run",
    }
    assert to_display_rows(EMPTY_MATRIX) == []


def test_to_display_rows_joins_author_lists_for_display_only() -> None:
    run = _run(
        _sprint2_result(
            dimension="Method",
            paper_summaries={"1809.04281v3": _paper(authors=["A. Smith", "C. Doe"])},
        )
    )
    matrix = build_literature_matrix([run])

    display_rows = to_display_rows(matrix)

    assert display_rows[0]["authors"] == "A. Smith, C. Doe"
    assert matrix["rows"][0]["authors"] == ["A. Smith", "C. Doe"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda matrix: matrix.pop("schema_version"),
        lambda matrix: matrix.__setitem__("rows", {}),
        lambda matrix: matrix["rows"].__setitem__(0, ["not", "a", "mapping"]),
        lambda matrix: matrix["rows"][0].__setitem__("paper_id", ""),
        lambda matrix: matrix["rows"][0].__setitem__("dimensions", None),
        lambda matrix: matrix["rows"][0].__setitem__("title", {"text": "bad"}),
        lambda matrix: matrix["rows"][0].__setitem__("year", True),
        lambda matrix: matrix["rows"][0].__setitem__("authors", ""),
        lambda matrix: matrix["rows"][0].__setitem__("authors", ["A. Smith", ""]),
        lambda matrix: matrix["rows"][0]["dimensions"].pop("Dataset"),
        lambda matrix: matrix["rows"][0]["dimensions"]["Method"].__setitem__("text", None),
        lambda matrix: matrix["rows"][0]["dimensions"]["Method"].__setitem__(
            "evidence_status", "unknown"
        ),
        lambda matrix: matrix["rows"][0].__setitem__("authors", {"name": "A. Smith"}),
    ],
)
def test_to_display_rows_rejects_malformed_matrices_with_value_error(mutate: Any) -> None:
    matrix = build_literature_matrix([_fixture_run("success")])
    mutate(matrix)

    with pytest.raises(ValueError):
        to_display_rows(matrix)


def test_builder_and_display_conversion_do_not_mutate_inputs() -> None:
    fixture = _load_fixture("success")
    run = _run(fixture)
    fixture_snapshot = copy.deepcopy(fixture)
    run_snapshot = run.to_dict()

    matrix = build_literature_matrix([run])
    matrix_snapshot = copy.deepcopy(matrix)
    display_rows = to_display_rows(matrix)

    assert matrix == matrix_snapshot
    assert fixture == fixture_snapshot
    assert run.to_dict() == run_snapshot
    assert run.to_sprint2_result() == fixture_snapshot

    display_rows[0]["Method"] = "overwritten"
    matrix["rows"][0]["dimensions"]["Method"]["text"] = "overwritten"

    assert fixture == fixture_snapshot
    assert run.to_dict() == run_snapshot
    assert build_literature_matrix([run]) == matrix_snapshot


def test_matrix_is_json_serializable() -> None:
    matrix = build_literature_matrix(
        [_fixture_run("success"), _fixture_run("unavailable_evidence")]
    )

    encoded = json.dumps(matrix, ensure_ascii=False)

    assert json.loads(encoded) == matrix


def test_non_analysis_run_input_raises_type_error() -> None:
    with pytest.raises(TypeError, match="runs\\[0\\] must be an AnalysisRun"):
        build_literature_matrix([{"request": {"dimension": "Method"}}])  # type: ignore[list-item]
