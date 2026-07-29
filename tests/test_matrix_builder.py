"""Deterministic pure-contract tests for the evidence-derived literature matrix."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from src.application.models import AnalysisRun
from src.dimensions import CANONICAL_DIMENSIONS
from src.output.matrix_builder import (
    MATRIX_SCHEMA_VERSION,
    LiteratureMatrix,
    build_literature_matrix,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "application"
CORPUS_ID = "a" * 64
OTHER_CORPUS_ID = "9" * 64
INDEX_ID = "b" * 64
SOFTWARE_COMMIT = "4968b4571efdbda00585d9e54419d973eb8879d1"
CLIENT_POLICY_ID = "c" * 64
PROMPT_HASHES = {
    "extraction": "d" * 64,
    "synthesis": "e" * 64,
    "repair": "f" * 64,
}
HAIKU_MODEL = {"id": "claude-haiku-test", "revision": "2026-01-01"}
SONNET_MODEL = {"id": "claude-sonnet-test", "revision": "2026-01-02"}
TOPIC = "deterministic attention"
PAPERS = (
    {
        "paper_id": "1809.04281v3",
        "title": "Synthetic Attention Study",
        "authors": ["A. Smith"],
        "year": 2018,
    },
    {
        "paper_id": "2002.00741v1",
        "title": "Synthetic Temporal Study",
        "authors": ["B. Lee"],
        "year": 2020,
    },
)


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _result(
    dimension: str,
    *,
    fixture: str = "success",
    synthesis_marker: str | None = None,
) -> dict[str, Any]:
    result = _fixture(fixture)
    result["topic"] = TOPIC
    result["dimension"] = dimension
    if synthesis_marker is not None:
        result["synthesis"] = synthesis_marker
    snapshot: list[dict[str, Any]] = []
    registry: list[dict[str, Any]] = []
    for rank, paper in enumerate(PAPERS, start=1):
        paper_id = str(paper["paper_id"])
        summary = result["paper_summaries"].get(paper_id)
        if not isinstance(summary, dict):
            continue
        chunk_id = f"{paper_id}:0001"
        retrieval_ref = f"retrieval:{rank:04d}:{chunk_id}"
        grounding_key = "Smith2018" if rank == 1 else "Lee2020"
        summary.update(
            {
                "paper_id": paper_id,
                "provenance_status": "available",
                "grounding_key": grounding_key,
                "source_chunk_ids": [chunk_id],
                "retrieval_refs": [retrieval_ref],
            }
        )
        snapshot.append(
            {
                "retrieval_ref": retrieval_ref,
                "chunk_id": chunk_id,
                "paper_id": paper_id,
                "score": 1.0 - rank / 10,
                "text_ref": f"chunk:{chunk_id}",
                "char_offset": None if rank == 2 else rank * 10,
            }
        )
        registry.append(
            {
                "paper_id": paper_id,
                "grounding_key": grounding_key,
                "render_number": rank,
            }
        )
    result["retrieval_snapshot"] = snapshot
    result["citation_registry"] = registry
    return result


def _run(
    dimension: str,
    *,
    suffix: str,
    fixture: str = "success",
    corpus_id: str = CORPUS_ID,
    topic: str = TOPIC,
    synthesis_marker: str | None = None,
) -> AnalysisRun:
    result = _result(dimension, fixture=fixture, synthesis_marker=synthesis_marker)
    result["topic"] = topic
    run = AnalysisRun.from_sprint2_result(
        result,
        corpus_id=corpus_id,
        index_id=INDEX_ID,
        software_commit=SOFTWARE_COMMIT,
        started_at="2026-07-29T10:00:00Z",
        completed_at="2026-07-29T10:00:03Z",
        haiku_model=HAIKU_MODEL,
        sonnet_model=SONNET_MODEL,
        prompt_hashes=PROMPT_HASHES,
        client_policy_id=CLIENT_POLICY_ID,
        retrieval_policy_version="dimension-retrieval-v1",
        extraction_policy_version="haiku-extraction-v1",
        synthesis_policy_version="sonnet-synthesis-v1",
    )
    record = run.to_dict()
    record["run_id"] = f"{run.logical_run_key[:12]}-20260729T100000Z-{suffix}"
    return AnalysisRun.from_dict(record)


def _selection(runs: list[AnalysisRun]) -> dict[str, str]:
    return {run.request.dimension: run.run_id for run in runs}


def _build(
    runs: list[AnalysisRun],
    *,
    selection: dict[str, str] | None = None,
    papers: tuple[dict[str, Any], ...] = PAPERS,
    topic: str | None = TOPIC,
) -> LiteratureMatrix:
    return build_literature_matrix(
        corpus_id=CORPUS_ID,
        paper_registry=papers,
        completed_runs=runs,
        selected_run_ids=selection or {},
        topic=topic,
    )


def test_complete_matrix_has_every_coordinate_in_exact_order() -> None:
    runs = [
        _run(dimension, suffix=f"run{index:03d}")
        for index, dimension in enumerate(CANONICAL_DIMENSIONS, start=1)
    ]

    matrix = _build(runs, selection=_selection(runs))

    assert matrix.schema_version == MATRIX_SCHEMA_VERSION == 1
    assert matrix.dimensions == CANONICAL_DIMENSIONS
    assert [paper.paper_id for paper in matrix.papers] == [
        "1809.04281v3",
        "2002.00741v1",
    ]
    assert len(matrix.cells) == len(PAPERS) * len(CANONICAL_DIMENSIONS)
    assert [(cell.paper_id, cell.dimension) for cell in matrix.cells] == [
        (paper["paper_id"], dimension) for paper in PAPERS for dimension in CANONICAL_DIMENSIONS
    ]
    assert tuple(dimension for dimension, _ in matrix.selected_run_ids) == CANONICAL_DIMENSIONS
    assert {cell.state for cell in matrix.cells} == {"evidence"}
    assert all(cell.run_id is not None for cell in matrix.cells)
    assert all(cell.source_chunk_ids and cell.retrieval_refs for cell in matrix.cells)


def test_sparse_and_non_contiguous_selections_make_complete_not_run_columns() -> None:
    empty = _build([], topic=None)
    assert len(empty.cells) == 10
    assert {cell.state for cell in empty.cells} == {"not_run"}
    assert all(cell.run_id is None and cell.summary is None for cell in empty.cells)

    method = _run("Method", suffix="method01")
    results = _run("Results", suffix="results1")
    sparse = _build(
        [results, method],
        selection={"Results": results.run_id, "Method": method.run_id},
    )
    by_dimension = {
        dimension: [cell for cell in sparse.cells if cell.dimension == dimension]
        for dimension in CANONICAL_DIMENSIONS
    }
    assert {cell.state for cell in by_dimension["Method"]} == {"evidence"}
    assert {cell.state for cell in by_dimension["Results"]} == {"evidence"}
    for dimension in ("Problem", "Dataset", "Limitations"):
        assert {cell.state for cell in by_dimension[dimension]} == {"not_run"}


def test_unavailable_is_distinct_from_not_run_and_never_copies_placeholder_text() -> None:
    results = _run("Results", suffix="unavail1", fixture="unavailable_evidence")
    matrix = _build([results], selection={"Results": results.run_id})

    unavailable = [cell for cell in matrix.cells if cell.dimension == "Results"]
    not_run = [cell for cell in matrix.cells if cell.dimension == "Method"]
    assert {cell.state for cell in unavailable} == {"unavailable"}
    assert {cell.state for cell in not_run} == {"not_run"}
    assert all(cell.summary is None for cell in unavailable)
    assert all(cell.evidence_status == "unavailable" for cell in unavailable)


def test_partial_and_degraded_extraction_fields_are_preserved_without_state_collapse() -> None:
    run = _run("Method", suffix="partial1", fixture="partial")
    matrix = _build([run], selection={"Method": run.run_id})
    cells = [cell for cell in matrix.cells if cell.dimension == "Method"]

    fallback = next(cell for cell in cells if cell.paper_id == "1809.04281v3")
    model = next(cell for cell in cells if cell.paper_id == "2002.00741v1")
    assert fallback.state == "evidence"
    assert fallback.run_status == "partial"
    assert fallback.extraction_status == "degraded"
    assert fallback.generation_mode == "local_fallback"
    assert fallback.fallback_reason == "extraction_failure"
    assert fallback.model is None
    assert model.extraction_status == "success"
    assert model.generation_mode == "claude_haiku"
    assert model.model == "claude-haiku-test"


def test_final_synthesis_never_enters_matrix_cell_text() -> None:
    marker = "FINAL-SYNTHESIS-MUST-NEVER-BE-A-MATRIX-CELL"
    run = _run("Method", suffix="isolate1", synthesis_marker=marker)
    matrix = _build([run], selection={"Method": run.run_id})

    serialized_cells = json.dumps(
        [cell.to_dict() for cell in matrix.cells],
        ensure_ascii=False,
        sort_keys=True,
    )
    assert marker not in serialized_cells
    assert "The paper applies self-attention to sequence modeling." in serialized_cells


def test_exact_duplicate_instance_selection_does_not_collapse_logical_runs() -> None:
    first = _run("Method", suffix="first001")
    second_record = first.to_dict()
    second_record["run_id"] = f"{first.logical_run_key[:12]}-20260729T100000Z-second02"
    second_record["sprint2_result"]["paper_summaries"]["1809.04281v3"]["summary"] = (
        "Second exact paid execution."
    )
    second = AnalysisRun.from_dict(second_record)

    first_matrix = _build([second, first], selection={"Method": first.run_id})
    second_matrix = _build([first, second], selection={"Method": second.run_id})
    first_cell = next(
        cell
        for cell in first_matrix.cells
        if cell.paper_id == "1809.04281v3" and cell.dimension == "Method"
    )
    second_cell = next(
        cell
        for cell in second_matrix.cells
        if cell.paper_id == "1809.04281v3" and cell.dimension == "Method"
    )
    assert first.logical_run_key == second.logical_run_key
    assert first.run_id != second.run_id
    assert first_cell.run_id == first.run_id
    assert second_cell.run_id == second.run_id
    assert first_cell.summary != second_cell.summary


@pytest.mark.parametrize(
    ("runs", "selection", "topic", "match"),
    [
        (lambda: [], {"Method": "unknown-run"}, TOPIC, "unknown selected run_id"),
        (
            lambda: [_run("Method", suffix="wrongdim")],
            lambda runs: {"Results": runs[0].run_id},
            TOPIC,
            "selected run dimension",
        ),
        (
            lambda: [_run("Method", suffix="wrongcor", corpus_id=OTHER_CORPUS_ID)],
            lambda runs: {"Method": runs[0].run_id},
            TOPIC,
            "selected run corpus",
        ),
        (
            lambda: [_run("Method", suffix="wrongtop", topic="another topic")],
            lambda runs: {"Method": runs[0].run_id},
            TOPIC,
            "selected run topic",
        ),
    ],
)
def test_invalid_exact_run_selections_fail_closed(
    runs: Any,
    selection: Any,
    topic: str,
    match: str,
) -> None:
    resolved_runs = runs()
    resolved_selection = selection(resolved_runs) if callable(selection) else selection
    with pytest.raises(ValueError, match=match):
        _build(resolved_runs, selection=resolved_selection, topic=topic)


def test_duplicate_run_and_paper_identities_fail_closed() -> None:
    run = _run("Method", suffix="duplicate")
    with pytest.raises(ValueError, match="duplicate completed run_id"):
        _build([run, run], selection={"Method": run.run_id})
    with pytest.raises(ValueError, match="duplicate paper_id"):
        _build([], papers=(PAPERS[0], copy.deepcopy(PAPERS[0])), topic=None)


def test_unknown_analysis_only_paper_fails_and_missing_manifest_paper_is_structural() -> None:
    unknown_record = _run("Method", suffix="unknown1").to_dict()
    unknown_record["sprint2_result"]["paper_summaries"]["unknown-paper"] = copy.deepcopy(
        unknown_record["sprint2_result"]["paper_summaries"]["1809.04281v3"]
    )
    unknown_record["sprint2_result"]["paper_summaries"]["unknown-paper"]["paper_id"] = (
        "unknown-paper"
    )
    unknown_record["sprint2_result"]["paper_summaries"]["unknown-paper"]["provenance_status"] = (
        "unavailable"
    )
    unknown_record["sprint2_result"]["paper_summaries"]["unknown-paper"]["source_chunk_ids"] = []
    unknown_record["sprint2_result"]["paper_summaries"]["unknown-paper"]["retrieval_refs"] = []
    unknown = AnalysisRun.from_dict(unknown_record)
    with pytest.raises(ValueError, match="analysis paper is absent"):
        _build([unknown], selection={"Method": unknown.run_id})

    missing_record = _run("Method", suffix="missing1").to_dict()
    del missing_record["sprint2_result"]["paper_summaries"]["2002.00741v1"]
    missing_record["sprint2_result"]["n_papers"] = 1
    missing = AnalysisRun.from_dict(missing_record)
    matrix = _build([missing], selection={"Method": missing.run_id})
    cell = next(
        cell
        for cell in matrix.cells
        if cell.paper_id == "2002.00741v1" and cell.dimension == "Method"
    )
    assert cell.state == "structural_error"
    assert cell.run_id == missing.run_id
    assert cell.summary is None
    assert cell.source_chunk_ids == ()


def test_malformed_evidence_and_citation_identity_fail_closed() -> None:
    malformed = _run("Method", suffix="malform").to_dict()
    malformed["sprint2_result"]["paper_summaries"]["1809.04281v3"]["evidence_status"] = "usable"
    malformed["sprint2_result"]["paper_summaries"]["1809.04281v3"]["summary"] = None
    run = AnalysisRun.from_dict(malformed)
    matrix = _build([run], selection={"Method": run.run_id})
    cell = next(
        cell
        for cell in matrix.cells
        if cell.paper_id == "1809.04281v3" and cell.dimension == "Method"
    )
    assert cell.state == "structural_error"

    invalid_registry = _run("Method", suffix="citation").to_dict()
    invalid_registry["sprint2_result"]["citation_registry"][1]["grounding_key"] = "Smith2018"
    invalid = AnalysisRun.from_dict(invalid_registry)
    with pytest.raises(ValueError, match="citation registry"):
        _build([invalid], selection={"Method": invalid.run_id})

    unknown_citation_record = _run("Method", suffix="citeunkn").to_dict()
    unknown_citation_record["sprint2_result"]["citation_registry"].append(
        {
            "paper_id": "unknown-paper",
            "grounding_key": "Unknown2026",
            "render_number": 3,
        }
    )
    unknown_citation = AnalysisRun.from_dict(unknown_citation_record)
    with pytest.raises(ValueError, match="citation paper is absent"):
        _build([unknown_citation], selection={"Method": unknown_citation.run_id})


def test_provenance_and_citation_identities_remain_exact_and_separate() -> None:
    run = _run("Method", suffix="trace001")
    matrix = _build([run], selection={"Method": run.run_id})
    cell = next(
        cell
        for cell in matrix.cells
        if cell.paper_id == "1809.04281v3" and cell.dimension == "Method"
    )
    assert cell.run_id == run.run_id
    assert cell.paper_id == "1809.04281v3"
    assert cell.retrieval_refs == ("retrieval:0001:1809.04281v3:0001",)
    assert cell.source_chunk_ids == ("1809.04281v3:0001",)
    assert cell.provenance_status == "available"
    assert cell.grounding_key == "Smith2018"
    assert cell.render_number == 1
    assert "page" not in cell.to_dict()
    assert "confidence" not in cell.to_dict()


def test_legacy_provenance_stays_unavailable_without_fabricated_links() -> None:
    legacy = _fixture("success")
    legacy["topic"] = TOPIC
    run = _run("Method", suffix="legacy01")
    record = run.to_dict()
    record["sprint2_result"] = legacy
    record["retrieval_snapshot"] = []
    restored = AnalysisRun.from_dict(record)
    matrix = _build([restored], selection={"Method": restored.run_id})
    cell = next(
        cell
        for cell in matrix.cells
        if cell.paper_id == "1809.04281v3" and cell.dimension == "Method"
    )
    assert cell.provenance_status == "unavailable"
    assert cell.source_chunk_ids == ()
    assert cell.retrieval_refs == ()
    assert cell.render_number is None


def test_repeated_builds_and_plain_serialization_are_deterministic_and_non_mutating() -> None:
    problem = _run("Problem", suffix="problem1")
    method = _run("Method", suffix="method02")
    runs = [method, problem]
    papers = tuple(reversed(copy.deepcopy(PAPERS)))
    selection = {"Method": method.run_id, "Problem": problem.run_id}
    before_runs = [run.to_dict() for run in runs]
    before_papers = copy.deepcopy(papers)
    before_selection = copy.deepcopy(selection)

    first = _build(runs, papers=papers, selection=selection)
    second = _build(
        list(reversed(runs)), papers=papers, selection=dict(reversed(selection.items()))
    )

    assert first == second
    assert first.to_dict() == second.to_dict()
    assert json.dumps(first.to_dict(), sort_keys=True) == json.dumps(
        second.to_dict(), sort_keys=True
    )
    assert [run.to_dict() for run in runs] == before_runs
    assert papers == before_papers
    assert selection == before_selection
    serialized = json.dumps(first.to_dict(), sort_keys=True)
    assert "created_at" not in serialized
    assert "generated_at" not in serialized
