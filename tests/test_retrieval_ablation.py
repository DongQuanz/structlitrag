"""Focused tests for the retrieval-only ablation contract."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.evaluation.retrieval_ablation import (
    RankedChunk,
    RetrievalAblationContext,
    RetrievalAblationError,
    RetrievalAblationPlan,
    retrieval_ablation_preflight,
    retrieval_ablation_status,
    score_retrieval,
)

ROOT = Path(__file__).resolve().parents[1]


def test_retrieval_ablation_plan_is_frozen_one_factor_at_a_time() -> None:
    plan = RetrievalAblationPlan.from_path(ROOT / "benchmark" / "retrieval_ablation_v2.json")

    assert plan.protocol_version == "retrieval-ablation-v2"
    assert plan.query_policy_version == "dimension-retrieval-v1"
    assert plan.paper_selection_policy == "coverage-first-then-ranked-fill-v1"
    assert tuple(config.key for config in plan.configurations) == (
        "baseline",
        "chunk-256",
        "chunk-768",
        "overlap-32",
        "overlap-128",
        "top-k-3",
        "top-k-10",
        "embedding-l12",
    )
    assert len({config.materialization_id for config in plan.configurations}) == 6
    assert plan.configurations[0].embedding.model == "all-MiniLM-L6-v2"
    assert plan.configurations[-1].embedding.model == "all-MiniLM-L12-v2"


def test_retrieval_ablation_plan_rejects_identity_drift(tmp_path: Path) -> None:
    value = json.loads(
        (ROOT / "benchmark" / "retrieval_ablation_v2.json").read_text(encoding="utf-8")
    )
    value["search_k"] = 49
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(RetrievalAblationError, match="identity mismatch"):
        RetrievalAblationPlan.from_path(path)


def test_paper_level_metrics_use_primary_and_context_relevance() -> None:
    metrics = score_retrieval(
        labels={"p1": 2, "p2": 2, "p3": 1, "p4": 0, "p5": 0},
        ranked_chunks=(
            RankedChunk("c1", "p3", 0.9),
            RankedChunk("c2", "p1", 0.8),
            RankedChunk("c3", "p1", 0.7),
            RankedChunk("c4", "p4", 0.6),
        ),
        total_paper_count=5,
        latency_ms=12.34567,
    )

    assert metrics["primary_recall"] == 0.5
    assert metrics["context_recall"] == pytest.approx(2 / 3, abs=1e-8)
    assert metrics["graded_precision"] == 0.5
    assert metrics["mrr_primary"] == 0.5
    assert metrics["paper_coverage"] == 0.6
    assert metrics["chunk_redundancy"] == 0.25
    assert metrics["retrieved_chunk_count"] == 4
    assert metrics["unique_paper_count"] == 3
    assert metrics["retrieval_latency_ms"] == 12.3457


def test_private_ablation_retrieval_maximizes_five_paper_coverage() -> None:
    import numpy as np

    from src.evaluation.retrieval_ablation import _retrieve

    metadata = tuple(
        {"chunk_id": chunk_id, "paper_id": paper_id}
        for chunk_id, paper_id in (
            ("p1-a", "p1"),
            ("p1-b", "p1"),
            ("p2-a", "p2"),
            ("p2-b", "p2"),
            ("p3-a", "p3"),
            ("p4-a", "p4"),
            ("p5-a", "p5"),
        )
    )
    chunks = tuple(
        {"chunk_id": item["chunk_id"], "text": "method evidence"} for item in metadata
    )

    class FakeIndex:
        ntotal = len(metadata)

        def search(self, _vector, _count):
            return (
                np.asarray([[0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93]], dtype="float32"),
                np.asarray([[0, 1, 2, 3, 4, 5, 6]], dtype="int64"),
            )

    class FakeModel:
        def encode(self, *_args, **_kwargs):
            return np.asarray([[1.0, 0.0]], dtype="float32")

    ranked, _ = _retrieve(
        SimpleNamespace(index=FakeIndex(), metadata=metadata, chunks=chunks),
        model=FakeModel(),
        query="attention method",
        dimension="Method",
        top_k=5,
        search_k=7,
        max_chunks_per_paper=2,
    )

    assert [item.paper_id for item in ranked] == ["p1", "p2", "p3", "p4", "p5"]


def test_preflight_reports_no_provider_calls_and_eighty_retrieval_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = RetrievalAblationPlan.from_path(ROOT / "benchmark" / "retrieval_ablation_v2.json")
    pdf_root = tmp_path / "pdf-cache"
    pdf_root.mkdir()
    paper_ids = tuple(f"paper-{index}" for index in range(5))
    for paper_id in paper_ids:
        (pdf_root / f"{paper_id}.pdf").write_bytes(b"%PDF-local")
    monkeypatch.setattr(
        "src.evaluation.retrieval_ablation.importlib.util.find_spec",
        lambda _name: object(),
    )
    context = RetrievalAblationContext(
        repository_root=tmp_path,
        private_root=tmp_path,
        output_root=tmp_path / "output",
        suite=SimpleNamespace(
            suite_id="s" * 64,
            ordered_paper_ids=paper_ids,
        ),
        prepared=SimpleNamespace(
            receipt={"readiness_id": "r" * 64},
            corpus_manifest=SimpleNamespace(corpus_id="c" * 64),
        ),
        plan=plan,
        software_commit="a" * 40,
        questions=tuple({"question_id": str(index)} for index in range(10)),
    )

    result = retrieval_ablation_preflight(context)

    assert result["question_count"] == 10
    assert result["configuration_count"] == 8
    assert result["retrieval_run_count"] == 80
    assert result["unique_index_materialization_count"] == 6
    assert result["provider_calls_required"] == 0
    assert result["paper_selection_policy"] == "coverage-first-then-ranked-fill-v1"
    assert result["execution_ready"] is True


def test_status_is_explicit_before_and_after_completion(tmp_path: Path) -> None:
    assert retrieval_ablation_status(tmp_path)["completed"] is False

    (tmp_path / "retrieval-ablation-manifest.json").write_text(
        json.dumps(
            {
                "completed": True,
                "plan_id": "p" * 64,
                "item_count": 80,
                "configuration_count": 8,
                "paper_selection_policy": "coverage-first-then-ranked-fill-v1",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "retrieval-ablation-summary.json").write_text("{}", encoding="utf-8")

    status = retrieval_ablation_status(tmp_path)
    assert status["completed"] is True
    assert status["item_count"] == 80
    assert status["configuration_count"] == 8


def test_execute_path_produces_eighty_content_free_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.evaluation.retrieval_ablation as module
    from src.evaluation.retrieval_ablation import MaterializedIndex

    plan = RetrievalAblationPlan.from_path(ROOT / "benchmark" / "retrieval_ablation_v2.json")
    paper_ids = ("p1", "p2", "p3", "p4", "p5")
    questions = tuple(
        {
            "question_id": f"Q{index:03d}",
            "topic": f"topic {index}",
            "dimension": ("Problem", "Method", "Dataset", "Results", "Limitations")[index % 5],
            "paper_relevance": [
                {"paper_id": paper_id, "label": 2 if offset < 2 else 0, "note": None}
                for offset, paper_id in enumerate(paper_ids)
            ],
        }
        for index in range(10)
    )
    context = RetrievalAblationContext(
        repository_root=tmp_path,
        private_root=tmp_path / "private",
        output_root=tmp_path / "output",
        suite=SimpleNamespace(
            suite_id="s" * 64,
            ordered_paper_ids=paper_ids,
            question_set=SimpleNamespace(question_set_id="q" * 64),
        ),
        prepared=SimpleNamespace(
            receipt={"readiness_id": "r" * 64},
            corpus_manifest=SimpleNamespace(corpus_id="c" * 64),
        ),
        plan=plan,
        software_commit="a" * 40,
        questions=questions,
    )
    context.output_root.mkdir(parents=True)
    for config in plan.configurations:
        paths = module._materialization_paths(context, config.materialization_id)
        paths["root"].mkdir(parents=True, exist_ok=True)
        paths["index"].write_bytes(b"index")

    monkeypatch.setattr(
        module,
        "retrieval_ablation_preflight",
        lambda _context: {"execution_ready": True},
    )
    monkeypatch.setattr(module, "_model", lambda *_args, **_kwargs: object())

    def fake_materialization(_context, config):
        return MaterializedIndex(
            materialization_id=config.materialization_id,
            config=config,
            chunks=(),
            metadata=(),
            index=SimpleNamespace(ntotal=5),
            manifest={
                "chunk_count": 5,
                "vector_count": 5,
                "dimension": 384,
                "build_elapsed_ms": 1.0,
                "source": "test_materialization",
            },
        )

    monkeypatch.setattr(module, "_load_cached_materialization", fake_materialization)
    monkeypatch.setattr(
        module,
        "_retrieve",
        lambda *_args, **_kwargs: (
            (
                RankedChunk("c1", "p1", 0.9),
                RankedChunk("c2", "p2", 0.8),
                RankedChunk("c3", "p3", 0.7),
            ),
            2.5,
        ),
    )

    result = module.execute_retrieval_ablation(context, offline=True)

    assert result["manifest"]["completed"] is True
    assert result["manifest"]["item_count"] == 80
    assert len(result["configurations"]) == 8
    items = json.loads(
        (context.output_root / "retrieval-ablation-items.json").read_text(encoding="utf-8")
    )
    assert len(items) == 80
    assert all("text" not in item for item in items)
    assert retrieval_ablation_status(context.output_root)["completed"] is True
