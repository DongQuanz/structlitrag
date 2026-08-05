from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.retrieval import retriever


class _FakeIndex:
    def __init__(
        self,
        scores: list[float],
        indices: list[int] | None = None,
        ntotal: int | None = None,
    ) -> None:
        self._scores = scores
        self._indices = indices if indices is not None else list(range(len(scores)))
        self.ntotal = len(scores) if ntotal is None else ntotal
        self.search_calls: list[tuple[np.ndarray, int]] = []

    def search(self, query_vector: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        self.search_calls.append((query_vector, count))
        return (
            np.asarray([self._scores[:count]], dtype=np.float32),
            np.asarray([self._indices[:count]], dtype=np.int64),
        )


def _metadata(chunk_id: str, paper_id: str, title: str | None = None) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "paper_id": paper_id,
        "title": title or f"Title {paper_id}",
        "authors": [f"Author {paper_id}"],
        "year": 2020,
    }


def _write_chunks(
    tmp_path: Path,
    metadata: list[dict[str, Any]],
    missing_text_ids: set[str] | None = None,
    texts: dict[str, str] | None = None,
) -> Path:
    missing_text_ids = missing_text_ids or set()
    texts = texts or {}
    chunks = [
        {
            "chunk_id": item["chunk_id"],
            "text": texts.get(
                str(item["chunk_id"]),
                f"Original text for {item['chunk_id']}",
            ),
        }
        for item in metadata
        if item.get("chunk_id") and item["chunk_id"] not in missing_text_ids
    ]
    path = tmp_path / "chunks.json"
    path.write_text(json.dumps(chunks), encoding="utf-8")
    return path


def _retrieve(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    metadata: list[dict[str, Any]],
    scores: list[float],
    indices: list[int] | None = None,
    ntotal: int | None = None,
    top_k: int = 5,
    search_k: int = 50,
    missing_text_ids: set[str] | None = None,
    texts: dict[str, str] | None = None,
    dimension: str = "Method",
) -> tuple[list[dict[str, Any]], _FakeIndex, list[str]]:
    index = _FakeIndex(scores=scores, indices=indices, ntotal=ntotal)
    chunks_path = _write_chunks(
        tmp_path,
        metadata,
        missing_text_ids=missing_text_ids,
        texts=texts,
    )
    embedded_queries: list[str] = []

    def fake_embed(query: str) -> np.ndarray:
        embedded_queries.append(query)
        return np.asarray([[1.0, 0.0]], dtype=np.float32)

    monkeypatch.setattr(retriever, "_load_faiss_index", lambda _path: (index, metadata))
    monkeypatch.setattr(retriever, "_embed_query", fake_embed)

    result = retriever.retrieve(
        topic="vision transformer",
        dimension=dimension,
        index_dir="unused-index",
        chunks_path=str(chunks_path),
        top_k=top_k,
        search_k=search_k,
    )
    return result, index, embedded_queries


@pytest.mark.parametrize("dimension", retriever.VALID_DIMENSIONS)
def test_all_canonical_dimensions_select_their_query_template(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dimension: str,
) -> None:
    metadata = [_metadata("chunk-1", "paper-1")]
    result, _, embedded_queries = _retrieve(
        monkeypatch,
        tmp_path,
        metadata=metadata,
        scores=[0.9],
        top_k=1,
        dimension=dimension,
    )

    assert len(result) == 1
    assert embedded_queries == [
        retriever.DIMENSION_QUERIES[dimension].format(topic="vision transformer")
    ]


def test_results_query_explicitly_targets_reported_experimental_evidence() -> None:
    template = retriever.DIMENSION_QUERIES["Results"]

    assert "experimental results" in template
    assert "quantitative performance metrics" in template
    assert "benchmark comparison" in template
    assert "ablation study" in template
    assert "outperforms baseline" in template


@pytest.mark.parametrize("dimension", ["Unknown", "method", ""])
def test_invalid_or_noncanonical_dimensions_fail_clearly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dimension: str,
) -> None:
    monkeypatch.setattr(
        retriever,
        "_load_faiss_index",
        lambda _path: pytest.fail("index must not load for an invalid dimension"),
    )

    with pytest.raises(ValueError, match="Invalid dimension"):
        retriever.retrieve(
            topic="vision transformer",
            dimension=dimension,
            chunks_path=str(tmp_path / "unused.json"),
        )


def test_results_preserve_faiss_ranking_score_and_metadata_alignment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    metadata = [
        _metadata("chunk-a", "paper-a", "Paper A"),
        _metadata("chunk-b", "paper-b", "Paper B"),
        _metadata("chunk-c", "paper-c", "Paper C"),
    ]
    result, _, _ = _retrieve(
        monkeypatch,
        tmp_path,
        metadata=metadata,
        scores=[0.95, 0.80, 0.55],
        top_k=3,
    )

    assert [item["score"] for item in result] == pytest.approx([0.95, 0.80, 0.55])
    assert [item["chunk_id"] for item in result] == ["chunk-a", "chunk-b", "chunk-c"]
    assert [item["title"] for item in result] == ["Paper A", "Paper B", "Paper C"]
    assert [item["text"] for item in result] == [
        "Original text for chunk-a",
        "Original text for chunk-b",
        "Original text for chunk-c",
    ]


def test_tied_scores_keep_stable_faiss_candidate_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    metadata = [
        _metadata("chunk-a", "paper-a"),
        _metadata("chunk-b", "paper-b"),
        _metadata("chunk-c", "paper-c"),
    ]
    result, _, _ = _retrieve(
        monkeypatch,
        tmp_path,
        metadata=metadata,
        scores=[0.8, 0.8, 0.7],
        indices=[1, 0, 2],
        top_k=3,
    )

    assert [item["chunk_id"] for item in result] == ["chunk-b", "chunk-a", "chunk-c"]
    assert [item["score"] for item in result] == pytest.approx([0.8, 0.8, 0.7])


def test_results_retrieval_prefers_result_evidence_over_method_only_candidates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    metadata = [
        _metadata("method-high", "paper-method"),
        _metadata("results-b", "paper-b"),
        _metadata("results-c", "paper-c"),
    ]
    result, _, _ = _retrieve(
        monkeypatch,
        tmp_path,
        metadata=metadata,
        scores=[0.99, 0.90, 0.85],
        top_k=2,
        dimension="Results",
        texts={
            "method-high": (
                "We propose an attention architecture and describe its encoder layers "
                "and training procedure."
            ),
            "results-b": (
                "Results in Table 3 report 83.1% accuracy, outperforming every baseline."
            ),
            "results-c": (
                "The experimental evaluation achieves 58.4 mAP and improves prior performance."
            ),
        },
    )

    assert [item["chunk_id"] for item in result] == ["results-b", "results-c"]
    assert [item["score"] for item in result] == pytest.approx([0.90, 0.85])


def test_wide_search_returns_five_chunks_from_three_papers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    metadata = [
        _metadata("p1-a", "paper-1"),
        _metadata("p1-b", "paper-1"),
        _metadata("p1-c", "paper-1"),
        _metadata("p2-a", "paper-2"),
        _metadata("p2-a", "paper-2"),
        _metadata("p2-b", "paper-2"),
        _metadata("p3-a", "paper-3"),
    ]
    result, index, _ = _retrieve(
        monkeypatch,
        tmp_path,
        metadata=metadata,
        scores=[0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93],
        top_k=5,
        search_k=7,
    )

    assert [item["chunk_id"] for item in result] == [
        "p1-a",
        "p2-a",
        "p3-a",
        "p1-b",
        "p2-b",
    ]
    assert len({item["paper_id"] for item in result}) == 3
    assert (
        max(
            sum(item["paper_id"] == paper_id for item in result)
            for paper_id in {item["paper_id"] for item in result}
        )
        == retriever.MAX_CHUNKS_PER_PAPER
    )
    assert len({item["chunk_id"] for item in result}) == len(result)
    assert index.search_calls[0][1] == 7


def test_top_k_five_maximizes_coverage_across_five_papers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    metadata = [
        _metadata("p1-a", "paper-1"),
        _metadata("p1-b", "paper-1"),
        _metadata("p2-a", "paper-2"),
        _metadata("p2-b", "paper-2"),
        _metadata("p3-a", "paper-3"),
        _metadata("p4-a", "paper-4"),
        _metadata("p5-a", "paper-5"),
    ]
    result, _, _ = _retrieve(
        monkeypatch,
        tmp_path,
        metadata=metadata,
        scores=[0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93],
        top_k=5,
        search_k=7,
    )

    assert [item["paper_id"] for item in result] == [
        "paper-1",
        "paper-2",
        "paper-3",
        "paper-4",
        "paper-5",
    ]
    assert len({item["paper_id"] for item in result}) == 5


def test_top_k_one_returns_one_result(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    metadata = [_metadata("chunk-a", "paper-a"), _metadata("chunk-b", "paper-b")]
    result, _, _ = _retrieve(
        monkeypatch,
        tmp_path,
        metadata=metadata,
        scores=[0.9, 0.8],
        top_k=1,
    )

    assert [item["chunk_id"] for item in result] == ["chunk-a"]


def test_top_k_larger_than_available_returns_all_available(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    metadata = [_metadata("chunk-a", "paper-a"), _metadata("chunk-b", "paper-b")]
    result, _, _ = _retrieve(
        monkeypatch,
        tmp_path,
        metadata=metadata,
        scores=[0.9, 0.8],
        top_k=10,
    )

    assert len(result) == 2


def test_search_k_smaller_than_top_k_still_searches_for_requested_count(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    metadata = [
        _metadata("chunk-a", "paper-a"),
        _metadata("chunk-b", "paper-b"),
        _metadata("chunk-c", "paper-c"),
    ]
    result, index, _ = _retrieve(
        monkeypatch,
        tmp_path,
        metadata=metadata,
        scores=[0.9, 0.8, 0.7],
        top_k=3,
        search_k=1,
    )

    assert len(result) == 3
    assert index.search_calls[0][1] == 3


def test_search_k_larger_than_index_is_capped_at_index_size(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    metadata = [_metadata("chunk-a", "paper-a"), _metadata("chunk-b", "paper-b")]
    _, index, _ = _retrieve(
        monkeypatch,
        tmp_path,
        metadata=metadata,
        scores=[0.9, 0.8],
        top_k=2,
        search_k=100,
    )

    assert index.search_calls[0][1] == 2


@pytest.mark.parametrize(("parameter", "value"), [("top_k", 0), ("top_k", -1), ("search_k", 0)])
def test_nonpositive_limits_fail_before_loading_index(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    parameter: str,
    value: int,
) -> None:
    monkeypatch.setattr(
        retriever,
        "_load_faiss_index",
        lambda _path: pytest.fail("index must not load for invalid limits"),
    )
    kwargs = {"top_k": 5, "search_k": 50, parameter: value}

    with pytest.raises(ValueError, match=parameter):
        retriever.retrieve(
            topic="vision transformer",
            dimension="Method",
            chunks_path=str(tmp_path / "unused.json"),
            **kwargs,
        )


def test_empty_faiss_index_returns_without_loading_text_or_embedding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = _FakeIndex(scores=[], ntotal=0)
    monkeypatch.setattr(retriever, "_load_faiss_index", lambda _path: (index, []))
    monkeypatch.setattr(
        retriever,
        "_load_texts",
        lambda _path: pytest.fail("chunk text must not load for an empty index"),
    )
    monkeypatch.setattr(
        retriever,
        "_embed_query",
        lambda _query: pytest.fail("embedding model must not load for an empty index"),
    )

    result = retriever.retrieve(
        topic="vision transformer",
        dimension="Method",
        index_dir="unused-index",
        chunks_path="unused-chunks",
    )

    assert result == []
    assert index.search_calls == []


def test_empty_faiss_search_result_returns_empty_list(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    metadata = [_metadata("chunk-a", "paper-a")]
    result, _, _ = _retrieve(
        monkeypatch,
        tmp_path,
        metadata=metadata,
        scores=[],
        indices=[],
        ntotal=1,
    )

    assert result == []


def test_missing_source_text_is_explicit_and_controlled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    metadata = [_metadata("chunk-a", "paper-a")]
    with caplog.at_level(logging.WARNING):
        result, _, _ = _retrieve(
            monkeypatch,
            tmp_path,
            metadata=metadata,
            scores=[0.9],
            top_k=1,
            missing_text_ids={"chunk-a"},
        )

    assert result[0]["text"] == ""
    assert "Text not found for chunk_id=chunk-a" in caplog.text


def test_missing_required_metadata_is_skipped_without_malformed_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    incomplete = _metadata("chunk-a", "paper-a")
    del incomplete["title"]
    complete = _metadata("chunk-b", "paper-b")

    with caplog.at_level(logging.WARNING):
        result, _, _ = _retrieve(
            monkeypatch,
            tmp_path,
            metadata=[incomplete, complete],
            scores=[0.9, 0.8],
            top_k=2,
        )

    assert [item["chunk_id"] for item in result] == ["chunk-b"]
    assert "missing required keys title" in caplog.text
    assert set(retriever.REQUIRED_OUTPUT_KEYS).issubset(result[0])


def test_out_of_range_faiss_metadata_position_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    metadata = [_metadata("chunk-a", "paper-a")]
    with caplog.at_level(logging.WARNING):
        result, _, _ = _retrieve(
            monkeypatch,
            tmp_path,
            metadata=metadata,
            scores=[0.9, 0.8],
            indices=[5, 0],
            ntotal=2,
            top_k=2,
        )

    assert [item["chunk_id"] for item in result] == ["chunk-a"]
    assert "out of metadata range" in caplog.text
