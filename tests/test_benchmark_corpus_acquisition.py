from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.evaluation import BenchmarkSuiteV2
from src.evaluation import corpus_acquisition


def test_acquisition_requires_exactly_one_source(tmp_path: Path) -> None:
    suite = BenchmarkSuiteV2.from_paths(
        "benchmark/cases_v2.json", "benchmark/questions_v2.json"
    )
    with pytest.raises(ValueError):
        corpus_acquisition.acquire_benchmark_corpus(
            suite=suite,
            private_root=tmp_path / "private",
        )
    with pytest.raises(ValueError):
        corpus_acquisition.acquire_benchmark_corpus(
            suite=suite,
            private_root=tmp_path / "private",
            application_cache=tmp_path,
            download=True,
        )


def test_acquisition_rebuilds_from_application_cache(monkeypatch, tmp_path: Path) -> None:
    suite = BenchmarkSuiteV2.from_paths(
        "benchmark/cases_v2.json", "benchmark/questions_v2.json"
    )
    cache = tmp_path / "app-cache"
    cache.mkdir()
    papers = suite.value["corpus_authority"]["papers"]
    for paper in papers:
        (cache / f"{paper['paper_id']}.pdf").write_bytes(b"%PDF" + b"x" * 11000)

    fake_chunks = [{"paper_id": paper["paper_id"]} for paper in papers]
    monkeypatch.setattr(corpus_acquisition, "_build_chunks", lambda *_args, **_kwargs: fake_chunks)
    monkeypatch.setattr(corpus_acquisition, "_build_index", lambda *_args, **_kwargs: None)

    observed = {}

    def fake_prepare(**kwargs):
        reader = kwargs["reader"]
        for paper in papers:
            assert reader.read(f"data/cache/{paper['paper_id']}.pdf").startswith(b"%PDF")
        observed["private_root"] = Path(kwargs["private_root"])
        return SimpleNamespace(
            receipt={
                "readiness_id": "a" * 64,
                "suite_id": suite.suite_id,
                "paper_set_id": suite.value["corpus_authority"]["paper_set_id"],
                "validation": {"execution_ready": True},
            },
            corpus_manifest=SimpleNamespace(corpus_id="b" * 64, papers=papers),
            index_manifest=SimpleNamespace(index_id="c" * 64, chunk_count=179),
            private_root=Path(kwargs["private_root"]),
        )

    monkeypatch.setattr(corpus_acquisition, "prepare_benchmark_corpus", fake_prepare)
    result = corpus_acquisition.acquire_benchmark_corpus(
        suite=suite,
        private_root=tmp_path / "private",
        application_cache=cache,
        progress=False,
    )
    assert result.receipt["validation"]["execution_ready"] is True
    assert observed["private_root"] == tmp_path / "private"


def test_acquisition_download_mode_uses_exact_frozen_order(monkeypatch, tmp_path: Path) -> None:
    suite = BenchmarkSuiteV2.from_paths(
        "benchmark/cases_v2.json", "benchmark/questions_v2.json"
    )
    expected = tuple(suite.value["corpus_authority"]["ordered_paper_ids"])
    observed: list[str] = []

    def fake_download(papers, cache_root):
        observed.extend(str(paper["paper_id"]) for paper in papers)
        cache_root.mkdir(parents=True, exist_ok=True)
        for paper in papers:
            (cache_root / f"{paper['paper_id']}.pdf").write_bytes(b"%PDF" + b"x" * 11000)

    monkeypatch.setattr(corpus_acquisition, "_build_chunks", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(corpus_acquisition, "_build_index", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        corpus_acquisition,
        "prepare_benchmark_corpus",
        lambda **kwargs: SimpleNamespace(
            receipt={"validation": {"execution_ready": True}},
            private_root=Path(kwargs["private_root"]),
        ),
    )

    result = corpus_acquisition.acquire_benchmark_corpus(
        suite=suite,
        private_root=tmp_path / "private",
        download=True,
        progress=False,
        downloader=fake_download,
    )

    assert tuple(observed) == expected
    assert result.receipt["validation"]["execution_ready"] is True
