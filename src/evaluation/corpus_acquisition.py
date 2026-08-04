"""Reacquire and rebuild the private exact-five benchmark corpus from arXiv PDFs.

The generated PDFs, chunks, and FAISS artifacts remain under ``data/evaluation`` and are
therefore excluded from Git. This module deliberately reuses the accepted ingestion and
indexing boundaries instead of maintaining a second benchmark-only parser or chunker.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from src.evaluation.benchmark_cases import BenchmarkSuiteV2
from src.evaluation.corpus_readiness import (
    DEFAULT_CREATED_AT,
    DirectoryArtifactReader,
    PreparedBenchmarkCorpus,
    prepare_benchmark_corpus,
)


class BenchmarkCorpusAcquisitionError(RuntimeError):
    """Stable failure at the exact-five network/cache acquisition boundary."""


def _authority_papers(suite: BenchmarkSuiteV2) -> tuple[dict[str, Any], ...]:
    authority = suite.value["corpus_authority"]
    papers = tuple(dict(value) for value in authority["papers"])
    expected = tuple(str(value) for value in authority["ordered_paper_ids"])
    observed = tuple(str(value["paper_id"]) for value in papers)
    if expected != observed:
        raise BenchmarkCorpusAcquisitionError("frozen paper order is inconsistent")
    return papers


def _copy_cached_pdfs(
    papers: tuple[dict[str, Any], ...],
    *,
    source_cache: Path,
    target_cache: Path,
) -> None:
    target_cache.mkdir(parents=True, exist_ok=True)
    for paper in papers:
        paper_id = str(paper["paper_id"])
        candidates = (
            source_cache / f"{paper_id}.pdf",
            source_cache / f"{paper_id.replace('/', '_')}.pdf",
        )
        source = next((path for path in candidates if path.is_file()), None)
        if source is None:
            raise BenchmarkCorpusAcquisitionError(
                f"the application cache does not contain {paper_id}"
            )
        shutil.copyfile(source, target_cache / f"{paper_id}.pdf")


def _download_exact_pdfs(
    papers: tuple[dict[str, Any], ...],
    *,
    target_cache: Path,
) -> None:
    from src.ingestion.pdf_downloader import download_pdfs

    requests = [
        {
            "id": str(paper["paper_id"]),
            "pdf_url": f"https://arxiv.org/pdf/{paper['paper_id']}.pdf",
        }
        for paper in papers
    ]
    results = download_pdfs(requests, cache_dir=str(target_cache))
    unavailable = [
        str(paper["id"])
        for paper in results
        if not isinstance(paper.get("local_pdf_path"), str)
    ]
    if unavailable:
        raise BenchmarkCorpusAcquisitionError(
            "exact benchmark PDFs could not be downloaded: " + ", ".join(unavailable)
        )


def _build_chunks(
    papers: tuple[dict[str, Any], ...],
    *,
    cache_root: Path,
) -> list[dict[str, Any]]:
    from src.indexing.chunker import chunk_text
    from src.ingestion.pdf_parser import parse_pdf

    chunks: list[dict[str, Any]] = []
    for paper in papers:
        paper_id = str(paper["paper_id"])
        path = cache_root / f"{paper_id}.pdf"
        parsed = parse_pdf(str(path))
        if not isinstance(parsed, Mapping) or parsed.get("is_scanned") is True:
            raise BenchmarkCorpusAcquisitionError(f"exact PDF could not be parsed: {paper_id}")
        paper_chunks = chunk_text(
            dict(parsed),
            {
                "id": paper_id,
                "paper_id": paper_id,
                "title": str(paper["title"]),
                "authors": list(paper["authors"]),
                "year": int(paper["year"]),
            },
            chunk_size=512,
            overlap=64,
        )
        if len(paper_chunks) != int(paper["chunk_count"]):
            raise BenchmarkCorpusAcquisitionError(
                f"chunk count drift for {paper_id}: "
                f"observed {len(paper_chunks)}, expected {paper['chunk_count']}"
            )
        chunks.extend(paper_chunks)
    return chunks


def _build_index(
    chunks: list[dict[str, Any]],
    *,
    index_root: Path,
    progress: bool,
) -> None:
    from src.retrieval.indexer import build_index, embed_chunks, save_index

    embeddings = embed_chunks(chunks, show_progress_bar=progress)
    index = build_index(embeddings)
    save_index(index, chunks, index_root)


def acquire_benchmark_corpus(
    *,
    suite: BenchmarkSuiteV2,
    private_root: str | Path,
    receipt_path: str | Path | None = None,
    created_at: str = DEFAULT_CREATED_AT,
    application_cache: str | Path | None = None,
    download: bool = False,
    progress: bool = True,
    downloader: Callable[[tuple[dict[str, Any], ...], Path], None] | None = None,
) -> PreparedBenchmarkCorpus:
    """Rebuild Task 1 from either the application PDF cache or exact arXiv URLs.

    Exactly one of ``application_cache`` or ``download`` must be selected. The output is
    validated by :func:`prepare_benchmark_corpus`, including frozen PDF hashes, paper order,
    per-paper chunk counts, metadata alignment, and FAISS structure.
    """

    if not isinstance(suite, BenchmarkSuiteV2):
        raise TypeError("suite must be a BenchmarkSuiteV2")
    if (application_cache is None) == (not download):
        raise ValueError("select exactly one of application_cache or download")

    papers = _authority_papers(suite)
    with tempfile.TemporaryDirectory(prefix="structlitrag-benchmark-v2-") as temporary:
        source_root = Path(temporary)
        cache_root = source_root / "data" / "cache"
        chunks_root = source_root / "data" / "chunks"
        index_root = source_root / "data" / "index"
        cache_root.mkdir(parents=True, exist_ok=True)
        chunks_root.mkdir(parents=True, exist_ok=True)

        if application_cache is not None:
            _copy_cached_pdfs(
                papers,
                source_cache=Path(application_cache),
                target_cache=cache_root,
            )
        elif downloader is not None:
            downloader(papers, cache_root)
        else:
            _download_exact_pdfs(papers, target_cache=cache_root)

        try:
            chunks = _build_chunks(papers, cache_root=cache_root)
            (chunks_root / "chunks.json").write_text(
                json.dumps(chunks, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
            _build_index(chunks, index_root=index_root, progress=progress)
        except BenchmarkCorpusAcquisitionError:
            raise
        except Exception as exc:
            raise BenchmarkCorpusAcquisitionError(
                "exact benchmark corpus/index rebuild failed"
            ) from exc

        return prepare_benchmark_corpus(
            suite=suite,
            reader=DirectoryArtifactReader(source_root),
            private_root=private_root,
            receipt_path=receipt_path,
            created_at=created_at,
        )


__all__ = [
    "BenchmarkCorpusAcquisitionError",
    "acquire_benchmark_corpus",
]
