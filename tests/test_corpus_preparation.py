from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import src.application.corpus_preparation as corpus_preparation
import src.ingestion.pdf_downloader as pdf_downloader
from src.application.corpus_preparation import (
    CorpusPreparationConfig,
    CorpusPreparationStatus,
    DownloadArtifact,
    ExpectedAcquisitionAction,
    PaperPreparationState,
    build_prepared_corpus_index,
    corpus_plan_matches,
    execute_corpus_plan,
    prepare_corpus_plan,
)
from src.application.discovery import LiteratureSearchRequest, search_literature
from src.application.index_manifest import IndexBuildConfig
from src.application.models import IDENTITY_VERSION, identity_digest


def _metadata(paper_id: str, year: int) -> dict[str, object]:
    return {
        "id": paper_id,
        "title": f"Study {paper_id}",
        "authors": [f"Author {paper_id}"],
        "year": year,
        "abstract": "Deterministic metadata for offline preparation.",
        "categories": ["cs.IR"],
        "pdf_url": f"https://arxiv.org/pdf/{paper_id}",
    }


def _search_result(ids: tuple[str, ...] = ("2501.00001v1", "2501.00002v2", "2501.00003v1")):
    request = LiteratureSearchRequest.create(topic="evidence retrieval", result_limit=10)
    return search_literature(
        request,
        search_backend=lambda *_: [
            _metadata(paper_id, 2025 - index) for index, paper_id in enumerate(ids)
        ],
    )


def _write_pdf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"%PDF-1.7\n" + b"x" * (10 * 1024))
    return path


def _artifact_snapshot(path: Path) -> dict[str, tuple[str, int]]:
    return {
        item.name: (hashlib.sha256(item.read_bytes()).hexdigest(), item.stat().st_mtime_ns)
        for item in sorted(path.iterdir())
        if item.is_file()
    }


def _downloader(
    paper,
    cache_dir: Path,
    action: ExpectedAcquisitionAction,
) -> DownloadArtifact:
    state = (
        PaperPreparationState.CACHED
        if action is ExpectedAcquisitionAction.CACHE_REUSE
        else PaperPreparationState.DOWNLOADED
    )
    return DownloadArtifact(_write_pdf(cache_dir / f"{paper.paper_id}.pdf"), state)


def _offline_cache_downloader(
    paper,
    cache_dir: Path,
    action: ExpectedAcquisitionAction,
    *,
    fail_ids: frozenset[str] = frozenset(),
) -> DownloadArtifact | None:
    del action
    cached = pdf_downloader.get_cached_path(paper.paper_id, str(cache_dir))
    if cached is not None:
        return DownloadArtifact(Path(cached), PaperPreparationState.CACHED)
    if paper.paper_id in fail_ids:
        return None
    safe_id = paper.paper_id.replace("/", "_")
    return DownloadArtifact(
        _write_pdf(cache_dir / f"{safe_id}.pdf"),
        PaperPreparationState.DOWNLOADED,
    )


def _parser(path: str):
    return {
        "paper_id": Path(path).stem,
        "full_text": "A sufficiently useful deterministic paper body.",
        "page_count": 1,
        "is_scanned": False,
        "char_count": 47,
    }


def _chunker(parsed, metadata, chunk_size, overlap):
    del chunk_size, overlap
    return [
        {
            "chunk_id": f"{metadata['paper_id']}:0000",
            "paper_id": metadata["paper_id"],
            "title": metadata["title"],
            "authors": metadata["authors"],
            "year": metadata["year"],
            "chunk_index": 0,
            "total_chunks": 1,
            "text": parsed["full_text"],
            "token_count": 8,
            "char_offset": 0,
        }
    ]


def _plan(ids: tuple[str, ...] = ("2501.00001v1", "2501.00002v2"), **kwargs):
    result = _search_result()
    return prepare_corpus_plan(result, ids, CorpusPreparationConfig(), **kwargs)


def _search_result_with_metadata(
    *,
    title_label: str | None = None,
    authors_label: str | None = None,
    year_offset: int = 0,
    source_host: str = "arxiv.org",
    result_limit: int = 10,
):
    ids = ("2501.00001v1", "2501.00002v2")
    request = LiteratureSearchRequest.create(
        topic="finalized compatibility",
        result_limit=result_limit,
    )
    rows = []
    for index, paper_id in enumerate(ids):
        row = _metadata(paper_id, 2025 - index + year_offset)
        if title_label is not None:
            row["title"] = f"Study {index} {title_label}"
        if authors_label is not None:
            row["authors"] = [f"Author {index} {authors_label}"]
        row["source_url"] = f"https://{source_host}/abs/{paper_id}"
        rows.append(row)
    return search_literature(request, search_backend=lambda *_: rows)


def _plan_for_result(
    result,
    *,
    config: CorpusPreparationConfig | None = None,
    cached: bool,
    **kwargs,
):
    ids = tuple(paper.paper_id for paper in result.papers)
    return prepare_corpus_plan(
        result,
        ids,
        config or CorpusPreparationConfig(),
        cache_available={paper_id: cached for paper_id in ids},
        **kwargs,
    )


def _execute(plan, workspace_root: Path, **kwargs):
    return execute_corpus_plan(
        plan,
        confirmed_plan_id=plan.plan_id,
        workspace_root=workspace_root,
        downloader=kwargs.pop("downloader", _downloader),
        parser=kwargs.pop("parser", _parser),
        chunker=kwargs.pop("chunker", _chunker),
        created_at=kwargs.pop("created_at", "2026-08-01T00:00:00Z"),
        **kwargs,
    )


def _legacy_circular_candidate_id(prepared, plan, cache_root: Path) -> str:
    papers = []
    for paper in plan.selected_papers:
        digest = hashlib.sha256((cache_root / f"{paper.paper_id}.pdf").read_bytes()).hexdigest()
        papers.append(
            {
                "paper_id": paper.paper_id,
                "source_version": paper.source_version,
                "content_sha256": digest,
            }
        )
    return identity_digest(
        {
            "identity_type": "corpus",
            "identity_version": IDENTITY_VERSION,
            "papers": sorted(papers, key=lambda item: item["paper_id"]),
            "parser": prepared.manifest.parser,
            "chunking": prepared.manifest.chunking,
            "chunks_digest": prepared.manifest.chunks_digest,
        }
    )


def test_exact_plan_freezes_order_metadata_config_actions_and_active_readiness() -> None:
    result = _search_result()
    config = CorpusPreparationConfig(chunk_size=256, overlap=32)
    plan = prepare_corpus_plan(
        result,
        ("2501.00002v2", "2501.00001v1"),
        config,
        cache_available={"2501.00002v2": True},
        active_corpus_id="a" * 64,
        active_index_id="b" * 64,
    )

    assert plan.selected_paper_ids == ("2501.00002v2", "2501.00001v1")
    assert plan.expected_actions == (
        ("2501.00002v2", ExpectedAcquisitionAction.CACHE_REUSE),
        ("2501.00001v1", ExpectedAcquisitionAction.DOWNLOAD),
    )
    assert corpus_plan_matches(
        plan,
        result,
        plan.selected_paper_ids,
        config,
        cache_available={"2501.00002v2": True},
        active_corpus_id="a" * 64,
        active_index_id="b" * 64,
    )
    assert not corpus_plan_matches(
        plan,
        result,
        tuple(reversed(plan.selected_paper_ids)),
        config,
        cache_available={"2501.00002v2": True},
        active_corpus_id="a" * 64,
        active_index_id="b" * 64,
    )
    assert not corpus_plan_matches(
        plan,
        result,
        plan.selected_paper_ids,
        CorpusPreparationConfig(chunk_size=257, overlap=32),
        cache_available={"2501.00002v2": True},
        active_corpus_id="a" * 64,
        active_index_id="b" * 64,
    )
    assert not corpus_plan_matches(
        plan,
        result,
        plan.selected_paper_ids,
        config,
        cache_available={"2501.00002v2": True},
        active_corpus_id="c" * 64,
        active_index_id="b" * 64,
    )


def test_empty_unknown_and_duplicate_selection_are_rejected() -> None:
    result = _search_result()
    config = CorpusPreparationConfig()
    with pytest.raises(ValueError):
        prepare_corpus_plan(result, (), config)
    with pytest.raises(ValueError):
        prepare_corpus_plan(result, ("2501.99999v1",), config)
    with pytest.raises(ValueError):
        prepare_corpus_plan(
            result,
            ("2501.00001v1", "2501.00001v1"),
            config,
        )
    with pytest.raises(ValueError):
        CorpusPreparationConfig(parser_config={"local_path": r"C:\private\paper.pdf"})
    with pytest.raises(ValueError):
        CorpusPreparationConfig(parser_config={"threshold": 0.5})


def test_exact_confirmation_is_required_before_any_acquisition(tmp_path: Path) -> None:
    calls = 0

    def downloader(*args):
        nonlocal calls
        calls += 1
        return _downloader(*args)

    with pytest.raises(ValueError):
        execute_corpus_plan(
            _plan(),
            confirmed_plan_id="0" * 64,
            workspace_root=tmp_path,
            downloader=downloader,
            parser=_parser,
            chunker=_chunker,
        )
    assert calls == 0


def test_partial_download_failure_continues_and_finalizes_two_usable_papers(
    tmp_path: Path,
) -> None:
    plan = _plan(("2501.00001v1", "2501.00002v2", "2501.00003v1"))
    progress: list[tuple[str, PaperPreparationState]] = []

    def downloader(paper, cache_dir, action):
        if paper.paper_id == "2501.00002v2":
            return None
        return _downloader(paper, cache_dir, action)

    result = execute_corpus_plan(
        plan,
        confirmed_plan_id=plan.plan_id,
        workspace_root=tmp_path,
        downloader=downloader,
        parser=_parser,
        chunker=_chunker,
        progress_callback=lambda paper_id, state: progress.append((paper_id, state)),
        created_at="2026-07-31T01:00:00Z",
    )

    assert result.status is CorpusPreparationStatus.READY
    assert result.prepared_corpus is not None
    assert len(result.prepared_corpus.manifest.papers) == 2
    assert [record.final_state for record in result.paper_records] == [
        PaperPreparationState.CHUNKED,
        PaperPreparationState.DOWNLOAD_FAILED,
        PaperPreparationState.CHUNKED,
    ]
    assert not any((tmp_path / "staging").iterdir())
    serialized = json.dumps(result.to_dict())
    assert str(tmp_path) not in serialized
    assert "pdf-cache" not in serialized
    assert progress == [
        ("2501.00001v1", PaperPreparationState.SELECTED),
        ("2501.00001v1", PaperPreparationState.DOWNLOADED),
        ("2501.00001v1", PaperPreparationState.CHUNKED),
        ("2501.00002v2", PaperPreparationState.SELECTED),
        ("2501.00002v2", PaperPreparationState.DOWNLOAD_FAILED),
        ("2501.00003v1", PaperPreparationState.SELECTED),
        ("2501.00003v1", PaperPreparationState.DOWNLOADED),
        ("2501.00003v1", PaperPreparationState.CHUNKED),
    ]


def test_partial_finalized_corpus_retries_missing_paper_and_builds_fuller_corpus(
    tmp_path: Path,
) -> None:
    plan = _plan(("2501.00001v1", "2501.00002v2", "2501.00003v1"))
    failed_ids = {"2501.00002v2"}
    calls: dict[str, list[str]] = {"downloader": [], "parser": [], "chunker": []}

    def downloader(paper, cache_dir, action):
        calls["downloader"].append(paper.paper_id)
        return _offline_cache_downloader(
            paper,
            cache_dir,
            action,
            fail_ids=frozenset(failed_ids),
        )

    def parser(path):
        calls["parser"].append(Path(path).stem)
        return _parser(path)

    def chunker(parsed, metadata, chunk_size, overlap):
        calls["chunker"].append(metadata["paper_id"])
        return _chunker(parsed, metadata, chunk_size, overlap)

    first = _execute(
        plan,
        tmp_path,
        downloader=downloader,
        parser=parser,
        chunker=chunker,
    )
    assert first.status is CorpusPreparationStatus.READY
    assert first.prepared_corpus is not None
    assert [paper["paper_id"] for paper in first.prepared_corpus.manifest.papers] == [
        "2501.00001v1",
        "2501.00003v1",
    ]
    old_workspace = first.prepared_corpus.workspace_dir
    old_snapshot = _artifact_snapshot(old_workspace)

    failed_ids.clear()
    for boundary_calls in calls.values():
        boundary_calls.clear()
    second = _execute(
        plan,
        tmp_path,
        downloader=downloader,
        parser=parser,
        chunker=chunker,
        created_at="2026-08-01T00:01:00Z",
    )

    assert second.status is CorpusPreparationStatus.READY
    assert second.prepared_corpus is not None
    assert [paper["paper_id"] for paper in second.prepared_corpus.manifest.papers] == list(
        plan.selected_paper_ids
    )
    assert calls == {
        "downloader": list(plan.selected_paper_ids),
        "parser": list(plan.selected_paper_ids),
        "chunker": list(plan.selected_paper_ids),
    }
    assert second.paper_records[0].states[1] is PaperPreparationState.CACHED
    assert second.paper_records[1].states[1] is PaperPreparationState.DOWNLOADED
    assert second.paper_records[2].states[1] is PaperPreparationState.CACHED
    assert _artifact_snapshot(old_workspace) == old_snapshot
    assert len(tuple((tmp_path / "corpora").iterdir())) == 2


def test_partial_finalized_corpus_retries_repeated_failure_and_preserves_record(
    tmp_path: Path,
) -> None:
    plan = _plan(("2501.00001v1", "2501.00002v2", "2501.00003v1"))
    failed_ids = frozenset({"2501.00002v2"})
    calls: dict[str, list[str]] = {"downloader": [], "parser": [], "chunker": []}

    def downloader(paper, cache_dir, action):
        calls["downloader"].append(paper.paper_id)
        return _offline_cache_downloader(
            paper,
            cache_dir,
            action,
            fail_ids=failed_ids,
        )

    def parser(path):
        calls["parser"].append(Path(path).stem)
        return _parser(path)

    def chunker(parsed, metadata, chunk_size, overlap):
        calls["chunker"].append(metadata["paper_id"])
        return _chunker(parsed, metadata, chunk_size, overlap)

    first = _execute(
        plan,
        tmp_path,
        downloader=downloader,
        parser=parser,
        chunker=chunker,
    )
    assert first.status is CorpusPreparationStatus.READY
    assert first.prepared_corpus is not None
    old_workspace = first.prepared_corpus.workspace_dir
    old_snapshot = _artifact_snapshot(old_workspace)

    for boundary_calls in calls.values():
        boundary_calls.clear()
    second = _execute(
        plan,
        tmp_path,
        downloader=downloader,
        parser=parser,
        chunker=chunker,
        created_at="2026-08-01T00:01:00Z",
    )

    assert second.status is CorpusPreparationStatus.REUSED
    assert second.prepared_corpus is not None
    assert second.prepared_corpus.manifest.corpus_id == first.prepared_corpus.manifest.corpus_id
    assert [record.paper_id for record in second.paper_records] == list(plan.selected_paper_ids)
    assert [record.final_state for record in second.paper_records] == [
        PaperPreparationState.CHUNKED,
        PaperPreparationState.DOWNLOAD_FAILED,
        PaperPreparationState.CHUNKED,
    ]
    assert second.paper_records[1].error_code == "download_failed"
    assert calls == {
        "downloader": list(plan.selected_paper_ids),
        "parser": ["2501.00001v1", "2501.00003v1"],
        "chunker": ["2501.00001v1", "2501.00003v1"],
    }
    assert _artifact_snapshot(old_workspace) == old_snapshot
    assert len(tuple((tmp_path / "corpora").iterdir())) == 1


def test_complete_corpus_immediate_reuse_skips_work_and_preserves_artifacts(
    tmp_path: Path,
) -> None:
    plan = _plan()
    first = _execute(plan, tmp_path)
    assert first.prepared_corpus is not None
    before = _artifact_snapshot(first.prepared_corpus.workspace_dir)
    calls = {"downloader": 0, "parser": 0, "chunker": 0}

    def forbidden(boundary):
        def invoke(*_args):
            calls[boundary] += 1
            raise AssertionError(f"{boundary} must not run for complete immediate reuse")

        return invoke

    progress: list[tuple[str, PaperPreparationState]] = []
    reused = _execute(
        plan,
        tmp_path,
        downloader=forbidden("downloader"),
        parser=forbidden("parser"),
        chunker=forbidden("chunker"),
        progress_callback=lambda paper_id, state: progress.append((paper_id, state)),
    )

    assert reused.status is CorpusPreparationStatus.REUSED
    assert calls == {"downloader": 0, "parser": 0, "chunker": 0}
    assert progress == [
        (paper_id, state)
        for paper_id in plan.selected_paper_ids
        for state in (
            PaperPreparationState.SELECTED,
            PaperPreparationState.CACHED,
            PaperPreparationState.CHUNKED,
        )
    ]
    assert _artifact_snapshot(first.prepared_corpus.workspace_dir) == before


def test_modern_and_legacy_ids_use_validated_cache_boundary_for_reuse(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ids = ("2501.00001v1", "hep-th/9901001v3", "cs.ai/0510030v1")
    result = _search_result(ids)
    first_plan = prepare_corpus_plan(
        result,
        ids,
        CorpusPreparationConfig(),
        cache_available={paper_id: False for paper_id in ids},
    )
    monkeypatch.setattr(
        pdf_downloader.requests,
        "get",
        lambda *_args, **_kwargs: pytest.fail("legacy cache reuse must make zero HTTP calls"),
    )
    first = _execute(first_plan, tmp_path, downloader=_offline_cache_downloader)
    assert first.status is CorpusPreparationStatus.READY
    assert first.prepared_corpus is not None
    assert sorted(path.name for path in (tmp_path / "pdf-cache").iterdir()) == [
        "2501.00001v1.pdf",
        "cs.ai_0510030v1.pdf",
        "hep-th_9901001v3.pdf",
    ]
    before = _artifact_snapshot(first.prepared_corpus.workspace_dir)
    calls = {"downloader": 0, "parser": 0, "chunker": 0}

    def forbidden(boundary):
        def invoke(*_args):
            calls[boundary] += 1
            raise AssertionError(f"{boundary} must not run for validated legacy-ID reuse")

        return invoke

    exact = _execute(
        first_plan,
        tmp_path,
        downloader=forbidden("downloader"),
        parser=forbidden("parser"),
        chunker=forbidden("chunker"),
    )
    cache_plan = prepare_corpus_plan(
        result,
        ids,
        CorpusPreparationConfig(),
        cache_available={paper_id: True for paper_id in ids},
    )
    cache_aware = _execute(
        cache_plan,
        tmp_path,
        downloader=forbidden("downloader"),
        parser=forbidden("parser"),
        chunker=forbidden("chunker"),
    )

    assert exact.status is CorpusPreparationStatus.REUSED
    assert cache_aware.status is CorpusPreparationStatus.REUSED
    assert cache_aware.error_code is None
    assert cache_plan.plan_id != first_plan.plan_id
    assert calls == {"downloader": 0, "parser": 0, "chunker": 0}
    assert _artifact_snapshot(first.prepared_corpus.workspace_dir) == before
    portable = json.dumps(
        {"exact": exact.to_dict(), "cache_aware": cache_aware.to_dict()},
        sort_keys=True,
    )
    assert str(tmp_path) not in portable


def test_invalid_legacy_id_cache_does_not_satisfy_finalized_compatibility(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    invalid_id = "hep-th/9901001v3"
    ids = (invalid_id, "2501.00001v1", "2501.00002v2")
    result = _search_result(ids)
    first_plan = prepare_corpus_plan(
        result,
        ids,
        CorpusPreparationConfig(),
        cache_available={paper_id: False for paper_id in ids},
    )
    first = _execute(first_plan, tmp_path, downloader=_offline_cache_downloader)
    assert first.status is CorpusPreparationStatus.READY
    assert first.prepared_corpus is not None
    old_snapshot = _artifact_snapshot(first.prepared_corpus.workspace_dir)
    invalid_path = tmp_path / "pdf-cache" / "hep-th_9901001v3.pdf"
    invalid_path.write_bytes(b"%PDF undersized")
    assert pdf_downloader.get_cached_path(invalid_id, str(tmp_path / "pdf-cache")) is None
    monkeypatch.setattr(
        pdf_downloader.requests,
        "get",
        lambda *_args, **_kwargs: pytest.fail("invalid cache handling must stay offline"),
    )
    availability = {
        paper_id: pdf_downloader.get_cached_path(paper_id, str(tmp_path / "pdf-cache")) is not None
        for paper_id in ids
    }
    current_plan = prepare_corpus_plan(
        result,
        ids,
        CorpusPreparationConfig(),
        cache_available=availability,
    )
    calls: list[tuple[str, ExpectedAcquisitionAction]] = []

    def structured_acquisition(paper, cache_dir, action):
        calls.append((paper.paper_id, action))
        if paper.paper_id == invalid_id:
            return None
        return _offline_cache_downloader(paper, cache_dir, action)

    current = _execute(current_plan, tmp_path, downloader=structured_acquisition)

    assert current.status is CorpusPreparationStatus.READY
    assert current.prepared_corpus is not None
    assert len(current.prepared_corpus.manifest.papers) == 2
    assert calls[0] == (invalid_id, ExpectedAcquisitionAction.DOWNLOAD)
    assert current.paper_records[0].states == (
        PaperPreparationState.SELECTED,
        PaperPreparationState.DOWNLOAD_FAILED,
    )
    assert current.paper_records[0].error_code == "download_failed"
    assert PaperPreparationState.CACHED not in current.paper_records[0].states
    assert _artifact_snapshot(first.prepared_corpus.workspace_dir) == old_snapshot
    assert str(tmp_path) not in json.dumps(current.to_dict(), sort_keys=True)


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        ("invalid", PaperPreparationState.INVALID_PDF),
        ("scanned", PaperPreparationState.SCANNED_UNSUPPORTED),
        ("parse", PaperPreparationState.PARSE_FAILED),
        ("empty", PaperPreparationState.PARSE_FAILED),
        ("chunk", PaperPreparationState.CHUNK_FAILED),
    ],
)
def test_per_paper_failure_states_and_minimum_gate(
    tmp_path: Path,
    failure: str,
    expected: PaperPreparationState,
) -> None:
    plan = _plan()

    def downloader(paper, cache_dir, action):
        artifact = _downloader(paper, cache_dir, action)
        if failure == "invalid" and paper.paper_id == "2501.00002v2":
            artifact.path.write_bytes(b"not a pdf")
        return artifact

    def parser(path):
        if path.endswith("2501.00002v2.pdf"):
            if failure == "parse":
                return None
            if failure == "scanned":
                return {"paper_id": "x", "full_text": "", "is_scanned": True}
            if failure == "empty":
                return {"paper_id": "x", "full_text": "", "is_scanned": False}
        return _parser(path)

    def chunker(parsed, metadata, chunk_size, overlap):
        if failure == "chunk" and metadata["paper_id"] == "2501.00002v2":
            return []
        return _chunker(parsed, metadata, chunk_size, overlap)

    result = execute_corpus_plan(
        plan,
        confirmed_plan_id=plan.plan_id,
        workspace_root=tmp_path,
        downloader=downloader,
        parser=parser,
        chunker=chunker,
    )

    assert result.status is CorpusPreparationStatus.INSUFFICIENT
    assert result.error_code == "fewer_than_two_usable_papers"
    assert result.paper_records[1].final_state is expected
    assert result.prepared_corpus is None
    assert not any((tmp_path / "corpora").iterdir())
    assert not any((tmp_path / "staging").iterdir())


def test_validation_failure_cannot_replace_prior_working_corpus(tmp_path: Path) -> None:
    active_marker = tmp_path / "active-corpus.json"
    active_marker.write_text('{"corpus_id":"existing"}\n', encoding="utf-8")
    plan = _plan()

    def invalid_chunker(parsed, metadata, chunk_size, overlap):
        chunks = _chunker(parsed, metadata, chunk_size, overlap)
        chunks[0]["title"] = "mismatched title"
        return chunks

    result = execute_corpus_plan(
        plan,
        confirmed_plan_id=plan.plan_id,
        workspace_root=tmp_path,
        downloader=_downloader,
        parser=_parser,
        chunker=invalid_chunker,
    )

    assert result.status is CorpusPreparationStatus.FAILED
    assert active_marker.read_text(encoding="utf-8") == '{"corpus_id":"existing"}\n'
    assert not any((tmp_path / "corpora").iterdir())
    assert not any((tmp_path / "staging").iterdir())


def test_exact_finalized_corpus_is_reused_without_repeating_pipeline(tmp_path: Path) -> None:
    plan = _plan()
    first = execute_corpus_plan(
        plan,
        confirmed_plan_id=plan.plan_id,
        workspace_root=tmp_path,
        downloader=_downloader,
        parser=_parser,
        chunker=_chunker,
        created_at="2026-07-31T01:00:00Z",
    )
    assert first.status is CorpusPreparationStatus.READY

    def forbidden(*_):
        raise AssertionError("pipeline must not run for exact finalized reuse")

    progress: list[tuple[str, PaperPreparationState]] = []
    second = execute_corpus_plan(
        plan,
        confirmed_plan_id=plan.plan_id,
        workspace_root=tmp_path,
        downloader=forbidden,
        parser=forbidden,
        chunker=forbidden,
        progress_callback=lambda paper_id, state: progress.append((paper_id, state)),
        created_at="2026-07-31T02:00:00Z",
    )

    assert second.status is CorpusPreparationStatus.REUSED
    assert second.plan_id == plan.plan_id
    assert second.prepared_corpus is not None
    assert first.prepared_corpus is not None
    assert second.prepared_corpus.manifest.corpus_id == first.prepared_corpus.manifest.corpus_id
    assert progress == [
        (paper_id, state)
        for paper_id in plan.selected_paper_ids
        for state in (
            PaperPreparationState.SELECTED,
            PaperPreparationState.CACHED,
            PaperPreparationState.CHUNKED,
        )
    ]


def test_download_then_cache_plan_reuses_identical_finalized_corpus(tmp_path: Path) -> None:
    selected = ("2501.00001v1", "2501.00002v2")
    first_plan = _plan(selected, cache_available={paper_id: False for paper_id in selected})
    assert all(
        action is ExpectedAcquisitionAction.DOWNLOAD for _, action in first_plan.expected_actions
    )
    first = execute_corpus_plan(
        first_plan,
        confirmed_plan_id=first_plan.plan_id,
        workspace_root=tmp_path,
        downloader=_downloader,
        parser=_parser,
        chunker=_chunker,
        created_at="2026-07-31T01:00:00Z",
    )
    assert first.status is CorpusPreparationStatus.READY
    assert first.prepared_corpus is not None
    historical_plan_id = first.prepared_corpus.manifest.extensions["preparation_plan_id"]
    before = _artifact_snapshot(first.prepared_corpus.workspace_dir)

    assert all(
        corpus_preparation._pdf_valid(tmp_path / "pdf-cache" / f"{paper_id}.pdf")
        for paper_id in selected
    )
    second_plan = _plan(selected, cache_available={paper_id: True for paper_id in selected})
    assert all(
        action is ExpectedAcquisitionAction.CACHE_REUSE
        for _, action in second_plan.expected_actions
    )
    assert second_plan.plan_id != first_plan.plan_id
    calls = {"downloader": 0, "parser": 0, "chunker": 0}

    def forbidden(boundary):
        def invoke(*_args):
            calls[boundary] += 1
            raise AssertionError(f"{boundary} must not run for validated corpus reuse")

        return invoke

    progress: list[tuple[str, PaperPreparationState]] = []
    second = execute_corpus_plan(
        second_plan,
        confirmed_plan_id=second_plan.plan_id,
        workspace_root=tmp_path,
        downloader=forbidden("downloader"),
        parser=forbidden("parser"),
        chunker=forbidden("chunker"),
        progress_callback=lambda paper_id, state: progress.append((paper_id, state)),
        created_at="2026-07-31T02:00:00Z",
    )

    assert second.status is CorpusPreparationStatus.REUSED
    assert second.plan_id == second_plan.plan_id
    assert second.prepared_corpus is not None
    assert second.prepared_corpus.manifest.corpus_id == first.prepared_corpus.manifest.corpus_id
    assert second.prepared_corpus.manifest.extensions["preparation_plan_id"] == historical_plan_id
    assert historical_plan_id == first_plan.plan_id
    assert calls == {"downloader": 0, "parser": 0, "chunker": 0}
    assert progress == [
        (paper_id, state)
        for paper_id in selected
        for state in (
            PaperPreparationState.SELECTED,
            PaperPreparationState.CACHED,
            PaperPreparationState.CHUNKED,
        )
    ]
    assert _artifact_snapshot(first.prepared_corpus.workspace_dir) == before


def test_active_workspace_change_reuses_same_normative_corpus(tmp_path: Path) -> None:
    selected = ("2501.00001v1", "2501.00002v2")
    first_plan = _plan(selected)
    first = execute_corpus_plan(
        first_plan,
        confirmed_plan_id=first_plan.plan_id,
        workspace_root=tmp_path,
        downloader=_downloader,
        parser=_parser,
        chunker=_chunker,
    )
    assert first.prepared_corpus is not None
    changed_context_plan = _plan(
        selected,
        cache_available={paper_id: True for paper_id in selected},
        active_corpus_id="a" * 64,
        active_index_id="b" * 64,
    )
    assert changed_context_plan.plan_id != first_plan.plan_id
    progress: list[tuple[str, PaperPreparationState]] = []

    def forbidden(*_args):
        raise AssertionError("the preparation pipeline must not run for validated reuse")

    reused = execute_corpus_plan(
        changed_context_plan,
        confirmed_plan_id=changed_context_plan.plan_id,
        workspace_root=tmp_path,
        downloader=forbidden,
        parser=forbidden,
        chunker=forbidden,
        progress_callback=lambda paper_id, state: progress.append((paper_id, state)),
    )

    assert reused.status is CorpusPreparationStatus.REUSED
    assert reused.plan_id == changed_context_plan.plan_id
    assert reused.prepared_corpus is not None
    assert reused.prepared_corpus.manifest.corpus_id == first.prepared_corpus.manifest.corpus_id
    assert [state for _, state in progress] == [
        state
        for _paper_id in selected
        for state in (
            PaperPreparationState.SELECTED,
            PaperPreparationState.CACHED,
            PaperPreparationState.CHUNKED,
        )
    ]


def test_title_change_prepares_current_corpus_and_rejects_circular_old_digest(
    tmp_path: Path,
) -> None:
    first_plan = _plan_for_result(_search_result_with_metadata(title_label="T1"), cached=False)
    first = _execute(first_plan, tmp_path)
    assert first.status is CorpusPreparationStatus.READY
    assert first.prepared_corpus is not None
    old = first.prepared_corpus
    old_snapshot = _artifact_snapshot(old.workspace_dir)

    current_plan = _plan_for_result(
        _search_result_with_metadata(title_label="T2"),
        cached=True,
    )
    assert current_plan.plan_id != first_plan.plan_id
    assert (
        _legacy_circular_candidate_id(old, current_plan, tmp_path / "pdf-cache")
        == old.manifest.corpus_id
    )

    current = _execute(current_plan, tmp_path)

    assert current.status is CorpusPreparationStatus.READY
    assert current.plan_id == current_plan.plan_id
    assert current.prepared_corpus is not None
    assert current.prepared_corpus.manifest.corpus_id != old.manifest.corpus_id
    assert {paper["title"] for paper in current.prepared_corpus.manifest.papers} == {
        "Study 0 T2",
        "Study 1 T2",
    }
    assert {chunk["title"] for chunk in current.prepared_corpus.chunks} == {
        "Study 0 T2",
        "Study 1 T2",
    }
    assert _artifact_snapshot(old.workspace_dir) == old_snapshot
    assert len(tuple((tmp_path / "corpora").iterdir())) == 2


@pytest.mark.parametrize(
    ("field_name", "metadata_change"),
    [
        ("authors", {"authors_label": "A2"}),
        ("year", {"year_offset": -1}),
    ],
)
def test_author_or_year_change_prepares_current_metadata(
    tmp_path: Path,
    field_name: str,
    metadata_change: dict[str, object],
) -> None:
    first_plan = _plan_for_result(_search_result_with_metadata(), cached=False)
    first = _execute(first_plan, tmp_path)
    assert first.prepared_corpus is not None
    old = first.prepared_corpus
    old_snapshot = _artifact_snapshot(old.workspace_dir)
    current_plan = _plan_for_result(
        _search_result_with_metadata(**metadata_change),
        cached=True,
    )

    current = _execute(current_plan, tmp_path)

    assert current.status is CorpusPreparationStatus.READY
    assert current.prepared_corpus is not None
    assert current.prepared_corpus.manifest.corpus_id != old.manifest.corpus_id
    expected = current_plan.selected_papers[0]
    expected_value = list(expected.authors) if field_name == "authors" else expected.year
    assert current.prepared_corpus.manifest.papers[0][field_name] == expected_value
    assert current.prepared_corpus.chunks[0][field_name] == expected_value
    assert _artifact_snapshot(old.workspace_dir) == old_snapshot


def test_redistribution_policy_change_fails_collision_without_reusing_or_overwriting(
    tmp_path: Path,
) -> None:
    first_config = CorpusPreparationConfig(redistribution_policy="P1 local-only")
    current_config = CorpusPreparationConfig(redistribution_policy="P2 portable")
    first_plan = _plan_for_result(
        _search_result_with_metadata(),
        config=first_config,
        cached=False,
    )
    first = _execute(first_plan, tmp_path)
    assert first.prepared_corpus is not None
    old = first.prepared_corpus
    old_snapshot = _artifact_snapshot(old.workspace_dir)
    current_plan = _plan_for_result(
        _search_result_with_metadata(),
        config=current_config,
        cached=True,
    )

    current = _execute(current_plan, tmp_path)

    assert current.status is CorpusPreparationStatus.FAILED
    assert current.plan_id == current_plan.plan_id
    assert current.error_code == "corpus_identity_collision"
    assert current.prepared_corpus is None
    assert old.manifest.extensions["redistribution_policy"] == "P1 local-only"
    assert _artifact_snapshot(old.workspace_dir) == old_snapshot
    assert len(tuple((tmp_path / "corpora").iterdir())) == 1
    assert not any((tmp_path / "staging").iterdir())


def test_equivalent_source_url_alias_uses_current_canonical_provenance(
    tmp_path: Path,
) -> None:
    first_result = _search_result_with_metadata(source_host="arxiv.org")
    current_result = _search_result_with_metadata(source_host="www.arxiv.org")
    assert first_result.papers[0].source_url == current_result.papers[0].source_url
    first_plan = _plan_for_result(first_result, cached=False)
    first = _execute(first_plan, tmp_path)
    assert first.prepared_corpus is not None
    before = _artifact_snapshot(first.prepared_corpus.workspace_dir)
    current_plan = _plan_for_result(current_result, cached=True)
    calls = {"downloader": 0, "parser": 0, "chunker": 0}

    def forbidden(boundary):
        def invoke(*_args):
            calls[boundary] += 1
            raise AssertionError(f"{boundary} must not run for canonical provenance reuse")

        return invoke

    current = _execute(
        current_plan,
        tmp_path,
        downloader=forbidden("downloader"),
        parser=forbidden("parser"),
        chunker=forbidden("chunker"),
    )

    assert current.status is CorpusPreparationStatus.REUSED
    assert current.prepared_corpus is not None
    assert current.prepared_corpus.manifest.papers[0]["acquisition_url"] == (
        current_result.papers[0].source_url
    )
    assert calls == {"downloader": 0, "parser": 0, "chunker": 0}
    assert _artifact_snapshot(first.prepared_corpus.workspace_dir) == before


def test_incompatible_finalized_provenance_fails_closed_without_stale_reuse(
    tmp_path: Path,
) -> None:
    plan = _plan_for_result(_search_result_with_metadata(), cached=False)
    first = _execute(plan, tmp_path)
    assert first.prepared_corpus is not None
    manifest_path = first.prepared_corpus.workspace_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["papers"][0]["acquisition_url"] = "https://www.arxiv.org/abs/2501.00001v1"
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    before = _artifact_snapshot(first.prepared_corpus.workspace_dir)

    current = _execute(plan, tmp_path)

    assert current.status is CorpusPreparationStatus.FAILED
    assert current.error_code == "corpus_identity_collision"
    assert current.prepared_corpus is None
    assert _artifact_snapshot(first.prepared_corpus.workspace_dir) == before


def test_multiple_metadata_changes_prepare_all_current_canonical_values(
    tmp_path: Path,
) -> None:
    first_plan = _plan_for_result(
        _search_result_with_metadata(
            title_label="T1",
            authors_label="A1",
            source_host="arxiv.org",
        ),
        cached=False,
    )
    first = _execute(first_plan, tmp_path)
    assert first.prepared_corpus is not None
    old = first.prepared_corpus
    old_snapshot = _artifact_snapshot(old.workspace_dir)
    current_plan = _plan_for_result(
        _search_result_with_metadata(
            title_label="T2",
            authors_label="A2",
            year_offset=-1,
            source_host="www.arxiv.org",
        ),
        cached=True,
    )

    current = _execute(current_plan, tmp_path)

    assert current.status is CorpusPreparationStatus.READY
    assert current.prepared_corpus is not None
    assert current.prepared_corpus.manifest.corpus_id != old.manifest.corpus_id
    for selected, manifested in zip(
        current_plan.selected_papers,
        current.prepared_corpus.manifest.papers,
        strict=True,
    ):
        assert manifested["title"] == selected.title
        assert manifested["authors"] == list(selected.authors)
        assert manifested["year"] == selected.year
        assert manifested["acquisition_url"] == selected.source_url
    assert _artifact_snapshot(old.workspace_dir) == old_snapshot


def test_search_request_identity_change_reuses_same_normative_corpus(tmp_path: Path) -> None:
    for paper_id in ("2501.00001v1", "2501.00002v2"):
        _write_pdf(tmp_path / "pdf-cache" / f"{paper_id}.pdf")
    first_plan = _plan_for_result(
        _search_result_with_metadata(result_limit=10),
        cached=True,
    )
    current_plan = _plan_for_result(
        _search_result_with_metadata(result_limit=11),
        cached=True,
    )
    assert first_plan.expected_actions == current_plan.expected_actions
    assert first_plan.selected_papers == current_plan.selected_papers
    assert first_plan.plan_id != current_plan.plan_id
    first = _execute(first_plan, tmp_path)
    assert first.prepared_corpus is not None
    before = _artifact_snapshot(first.prepared_corpus.workspace_dir)

    def forbidden(*_args):
        raise AssertionError("search identity alone must not rerun the pipeline")

    current = _execute(
        current_plan,
        tmp_path,
        downloader=forbidden,
        parser=forbidden,
        chunker=forbidden,
    )

    assert current.status is CorpusPreparationStatus.REUSED
    assert current.plan_id == current_plan.plan_id
    assert current.prepared_corpus is not None
    assert current.prepared_corpus.manifest.corpus_id == first.prepared_corpus.manifest.corpus_id
    assert _artifact_snapshot(first.prepared_corpus.workspace_dir) == before


def test_finalized_paper_chunk_metadata_disagreement_fails_without_repair(
    tmp_path: Path,
) -> None:
    plan = _plan_for_result(_search_result_with_metadata(), cached=False)
    first = _execute(plan, tmp_path)
    assert first.prepared_corpus is not None
    manifest_path = first.prepared_corpus.workspace_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["papers"][0]["title"] = "Manifest title disagrees with chunks"
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    before = _artifact_snapshot(first.prepared_corpus.workspace_dir)

    current = _execute(plan, tmp_path)

    assert current.status is CorpusPreparationStatus.FAILED
    assert current.error_code == "finalized_corpus_invalid"
    assert current.prepared_corpus is None
    assert _artifact_snapshot(first.prepared_corpus.workspace_dir) == before


@pytest.mark.parametrize(
    "corruption",
    [
        "malformed_manifest",
        "missing_manifest",
        "invalid_chunks",
        "missing_chunks",
        "stored_content_hash_mismatch",
        "manifest_corpus_id_mismatch",
    ],
)
def test_corrupted_finalized_corpus_fails_closed_without_overwrite(
    tmp_path: Path,
    corruption: str,
) -> None:
    plan = _plan()
    first = execute_corpus_plan(
        plan,
        confirmed_plan_id=plan.plan_id,
        workspace_root=tmp_path,
        downloader=_downloader,
        parser=_parser,
        chunker=_chunker,
    )
    assert first.prepared_corpus is not None
    final_path = first.prepared_corpus.workspace_dir
    manifest_path = final_path / "manifest.json"
    chunks_path = final_path / "chunks.json"
    if corruption == "malformed_manifest":
        manifest_path.write_text("{\n", encoding="utf-8")
    elif corruption == "missing_manifest":
        manifest_path.unlink()
    elif corruption == "invalid_chunks":
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks[0]["text"] = "corrupted finalized chunk"
        chunks_path.write_text(json.dumps(chunks), encoding="utf-8")
    elif corruption == "missing_chunks":
        chunks_path.unlink()
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if corruption == "stored_content_hash_mismatch":
            manifest["papers"][0]["content_sha256"] = "0" * 64
        else:
            manifest["corpus_id"] = "f" * 64
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    before = _artifact_snapshot(final_path)
    active_marker = tmp_path / "active-corpus.json"
    active_marker.write_text('{"corpus_id":"existing"}\n', encoding="utf-8")

    failed = execute_corpus_plan(
        plan,
        confirmed_plan_id=plan.plan_id,
        workspace_root=tmp_path,
        downloader=_downloader,
        parser=_parser,
        chunker=_chunker,
    )

    assert failed.status is CorpusPreparationStatus.FAILED
    assert failed.error_code == "finalized_corpus_invalid"
    assert failed.prepared_corpus is None
    assert _artifact_snapshot(final_path) == before
    assert active_marker.read_text(encoding="utf-8") == '{"corpus_id":"existing"}\n'
    assert not any((tmp_path / "staging").iterdir())


def test_changed_selection_changes_plan_and_corpus_identity(tmp_path: Path) -> None:
    first_plan = _plan(("2501.00001v1", "2501.00002v2"))
    second_plan = _plan(("2501.00001v1", "2501.00003v1"))
    assert first_plan.plan_id != second_plan.plan_id

    results = [
        execute_corpus_plan(
            plan,
            confirmed_plan_id=plan.plan_id,
            workspace_root=tmp_path,
            downloader=_downloader,
            parser=_parser,
            chunker=_chunker,
            created_at="2026-07-31T01:00:00Z",
        )
        for plan in (first_plan, second_plan)
    ]
    assert all(result.prepared_corpus is not None for result in results)
    assert (
        results[0].prepared_corpus.manifest.corpus_id
        != results[1].prepared_corpus.manifest.corpus_id
    )


def test_missing_index_builds_then_compatible_index_reuses_and_changed_config_rebuilds(
    tmp_path: Path,
) -> None:
    plan = _plan()
    result = execute_corpus_plan(
        plan,
        confirmed_plan_id=plan.plan_id,
        workspace_root=tmp_path / "workspace",
        downloader=_downloader,
        parser=_parser,
        chunker=_chunker,
        created_at="2026-07-31T01:00:00Z",
    )
    assert result.prepared_corpus is not None
    config = IndexBuildConfig(
        provider="local",
        model="fixture",
        revision="v1",
        dimension=2,
        normalized=True,
        index_type="IndexFlatIP",
        metadata_schema_version=1,
    )
    calls = 0

    def embedder(chunks):
        nonlocal calls
        calls += 1
        values = np.zeros((len(chunks), 2), dtype=np.float32)
        values[:, 0] = 1.0
        return values

    first = build_prepared_corpus_index(
        result.prepared_corpus,
        index_root=tmp_path / "index",
        config=config,
        embedder=embedder,
        created_at="2026-07-31T01:01:00Z",
    )
    second = build_prepared_corpus_index(
        result.prepared_corpus,
        index_root=tmp_path / "index",
        config=config,
        embedder=embedder,
        created_at="2026-07-31T01:02:00Z",
    )
    changed = IndexBuildConfig(
        provider="local",
        model="fixture-changed",
        revision="v1",
        dimension=2,
        normalized=True,
        index_type="IndexFlatIP",
        metadata_schema_version=1,
    )
    third = build_prepared_corpus_index(
        result.prepared_corpus,
        index_root=tmp_path / "index",
        config=changed,
        embedder=embedder,
        created_at="2026-07-31T01:03:00Z",
    )

    assert (first.action, first.prior_state) == ("rebuilt", "missing")
    assert (second.action, second.prior_state) == ("reused", "compatible")
    assert (third.action, third.prior_state) == ("rebuilt", "stale")
    assert calls == 2
    assert first.handle.manifest.index_id != third.handle.manifest.index_id


def test_plan_and_result_portable_forms_contain_no_runtime_paths(tmp_path: Path) -> None:
    plan = _plan(cache_available={"2501.00001v1": True})
    result = execute_corpus_plan(
        plan,
        confirmed_plan_id=plan.plan_id,
        workspace_root=tmp_path,
        downloader=_downloader,
        parser=_parser,
        chunker=_chunker,
    )
    portable = json.dumps({"plan": plan.to_dict(), "result": result.to_dict()})
    assert str(tmp_path) not in portable
    assert "local_pdf_path" not in portable
    assert "workspace_dir" not in portable


def test_default_acquisition_reports_valid_preexisting_cache_without_network(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paper = _search_result().papers[0]
    _write_pdf(tmp_path / f"{paper.paper_id}.pdf")
    monkeypatch.setattr(
        pdf_downloader.requests,
        "get",
        lambda *_args, **_kwargs: pytest.fail("valid cache reuse must make zero HTTP calls"),
    )

    artifact = corpus_preparation._default_downloader(
        paper,
        tmp_path,
        ExpectedAcquisitionAction.DOWNLOAD,
    )

    assert artifact is not None
    assert artifact.state is PaperPreparationState.CACHED


@pytest.mark.parametrize("invalid_content", [None, b"not a pdf"])
def test_default_acquisition_reports_download_for_missing_or_invalid_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    invalid_content: bytes | None,
) -> None:
    paper = _search_result().papers[0]
    if invalid_content is not None:
        (tmp_path / f"{paper.paper_id}.pdf").write_bytes(invalid_content)
    calls = 0

    class Response:
        status_code = 200
        content = b"%PDF-1.7\n" + b"x" * (10 * 1024)

    def request(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return Response()

    monkeypatch.setattr(pdf_downloader.requests, "get", request)
    monkeypatch.setattr(pdf_downloader.time, "sleep", lambda _seconds: None)

    artifact = corpus_preparation._default_downloader(
        paper,
        tmp_path,
        ExpectedAcquisitionAction.CACHE_REUSE,
    )

    assert calls == 1
    assert artifact is not None
    assert artifact.state is PaperPreparationState.DOWNLOADED
