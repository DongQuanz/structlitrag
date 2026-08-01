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
