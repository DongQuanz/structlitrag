"""Complete offline topic-to-review service acceptance."""

from __future__ import annotations

import copy
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.application import orchestrator
from src.application.client_policy import EVALUATION_CLIENT_POLICY
from src.application.corpus_preparation import (
    CorpusPreparationConfig,
    CorpusPreparationStatus,
    DownloadArtifact,
    ExpectedAcquisitionAction,
    PaperPreparationState,
    build_prepared_corpus_index,
    execute_corpus_plan,
    prepare_corpus_plan,
)
from src.application.discovery import LiteratureSearchRequest, search_literature
from src.application.index_manifest import IndexBuildConfig
from src.application.index_service import GENERATIONS_DIRECTORY
from src.application.models import AnalysisRequest
from src.application.orchestrator import AnalysisWorkspace, analyze_all
from src.output import (
    build_literature_matrix,
    build_workspace_export,
    canonical_workspace_json_bytes,
    literature_review_bytes,
    render_workspace_bibtex,
    render_workspace_citations,
    workspace_markdown_bytes,
)

ROOT = Path(__file__).parents[1]
SUCCESS = json.loads(
    (ROOT / "tests" / "fixtures" / "application" / "success.json").read_text(encoding="utf-8")
)


def _metadata():
    return [
        {
            "id": "1809.04281v3",
            "title": "Synthetic Attention Study",
            "authors": ["A. Smith"],
            "year": 2018,
            "abstract": "An offline abstract about attention.",
            "categories": ["cs.CL"],
            "source_url": "https://arxiv.org/abs/1809.04281v3",
            "pdf_url": "https://arxiv.org/pdf/1809.04281v3.pdf",
        },
        {
            "id": "2002.00741v1",
            "title": "Synthetic Temporal Study",
            "authors": ["B. Lee"],
            "year": 2020,
            "abstract": "An offline abstract about temporal context.",
            "categories": ["cs.IR"],
            "source_url": "https://arxiv.org/abs/2002.00741v1",
            "pdf_url": "https://arxiv.org/pdf/2002.00741v1.pdf",
        },
    ]


def _downloader(paper, cache_dir: Path, action: ExpectedAcquisitionAction):
    path = cache_dir / f"{paper.paper_id}.pdf"
    path.write_bytes(b"%PDF-1.7\n" + b"x" * (10 * 1024))
    state = (
        PaperPreparationState.CACHED
        if action is ExpectedAcquisitionAction.CACHE_REUSE
        else PaperPreparationState.DOWNLOADED
    )
    return DownloadArtifact(path, state)


def _parser(path: str):
    return {
        "paper_id": Path(path).stem,
        "full_text": "Deterministic evidence text for an offline literature review.",
        "page_count": 1,
        "is_scanned": False,
        "char_count": 61,
    }


def _chunker(parsed, metadata, _chunk_size, _overlap):
    return [
        {
            "chunk_id": f"{metadata['paper_id']}:0001",
            "paper_id": metadata["paper_id"],
            "title": metadata["title"],
            "authors": metadata["authors"],
            "year": metadata["year"],
            "chunk_index": 0,
            "total_chunks": 1,
            "text": parsed["full_text"],
            "token_count": 9,
            "char_offset": 0,
        }
    ]


def test_complete_topic_to_review_vertical_is_offline_and_deterministic(
    monkeypatch,
    tmp_path,
) -> None:
    def no_network(*_args, **_kwargs):
        raise AssertionError("acceptance attempted application network access")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)

    request = LiteratureSearchRequest.create(topic="deterministic attention", result_limit=5)
    search = search_literature(request, search_backend=lambda *_: _metadata())
    selected = tuple(paper.paper_id for paper in search.papers)
    plan = prepare_corpus_plan(search, selected, CorpusPreparationConfig())
    prepared_result = execute_corpus_plan(
        plan,
        confirmed_plan_id=plan.plan_id,
        workspace_root=tmp_path / "topic-workspace",
        downloader=_downloader,
        parser=_parser,
        chunker=_chunker,
        created_at="2026-07-31T06:00:00Z",
    )
    assert prepared_result.status is CorpusPreparationStatus.READY
    prepared = prepared_result.prepared_corpus
    assert prepared is not None

    config = IndexBuildConfig(
        provider="deterministic-fixture",
        model="fixture-embedding",
        revision="v1",
        dimension=4,
        normalized=True,
        index_type="IndexFlatIP",
        metadata_schema_version=1,
    )

    def embed(records):
        values = np.asarray(
            [[1.0, index + 1.0, 0.5, 0.25] for index, _ in enumerate(records)],
            dtype=np.float32,
        )
        return values / np.linalg.norm(values, axis=1, keepdims=True)

    index_root = tmp_path / "topic-index"
    built = build_prepared_corpus_index(
        prepared,
        index_root=index_root,
        config=config,
        embedder=embed,
        created_at="2026-07-31T06:00:01Z",
    )
    reused = build_prepared_corpus_index(
        prepared,
        index_root=index_root,
        config=config,
        embedder=lambda _records: (_ for _ in ()).throw(
            AssertionError("compatible index reuse attempted embedding")
        ),
    )
    assert reused.action == "reused"
    assert reused.handle.manifest.index_id == built.handle.manifest.index_id

    def fake_pipeline(request, *, emitter, client_policy_id, **_kwargs):
        emitter.emit("retrieval", "started")
        emitter.emit("retrieval", "completed", item_count=2)
        emitter.emit("extraction", "started")
        emitter.emit("extraction", "completed", item_count=2)
        emitter.emit("synthesis", "started")
        emitter.emit("synthesis", "completed", item_count=1)
        result = copy.deepcopy(SUCCESS)
        result.update(
            {
                "topic": request.topic,
                "dimension": request.dimension,
                "top_k": request.top_k,
                "client_policy_id": client_policy_id,
            }
        )
        return result

    monkeypatch.setattr(orchestrator, "_execute_pipeline", fake_pipeline)
    handle = reused.handle
    analysis_workspace = AnalysisWorkspace(
        corpus_id=prepared.manifest.corpus_id,
        index_id=handle.manifest.index_id,
        index_dir=index_root / GENERATIONS_DIRECTORY / handle.generation,
        chunks_path=prepared.workspace_dir / "chunks.json",
        software_commit="1" * 40,
        client_policy_id=EVALUATION_CLIENT_POLICY.policy_id,
    )
    analysis_request = AnalysisRequest.create(
        corpus_id=prepared.manifest.corpus_id,
        index_id=handle.manifest.index_id,
        topic=request.topic,
        dimension="Problem",
        top_k=2,
        search_k=2,
        retrieval_policy_version="dimension-retrieval-v1",
        extraction_policy_version="haiku-extraction-v1",
        synthesis_policy_version="sonnet-synthesis-v1",
    )
    client = SimpleNamespace(
        messages=SimpleNamespace(create=no_network),
        max_retries=EVALUATION_CLIENT_POLICY.max_transport_retries,
        timeout=EVALUATION_CLIENT_POLICY.timeout_value,
    )
    runs = analyze_all(
        analysis_request,
        analysis_workspace,
        client,
        client_policy=EVALUATION_CLIENT_POLICY,
    )
    assert tuple(run.request.dimension for run in runs) == (
        "Problem",
        "Method",
        "Dataset",
        "Results",
        "Limitations",
    )
    assert all(run.sprint2_result["status"] == "success" for run in runs)

    registry = [
        {
            "paper_id": paper["paper_id"],
            "title": paper["title"],
            "authors": paper["authors"],
            "year": paper["year"],
        }
        for paper in prepared.manifest.papers
    ]
    selected_runs = {run.request.dimension: run.run_id for run in runs}
    matrix = build_literature_matrix(
        corpus_id=prepared.manifest.corpus_id,
        paper_registry=registry,
        completed_runs=runs,
        selected_run_ids=selected_runs,
        topic=request.topic,
    )
    export = build_workspace_export(
        exported_at=max(run.completed_at for run in runs),
        corpus_manifest=prepared.manifest,
        index_manifest=handle.manifest,
        completed_analyses=runs,
        outcome={
            "state": "success",
            "run_ids": [run.run_id for run in runs],
            "message": "All five dimensions completed.",
        },
        literature_matrix=matrix,
        paper_registry=registry,
    )
    outputs = (
        canonical_workspace_json_bytes(export),
        workspace_markdown_bytes(export),
        literature_review_bytes(export),
        render_workspace_citations(export).encode("utf-8"),
        render_workspace_bibtex(export).encode("utf-8"),
    )
    assert outputs == (
        canonical_workspace_json_bytes(export),
        workspace_markdown_bytes(export),
        literature_review_bytes(export),
        render_workspace_citations(export).encode("utf-8"),
        render_workspace_bibtex(export).encode("utf-8"),
    )
    for output in outputs:
        assert b"\r" not in output
    for output in outputs[1:]:
        assert output.endswith(b"\n")
    assert b"# Literature Review: deterministic attention" in outputs[2]
