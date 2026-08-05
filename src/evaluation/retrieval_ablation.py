"""Retrieval-only one-factor-at-a-time ablation for benchmark v2.

This evaluation performs no extraction or synthesis provider calls. It rebuilds
private chunk/index variants from the exact five Task 1 PDFs, runs the ten
pre-output-frozen benchmark questions, and evaluates retrieval at paper level
using the audited 0/1/2 relevance labels.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

from src.application.models import JSONValue, identity_digest
from src.evaluation.benchmark_cases import BenchmarkSuiteV2
from src.evaluation.corpus_readiness import (
    PreparedBenchmarkCorpus,
    validate_prepared_benchmark_corpus,
)
from src.retrieval.query_policy import QUERY_POLICY_VERSION, build_dimension_query
from src.retrieval.ranking_policy import (
    MIN_RESULTS_EVIDENCE_SCORE,
    results_evidence_score,
)
from src.retrieval.selection_policy import (
    PAPER_SELECTION_POLICY_VERSION,
    select_coverage_first,
)

DEFAULT_PRIVATE_ROOT = Path("data/evaluation/benchmark-v2")
DEFAULT_OUTPUT_ROOT = Path("data/evaluation/benchmark-v2-retrieval-ablation")
DEFAULT_PLAN = Path("benchmark/retrieval_ablation_v2.json")
DEFAULT_CASES = Path("benchmark/cases_v2.json")
DEFAULT_QUESTIONS = Path("benchmark/questions_v2.json")

_REQUIRED_MODULES = (
    "fitz",
    "tiktoken",
    "sentence_transformers",
    "faiss",
    "numpy",
)
_METRIC_NAMES = (
    "primary_recall",
    "context_recall",
    "graded_precision",
    "ndcg",
    "mrr_primary",
    "paper_coverage",
    "chunk_redundancy",
    "retrieval_latency_ms",
)


class RetrievalAblationError(ValueError):
    """Stable failure at the retrieval-only ablation boundary."""


@dataclass(frozen=True, slots=True)
class EmbeddingAuthority:
    provider: str
    model: str
    revision: str
    dimension: int
    normalized: bool

    @classmethod
    def from_value(cls, value: Any) -> "EmbeddingAuthority":
        expected = {"provider", "model", "revision", "dimension", "normalized"}
        if not isinstance(value, Mapping) or set(value) != expected:
            raise RetrievalAblationError("retrieval embedding authority is invalid")
        authority = cls(
            provider=str(value["provider"]),
            model=str(value["model"]),
            revision=str(value["revision"]),
            dimension=value["dimension"],
            normalized=value["normalized"],
        )
        authority.validate()
        return authority

    def validate(self) -> None:
        if self.provider != "sentence-transformers":
            raise RetrievalAblationError("unsupported retrieval embedding provider")
        if not self.model.strip() or not self.revision.strip():
            raise RetrievalAblationError("retrieval embedding identity is incomplete")
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, int):
            raise RetrievalAblationError("retrieval embedding dimension must be an integer")
        if self.dimension < 1 or self.normalized is not True:
            raise RetrievalAblationError("retrieval embedding contract is invalid")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "provider": self.provider,
            "model": self.model,
            "revision": self.revision,
            "dimension": self.dimension,
            "normalized": self.normalized,
        }


@dataclass(frozen=True, slots=True)
class RetrievalConfiguration:
    key: str
    chunk_size: int
    overlap: int
    top_k: int
    embedding: EmbeddingAuthority

    @classmethod
    def from_value(cls, value: Any) -> "RetrievalConfiguration":
        expected = {"key", "chunk_size", "overlap", "top_k", "embedding"}
        if not isinstance(value, Mapping) or set(value) != expected:
            raise RetrievalAblationError("retrieval configuration fields are invalid")
        config = cls(
            key=str(value["key"]),
            chunk_size=value["chunk_size"],
            overlap=value["overlap"],
            top_k=value["top_k"],
            embedding=EmbeddingAuthority.from_value(value["embedding"]),
        )
        config.validate()
        return config

    def validate(self) -> None:
        allowed = "abcdefghijklmnopqrstuvwxyz0123456789-"
        if not self.key or any(char not in allowed for char in self.key):
            raise RetrievalAblationError("retrieval configuration key is invalid")
        for name in ("chunk_size", "overlap", "top_k"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise RetrievalAblationError(f"{name} must be an integer")
        if self.chunk_size < 1 or self.overlap < 0 or self.overlap >= self.chunk_size:
            raise RetrievalAblationError("retrieval chunking configuration is invalid")
        if self.top_k < 1:
            raise RetrievalAblationError("retrieval top_k must be positive")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "key": self.key,
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "top_k": self.top_k,
            "embedding": self.embedding.to_dict(),
        }

    @property
    def materialization_id(self) -> str:
        return identity_digest(
            {
                "identity_type": "retrieval_ablation_materialization",
                "identity_version": 1,
                "chunk_size": self.chunk_size,
                "overlap": self.overlap,
                "embedding": self.embedding.to_dict(),
            }
        )

    @property
    def config_id(self) -> str:
        return identity_digest(
            {
                "identity_type": "retrieval_ablation_configuration",
                "identity_version": 1,
                **self.to_dict(),
            }
        )


@dataclass(frozen=True, slots=True)
class RetrievalAblationPlan:
    schema_version: int
    plan_id: str
    protocol_version: str
    question_set_id: str
    paper_set_id: str
    query_policy_version: str
    paper_selection_policy: str
    relevance_policy: dict[str, JSONValue]
    search_k: int
    max_chunks_per_paper: int
    configurations: tuple[RetrievalConfiguration, ...]
    metrics: tuple[str, ...]

    @classmethod
    def from_path(cls, path: str | Path) -> "RetrievalAblationPlan":
        try:
            value = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RetrievalAblationError("retrieval ablation plan is unavailable") from exc
        expected = {
            "schema_version",
            "plan_id",
            "protocol_version",
            "question_set_id",
            "paper_set_id",
            "query_policy_version",
            "paper_selection_policy",
            "relevance_policy",
            "search_k",
            "max_chunks_per_paper",
            "configurations",
            "metrics",
        }
        if not isinstance(value, dict) or set(value) != expected:
            raise RetrievalAblationError("retrieval ablation plan fields are invalid")
        configurations = value["configurations"]
        if not isinstance(configurations, list):
            raise RetrievalAblationError("retrieval configurations must be a list")
        metrics = value["metrics"]
        if not isinstance(metrics, list):
            raise RetrievalAblationError("retrieval metrics must be a list")
        plan = cls(
            schema_version=value["schema_version"],
            plan_id=str(value["plan_id"]),
            protocol_version=str(value["protocol_version"]),
            question_set_id=str(value["question_set_id"]),
            paper_set_id=str(value["paper_set_id"]),
            query_policy_version=str(value["query_policy_version"]),
            paper_selection_policy=str(value["paper_selection_policy"]),
            relevance_policy=dict(value["relevance_policy"]),
            search_k=value["search_k"],
            max_chunks_per_paper=value["max_chunks_per_paper"],
            configurations=tuple(
                RetrievalConfiguration.from_value(item) for item in configurations
            ),
            metrics=tuple(str(item) for item in metrics),
        )
        plan.validate()
        return plan

    def _identity_fields(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "protocol_version": self.protocol_version,
            "question_set_id": self.question_set_id,
            "paper_set_id": self.paper_set_id,
            "query_policy_version": self.query_policy_version,
            "paper_selection_policy": self.paper_selection_policy,
            "relevance_policy": dict(self.relevance_policy),
            "search_k": self.search_k,
            "max_chunks_per_paper": self.max_chunks_per_paper,
            "configurations": [item.to_dict() for item in self.configurations],
            "metrics": list(self.metrics),
        }

    def validate(self) -> None:
        if self.schema_version != 2 or self.protocol_version != "retrieval-ablation-v2":
            raise RetrievalAblationError("retrieval ablation protocol is unsupported")
        if self.query_policy_version != QUERY_POLICY_VERSION:
            raise RetrievalAblationError("retrieval query policy differs from the product")
        if self.paper_selection_policy != PAPER_SELECTION_POLICY_VERSION:
            raise RetrievalAblationError(
                "retrieval paper-selection policy differs from the product"
            )
        if isinstance(self.search_k, bool) or not isinstance(self.search_k, int):
            raise RetrievalAblationError("retrieval search_k must be an integer")
        if self.search_k < 1 or self.max_chunks_per_paper != 2:
            raise RetrievalAblationError("retrieval search policy is unsupported")
        expected_relevance = {
            "primary_label": 2,
            "context_min_label": 1,
            "maximum_label": 2,
            "evaluation_level": "paper",
        }
        if self.relevance_policy != expected_relevance:
            raise RetrievalAblationError("retrieval relevance policy is unsupported")
        if len(self.configurations) != 8:
            raise RetrievalAblationError("retrieval ablation requires eight configurations")
        keys = tuple(item.key for item in self.configurations)
        if len(set(keys)) != len(keys) or keys[0] != "baseline":
            raise RetrievalAblationError("retrieval configuration order is invalid")
        expected_configurations = (
            ("baseline", 512, 64, 5, "all-MiniLM-L6-v2"),
            ("chunk-256", 256, 64, 5, "all-MiniLM-L6-v2"),
            ("chunk-768", 768, 64, 5, "all-MiniLM-L6-v2"),
            ("overlap-32", 512, 32, 5, "all-MiniLM-L6-v2"),
            ("overlap-128", 512, 128, 5, "all-MiniLM-L6-v2"),
            ("top-k-3", 512, 64, 3, "all-MiniLM-L6-v2"),
            ("top-k-10", 512, 64, 10, "all-MiniLM-L6-v2"),
            ("embedding-l12", 512, 64, 5, "all-MiniLM-L12-v2"),
        )
        observed_configurations = tuple(
            (
                item.key,
                item.chunk_size,
                item.overlap,
                item.top_k,
                item.embedding.model,
            )
            for item in self.configurations
        )
        if observed_configurations != expected_configurations:
            raise RetrievalAblationError("retrieval configuration matrix is invalid")
        if any(item.top_k > self.search_k for item in self.configurations):
            raise RetrievalAblationError("retrieval top_k exceeds search_k")
        if self.metrics != _METRIC_NAMES:
            raise RetrievalAblationError("retrieval metric inventory is invalid")
        expected_id = identity_digest(
            {
                "identity_type": "retrieval_ablation_plan",
                "identity_version": 1,
                **self._identity_fields(),
            }
        )
        if self.plan_id != expected_id:
            raise RetrievalAblationError("retrieval ablation plan identity mismatch")

    def to_dict(self) -> dict[str, JSONValue]:
        return {"plan_id": self.plan_id, **self._identity_fields()}


@dataclass(frozen=True, slots=True)
class RetrievalAblationContext:
    repository_root: Path
    private_root: Path
    output_root: Path
    suite: BenchmarkSuiteV2
    prepared: PreparedBenchmarkCorpus
    plan: RetrievalAblationPlan
    software_commit: str
    questions: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class RankedChunk:
    chunk_id: str
    paper_id: str
    score: float


@dataclass(frozen=True, slots=True)
class MaterializedIndex:
    materialization_id: str
    config: RetrievalConfiguration
    chunks: tuple[dict[str, Any], ...]
    metadata: tuple[dict[str, Any], ...]
    index: Any
    manifest: dict[str, Any]


def _current_commit(repository_root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD^{commit}"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def _runtime_versions() -> dict[str, str]:
    result: dict[str, str] = {}
    for distribution in (
        "numpy",
        "pymupdf",
        "tiktoken",
        "sentence-transformers",
        "faiss-cpu",
    ):
        try:
            result[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            result[distribution] = "unavailable"
    return result


def build_retrieval_ablation_context(
    *,
    repository_root: str | Path,
    private_root: str | Path,
    output_root: str | Path,
    plan_path: str | Path,
    cases_path: str | Path,
    questions_path: str | Path,
) -> RetrievalAblationContext:
    root = Path(repository_root).resolve()
    private = Path(private_root).resolve()
    output = Path(output_root).resolve()
    suite = BenchmarkSuiteV2.from_paths(cases_path, questions_path)
    prepared = validate_prepared_benchmark_corpus(suite=suite, private_root=private)
    plan = RetrievalAblationPlan.from_path(plan_path)
    if plan.question_set_id != suite.question_set.question_set_id:
        raise RetrievalAblationError("retrieval plan belongs to another question set")
    if plan.paper_set_id != suite.value["corpus_authority"]["paper_set_id"]:
        raise RetrievalAblationError("retrieval plan belongs to another paper set")
    questions = tuple(dict(item) for item in suite.question_set.value["questions"])
    if len(questions) != 10:
        raise RetrievalAblationError("retrieval ablation requires ten frozen questions")
    return RetrievalAblationContext(
        repository_root=root,
        private_root=private,
        output_root=output,
        suite=suite,
        prepared=prepared,
        plan=plan,
        software_commit=_current_commit(root),
        questions=questions,
    )


def retrieval_ablation_preflight(context: RetrievalAblationContext) -> dict[str, JSONValue]:
    dependencies = {name: importlib.util.find_spec(name) is not None for name in _REQUIRED_MODULES}
    pdfs = tuple(
        context.private_root / "pdf-cache" / f"{paper_id}.pdf"
        for paper_id in context.suite.ordered_paper_ids
    )
    pdfs_available = all(path.is_file() for path in pdfs)
    unique_materializations = {item.materialization_id for item in context.plan.configurations}
    models = sorted({item.embedding.model for item in context.plan.configurations})
    return {
        "schema_version": 1,
        "software_commit": context.software_commit,
        "suite_id": context.suite.suite_id,
        "plan_id": context.plan.plan_id,
        "local_readiness_id": context.prepared.receipt["readiness_id"],
        "local_corpus_id": context.prepared.corpus_manifest.corpus_id,
        "question_count": len(context.questions),
        "configuration_count": len(context.plan.configurations),
        "retrieval_run_count": len(context.questions) * len(context.plan.configurations),
        "unique_index_materialization_count": len(unique_materializations),
        "embedding_models": models,
        "pdfs_available": pdfs_available,
        "private_corpus_valid": True,
        "provider_calls_required": 0,
        "paper_selection_policy": context.plan.paper_selection_policy,
        "dependencies": dependencies,
        "execution_ready": pdfs_available and all(dependencies.values()),
    }


def _paper_labels(question: Mapping[str, Any]) -> dict[str, int]:
    raw = question.get("paper_relevance")
    if not isinstance(raw, list):
        raise RetrievalAblationError("question relevance labels are unavailable")
    labels: dict[str, int] = {}
    for item in raw:
        if not isinstance(item, Mapping):
            raise RetrievalAblationError("question relevance record is invalid")
        paper_id = str(item.get("paper_id"))
        label = item.get("label")
        if isinstance(label, bool) or not isinstance(label, int) or label not in {0, 1, 2}:
            raise RetrievalAblationError("question relevance label is invalid")
        labels[paper_id] = label
    return labels


def _unique_papers(chunks: Sequence[RankedChunk]) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.paper_id not in seen:
            seen.add(chunk.paper_id)
            result.append(chunk.paper_id)
    return tuple(result)


def score_retrieval(
    *,
    labels: Mapping[str, int],
    ranked_chunks: Sequence[RankedChunk],
    total_paper_count: int,
    latency_ms: float,
) -> dict[str, float | int]:
    """Compute paper-level retrieval metrics from audited 0/1/2 labels."""

    if total_paper_count < 1:
        raise ValueError("total_paper_count must be positive")
    papers = _unique_papers(ranked_chunks)
    primary = {paper_id for paper_id, label in labels.items() if label == 2}
    context = {paper_id for paper_id, label in labels.items() if label >= 1}
    primary_hits = sum(paper_id in primary for paper_id in papers)
    context_hits = sum(paper_id in context for paper_id in papers)
    primary_recall = primary_hits / len(primary) if primary else 1.0
    context_recall = context_hits / len(context) if context else 1.0
    graded_precision = (
        sum(labels.get(paper_id, 0) / 2 for paper_id in papers) / len(papers) if papers else 0.0
    )

    gains = [2 ** labels.get(paper_id, 0) - 1 for paper_id in papers]
    dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))
    ideal_labels = sorted(labels.values(), reverse=True)[: len(papers)]
    ideal_dcg = sum((2**label - 1) / math.log2(rank + 2) for rank, label in enumerate(ideal_labels))
    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0

    first_primary = next(
        (rank for rank, paper_id in enumerate(papers, start=1) if paper_id in primary),
        None,
    )
    mrr = 1 / first_primary if first_primary is not None else 0.0
    redundancy = 1 - (len(papers) / len(ranked_chunks)) if ranked_chunks else 0.0
    return {
        "primary_recall": round(primary_recall, 8),
        "context_recall": round(context_recall, 8),
        "graded_precision": round(graded_precision, 8),
        "ndcg": round(ndcg, 8),
        "mrr_primary": round(mrr, 8),
        "paper_coverage": round(len(papers) / total_paper_count, 8),
        "chunk_redundancy": round(redundancy, 8),
        "retrieval_latency_ms": round(max(float(latency_ms), 0.0), 4),
        "retrieved_chunk_count": len(ranked_chunks),
        "unique_paper_count": len(papers),
        "primary_paper_hits": primary_hits,
        "primary_paper_total": len(primary),
        "context_paper_hits": context_hits,
        "context_paper_total": len(context),
    }


def _parse_exact_papers(context: RetrievalAblationContext) -> dict[str, dict[str, Any]]:
    from src.ingestion.pdf_parser import parse_pdf

    parsed: dict[str, dict[str, Any]] = {}
    for paper in context.suite.value["corpus_authority"]["papers"]:
        paper_id = str(paper["paper_id"])
        value = parse_pdf(str(context.private_root / "pdf-cache" / f"{paper_id}.pdf"))
        if not isinstance(value, Mapping) or value.get("is_scanned") is True:
            raise RetrievalAblationError(f"retrieval ablation could not parse {paper_id}")
        if not str(value.get("full_text", "")).strip():
            raise RetrievalAblationError(f"retrieval ablation parsed empty text for {paper_id}")
        parsed[paper_id] = dict(value)
    return parsed


def _chunk_variant(
    context: RetrievalAblationContext,
    config: RetrievalConfiguration,
    parsed: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    from src.indexing.chunker import chunk_text

    chunks: list[dict[str, Any]] = []
    for paper in context.suite.value["corpus_authority"]["papers"]:
        paper_id = str(paper["paper_id"])
        paper_chunks = chunk_text(
            dict(parsed[paper_id]),
            {
                "id": paper_id,
                "paper_id": paper_id,
                "title": str(paper["title"]),
                "authors": list(paper["authors"]),
                "year": int(paper["year"]),
            },
            chunk_size=config.chunk_size,
            overlap=config.overlap,
        )
        if not paper_chunks:
            raise RetrievalAblationError(f"retrieval ablation created no chunks for {paper_id}")
        chunks.extend(paper_chunks)
    return chunks


def _model(model_name: str, *, offline: bool) -> Any:
    from sentence_transformers import SentenceTransformer

    previous = os.environ.get("HF_HUB_OFFLINE")
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        try:
            return SentenceTransformer(model_name, local_files_only=offline)
        except TypeError:
            return SentenceTransformer(model_name)
    except Exception as exc:
        mode = "offline cache" if offline else "model download/cache"
        raise RetrievalAblationError(
            f"embedding model {model_name!r} is unavailable in {mode} mode"
        ) from exc
    finally:
        if previous is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = previous


def _materialization_paths(
    context: RetrievalAblationContext,
    materialization_id: str,
) -> dict[str, Path]:
    root = context.output_root / "private-materializations" / materialization_id
    return {
        "root": root,
        "chunks": root / "chunks.json",
        "metadata": root / "metadata.json",
        "index": root / "index.faiss",
        "manifest": root / "manifest.json",
    }


def _load_cached_materialization(
    context: RetrievalAblationContext,
    config: RetrievalConfiguration,
) -> MaterializedIndex | None:
    paths = _materialization_paths(context, config.materialization_id)
    if not all(paths[name].is_file() for name in ("chunks", "metadata", "index", "manifest")):
        return None
    try:
        manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        chunks = json.loads(paths["chunks"].read_text(encoding="utf-8"))
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RetrievalAblationError("cached retrieval materialization is invalid") from exc
    expected = {
        "schema_version",
        "materialization_id",
        "plan_id",
        "local_readiness_id",
        "configuration",
        "chunk_count",
        "vector_count",
        "dimension",
        "chunks_sha256",
        "metadata_sha256",
        "index_sha256",
        "build_elapsed_ms",
        "source",
    }
    if not isinstance(manifest, dict) or set(manifest) != expected:
        raise RetrievalAblationError("cached retrieval manifest fields are invalid")
    if manifest["materialization_id"] != config.materialization_id:
        raise RetrievalAblationError("cached retrieval materialization identity drift")
    if manifest["plan_id"] != context.plan.plan_id:
        raise RetrievalAblationError("cached retrieval materialization belongs to another plan")
    if manifest["local_readiness_id"] != context.prepared.receipt["readiness_id"]:
        raise RetrievalAblationError("cached retrieval materialization belongs to another corpus")
    if manifest["configuration"] != {
        "chunk_size": config.chunk_size,
        "overlap": config.overlap,
        "embedding": config.embedding.to_dict(),
    }:
        raise RetrievalAblationError("cached retrieval configuration drift")
    if not isinstance(chunks, list) or not isinstance(metadata, list):
        raise RetrievalAblationError("cached retrieval materialization payload is invalid")
    if manifest["chunks_sha256"] != _sha256_file(paths["chunks"]):
        raise RetrievalAblationError("cached retrieval chunks hash drift")
    if manifest["metadata_sha256"] != _sha256_file(paths["metadata"]):
        raise RetrievalAblationError("cached retrieval metadata hash drift")
    if manifest["index_sha256"] != _sha256_file(paths["index"]):
        raise RetrievalAblationError("cached retrieval index hash drift")
    if len(chunks) != manifest["chunk_count"] or len(metadata) != len(chunks):
        raise RetrievalAblationError("cached retrieval item count drift")

    import faiss  # type: ignore[import-not-found]

    index = faiss.read_index(str(paths["index"]))
    if int(index.ntotal) != len(chunks) or int(index.d) != config.embedding.dimension:
        raise RetrievalAblationError("cached retrieval FAISS structure drift")
    return MaterializedIndex(
        materialization_id=config.materialization_id,
        config=config,
        chunks=tuple(dict(item) for item in chunks),
        metadata=tuple(dict(item) for item in metadata),
        index=index,
        manifest=manifest,
    )


def _is_task1_baseline(config: RetrievalConfiguration) -> bool:
    return (
        config.chunk_size == 512
        and config.overlap == 64
        and config.embedding.provider == "sentence-transformers"
        and config.embedding.model == "all-MiniLM-L6-v2"
        and config.embedding.dimension == 384
        and config.embedding.normalized is True
    )


def _retain_task1_materialization(
    context: RetrievalAblationContext,
    config: RetrievalConfiguration,
) -> MaterializedIndex:
    """Retain the validated Task 1 corpus/index as the ablation baseline."""

    if not _is_task1_baseline(config):
        raise RetrievalAblationError("Task 1 materialization is not the baseline configuration")
    manifest_embedding = dict(context.prepared.index_manifest.embedding)
    if manifest_embedding != config.embedding.to_dict():
        raise RetrievalAblationError("Task 1 embedding contract differs from the ablation baseline")
    chunking = dict(context.prepared.corpus_manifest.chunking)
    if chunking.get("chunk_size") != 512 or chunking.get("overlap") != 64:
        raise RetrievalAblationError("Task 1 chunking differs from the ablation baseline")

    source_generation = context.private_root / "index" / "generations" / context.prepared.generation
    source_paths = {
        "chunks": context.private_root / "corpus" / "chunks.json",
        "metadata": source_generation / "metadata.json",
        "index": source_generation / "index.faiss",
    }
    if not all(path.is_file() for path in source_paths.values()):
        raise RetrievalAblationError("validated Task 1 baseline artifacts are unavailable")

    paths = _materialization_paths(context, config.materialization_id)
    staging = Path(tempfile.mkdtemp(prefix=".retrieval-ablation-", dir=context.output_root))
    try:
        for key in ("chunks", "metadata", "index"):
            shutil.copyfile(source_paths[key], staging / paths[key].name)
        chunks = json.loads((staging / "chunks.json").read_text(encoding="utf-8"))
        metadata = json.loads((staging / "metadata.json").read_text(encoding="utf-8"))
        if not isinstance(chunks, list) or not isinstance(metadata, list):
            raise RetrievalAblationError("Task 1 baseline payload is invalid")
        manifest = {
            "schema_version": 1,
            "materialization_id": config.materialization_id,
            "plan_id": context.plan.plan_id,
            "local_readiness_id": context.prepared.receipt["readiness_id"],
            "configuration": {
                "chunk_size": config.chunk_size,
                "overlap": config.overlap,
                "embedding": config.embedding.to_dict(),
            },
            "chunk_count": len(chunks),
            "vector_count": int(context.prepared.index_manifest.chunk_count),
            "dimension": int(config.embedding.dimension),
            "chunks_sha256": _sha256_file(staging / "chunks.json"),
            "metadata_sha256": _sha256_file(staging / "metadata.json"),
            "index_sha256": _sha256_file(staging / "index.faiss"),
            "build_elapsed_ms": 0.0,
            "source": "validated_task1_materialization",
        }
        if len(metadata) != len(chunks) or manifest["vector_count"] != len(chunks):
            raise RetrievalAblationError("Task 1 baseline item count drift")
        _atomic_json(staging / "manifest.json", manifest)
        paths["root"].parent.mkdir(parents=True, exist_ok=True)
        if paths["root"].exists():
            shutil.rmtree(paths["root"])
        staging.replace(paths["root"])
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    loaded = _load_cached_materialization(context, config)
    if loaded is None:
        raise RetrievalAblationError("Task 1 baseline materialization was not retained")
    return loaded


def _build_materialization(
    context: RetrievalAblationContext,
    config: RetrievalConfiguration,
    *,
    parsed: Mapping[str, Mapping[str, Any]],
    models: dict[str, Any],
    offline: bool,
) -> MaterializedIndex:
    import faiss  # type: ignore[import-not-found]
    import numpy as np

    paths = _materialization_paths(context, config.materialization_id)
    staging = Path(tempfile.mkdtemp(prefix=".retrieval-ablation-", dir=context.output_root))
    started = time.perf_counter()
    try:
        chunks = _chunk_variant(context, config, parsed)
        model = models.get(config.embedding.model)
        if model is None:
            model = _model(config.embedding.model, offline=offline)
            models[config.embedding.model] = model
        texts = [str(item["text"]) for item in chunks]
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        vectors = np.asarray(vectors, dtype="float32")
        if vectors.ndim != 2 or vectors.shape != (len(chunks), config.embedding.dimension):
            raise RetrievalAblationError("embedding output shape differs from the plan")
        index = faiss.IndexFlatIP(config.embedding.dimension)
        index.add(vectors)
        metadata = [
            {key: value for key, value in chunk.items() if key != "text"} for chunk in chunks
        ]

        chunks_path = staging / "chunks.json"
        metadata_path = staging / "metadata.json"
        index_path = staging / "index.faiss"
        chunks_path.write_text(
            json.dumps(chunks, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        faiss.write_index(index, str(index_path))
        elapsed_ms = round((time.perf_counter() - started) * 1000, 4)
        manifest = {
            "schema_version": 1,
            "materialization_id": config.materialization_id,
            "plan_id": context.plan.plan_id,
            "local_readiness_id": context.prepared.receipt["readiness_id"],
            "configuration": {
                "chunk_size": config.chunk_size,
                "overlap": config.overlap,
                "embedding": config.embedding.to_dict(),
            },
            "chunk_count": len(chunks),
            "vector_count": int(index.ntotal),
            "dimension": int(index.d),
            "chunks_sha256": _sha256_file(chunks_path),
            "metadata_sha256": _sha256_file(metadata_path),
            "index_sha256": _sha256_file(index_path),
            "build_elapsed_ms": elapsed_ms,
            "source": "rebuilt_ablation_variant",
        }
        _atomic_json(staging / "manifest.json", manifest)
        paths["root"].parent.mkdir(parents=True, exist_ok=True)
        if paths["root"].exists():
            shutil.rmtree(paths["root"])
        staging.replace(paths["root"])
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    loaded = _load_cached_materialization(context, config)
    if loaded is None:
        raise RetrievalAblationError("retrieval materialization was not retained")
    return loaded


def _retrieve(
    material: MaterializedIndex,
    *,
    model: Any,
    query: str,
    dimension: str,
    top_k: int,
    search_k: int,
    max_chunks_per_paper: int,
) -> tuple[tuple[RankedChunk, ...], float]:
    import numpy as np

    started = time.perf_counter()
    vector = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    vector = np.asarray(vector, dtype="float32")
    candidate_count = min(max(search_k, top_k), int(material.index.ntotal))
    scores, indices = material.index.search(vector, candidate_count)
    candidates: list[tuple[RankedChunk, str]] = []
    seen_chunks: set[str] = set()
    text_by_id = {str(item["chunk_id"]): str(item["text"]) for item in material.chunks}
    for score, position in zip(scores[0], indices[0], strict=True):
        if int(position) < 0 or int(position) >= len(material.metadata):
            continue
        meta = material.metadata[int(position)]
        chunk_id = str(meta.get("chunk_id", ""))
        paper_id = str(meta.get("paper_id", ""))
        if not chunk_id or not paper_id or chunk_id in seen_chunks:
            continue
        seen_chunks.add(chunk_id)
        candidates.append(
            (
                RankedChunk(chunk_id=chunk_id, paper_id=paper_id, score=float(score)),
                text_by_id.get(chunk_id, ""),
            )
        )
    if dimension == "Results":
        candidates.sort(
            key=lambda item: (
                results_evidence_score(item[1]) >= MIN_RESULTS_EVIDENCE_SCORE,
                results_evidence_score(item[1]),
                item[0].score,
            ),
            reverse=True,
        )
    retained = [
        item[0]
        for item in select_coverage_first(
            candidates,
            top_k=top_k,
            max_items_per_paper=max_chunks_per_paper,
            paper_id=lambda item: item[0].paper_id,
            item_id=lambda item: item[0].chunk_id,
        )
    ]
    if dimension == "Results":
        retained.sort(key=lambda chunk: chunk.score, reverse=True)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return tuple(retained), elapsed_ms


def _item_path(
    context: RetrievalAblationContext,
    config: RetrievalConfiguration,
    question_id: str,
) -> Path:
    return context.output_root / "items" / config.key / f"{question_id}.json"


def _load_existing_item(
    context: RetrievalAblationContext,
    config: RetrievalConfiguration,
    question: Mapping[str, Any],
) -> dict[str, Any] | None:
    path = _item_path(context, config, str(question["question_id"]))
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RetrievalAblationError("retained retrieval item is invalid") from exc
    if not isinstance(value, dict):
        raise RetrievalAblationError("retained retrieval item must be an object")
    if value.get("plan_id") != context.plan.plan_id:
        raise RetrievalAblationError("retained retrieval item belongs to another plan")
    if value.get("config_id") != config.config_id:
        raise RetrievalAblationError("retained retrieval item configuration drift")
    if value.get("question_id") != question["question_id"]:
        raise RetrievalAblationError("retained retrieval item question drift")
    if value.get("suite_id") != context.suite.suite_id:
        raise RetrievalAblationError("retained retrieval item suite drift")
    if value.get("software_commit") != context.software_commit:
        raise RetrievalAblationError("retained retrieval item software drift")
    if value.get("local_readiness_id") != context.prepared.receipt["readiness_id"]:
        raise RetrievalAblationError("retained retrieval item corpus drift")
    if value.get("dimension") != question["dimension"]:
        raise RetrievalAblationError("retained retrieval item dimension drift")
    query = build_dimension_query(
        str(question["topic"]),
        str(question["dimension"]),
    )
    if value.get("query_sha256") != _sha256_bytes(query.encode("utf-8")):
        raise RetrievalAblationError("retained retrieval item query drift")
    materialization = value.get("materialization")
    if not isinstance(materialization, Mapping):
        raise RetrievalAblationError("retained retrieval item materialization is invalid")
    if materialization.get("materialization_id") != config.materialization_id:
        raise RetrievalAblationError("retained retrieval item materialization drift")
    return value


def _aggregate(
    items: Sequence[Mapping[str, Any]],
    config: RetrievalConfiguration,
) -> dict[str, Any]:
    numeric_metrics = _METRIC_NAMES
    averages: dict[str, float] = {}
    for metric in numeric_metrics:
        averages[metric] = round(
            sum(float(item["metrics"][metric]) for item in items) / len(items),
            8 if metric != "retrieval_latency_ms" else 4,
        )
    dimensions: dict[str, dict[str, float]] = {}
    for dimension in ("Problem", "Method", "Dataset", "Results", "Limitations"):
        subset = [item for item in items if item["dimension"] == dimension]
        dimensions[dimension] = {
            metric: round(
                sum(float(item["metrics"][metric]) for item in subset) / len(subset),
                8 if metric != "retrieval_latency_ms" else 4,
            )
            for metric in numeric_metrics
        }
    manifest = items[0]["materialization"]
    return {
        "config_key": config.key,
        "config_id": config.config_id,
        "configuration": config.to_dict(),
        "question_count": len(items),
        "materialization": manifest,
        "overall": averages,
        "by_dimension": dimensions,
    }


def _csv_items(items: Sequence[Mapping[str, Any]]) -> str:
    output = StringIO()
    fields = [
        "config_key",
        "question_id",
        "dimension",
        "primary_recall",
        "context_recall",
        "graded_precision",
        "ndcg",
        "mrr_primary",
        "paper_coverage",
        "chunk_redundancy",
        "retrieval_latency_ms",
        "retrieved_chunk_count",
        "unique_paper_count",
        "retrieved_paper_ids",
    ]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for item in items:
        metrics = item["metrics"]
        writer.writerow(
            {
                "config_key": item["config_key"],
                "question_id": item["question_id"],
                "dimension": item["dimension"],
                **{key: metrics[key] for key in fields if key in metrics},
                "retrieved_paper_ids": "|".join(item["retrieved_paper_ids"]),
            }
        )
    return output.getvalue()


def _csv_summary(summaries: Sequence[Mapping[str, Any]]) -> str:
    output = StringIO()
    fields = [
        "config_key",
        *_METRIC_NAMES,
        "chunk_count",
        "index_size_bytes",
        "build_elapsed_ms",
    ]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for summary in summaries:
        writer.writerow(
            {
                "config_key": summary["config_key"],
                **summary["overall"],
                "chunk_count": summary["materialization"]["chunk_count"],
                "index_size_bytes": summary["materialization"]["index_size_bytes"],
                "build_elapsed_ms": summary["materialization"]["build_elapsed_ms"],
            }
        )
    return output.getvalue()


def execute_retrieval_ablation(
    context: RetrievalAblationContext,
    *,
    offline: bool,
) -> dict[str, JSONValue]:
    preflight = retrieval_ablation_preflight(context)
    if not preflight["execution_ready"]:
        raise RetrievalAblationError("retrieval ablation preflight is not execution-ready")
    context.output_root.mkdir(parents=True, exist_ok=True)
    parsed: dict[str, dict[str, Any]] | None = None
    models: dict[str, Any] = {}
    materializations: dict[str, MaterializedIndex] = {}
    items: list[dict[str, Any]] = []

    for config in context.plan.configurations:
        material = materializations.get(config.materialization_id)
        if material is None:
            material = _load_cached_materialization(context, config)
            if material is None:
                if _is_task1_baseline(config):
                    material = _retain_task1_materialization(context, config)
                else:
                    if parsed is None:
                        parsed = _parse_exact_papers(context)
                    material = _build_materialization(
                        context,
                        config,
                        parsed=parsed,
                        models=models,
                        offline=offline,
                    )
            materializations[config.materialization_id] = material
        model = models.get(config.embedding.model)
        if model is None:
            model = _model(config.embedding.model, offline=offline)
            models[config.embedding.model] = model

        material_view = {
            "materialization_id": material.materialization_id,
            "chunk_count": material.manifest["chunk_count"],
            "vector_count": material.manifest["vector_count"],
            "dimension": material.manifest["dimension"],
            "index_size_bytes": _materialization_paths(context, material.materialization_id)[
                "index"
            ]
            .stat()
            .st_size,
            "build_elapsed_ms": material.manifest["build_elapsed_ms"],
            "source": material.manifest["source"],
        }
        for question in context.questions:
            existing = _load_existing_item(context, config, question)
            if existing is not None:
                items.append(existing)
                continue
            query = build_dimension_query(str(question["topic"]), str(question["dimension"]))
            ranked, latency_ms = _retrieve(
                material,
                model=model,
                query=query,
                dimension=str(question["dimension"]),
                top_k=config.top_k,
                search_k=context.plan.search_k,
                max_chunks_per_paper=context.plan.max_chunks_per_paper,
            )
            metrics = score_retrieval(
                labels=_paper_labels(question),
                ranked_chunks=ranked,
                total_paper_count=len(context.suite.ordered_paper_ids),
                latency_ms=latency_ms,
            )
            item = {
                "schema_version": 1,
                "plan_id": context.plan.plan_id,
                "suite_id": context.suite.suite_id,
                "software_commit": context.software_commit,
                "local_readiness_id": context.prepared.receipt["readiness_id"],
                "config_key": config.key,
                "config_id": config.config_id,
                "question_id": question["question_id"],
                "dimension": question["dimension"],
                "query_sha256": _sha256_bytes(query.encode("utf-8")),
                "retrieved_chunk_ids": [item.chunk_id for item in ranked],
                "retrieved_paper_ids": list(_unique_papers(ranked)),
                "metrics": metrics,
                "materialization": material_view,
            }
            _atomic_json(_item_path(context, config, str(question["question_id"])), item)
            items.append(item)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        grouped[str(item["config_key"])].append(item)
    summaries = [_aggregate(grouped[config.key], config) for config in context.plan.configurations]
    baseline = summaries[0]
    baseline_metrics = baseline["overall"]
    for summary in summaries:
        summary["delta_from_baseline"] = {
            metric: round(
                float(summary["overall"][metric]) - float(baseline_metrics[metric]),
                8,
            )
            for metric in _METRIC_NAMES
        }

    manifest = {
        "schema_version": 1,
        "plan_id": context.plan.plan_id,
        "suite_id": context.suite.suite_id,
        "question_set_id": context.suite.question_set.question_set_id,
        "paper_set_id": context.plan.paper_set_id,
        "software_commit": context.software_commit,
        "local_readiness_id": context.prepared.receipt["readiness_id"],
        "local_corpus_id": context.prepared.corpus_manifest.corpus_id,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.system().lower(),
            "packages": _runtime_versions(),
        },
        "question_count": len(context.questions),
        "configuration_count": len(context.plan.configurations),
        "item_count": len(items),
        "provider_calls": 0,
        "evaluation_level": "paper",
        "paper_selection_policy": context.plan.paper_selection_policy,
        "completed": len(items) == len(context.questions) * len(context.plan.configurations),
    }
    result = {
        "schema_version": 1,
        "manifest": manifest,
        "configurations": summaries,
        "interpretation": {
            "primary_relevance": "paper_relevance label 2",
            "context_relevance": "paper_relevance labels 1 or 2",
            "scope": "paper-level retrieval only; no chunk-level relevance judgments",
            "paper_selection": context.plan.paper_selection_policy,
        },
    }
    _atomic_json(context.output_root / "retrieval-ablation-items.json", items)
    _atomic_text(context.output_root / "retrieval-ablation-items.csv", _csv_items(items))
    _atomic_json(context.output_root / "retrieval-ablation-summary.json", result)
    _atomic_text(
        context.output_root / "retrieval-ablation-summary.csv",
        _csv_summary(summaries),
    )
    _atomic_json(context.output_root / "retrieval-ablation-manifest.json", manifest)
    return json.loads(json.dumps(result, ensure_ascii=False, sort_keys=True))


def retrieval_ablation_status(output_root: str | Path) -> dict[str, JSONValue]:
    root = Path(output_root)
    manifest_path = root / "retrieval-ablation-manifest.json"
    summary_path = root / "retrieval-ablation-summary.json"
    if not manifest_path.is_file() or not summary_path.is_file():
        item_paths = tuple(sorted((root / "items").glob("*/*.json")))
        configurations = {path.parent.name for path in item_paths}
        return {
            "schema_version": 1,
            "completed": False,
            "item_count": len(item_paths),
            "configuration_count": len(configurations),
        }
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RetrievalAblationError("retrieval ablation status artifacts are invalid") from exc
    if not isinstance(manifest, dict) or not isinstance(summary, dict):
        raise RetrievalAblationError("retrieval ablation status artifacts are invalid")
    return {
        "schema_version": 1,
        "completed": bool(
            manifest.get("completed")
            and manifest.get("item_count") == 80
            and manifest.get("configuration_count") == 8
            and manifest.get("paper_selection_policy") == PAPER_SELECTION_POLICY_VERSION
        ),
        "plan_id": manifest.get("plan_id"),
        "item_count": int(manifest.get("item_count", 0)),
        "configuration_count": int(manifest.get("configuration_count", 0)),
        "summary_path": str(summary_path),
    }


__all__ = [
    "DEFAULT_CASES",
    "DEFAULT_OUTPUT_ROOT",
    "DEFAULT_PLAN",
    "DEFAULT_PRIVATE_ROOT",
    "DEFAULT_QUESTIONS",
    "EmbeddingAuthority",
    "RankedChunk",
    "RetrievalAblationContext",
    "RetrievalAblationError",
    "RetrievalAblationPlan",
    "RetrievalConfiguration",
    "build_retrieval_ablation_context",
    "execute_retrieval_ablation",
    "retrieval_ablation_preflight",
    "retrieval_ablation_status",
    "score_retrieval",
]
