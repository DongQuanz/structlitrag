"""Fully supplied synthetic identities for the offline evidence-infrastructure gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.application.client_policy import EVALUATION_CLIENT_POLICY
from src.application.index_manifest import IndexBuildConfig, IndexManifest
from src.application.models import CorpusManifest, identity_digest

from .manifest import EnvironmentFingerprint, EvaluationManifest
from .retention import run_dry_run


def synthetic_papers() -> list[dict[str, Any]]:
    """Return rights-safe metadata-only records; no paper content is used."""
    return [
        {
            "paper_id": "synthetic-paper-001",
            "source": "synthetic_fixture",
            "source_version": "v1",
            "title": "Synthetic Evidence Architecture Study",
            "authors": ["Fixture Author A"],
            "year": 2026,
            "acquisition_url": "https://example.invalid/synthetic-paper-001/v1",
            "license_when_known": "CC0-1.0",
            "rights_status": "synthetic-metadata-only",
            "pdf_sha256_when_local": None,
            "content_sha256": "1" * 64,
        },
        {
            "paper_id": "synthetic-paper-002",
            "source": "synthetic_fixture",
            "source_version": "v1",
            "title": "Synthetic Retention Protocol Study",
            "authors": ["Fixture Author B"],
            "year": 2026,
            "acquisition_url": "https://example.invalid/synthetic-paper-002/v1",
            "license_when_known": "CC0-1.0",
            "rights_status": "synthetic-metadata-only",
            "pdf_sha256_when_local": None,
            "content_sha256": "2" * 64,
        },
    ]


def build_synthetic_dry_run_manifest(*, software_commit: str) -> EvaluationManifest:
    """Build a deterministic manifest without search, download, model, or index work."""
    papers = synthetic_papers()
    chunks_digest = identity_digest(
        {
            "identity_type": "synthetic_chunk_inventory",
            "identity_version": 1,
            "chunk_ids": ["synthetic-paper-001:0001", "synthetic-paper-002:0001"],
        }
    )
    corpus = CorpusManifest.create(
        name="Synthetic evaluation evidence corpus",
        created_at="2026-01-01T00:00:00Z",
        papers=papers,
        parser={
            "implementation_version": "synthetic-parser-contract-v1",
            "config": {"execution": "not_executed"},
        },
        chunking={
            "implementation_version": "synthetic-chunker-contract-v1",
            "tokenizer_id": "synthetic-tokenizer-v1",
            "chunk_size": 512,
            "overlap": 64,
        },
        chunks_digest=chunks_digest,
        extensions={
            "corpus_policy_version": 1,
            "chunk_count": 2,
            "redistribution_policy": "synthetic-metadata-only",
        },
    )
    index = IndexManifest.create(
        corpus=corpus,
        config=IndexBuildConfig(
            provider="synthetic-local",
            model="synthetic-embedding-contract",
            revision="v1",
            dimension=8,
            normalized=True,
            index_type="SyntheticIndexContract",
            metadata_schema_version=1,
        ),
        created_at="2026-01-01T00:00:00Z",
        chunk_count=2,
        metadata_digest="3" * 64,
        index_sha256="4" * 64,
        metadata_sha256="5" * 64,
        extensions={"execution": "not_executed"},
    )
    environment = EnvironmentFingerprint.from_current(
        package_names=("anthropic", "faiss-cpu", "numpy", "streamlit"),
        application_versions={
            "analysis_run_schema": 1,
            "corpus_manifest_schema": 1,
            "evaluation_manifest_schema": 1,
            "index_manifest_schema": 1,
            "workspace_schema": 1,
        },
    )
    prompt_hashes = {
        stage: identity_digest(
            {
                "identity_type": "prompt_contract",
                "identity_version": 1,
                "stage": stage,
                "execution": "not_executed",
            }
        )
        for stage in ("extraction", "synthesis", "repair")
    }
    return EvaluationManifest.create(
        software_commit=software_commit,
        case_label="Synthetic retained-evidence infrastructure gate",
        topic="synthetic evidence retention",
        source_mode="fixed_local",
        selected_papers=papers,
        corpus_manifest=corpus,
        index_manifest=index,
        index_generation="synthetic-generation-v1",
        dimensions=("Problem", "Method", "Dataset", "Results", "Limitations"),
        policy_versions={
            "retrieval": "retrieval-contract-v1",
            "extraction": "extraction-contract-v1",
            "synthesis": "synthesis-contract-v1",
        },
        models={
            "extraction": {"id": "synthetic-model-contract", "revision": "v1"},
            "synthesis": {"id": "synthetic-model-contract", "revision": "v1"},
            "repair": {"id": "synthetic-model-contract", "revision": "v1"},
        },
        prompt_hashes=prompt_hashes,
        client_policy=EVALUATION_CLIENT_POLICY,
        execution_mode="dry_run",
        environment=environment,
        expected_artifact_roles=("evaluation_manifest", "dry_run_result"),
    )


def execute_synthetic_dry_run(
    *,
    software_commit: str,
    output_root: str | Path,
) -> dict[str, Any]:
    """Execute exactly the local manifest/retention gate and return portable results."""
    manifest = build_synthetic_dry_run_manifest(software_commit=software_commit)
    return run_dry_run(manifest=manifest, output_root=output_root)


__all__ = [
    "build_synthetic_dry_run_manifest",
    "execute_synthetic_dry_run",
    "synthetic_papers",
]
