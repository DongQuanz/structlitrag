"""Offline readiness-UI tests for the fixed/local corpus and index lifecycle."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.components.workspace import (
    apply_readiness_patch,
    new_workspace_state,
    reset_workspace_state,
)
from app.readiness import (
    FixedLocalInputs,
    ReadinessServices,
    build_fixed_local_index,
    inspect_fixed_local_readiness,
)
from src.application.index_manifest import (
    IndexBuildConfig,
    IndexManifest,
    build_corpus_manifest,
    load_corpus_manifest,
    persist_corpus_manifest,
    validate_corpus_manifest,
)
from src.application.index_service import (
    IndexInspection,
    IndexLifecycleState,
    IndexLifecycleStatus,
)
from src.chunk_schema import validate_chunks

REPO_ROOT = Path(__file__).parents[1]
APP_PATH = REPO_ROOT / "tests" / "fixtures" / "technical_workspace_app.py"
FORBIDDEN_PASSIVE_PREFIXES = (
    "src.application.orchestrator",
    "src.application.index_service",
    "src.retrieval",
    "src.synthesis",
    "anthropic",
    "faiss",
    "sentence_transformers",
)


@dataclass(frozen=True)
class _FakeHandle:
    manifest: IndexManifest
    status: IndexLifecycleStatus
    generation: str


@dataclass(frozen=True)
class _FixtureInputs:
    inputs: FixedLocalInputs
    manifest: Any
    chunks: list[dict[str, Any]]
    config: IndexBuildConfig


def _chunks() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "paper-alpha:method:0000",
            "paper_id": "paper-alpha",
            "title": "Alpha methods",
            "authors": ["Ada Author"],
            "year": 2024,
            "chunk_index": 0,
            "total_chunks": 1,
            "text": "Alpha exact chunk text must stay outside session state.",
            "token_count": 9,
        },
        {
            "chunk_id": "paper-beta:method:0000",
            "paper_id": "paper-beta",
            "title": "Beta methods",
            "authors": ["Ben Author"],
            "year": 2025,
            "chunk_index": 0,
            "total_chunks": 1,
            "text": "Beta exact chunk text must stay outside session state.",
            "token_count": 9,
        },
    ]


def _papers() -> list[dict[str, Any]]:
    return [
        {
            "paper_id": "paper-alpha",
            "source": "arxiv",
            "source_version": "v1",
            "title": "Alpha methods",
            "authors": ["Ada Author"],
            "year": 2024,
            "acquisition_url": "https://arxiv.org/abs/paper-alpha",
            "license_when_known": "CC-BY-4.0",
            "rights_status": "reviewed-local-use",
            "pdf_sha256_when_local": "a" * 64,
            "content_sha256": "b" * 64,
        },
        {
            "paper_id": "paper-beta",
            "source": "arxiv",
            "source_version": "v2",
            "title": "Beta methods",
            "authors": ["Ben Author"],
            "year": 2025,
            "acquisition_url": "https://arxiv.org/abs/paper-beta",
            "license_when_known": None,
            "rights_status": "review-required",
            "pdf_sha256_when_local": "c" * 64,
            "content_sha256": "d" * 64,
        },
    ]


@pytest.fixture
def fixed_inputs(tmp_path: Path) -> _FixtureInputs:
    chunks = _chunks()
    manifest = build_corpus_manifest(
        name="Deterministic local corpus",
        created_at="2026-07-29T00:00:00Z",
        papers=_papers(),
        parser={"implementation_version": "fixture-parser-v1", "config": {}},
        chunking={
            "implementation_version": "fixture-chunker-v1",
            "tokenizer_id": "fixture-tokenizer",
            "chunk_size": 64,
            "overlap": 8,
        },
        chunks=chunks,
        redistribution_policy="local-only",
    )
    manifest = replace(
        manifest,
        extensions={
            **manifest.extensions,
            "warnings": ["Source records remain local-only."],
        },
    )
    manifest_path = tmp_path / "corpus_manifest.json"
    chunks_path = tmp_path / "chunks.json"
    persist_corpus_manifest(manifest, manifest_path, chunks=chunks)
    chunks_path.write_text(
        json.dumps(chunks, ensure_ascii=False, sort_keys=True, indent=2),
        encoding="utf-8",
    )
    config = IndexBuildConfig(
        provider="fixture-provider",
        model="fixture-embedding",
        revision="fixture-revision-v1",
        dimension=4,
        normalized=True,
        index_type="IndexFlatIP",
        metadata_schema_version=1,
    )
    return _FixtureInputs(
        inputs=FixedLocalInputs(
            manifest_path=manifest_path,
            chunks_path=chunks_path,
            index_root=tmp_path / "index",
        ),
        manifest=manifest,
        chunks=chunks,
        config=config,
    )


def _status(state: IndexLifecycleState, reason: str) -> IndexLifecycleStatus:
    actions = {
        IndexLifecycleState.COMPATIBLE: "reuse",
        IndexLifecycleState.MISSING: "build",
        IndexLifecycleState.STALE: "rebuild",
        IndexLifecycleState.CORRUPT: "rebuild",
    }
    return IndexLifecycleStatus(state=state, safe_action=actions[state], reason=reason)


def _handle(fixture: _FixtureInputs, generation: str = "fixture-generation") -> _FakeHandle:
    manifest = IndexManifest.create(
        corpus=fixture.manifest,
        config=fixture.config,
        created_at="2026-07-29T00:00:01Z",
        chunk_count=len(fixture.chunks),
        metadata_digest="e" * 64,
        index_sha256="f" * 64,
        metadata_sha256="1" * 64,
    )
    return _FakeHandle(
        manifest=manifest,
        status=_status(
            IndexLifecycleState.COMPATIBLE,
            "validated_manifest_and_artifacts",
        ),
        generation=generation,
    )


def _services(
    fixture: _FixtureInputs,
    *,
    inspect: Any,
    build: Any | None = None,
) -> ReadinessServices:
    return ReadinessServices(
        load_corpus_manifest=load_corpus_manifest,
        validate_chunks=validate_chunks,
        validate_corpus_manifest=validate_corpus_manifest,
        inspect_index=inspect,
        build_or_load_index=build or (lambda **_kwargs: pytest.fail("unexpected build")),
        index_config=fixture.config,
    )


def _run_cold_python(body: str) -> None:
    guard = f"""
import importlib.abc
import sys

FORBIDDEN_PASSIVE_PREFIXES = {FORBIDDEN_PASSIVE_PREFIXES!r}

def is_forbidden(name):
    return any(
        name == prefix or name.startswith(prefix + ".")
        for prefix in FORBIDDEN_PASSIVE_PREFIXES
    )

class ForbiddenBackendFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        del path, target
        if is_forbidden(fullname):
            raise ImportError("forbidden passive readiness import: " + fullname)
        return None

sys.meta_path.insert(0, ForbiddenBackendFinder())
"""
    footer = """
loaded_forbidden = sorted(name for name in sys.modules if is_forbidden(name))
assert loaded_forbidden == [], loaded_forbidden
"""
    result = subprocess.run(
        [sys.executable, "-c", guard + body + footer],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, (
        f"cold readiness check failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def _run_app_test(body: str) -> None:
    setup = f"""
import json
import socket
from types import SimpleNamespace
from streamlit.testing.v1 import AppTest

def reject_network(*args, **kwargs):
    del args, kwargs
    raise AssertionError("readiness UI attempted a network connection")

socket.create_connection = reject_network
socket.socket.connect = reject_network

import app.readiness as readiness
from app.components.workspace import WORKSPACE_SESSION_KEY, new_workspace_state
from app.readiness import ReadinessResult
from app.runtime_cache import get_cached_index_handle
APP_PATH = {str(APP_PATH)!r}

def start_app():
    app = AppTest.from_file(APP_PATH, default_timeout=10)
    app.run()
    assert not app.exception, [item.value for item in app.exception]
    return app

def button(app, label):
    return next(item for item in app.button if item.label == label)

def rendered_text(app):
    groups = (
        app.title,
        app.subheader,
        app.markdown,
        app.caption,
        app.info,
        app.warning,
        app.error,
        app.success,
        app.metric,
    )
    return "\\n".join(str(item.value) for group in groups for item in group)
"""
    _run_cold_python(setup + body)


def test_passive_readiness_import_and_rerun_are_backend_network_and_operation_free() -> None:
    _run_app_test(
        """
calls = {"inspect": 0, "build": 0}

def forbidden_inspect():
    calls["inspect"] += 1
    raise AssertionError("passive rerun inspected readiness")

def forbidden_build(**kwargs):
    del kwargs
    calls["build"] += 1
    raise AssertionError("passive rerun built an index")

readiness.inspect_fixed_local_readiness = forbidden_inspect
readiness.build_fixed_local_index = forbidden_build

app = start_app()
assert calls == {"inspect": 0, "build": 0}
initial = dict(app.session_state[WORKSPACE_SESSION_KEY])

app.run()
assert not app.exception, [item.value for item in app.exception]
assert calls == {"inspect": 0, "build": 0}
assert dict(app.session_state[WORKSPACE_SESSION_KEY]) == initial
"""
    )


def test_explicit_valid_load_uses_exact_manifest_chunks_and_real_short_id(
    fixed_inputs: _FixtureInputs,
) -> None:
    inspect_calls: list[dict[str, Any]] = []
    compatible_handle = _handle(fixed_inputs)

    def inspect(**kwargs: Any) -> IndexInspection:
        inspect_calls.append(kwargs)
        return IndexInspection(status=compatible_handle.status, handle=compatible_handle)

    result = inspect_fixed_local_readiness(
        inputs=fixed_inputs.inputs,
        services=_services(fixed_inputs, inspect=inspect),
    )

    assert len(inspect_calls) == 1
    assert inspect_calls[0]["corpus_manifest"] == fixed_inputs.manifest
    assert inspect_calls[0]["chunks"] == fixed_inputs.chunks
    assert result.corpus == {
        "source_mode": "fixed_local",
        "corpus_id": fixed_inputs.manifest.corpus_id,
        "fingerprint": fixed_inputs.manifest.corpus_id[:12],
        "name": "Deterministic local corpus",
        "paper_count": 2,
        "chunk_count": 2,
        "redistribution_policy": "local-only",
        "rights_statuses": ["review-required", "reviewed-local-use"],
        "licenses": ["CC-BY-4.0"],
        "policy_warnings": ["Source records remain local-only."],
        "paper_registry": [
            {
                "paper_id": "paper-alpha",
                "title": "Alpha methods",
                "authors": ["Ada Author"],
                "year": 2024,
            },
            {
                "paper_id": "paper-beta",
                "title": "Beta methods",
                "authors": ["Ben Author"],
                "year": 2025,
            },
        ],
    }
    assert result.readiness["state"] == "ready"
    assert result.readiness["analysis_eligible"] is True
    assert result.handle is compatible_handle
    serialized = json.dumps(result.state_patch(), ensure_ascii=False, sort_keys=True)
    assert str(fixed_inputs.inputs.manifest_path.parent) not in serialized
    assert "Alpha exact chunk text" not in serialized


def test_compatible_inspection_renders_complete_manifest_values_as_reused(
    fixed_inputs: _FixtureInputs,
) -> None:
    compatible_handle = _handle(fixed_inputs, generation="generation-compatible")
    result = inspect_fixed_local_readiness(
        inputs=fixed_inputs.inputs,
        services=_services(
            fixed_inputs,
            inspect=lambda **_kwargs: IndexInspection(
                status=compatible_handle.status,
                handle=compatible_handle,
            ),
        ),
    )

    assert result.index == {
        "index_id": compatible_handle.manifest.index_id,
        "fingerprint": compatible_handle.manifest.index_id[:12],
        "generation": "generation-compatible",
        "lifecycle_state": "compatible",
        "safe_action": "reuse",
        "disposition": "reused",
        "embedding_provider": "fixture-provider",
        "embedding_model": "fixture-embedding",
        "embedding_revision": "fixture-revision-v1",
        "vector_dimension": 4,
        "normalized": True,
        "index_type": "IndexFlatIP",
        "metadata_schema_version": 1,
        "chunk_count": 2,
        "reason_code": "validated_manifest_and_artifacts",
        "warning": "The active generation passed manifest and artifact validation.",
    }


def test_manifest_and_index_display_values_omit_embedded_paths_from_portable_state(
    fixed_inputs: _FixtureInputs,
) -> None:
    papers = [dict(paper) for paper in fixed_inputs.manifest.papers]
    papers[0]["rights_status"] = r"path=C:\Users\Example\private"
    papers[1]["license_when_known"] = 'file="\\\\server\\share\\private"'
    unsafe_multiline_warning = (
        "Review before release.\nartifact=/mnt/data/index.faiss\nDo not expose this location."
    )
    manifest = replace(
        fixed_inputs.manifest,
        name="Corpus (path=/home/example/private)",
        papers=tuple(papers),
        extensions={
            **fixed_inputs.manifest.extensions,
            "redistribution_policy": "source: file:///home/example/private",
            "warnings": [
                "https://arxiv.org/abs/example",
                "Ordinary prose, with punctuation (retained).",
                "Reviewed sample ratio: 1/2",
                unsafe_multiline_warning,
                "Quoted path: '/opt/private/corpus.json'.",
                "Bracketed path: [/srv/private/index].",
                "Forward UNC path: (//server/share/private).",
            ],
        },
    )
    persist_corpus_manifest(
        manifest,
        fixed_inputs.inputs.manifest_path,
        chunks=fixed_inputs.chunks,
    )
    index_manifest = SimpleNamespace(
        index_id="9" * 64,
        corpus_id=manifest.corpus_id,
        embedding={
            "provider": "source: (/tmp/provider-cache)",
            "model": "fixture-model",
            "revision": "revision-2026.07",
            "dimension": 4,
            "normalized": True,
        },
        index={"type": "IndexFlatIP", "metadata_schema_version": 1},
        chunk_count=len(fixed_inputs.chunks),
    )
    handle = SimpleNamespace(
        manifest=index_manifest,
        status=_status(
            IndexLifecycleState.COMPATIBLE,
            "validated_manifest_and_artifacts",
        ),
        generation="safe-generation",
    )

    result = inspect_fixed_local_readiness(
        inputs=fixed_inputs.inputs,
        services=_services(
            fixed_inputs,
            inspect=lambda **_kwargs: IndexInspection(
                status=handle.status,
                handle=handle,
            ),
        ),
    )

    def string_values(value: Any):
        if isinstance(value, dict):
            for item in value.values():
                yield from string_values(item)
        elif isinstance(value, list | tuple):
            for item in value:
                yield from string_values(item)
        elif isinstance(value, str):
            yield value

    portable = "\n".join(string_values(result.state_patch()))

    unsafe_values = (
        "path=/home/example/private",
        "artifact=/mnt/data/index.faiss",
        "file:///home/example/private",
        r"path=C:\Users\Example\private",
        r"\\server\share\private",
        unsafe_multiline_warning,
        "/opt/private/corpus.json",
        "/srv/private/index",
        "//server/share/private",
        "/tmp/provider-cache",
    )
    for unsafe_value in unsafe_values:
        assert unsafe_value not in portable

    for safe_value in (
        "https://arxiv.org/abs/example",
        "CC-BY-4.0",
        "review-required",
        "1/2",
        "IndexFlatIP",
        "revision-2026.07",
        "Ordinary prose, with punctuation (retained).",
    ):
        assert safe_value in portable

    assert result.corpus["name"] is None
    assert result.corpus["redistribution_policy"] is None
    assert result.corpus["rights_statuses"] == ["review-required"]
    assert result.corpus["licenses"] == ["CC-BY-4.0"]
    assert result.index["embedding_provider"] is None
    assert result.index["generation"] == "safe-generation"
    assert result.readiness["analysis_eligible"] is True


def test_unsafe_required_generation_fails_closed_without_portable_path(
    fixed_inputs: _FixtureInputs,
) -> None:
    handle = _handle(
        fixed_inputs,
        generation="source: file:///tmp/private-generation",
    )
    result = inspect_fixed_local_readiness(
        inputs=fixed_inputs.inputs,
        services=_services(
            fixed_inputs,
            inspect=lambda **_kwargs: IndexInspection(
                status=handle.status,
                handle=handle,
            ),
        ),
    )
    portable = json.dumps(result.state_patch(), ensure_ascii=False, sort_keys=True)

    assert result.handle is None
    assert result.readiness["state"] == "not_ready"
    assert result.readiness["analysis_eligible"] is False
    assert result.operation["code"] == "inspection_failed"
    assert "file:///tmp/private-generation" not in portable
    assert "/tmp/private-generation" not in portable


def test_missing_index_requires_explicit_single_build(fixed_inputs: _FixtureInputs) -> None:
    build_calls: list[dict[str, Any]] = []
    compatible_handle = _handle(fixed_inputs, generation="generation-built")
    missing = _status(IndexLifecycleState.MISSING, "active_reference_missing")

    inspection = inspect_fixed_local_readiness(
        inputs=fixed_inputs.inputs,
        services=_services(
            fixed_inputs,
            inspect=lambda **_kwargs: IndexInspection(status=missing),
        ),
    )
    assert inspection.index["lifecycle_state"] == "missing"
    assert inspection.index["safe_action"] == "build"
    assert inspection.readiness["analysis_eligible"] is False
    assert build_calls == []

    def build(**kwargs: Any) -> _FakeHandle:
        build_calls.append(kwargs)
        return compatible_handle

    built = build_fixed_local_index(
        expected_corpus_id=fixed_inputs.manifest.corpus_id,
        prior_lifecycle_state="missing",
        inputs=fixed_inputs.inputs,
        services=_services(
            fixed_inputs,
            inspect=lambda **_kwargs: pytest.fail("successful build must not reinspect"),
            build=build,
        ),
    )

    assert len(build_calls) == 1
    assert built.index["disposition"] == "built"
    assert built.readiness["analysis_eligible"] is True
    assert built.handle is compatible_handle


@pytest.mark.parametrize("state", [IndexLifecycleState.STALE, IndexLifecycleState.CORRUPT])
def test_stale_and_corrupt_require_explicit_rebuild_and_never_supply_a_handle(
    fixed_inputs: _FixtureInputs,
    state: IndexLifecycleState,
) -> None:
    status = _status(
        state,
        "embedding_mismatch"
        if state is IndexLifecycleState.STALE
        else (
            f"generation failed at {fixed_inputs.inputs.index_root} "
            "Traceback (most recent call last)"
        ),
    )
    result = inspect_fixed_local_readiness(
        inputs=fixed_inputs.inputs,
        services=_services(
            fixed_inputs,
            inspect=lambda **_kwargs: IndexInspection(status=status),
        ),
    )

    assert result.index["lifecycle_state"] == state.value
    assert result.index["safe_action"] == "rebuild"
    assert result.handle is None
    assert result.readiness == {
        "state": "not_ready",
        "reason": "Index action required: rebuild.",
        "analysis_eligible": False,
    }
    if state is IndexLifecycleState.CORRUPT:
        assert result.index["reason_code"] == "unavailable"
    assert str(fixed_inputs.inputs.index_root) not in json.dumps(result.state_patch())


def test_stale_explicit_rebuild_is_called_once_and_labelled_rebuilt(
    fixed_inputs: _FixtureInputs,
) -> None:
    calls = 0
    rebuilt_handle = _handle(fixed_inputs, generation="generation-rebuilt")

    def build(**_kwargs: Any) -> _FakeHandle:
        nonlocal calls
        calls += 1
        return rebuilt_handle

    result = build_fixed_local_index(
        expected_corpus_id=fixed_inputs.manifest.corpus_id,
        prior_lifecycle_state="stale",
        inputs=fixed_inputs.inputs,
        services=_services(
            fixed_inputs,
            inspect=lambda **_kwargs: pytest.fail("successful rebuild must not reinspect"),
            build=build,
        ),
    )

    assert calls == 1
    assert result.index["disposition"] == "rebuilt"
    assert result.operation["code"] == "rebuilt_compatible_index"
    assert result.readiness["analysis_eligible"] is True


@pytest.mark.parametrize(
    ("case", "expected_code"),
    [
        ("manifest_missing", "manifest_missing"),
        ("manifest_invalid", "manifest_invalid"),
        ("chunks_missing", "chunks_missing"),
        ("chunks_invalid", "chunks_invalid"),
        ("corpus_mismatch", "corpus_validation_failed"),
    ],
)
def test_corpus_input_failures_are_stable_serializable_and_path_safe(
    fixed_inputs: _FixtureInputs,
    case: str,
    expected_code: str,
) -> None:
    inputs = fixed_inputs.inputs
    if case == "manifest_missing":
        inputs = replace(inputs, manifest_path=inputs.manifest_path.parent / "absent.json")
    elif case == "manifest_invalid":
        inputs.manifest_path.write_text("{broken", encoding="utf-8")
    elif case == "chunks_missing":
        inputs = replace(inputs, chunks_path=inputs.chunks_path.parent / "absent.json")
    elif case == "chunks_invalid":
        inputs.chunks_path.write_text("{}", encoding="utf-8")
    else:
        changed = _chunks()
        changed[0]["text"] = "Changed but structurally valid chunk."
        inputs.chunks_path.write_text(json.dumps(changed), encoding="utf-8")

    result = inspect_fixed_local_readiness(
        inputs=inputs,
        services=_services(
            fixed_inputs,
            inspect=lambda **_kwargs: pytest.fail("invalid corpus must not inspect"),
        ),
    )
    serialized = json.dumps(result.state_patch(), ensure_ascii=False, sort_keys=True)

    assert result.operation["code"] == expected_code
    assert result.operation["state"] == "failed"
    assert result.readiness["analysis_eligible"] is False
    assert result.handle is None
    assert str(fixed_inputs.inputs.manifest_path.parent) not in serialized
    assert "Traceback" not in serialized
    assert "broken" not in serialized


def test_inspection_failure_discards_raw_exception_and_keeps_valid_corpus(
    fixed_inputs: _FixtureInputs,
) -> None:
    def fail_inspection(**_kwargs: Any) -> None:
        raise OSError(
            f"cannot inspect {fixed_inputs.inputs.index_root} Traceback (most recent call last)"
        )

    result = inspect_fixed_local_readiness(
        inputs=fixed_inputs.inputs,
        services=_services(fixed_inputs, inspect=fail_inspection),
    )
    serialized = json.dumps(result.state_patch(), ensure_ascii=False, sort_keys=True)

    assert result.corpus["corpus_id"] == fixed_inputs.manifest.corpus_id
    assert result.index["lifecycle_state"] is None
    assert result.operation["code"] == "inspection_failed"
    assert result.readiness["analysis_eligible"] is False
    assert str(fixed_inputs.inputs.index_root) not in serialized
    assert "Traceback" not in serialized


def test_rebuild_failure_retains_service_safe_action_without_raw_error(
    fixed_inputs: _FixtureInputs,
) -> None:
    build_calls = 0
    inspect_calls = 0
    stale = _status(IndexLifecycleState.STALE, "corpus_id_mismatch")

    def fail_build(**_kwargs: Any) -> None:
        nonlocal build_calls
        build_calls += 1
        raise RuntimeError(f"rebuild failed at {fixed_inputs.inputs.index_root}")

    def inspect(**_kwargs: Any) -> IndexInspection:
        nonlocal inspect_calls
        inspect_calls += 1
        return IndexInspection(status=stale)

    result = build_fixed_local_index(
        expected_corpus_id=fixed_inputs.manifest.corpus_id,
        prior_lifecycle_state="stale",
        inputs=fixed_inputs.inputs,
        services=_services(fixed_inputs, inspect=inspect, build=fail_build),
    )
    serialized = json.dumps(result.state_patch(), ensure_ascii=False, sort_keys=True)

    assert build_calls == 1
    assert inspect_calls == 1
    assert result.operation["code"] == "rebuild_failed"
    assert result.index["lifecycle_state"] == "stale"
    assert result.index["safe_action"] == "rebuild"
    assert result.readiness["analysis_eligible"] is False
    assert str(fixed_inputs.inputs.index_root) not in serialized


def test_failed_rebuild_preserves_a_still_compatible_validated_handle(
    fixed_inputs: _FixtureInputs,
) -> None:
    prior_handle = _handle(fixed_inputs, generation="preserved-generation")

    def fail_build(**_kwargs: Any) -> None:
        raise RuntimeError("simulated rebuild failure")

    result = build_fixed_local_index(
        expected_corpus_id=fixed_inputs.manifest.corpus_id,
        prior_lifecycle_state="stale",
        inputs=fixed_inputs.inputs,
        services=_services(
            fixed_inputs,
            inspect=lambda **_kwargs: IndexInspection(
                status=prior_handle.status,
                handle=prior_handle,
            ),
            build=fail_build,
        ),
    )

    assert result.operation["state"] == "failed"
    assert result.operation["code"] == "rebuild_failed"
    assert result.readiness["analysis_eligible"] is True
    assert result.index["disposition"] == "reused"
    assert result.index["generation"] == "preserved-generation"
    assert result.handle is prior_handle


def test_readiness_patch_keeps_state_axes_orthogonal_and_runtime_data_out(
    fixed_inputs: _FixtureInputs,
) -> None:
    compatible_handle = _handle(fixed_inputs)
    result = inspect_fixed_local_readiness(
        inputs=fixed_inputs.inputs,
        services=_services(
            fixed_inputs,
            inspect=lambda **_kwargs: IndexInspection(
                status=compatible_handle.status,
                handle=compatible_handle,
            ),
        ),
    )
    workspace = new_workspace_state()
    workspace["outcome"] = {
        "state": "degraded",
        "run_ids": ["prior-run"],
        "message": "Prior bounded fallback.",
    }

    apply_readiness_patch(workspace, result.state_patch())
    serialized = json.dumps(workspace, ensure_ascii=False, sort_keys=True)

    assert workspace["readiness"]["analysis_eligible"] is True
    assert workspace["operation"]["state"] == "idle"
    assert workspace["outcome"] == {
        "state": "not_run",
        "run_ids": [],
        "message": None,
    }
    assert workspace["corpus_id"] == fixed_inputs.manifest.corpus_id
    assert workspace["index_id"] == compatible_handle.manifest.index_id
    assert workspace["index_generation"] == compatible_handle.generation
    assert "faiss" not in serialized.casefold()
    assert "handle" not in serialized.casefold()
    assert "client" not in serialized.casefold()
    assert "secret" not in serialized.casefold()
    assert "Alpha exact chunk text" not in serialized
    assert str(fixed_inputs.inputs.index_root) not in serialized


def test_apptest_compatible_inspection_renders_reused_manifest_fields_once() -> None:
    _run_app_test(
        """
corpus_id = "8" * 64
index_id = "9" * 64
generation = "reused-generation"
handle = SimpleNamespace(
    manifest=SimpleNamespace(corpus_id=corpus_id, index_id=index_id),
    status=SimpleNamespace(state="compatible", safe_action="reuse"),
    generation=generation,
)
ready = ReadinessResult(
    corpus={
        "source_mode": "fixed_local",
        "corpus_id": corpus_id,
        "fingerprint": corpus_id[:12],
        "name": "Compatible corpus",
        "paper_count": 5,
        "chunk_count": 179,
        "redistribution_policy": "local-only",
        "rights_statuses": ["review-required"],
        "licenses": [],
        "policy_warnings": [],
    },
    index={
        "index_id": index_id,
        "fingerprint": index_id[:12],
        "generation": generation,
        "lifecycle_state": "compatible",
        "safe_action": "reuse",
        "disposition": "reused",
        "embedding_provider": "sentence-transformers",
        "embedding_model": "all-MiniLM-L6-v2",
        "embedding_revision": "UNPINNED",
        "vector_dimension": 384,
        "normalized": True,
        "index_type": "IndexFlatIP",
        "metadata_schema_version": 1,
        "chunk_count": 179,
        "reason_code": "validated_manifest_and_artifacts",
        "warning": "The active generation passed manifest and artifact validation.",
    },
    readiness={
        "state": "ready",
        "reason": "Compatible.",
        "analysis_eligible": True,
    },
    operation={
        "state": "idle",
        "stage": "index_inspection",
        "code": "inspection_completed",
        "message": "Completed.",
    },
    handle=handle,
)
calls = {"inspect": 0}

def inspect():
    calls["inspect"] += 1
    return ready

readiness.inspect_fixed_local_readiness = inspect
app = start_app()
button(app, "Load and inspect fixed/local corpus").click().run()
assert calls["inspect"] == 1

rendered = rendered_text(app)
for expected in (
    "Compatible corpus",
    "Compatible generation reused",
    "sentence-transformers",
    "all-MiniLM-L6-v2",
    "UNPINNED",
    "384",
    "IndexFlatIP",
    "179",
    "reused-generation",
):
    assert expected in rendered

workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert workspace["readiness"]["analysis_eligible"] is True
assert get_cached_index_handle(corpus_id, index_id, generation) is handle
assert "handle" not in json.dumps(workspace, sort_keys=True)

app.run()
assert not app.exception, [item.value for item in app.exception]
assert calls["inspect"] == 1
"""
    )


def test_apptest_omits_embedded_manifest_paths_and_keeps_safe_display_values() -> None:
    _run_app_test(
        """
import tempfile
from pathlib import Path

posix_label = "path=/home/example/private"
artifact_label = "artifact=/mnt/data/index.faiss"
file_uri = "file:///home/example/private"
windows_label = r"path=C:\\Users\\Example\\private"
unc_label = r'file="\\\\server\\share\\private"'
unc_fragment = r"\\\\server\\share\\private"
unsafe_multiline_warning = (
    "Review before release.\\n"
    + artifact_label
    + "\\nDo not expose this location."
)
unsafe_index_provider = "source: (/tmp/provider-cache)"
safe_url = "https://arxiv.org/abs/example"
safe_license = "CC-BY-4.0"
safe_rights = "review-required"
safe_ratio = "Reviewed sample ratio: 1/2"
safe_prose = "Ordinary prose, with punctuation (retained)."
safe_revision = "revision-2026.07"

corpus_id = "8" * 64
index_id = "9" * 64
generation = "safe-generation"
manifest = SimpleNamespace(
    corpus_id=corpus_id,
    name=f"Corpus ({posix_label})",
    papers=(
        {
            "rights_status": windows_label,
            "license_when_known": safe_license,
        },
        {
            "rights_status": safe_rights,
            "license_when_known": unc_label,
        },
    ),
    extensions={
        "redistribution_policy": "source: " + file_uri,
        "warnings": [
            safe_url,
            safe_ratio,
            safe_prose,
            unsafe_multiline_warning,
            "Quoted path: '/opt/private/corpus.json'.",
            "Bracketed path: [/srv/private/index].",
            "Forward UNC path: (//server/share/private).",
        ],
    },
)
status = SimpleNamespace(
    state="compatible",
    safe_action="reuse",
    reason="validated_manifest_and_artifacts",
)
index_manifest = SimpleNamespace(
    corpus_id=corpus_id,
    index_id=index_id,
    embedding={
        "provider": unsafe_index_provider,
        "model": "fixture-model",
        "revision": safe_revision,
        "dimension": 4,
        "normalized": True,
    },
    index={"type": "IndexFlatIP", "metadata_schema_version": 1},
    chunk_count=1,
)
handle = SimpleNamespace(
    manifest=index_manifest,
    status=status,
    generation=generation,
)

temporary_directory = tempfile.TemporaryDirectory()
temporary_root = Path(temporary_directory.name)
chunks_path = temporary_root / "chunks.json"
chunks_path.write_text('[{"chunk_id": "fixture"}]', encoding="utf-8")
inputs = readiness.FixedLocalInputs(
    manifest_path=temporary_root / "corpus_manifest.json",
    chunks_path=chunks_path,
    index_root=temporary_root / "index",
)
services = readiness.ReadinessServices(
    load_corpus_manifest=lambda _path: manifest,
    validate_chunks=lambda _chunks: None,
    validate_corpus_manifest=lambda _manifest, _chunks: None,
    inspect_index=lambda **_kwargs: SimpleNamespace(status=status, handle=handle),
    build_or_load_index=lambda **_kwargs: (_ for _ in ()).throw(
        AssertionError("unexpected build")
    ),
    index_config=SimpleNamespace(name="fixture-config"),
)
inspect_adapter = readiness.inspect_fixed_local_readiness
results = []
calls = {"inspect": 0}

def inspect():
    calls["inspect"] += 1
    result = inspect_adapter(inputs=inputs, services=services)
    results.append(result)
    return result

def string_values(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from string_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from string_values(item)
    elif isinstance(value, str):
        yield value

readiness.inspect_fixed_local_readiness = inspect
app = start_app()
button(app, "Load and inspect fixed/local corpus").click().run()
assert not app.exception, [item.value for item in app.exception]
assert calls["inspect"] == 1

portable_text = "\\n".join(string_values(results[0].state_patch()))
workspace_text = "\\n".join(
    string_values(dict(app.session_state[WORKSPACE_SESSION_KEY]))
)
rendered = rendered_text(app)
unsafe_values = (
    posix_label,
    artifact_label,
    file_uri,
    windows_label,
    unc_fragment,
    unsafe_multiline_warning,
    "/opt/private/corpus.json",
    "/srv/private/index",
    "//server/share/private",
    "/tmp/provider-cache",
)
for unsafe_value in unsafe_values:
    assert unsafe_value not in portable_text
    assert unsafe_value not in workspace_text
    assert unsafe_value not in rendered

for safe_value in (
    safe_url,
    safe_license,
    safe_rights,
    "1/2",
    "IndexFlatIP",
    safe_revision,
    safe_prose,
):
    assert safe_value in portable_text
    assert safe_value in workspace_text
    assert safe_value in rendered

workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert workspace["corpus"]["name"] is None
assert workspace["corpus"]["redistribution_policy"] is None
assert workspace["corpus"]["rights_statuses"] == [safe_rights]
assert workspace["corpus"]["licenses"] == [safe_license]
assert workspace["index"]["embedding_provider"] is None
assert workspace["index_generation"] == generation
assert workspace["readiness"]["analysis_eligible"] is True
"""
    )


def test_reset_clears_t02_state_and_resource_cache_but_preserves_unrelated_state() -> None:
    _run_app_test(
        """
corpus_id = "a" * 64
index_id = "b" * 64
generation = "cached-generation"
handle = SimpleNamespace(
    manifest=SimpleNamespace(corpus_id=corpus_id, index_id=index_id),
    status=SimpleNamespace(state="compatible", safe_action="reuse"),
    generation=generation,
)
ready = ReadinessResult(
    corpus={
        "source_mode": "fixed_local",
        "corpus_id": corpus_id,
        "fingerprint": corpus_id[:12],
        "name": "Fixture corpus",
        "paper_count": 2,
        "chunk_count": 2,
        "redistribution_policy": "local-only",
        "rights_statuses": ["review-required"],
        "licenses": [],
        "policy_warnings": [],
    },
    index={
        "index_id": index_id,
        "fingerprint": index_id[:12],
        "generation": generation,
        "lifecycle_state": "compatible",
        "safe_action": "reuse",
        "disposition": "reused",
        "embedding_provider": "fixture-provider",
        "embedding_model": "fixture-model",
        "embedding_revision": "v1",
        "vector_dimension": 4,
        "normalized": True,
        "index_type": "IndexFlatIP",
        "metadata_schema_version": 1,
        "chunk_count": 2,
        "reason_code": "validated_manifest_and_artifacts",
        "warning": "Validated.",
    },
    readiness={
        "state": "ready",
        "reason": "Compatible.",
        "analysis_eligible": True,
    },
    operation={
        "state": "idle",
        "stage": "index_inspection",
        "code": "inspection_completed",
        "message": "Completed.",
    },
    handle=handle,
)
calls = {"inspect": 0}

def inspect():
    calls["inspect"] += 1
    return ready

readiness.inspect_fixed_local_readiness = inspect
app = start_app()
button(app, "Load and inspect fixed/local corpus").click().run()

assert calls["inspect"] == 1
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert workspace["readiness"]["analysis_eligible"] is True
assert get_cached_index_handle(corpus_id, index_id, generation) is handle
encoded = json.dumps(workspace, sort_keys=True)
assert "handle" not in encoded
app.session_state["unrelated_widget"] = "preserved"

button(app, "Reset workspace").click().run()
assert not app.exception, [item.value for item in app.exception]
assert app.session_state[WORKSPACE_SESSION_KEY] == new_workspace_state()
assert app.session_state["unrelated_widget"] == "preserved"
assert get_cached_index_handle(corpus_id, index_id, generation) is None
"""
    )


def test_apptest_missing_then_explicit_build_is_single_and_truthful() -> None:
    _run_app_test(
        """
corpus_id = "c" * 64
index_id = "d" * 64
generation = "built-generation"
corpus = {
    "source_mode": "fixed_local",
    "corpus_id": corpus_id,
    "fingerprint": corpus_id[:12],
    "name": "AppTest corpus",
    "paper_count": 2,
    "chunk_count": 2,
    "redistribution_policy": "local-only",
    "rights_statuses": ["review-required"],
    "licenses": ["CC-BY-4.0"],
    "policy_warnings": ["Source records remain local-only."],
}
missing = ReadinessResult(
    corpus=corpus,
    index={
        "index_id": None,
        "fingerprint": None,
        "generation": None,
        "lifecycle_state": "missing",
        "safe_action": "build",
        "disposition": None,
        "embedding_provider": None,
        "embedding_model": None,
        "embedding_revision": None,
        "vector_dimension": None,
        "normalized": None,
        "index_type": None,
        "metadata_schema_version": None,
        "chunk_count": None,
        "reason_code": "active_reference_missing",
        "warning": "No manifest-validated active index generation is available.",
    },
    readiness={
        "state": "not_ready",
        "reason": "Index action required: build.",
        "analysis_eligible": False,
    },
    operation={
        "state": "idle",
        "stage": "index_inspection",
        "code": "inspection_completed",
        "message": "Completed.",
    },
)
handle = SimpleNamespace(
    manifest=SimpleNamespace(corpus_id=corpus_id, index_id=index_id),
    status=SimpleNamespace(state="compatible", safe_action="reuse"),
    generation=generation,
)
built = ReadinessResult(
    corpus=corpus,
    index={
        "index_id": index_id,
        "fingerprint": index_id[:12],
        "generation": generation,
        "lifecycle_state": "compatible",
        "safe_action": "reuse",
        "disposition": "built",
        "embedding_provider": "fixture-provider",
        "embedding_model": "fixture-model",
        "embedding_revision": "fixture-revision",
        "vector_dimension": 4,
        "normalized": True,
        "index_type": "IndexFlatIP",
        "metadata_schema_version": 1,
        "chunk_count": 2,
        "reason_code": "validated_manifest_and_artifacts",
        "warning": "The active generation passed manifest and artifact validation.",
    },
    readiness={
        "state": "ready",
        "reason": "Compatible.",
        "analysis_eligible": True,
    },
    operation={
        "state": "idle",
        "stage": "index_build",
        "code": "built_compatible_index",
        "message": "Built.",
    },
    handle=handle,
)
calls = {"inspect": 0, "build": 0}

def inspect():
    calls["inspect"] += 1
    return missing

def build(**kwargs):
    assert kwargs == {
        "expected_corpus_id": corpus_id,
        "prior_lifecycle_state": "missing",
    }
    calls["build"] += 1
    return built

readiness.inspect_fixed_local_readiness = inspect
readiness.build_fixed_local_index = build
app = start_app()
button(app, "Load and inspect fixed/local corpus").click().run()
assert calls == {"inspect": 1, "build": 0}
assert app.session_state[WORKSPACE_SESSION_KEY]["readiness"]["analysis_eligible"] is False
assert button(app, "Build compatible index")

app.run()
assert calls == {"inspect": 1, "build": 0}
button(app, "Build compatible index").click().run()
assert calls == {"inspect": 1, "build": 1}
workspace = app.session_state[WORKSPACE_SESSION_KEY]
assert workspace["readiness"]["analysis_eligible"] is True
assert workspace["index"]["disposition"] == "built"
assert json.loads(json.dumps(workspace)) == workspace

rendered = rendered_text(app)
for expected in (
    "AppTest corpus",
    "fixture-provider",
    "fixture-model",
    "fixture-revision",
    "IndexFlatIP",
    "built-generation",
    "New compatible generation built",
    "Source records remain local-only.",
):
    assert expected in rendered
"""
    )


def test_reset_workspace_helper_preserves_unrelated_session_values() -> None:
    session = {
        "workspace": {"stale": True},
        "unrelated": {"preserved": True},
    }

    reset = reset_workspace_state(session)

    assert reset == new_workspace_state()
    assert session["workspace"] == new_workspace_state()
    assert session["unrelated"] == {"preserved": True}


def test_stale_shell_schema_is_reset_without_touching_unrelated_session_values() -> None:
    from app.components.workspace import initialize_workspace_state

    session = {
        "workspace": {"schema_version": 1, "corpus_id": "stale"},
        "unrelated": "preserved",
    }

    workspace = initialize_workspace_state(session)

    assert workspace == new_workspace_state()
    assert session["unrelated"] == "preserved"
