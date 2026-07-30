"""Tests for the tracked-artifact security policy and CI gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scripts.check_artifacts import MAX_ARTIFACT_BYTES, main, scan_paths

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
APPLICATION_FIXTURES = REPOSITORY_ROOT / "tests" / "fixtures" / "application"
CI_WORKFLOW = REPOSITORY_ROOT / ".github" / "workflows" / "lint.yml"


def _write_json(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_current_application_export_fixtures_pass_policy() -> None:
    result = scan_paths([APPLICATION_FIXTURES])

    assert result.files_scanned == 6
    assert result.findings == ()


def test_safe_sanitized_artifact_passes(tmp_path: Path) -> None:
    artifact = _write_json(
        tmp_path / "run.json",
        {
            "schema_version": "1.0.0",
            "error_type": "transport_unavailable",
            "artifact_path": "artifacts/run.json",
        },
    )

    assert scan_paths([artifact]).findings == ()


def test_safe_sanitized_bibtex_artifact_passes(tmp_path: Path) -> None:
    artifact = tmp_path / "workspace.bib"
    artifact.write_text(
        "@misc{bib-smith-2018-study,\n"
        "  title = {Synthetic Study},\n"
        "  note = {Canonical paper ID: paper-1}\n"
        "}\n",
        encoding="utf-8",
    )

    assert scan_paths([artifact]).findings == ()


@pytest.mark.parametrize(
    ("relative_path", "content", "expected_rule"),
    [
        ("secret.json", {"api_key": "not-allowed"}, "secret-key"),
        (
            "token.json",
            {"value": "sk-ant-" + "a" * 24},
            "secret-value",
        ),
        (
            "home.json",
            {"artifact_path": "/home/example/private/run.json"},
            "absolute-home-path",
        ),
        (
            "error.json",
            {"traceback": "Traceback (most recent call last):"},
            "raw-error-key",
        ),
    ],
)
def test_sensitive_json_content_is_rejected(
    tmp_path: Path,
    relative_path: str,
    content: object,
    expected_rule: str,
) -> None:
    artifact = _write_json(tmp_path / relative_path, content)

    rules = {finding.rule for finding in scan_paths([artifact]).findings}

    assert expected_rule in rules


@pytest.mark.parametrize(
    ("relative_path", "expected_rule"),
    [
        ("paper.pdf", "extension-denylist"),
        ("index.faiss", "extension-denylist"),
        ("cache/run.json", "path-denylist"),
        (".pytest_cache/run.json", "path-denylist"),
    ],
)
def test_prohibited_artifact_paths_are_rejected(
    tmp_path: Path,
    relative_path: str,
    expected_rule: str,
) -> None:
    artifact = tmp_path / relative_path
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("sanitized", encoding="utf-8")

    rules = {finding.rule for finding in scan_paths([artifact]).findings}

    assert expected_rule in rules


def test_renamed_pdf_content_is_rejected(tmp_path: Path) -> None:
    artifact = tmp_path / "paper.txt"
    artifact.write_bytes(b"%PDF-1.7\n")

    rules = {finding.rule for finding in scan_paths([artifact]).findings}

    assert "pdf-content" in rules


def test_oversized_tracked_artifact_is_rejected(tmp_path: Path) -> None:
    artifact = tmp_path / "large.txt"
    artifact.write_bytes(b"x" * (MAX_ARTIFACT_BYTES + 1))

    rules = {finding.rule for finding in scan_paths([artifact]).findings}

    assert "size-limit" in rules


def test_cli_scans_only_approved_roots(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(tmp_path)]) == 2
    assert "path outside approved roots" in capsys.readouterr().out


def test_default_cli_scans_current_tracked_artifact_fixtures(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([]) == 0
    assert "Artifact policy check passed: 10 file(s) scanned." in capsys.readouterr().out


def test_ci_workflow_is_valid_yaml_and_runs_required_gates() -> None:
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))

    assert workflow["on"]["pull_request"]["branches"] == ["main", "dev", "feature/**"]
    assert workflow["permissions"] == {"contents": "read"}
    assert "astral-sh/ruff-action@v1" in {
        step.get("uses") for step in workflow["jobs"]["lint"]["steps"]
    }
    test_steps = workflow["jobs"]["test"]["steps"]
    assert any(step.get("run") == "python -m pytest -q" for step in test_steps)
    assert any(step.get("run") == "python scripts/check_artifacts.py" for step in test_steps)
    assert any(step.get("with", {}).get("python-version") == "3.11" for step in test_steps)
