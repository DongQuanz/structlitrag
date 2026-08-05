"""Focused public-tree hygiene checks that avoid whole-repository snapshots."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
# Legacy internal planning paths that must never be committed
REMOVED_PUBLIC_PATHS = (
    ".env.example",
    "benchmark/reference_answers.json",
    "docs/baseline_comparison.md",
    "docs/bertscore_calibration.md",
    "docs/r3_prompt_refinement_pr_comment.md",
    "evaluation/manifests/sprint3_candidate.json",
    "notebooks/ablation_study.ipynb",
    "notebooks/bertscore_calibration.ipynb",
    "tests/integration_log_sprint2.txt",
)
PUBLIC_DOCUMENTS = (
    REPOSITORY_ROOT / "README.md",
    *sorted((REPOSITORY_ROOT / "docs").glob("*.md")),
)
MARKDOWN_LINK = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")


def _tracked_paths() -> tuple[Path, ...]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
    )
    return tuple(
        REPOSITORY_ROOT / relative
        for relative in result.stdout.decode("utf-8").rstrip("\0").split("\0")
        if relative
    )


def _tracked_text_paths() -> tuple[Path, ...]:
    text_paths: list[Path] = []
    for tracked_path in _tracked_paths():
        if not tracked_path.is_file():
            continue
        raw = tracked_path.read_bytes()
        if b"\x00" in raw:
            continue
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        text_paths.append(tracked_path)
    return tuple(text_paths)


def test_internal_and_stale_public_files_are_absent() -> None:
    assert all(not (REPOSITORY_ROOT / relative).exists() for relative in REMOVED_PUBLIC_PATHS)


def test_tracked_text_has_no_local_account_identity() -> None:
    local_username = "endi" + "pi"

    for tracked_path in _tracked_text_paths():
        assert local_username not in tracked_path.read_text(encoding="utf-8").casefold()


def test_every_tracked_json_file_is_nonempty_and_valid() -> None:
    for tracked_path in _tracked_paths():
        if tracked_path.suffix.casefold() != ".json":
            continue
        raw = tracked_path.read_bytes()
        assert raw.strip(), f"empty JSON: {tracked_path.relative_to(REPOSITORY_ROOT)}"
        json.loads(raw)


def test_public_markdown_has_no_removed_reference_or_broken_relative_link() -> None:
    removed_names = {Path(relative).name for relative in REMOVED_PUBLIC_PATHS}

    for document in PUBLIC_DOCUMENTS:
        text = document.read_text(encoding="utf-8")
        assert removed_names.isdisjoint(text.split())
        for raw_target in MARKDOWN_LINK.findall(text):
            target = raw_target.strip().strip("<>").split("#", 1)[0]
            if not target or re.match(r"^(?:https?://|mailto:)", target, re.IGNORECASE):
                continue
            resolved = (document.parent / target).resolve()
            assert resolved.exists(), f"{document.name}: broken link {target!r}"


def test_public_docs_exclude_account_results_and_internal_workflow_metadata() -> None:
    forbidden_patterns = (
        re.compile(r"(?:elicit\.com|consensus\.app|perplexity\.ai)/[^\s)]*/", re.IGNORECASE),
        re.compile(r"\bS[34]-R\d+-T\d+\b", re.IGNORECASE),
        re.compile(r"\bready_for_review\b", re.IGNORECASE),
        re.compile(r"\b(?:feature|migration)/[A-Za-z0-9._/-]+\b", re.IGNORECASE),
        re.compile(r"\b[0-9a-f]{40}\b", re.IGNORECASE),
        re.compile(r"\bprompt[-_ ]hash\b", re.IGNORECASE),
        re.compile(r"\bowner[-_ ](?:state|approval)\b", re.IGNORECASE),
    )

    for document in PUBLIC_DOCUMENTS:
        text = document.read_text(encoding="utf-8")
        for pattern in forbidden_patterns:
            assert pattern.search(text) is None, f"{document.name}: {pattern.pattern}"


def test_public_docs_and_configuration_have_no_credential_assignment() -> None:
    assignment = re.compile(
        r"^\s*[A-Za-z0-9_-]*(?:api[_-]?key|credential|password|access[_-]?token)"
        r"[A-Za-z0-9_-]*\s*[:=]\s*\S+",
        flags=re.IGNORECASE | re.MULTILINE,
    )
    public_suffixes = {".cfg", ".ini", ".md", ".rst", ".toml", ".yaml", ".yml"}

    for tracked_path in _tracked_text_paths():
        if (
            tracked_path.suffix.casefold() not in public_suffixes
            and not tracked_path.name.startswith(".env")
        ):
            continue
        assert assignment.search(tracked_path.read_text(encoding="utf-8")) is None
