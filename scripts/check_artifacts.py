#!/usr/bin/env python3
"""Reject unsafe or non-portable content from approved artifact roots."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
APPROVED_ARTIFACT_ROOTS = (
    REPOSITORY_ROOT / "artifacts",
    REPOSITORY_ROOT / "tests" / "fixtures" / "application",
    REPOSITORY_ROOT / "tests" / "fixtures" / "exports",
)
ALLOWED_SUFFIXES = {
    ".bib",
    ".csv",
    ".json",
    ".jsonl",
    ".md",
    ".toml",
    ".tsv",
    ".txt",
    ".yaml",
    ".yml",
}
DENIED_SUFFIXES = {
    ".bin",
    ".faiss",
    ".idx",
    ".index",
    ".npy",
    ".npz",
    ".pdf",
    ".pickle",
    ".pkl",
    ".pt",
    ".pth",
}
DENIED_DIRECTORY_NAMES = {
    ".cache",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "cache",
    "caches",
    "index",
    "indexes",
}
MAX_ARTIFACT_BYTES = 1_000_000

SECRET_VALUE_PATTERNS = (
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
)
ABSOLUTE_HOME_PATTERNS = (
    re.compile(r"(?<![A-Za-z0-9_])/home/[^/\s\"']+(?:/[^ \t\r\n\"']*)?"),
    re.compile(r"(?<![A-Za-z0-9_])/Users/[^/\s\"']+(?:/[^ \t\r\n\"']*)?"),
    re.compile(r"(?i)\b[A-Z]:\\Users\\[^\\\s\"']+(?:\\[^ \t\r\n\"']*)?"),
)
RAW_TRACEBACK_PATTERN = re.compile(r"Traceback \(most recent call last\):")
SENSITIVE_ASSIGNMENT_PATTERN = re.compile(
    r"""(?im)^\s*["']?[A-Za-z0-9_-]*"""
    r"""(?:api[_-]?key|secret|password|credential|access[_-]?token|auth[_-]?token)"""
    r"""[A-Za-z0-9_-]*["']?\s*[:=]\s*(?!null\b|none\b|false\b|""\s*$|''\s*$)\S+"""
)
SENSITIVE_KEY_PATTERN = re.compile(
    r"(?:^|_)(?:api_?key|secret|password|credentials?|access_token|auth_token|"
    r"refresh_token)(?:_|$)"
)
RAW_ERROR_KEYS = {
    "error",
    "error_message",
    "exception",
    "raw_error",
    "stack",
    "stack_trace",
    "traceback",
}


@dataclass(frozen=True)
class Finding:
    """One artifact-policy violation without echoing the offending content."""

    path: Path
    rule: str
    detail: str
    line: int | None = None


@dataclass(frozen=True)
class ScanResult:
    """Aggregate scanner result."""

    files_scanned: int
    findings: tuple[Finding, ...]


def _display_path(path: Path) -> str:
    try:
        return path.resolve(strict=False).relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError:
        return path.name


def _normalized_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")


def _line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _json_values(value: Any) -> Iterable[tuple[str, Any]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key), item
            yield from _json_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from _json_values(item)


def _scan_json_value(value: Any, file_path: Path) -> list[Finding]:
    findings: list[Finding] = []
    for key, item in _json_values(value):
        normalized = _normalized_key(key)
        if SENSITIVE_KEY_PATTERN.search(normalized):
            findings.append(
                Finding(
                    file_path,
                    "secret-key",
                    f"serialized field {key!r} is not allowed",
                )
            )
        if normalized in RAW_ERROR_KEYS:
            findings.append(
                Finding(
                    file_path,
                    "raw-error-key",
                    f"serialized field {key!r} is not allowed; use a stable error code/type",
                )
            )
        if isinstance(item, str):
            findings.extend(_scan_text(item, file_path))
    return findings


def _scan_text(text: str, file_path: Path) -> list[Finding]:
    findings: list[Finding] = []
    for pattern in SECRET_VALUE_PATTERNS:
        match = pattern.search(text)
        if match:
            findings.append(
                Finding(
                    file_path,
                    "secret-value",
                    "secret-shaped value detected",
                    _line_number(text, match.start()),
                )
            )
            break

    assignment = SENSITIVE_ASSIGNMENT_PATTERN.search(text)
    if assignment:
        findings.append(
            Finding(
                file_path,
                "secret-assignment",
                "non-empty credential-shaped assignment detected",
                _line_number(text, assignment.start()),
            )
        )

    for pattern in ABSOLUTE_HOME_PATTERNS:
        match = pattern.search(text)
        if match:
            findings.append(
                Finding(
                    file_path,
                    "absolute-home-path",
                    "absolute user-home path detected",
                    _line_number(text, match.start()),
                )
            )
            break

    traceback_match = RAW_TRACEBACK_PATTERN.search(text)
    if traceback_match:
        findings.append(
            Finding(
                file_path,
                "raw-traceback",
                "raw traceback detected",
                _line_number(text, traceback_match.start()),
            )
        )
    return findings


def _load_json_documents(text: str, file_path: Path) -> tuple[list[Any], list[Finding]]:
    try:
        if file_path.suffix.lower() == ".jsonl":
            documents = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            documents = [json.loads(text)]
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return [], [
            Finding(
                file_path,
                "invalid-json",
                f"invalid serialized JSON at line {getattr(exc, 'lineno', 1)}",
            )
        ]
    return documents, []


def _scan_file(file_path: Path) -> list[Finding]:
    if file_path.is_symlink():
        return [Finding(file_path, "symlink", "symbolic links are not allowed")]

    path_parts = {part.lower() for part in file_path.parts}
    denied_directories = path_parts & DENIED_DIRECTORY_NAMES
    if denied_directories:
        denied = ", ".join(sorted(denied_directories))
        return [
            Finding(
                file_path,
                "path-denylist",
                f"cache/index directory is not allowed: {denied}",
            )
        ]

    suffix = file_path.suffix.lower()
    if suffix in DENIED_SUFFIXES:
        return [
            Finding(
                file_path,
                "extension-denylist",
                f"prohibited artifact extension: {suffix}",
            )
        ]
    if suffix not in ALLOWED_SUFFIXES:
        return [
            Finding(
                file_path,
                "extension-allowlist",
                f"artifact extension is not allowlisted: {suffix or '<none>'}",
            )
        ]

    try:
        size = file_path.stat().st_size
        raw = file_path.read_bytes()
    except OSError:
        return [Finding(file_path, "unreadable", "artifact could not be read")]

    if size > MAX_ARTIFACT_BYTES:
        return [
            Finding(
                file_path,
                "size-limit",
                f"artifact exceeds the {MAX_ARTIFACT_BYTES}-byte tracked-file limit",
            )
        ]
    if raw[:1024].lstrip().startswith(b"%PDF"):
        return [Finding(file_path, "pdf-content", "PDF content is not allowed")]
    if b"\x00" in raw:
        return [Finding(file_path, "binary-content", "binary content is not allowed")]

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return [Finding(file_path, "utf8", "artifact must be UTF-8 text")]

    findings = _scan_text(text, file_path)
    if suffix in {".json", ".jsonl"}:
        documents, load_findings = _load_json_documents(text, file_path)
        findings.extend(load_findings)
        for document in documents:
            findings.extend(_scan_json_value(document, file_path))
    return findings


def scan_paths(paths: Iterable[Path]) -> ScanResult:
    """Scan files recursively and return all policy findings."""

    findings: list[Finding] = []
    files_scanned = 0
    for root in paths:
        if not root.exists() and not root.is_symlink():
            findings.append(Finding(root, "missing-path", "approved artifact path is missing"))
            continue
        if root.is_file() or root.is_symlink():
            files = [root]
        else:
            files = sorted(
                candidate
                for candidate in root.rglob("*")
                if candidate.is_file() or candidate.is_symlink()
            )
        for file_path in files:
            files_scanned += 1
            findings.extend(_scan_file(file_path))
    return ScanResult(files_scanned, tuple(findings))


def _is_approved_path(path: Path) -> bool:
    resolved = path.resolve(strict=False)
    return any(
        resolved == root.resolve(strict=False)
        or resolved.is_relative_to(root.resolve(strict=False))
        for root in APPROVED_ARTIFACT_ROOTS
    )


def _requested_paths(raw_paths: Sequence[str]) -> tuple[list[Path], list[str]]:
    if not raw_paths:
        return [root for root in APPROVED_ARTIFACT_ROOTS if root.exists()], []

    paths: list[Path] = []
    rejected: list[str] = []
    for raw_path in raw_paths:
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = REPOSITORY_ROOT / candidate
        if _is_approved_path(candidate):
            paths.append(candidate)
        else:
            rejected.append(_display_path(candidate))
    return paths, rejected


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan approved tracked artifact roots for unsafe content."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Approved artifact paths, relative to the repository root by default.",
    )
    args = parser.parse_args(argv)

    paths, rejected = _requested_paths(args.paths)
    if rejected:
        for display_path in rejected:
            print(f"artifact-policy: path outside approved roots: {display_path}")
        return 2
    if not paths:
        print("artifact-policy: no approved artifact roots exist")
        return 2

    result = scan_paths(paths)
    if result.findings:
        for finding in result.findings:
            location = _display_path(finding.path)
            if finding.line is not None:
                location = f"{location}:{finding.line}"
            print(f"{location}: {finding.rule}: {finding.detail}")
        print(
            f"Artifact policy check failed: {len(result.findings)} finding(s) "
            f"in {result.files_scanned} file(s)."
        )
        return 1

    print(f"Artifact policy check passed: {result.files_scanned} file(s) scanned.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
