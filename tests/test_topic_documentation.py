"""Truthfulness and hygiene coverage for public topic-to-review documentation."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
PUBLIC = (
    ROOT / "README.md",
    ROOT / "docs" / "architecture.md",
    ROOT / "docs" / "application-usage.md",
    ROOT / "docs" / "artifact-policy.md",
)


def test_public_docs_describe_both_local_workflows_and_review_limits() -> None:
    usage = re.sub(
        r"\s+",
        " ",
        (ROOT / "docs" / "application-usage.md").read_text(encoding="utf-8"),
    ).casefold()
    for required in (
        "fixed corpus",
        "arxiv",
        "search papers",
        "select at least two papers",
        "canonical dimensions",
        "generate literature review",
        "download review markdown",
        "download bibtex",
        "start another review",
        "canonical json",
        "human verification",
        "not a systematic review",
        "reset",
    ):
        assert required in usage
    for obsolete in (
        "load and inspect fixed/local corpus",
        "prepare exact corpus plan",
        "confirm exact corpus plan",
        "build or reuse compatible index",
        "prepare review and exports",
    ):
        assert obsolete not in usage


def test_public_docs_do_not_claim_deferred_capabilities() -> None:
    text = "\n".join(path.read_text(encoding="utf-8") for path in PUBLIC).casefold()
    forbidden_claims = (
        "supports arbitrary upload",
        "automatic screening is available",
        "publication-ready output",
        "production deployment is available",
        "ocr fallback is available",
    )
    assert all(claim not in text for claim in forbidden_claims)
