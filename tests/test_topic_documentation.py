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
    text = re.sub(
        r"\s+",
        " ",
        "\n".join(path.read_text(encoding="utf-8") for path in PUBLIC),
    ).casefold()
    for required in (
        "topic to review",
        "fixed/local corpus",
        "prepare exact corpus plan",
        "separate",
        "canonical json",
        "literature-review draft",
        "human verification",
        "not a systematic review",
        "not a systematic",
        "not a systematic review or publication-ready manuscript",
        "reset",
    ):
        assert required in text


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
