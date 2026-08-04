"""Pure post-retrieval ranking policy shared by product and evaluation."""

from __future__ import annotations

import re
from typing import Any

MIN_RESULTS_EVIDENCE_SCORE = 3
RESULTS_EVIDENCE_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\b(?:results?|findings?)\b", flags=re.IGNORECASE), 1),
    (re.compile(r"\b(?:experiments?|experimental|evaluation)\b", flags=re.IGNORECASE), 1),
    (re.compile(r"\b(?:table|tab\.)\s*\d+\b", flags=re.IGNORECASE), 3),
    (
        re.compile(
            r"\b(?:accuracy|Accuracy|precision|Precision|recall|Recall|F1|mAP|AP50|AP75|"
            r"mIoU|IoU|AUC|BLEU|ROUGE|throughput|Throughput)\b"
        ),
        2,
    ),
    (
        re.compile(
            r"\b(?:outperform(?:s|ed|ing)?|improv(?:e|es|ed|ing|ement|ements)|"
            r"achiev(?:e|es|ed|ing)|higher|lower)\b",
            flags=re.IGNORECASE,
        ),
        2,
    ),
    (
        re.compile(
            r"\b\d+(?:\.\d+)?\s*(?:%|±|fps|imgs/sec)\b",
            flags=re.IGNORECASE,
        ),
        2,
    ),
)


def results_evidence_score(text: str) -> int:
    """Score explicit experimental-result signals without semantic invention."""

    return sum(weight for pattern, weight in RESULTS_EVIDENCE_PATTERNS if pattern.search(text))


def prioritize_results_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stably prefer candidates with explicit Results signals over method-only text."""

    return sorted(
        candidates,
        key=lambda chunk: (
            results_evidence_score(str(chunk.get("text", "")))
            >= MIN_RESULTS_EVIDENCE_SCORE,
            results_evidence_score(str(chunk.get("text", ""))),
            float(chunk["score"]),
        ),
        reverse=True,
    )


__all__ = [
    "MIN_RESULTS_EVIDENCE_SCORE",
    "RESULTS_EVIDENCE_PATTERNS",
    "prioritize_results_candidates",
    "results_evidence_score",
]
