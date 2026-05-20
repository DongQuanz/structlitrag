"""LLM-backed synthesis helpers for StructLitRAG."""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any

HAIKU_MODEL = "claude-haiku-4-5-20251001"

HAIKU_EXTRACTION_PROMPT_TEMPLATE = """Below is an excerpt from the paper "{title}" ({authors}, {year}).
Dimension: {dimension}

Excerpt:
{text}

In 2-4 sentences, summarize what this paper says about the dimension "{dimension}".
Be specific. If the excerpt does not contain relevant information, reply: "N/A"."""

_MAX_HAIKU_INPUT_CHARS = 3000
_UNKNOWN_TITLE = "Untitled paper"
_UNKNOWN_AUTHORS = "Unknown authors"
_UNKNOWN_YEAR = "n.d."


def _make_client() -> Any:
    """Create an Anthropic client from the ANTHROPIC_API_KEY environment variable."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY not set.")

    try:
        import anthropic
    except ImportError as exc:
        raise ImportError("Install anthropic>=0.30 to use synthesis features.") from exc

    return anthropic.Anthropic(api_key=api_key)


def _as_non_empty_string(value: Any, default: str) -> str:
    if value is None:
        return default

    text = str(value).strip()
    return text or default


def _format_authors(value: Any) -> str:
    if isinstance(value, str):
        return _as_non_empty_string(value, _UNKNOWN_AUTHORS)

    if isinstance(value, (list, tuple, set)):
        authors = [str(author).strip() for author in value if str(author).strip()]
        return ", ".join(authors) if authors else _UNKNOWN_AUTHORS

    return _as_non_empty_string(value, _UNKNOWN_AUTHORS)


def _response_text(response: Any) -> str:
    """Extract text from Anthropic message content blocks."""
    parts: list[str] = []
    for block in getattr(response, "content", []) or []:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(str(text))
            continue

        if isinstance(block, dict) and block.get("text") is not None:
            parts.append(str(block["text"]))

    return "".join(parts).strip()


def _is_na(summary: str) -> bool:
    return summary.strip().strip('"').strip("'").rstrip(".").upper() == "N/A"


def extract_per_paper(
    chunks: list[dict[str, Any]],
    dimension: str,
) -> dict[str, dict[str, Any]]:
    """
    Extract one dimension-specific summary per paper using Claude Haiku.

    Chunks are grouped by paper_id, concatenated, and capped at 3,000 characters
    per paper as a cost guard. Papers for which Haiku returns N/A are omitted so
    downstream synthesis receives only relevant summaries.
    """
    client = _make_client()

    grouped: dict[str, dict[str, Any]] = {}
    texts_by_paper: defaultdict[str, list[str]] = defaultdict(list)

    for chunk in chunks:
        paper_id = _as_non_empty_string(chunk.get("paper_id"), "")
        if not paper_id:
            continue

        if paper_id not in grouped:
            grouped[paper_id] = {
                "title": _as_non_empty_string(chunk.get("title"), _UNKNOWN_TITLE),
                "authors": _format_authors(chunk.get("authors")),
                "year": chunk.get("year") if chunk.get("year") is not None else _UNKNOWN_YEAR,
            }

        text = _as_non_empty_string(chunk.get("text"), "")
        if text:
            texts_by_paper[paper_id].append(text)

    results: dict[str, dict[str, Any]] = {}
    for paper_id, info in grouped.items():
        combined_text = "\n\n".join(texts_by_paper[paper_id])[:_MAX_HAIKU_INPUT_CHARS]
        if not combined_text.strip():
            continue

        prompt = HAIKU_EXTRACTION_PROMPT_TEMPLATE.format(
            title=info["title"],
            authors=info["authors"],
            year=info["year"],
            dimension=dimension,
            text=combined_text,
        )
        response = client.messages.create(
            model=HAIKU_MODEL,
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        summary = _response_text(response)
        if not summary or _is_na(summary):
            continue

        results[paper_id] = {
            "summary": summary,
            "title": info["title"],
            "authors": info["authors"],
            "year": info["year"],
        }
        print(f"  [Haiku] Extracted '{dimension}' for: {info['title'][:60]}...")

    return results
