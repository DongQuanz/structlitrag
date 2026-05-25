"""LLM-backed synthesis helpers for StructLitRAG."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from typing import Any

HAIKU_MODEL = "claude-haiku-4-5-20251001"
SONNET_MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """You are an academic research assistant. Your task is to synthesize information from provided paper excerpts ONLY. Follow these rules strictly:
1. Only use information explicitly stated in the provided context.
2. Never add information not present in the context.
3. Always cite the source paper for each claim using [AuthorYear] format.
4. Write in academic English, 150-250 words per dimension.
5. If context is insufficient, state: "Insufficient context for this dimension." """

HAIKU_EXTRACTION_PROMPT_TEMPLATE = """Below is an excerpt from the paper "{title}" ({authors}, {year}).
Dimension: {dimension}

Excerpt:
{text}

In 2-4 sentences, summarize what this paper says about the dimension "{dimension}".
Be specific. If the excerpt does not contain relevant information, reply: "N/A"."""
EXTRACT_PROMPT_TEMPLATE = HAIKU_EXTRACTION_PROMPT_TEMPLATE

SYNTHESIS_PROMPT_TEMPLATE = """Topic: {topic}
Dimension: {dimension}

You are given per-paper summaries extracted from {n_papers} papers. Synthesize them into a cohesive paragraph (150-250 words) for the "{dimension}" dimension of a Related Work section.
Cite each paper using [AuthorYear] format.

---
{summaries_block}
---

Write the synthesis paragraph now."""

_MAX_HAIKU_INPUT_CHARS = 3000
_MIN_SYNTHESIS_CHARS = 200
_CITATION_RE = re.compile(r"\[[A-Za-z][A-Za-z0-9]*\d{4}\]")
_UNKNOWN_TITLE = "Untitled paper"
_UNKNOWN_AUTHORS = "Unknown authors"
_UNKNOWN_YEAR = "n.d."
_INSUFFICIENT_CONTEXT = "Insufficient context for this dimension."


def _fallback_reason(exc: Exception) -> str:
    """Return a short, sanitized fallback reason for terminal output."""
    return type(exc).__name__


def _context_only_summary(text: str, dimension: str) -> str:
    """Build a bounded summary from retrieved context when Claude is unavailable."""
    clean_text = " ".join(text.split())
    if not clean_text:
        return "N/A"

    excerpt = clean_text[:900].rstrip()
    return (
        f"Retrieved context excerpt for the {dimension} dimension: {excerpt}. "
        "This context-only fallback is limited to the retrieved excerpt."
    )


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


def _citation_key(info: dict[str, Any]) -> str:
    """Build a compact [AuthorYear] key from paper metadata."""
    authors = _format_authors(info.get("authors"))
    first_author = re.split(r",|;|\band\b", authors, maxsplit=1)[0].strip()
    author_token = first_author.split()[-1] if first_author else "Unknown"
    author_token = re.sub(r"[^A-Za-z0-9]", "", author_token) or "Unknown"

    year_text = _as_non_empty_string(info.get("year"), _UNKNOWN_YEAR)
    year_match = re.search(r"\d{4}", year_text)
    year_token = year_match.group(0) if year_match else "nd"

    return f"[{author_token}{year_token}]"


def _valid_summary_items(
    paper_summaries: dict[str, dict[str, Any]],
) -> list[tuple[str, dict[str, Any], str]]:
    items: list[tuple[str, dict[str, Any], str]] = []
    for paper_id, info in paper_summaries.items():
        if not isinstance(info, dict):
            continue

        summary = _as_non_empty_string(info.get("summary"), "")
        if not summary or _is_na(summary):
            continue

        items.append((paper_id, info, summary))

    return items


def _fallback_synthesis(
    valid_items: list[tuple[str, dict[str, Any], str]],
    dimension: str,
    topic: str,
) -> str:
    """Return a context-only synthesis if the LLM response misses Sprint 2 constraints."""
    sentences: list[str] = []
    for _, info, summary in valid_items:
        citation = _citation_key(info)
        title = _as_non_empty_string(info.get("title"), _UNKNOWN_TITLE)
        clean_summary = " ".join(summary.split())
        sentences.append(
            f"For {topic}, {title} contributes evidence for the {dimension} dimension: "
            f"{clean_summary} {citation}"
        )

    synthesis = " ".join(sentences)
    while len(synthesis) < _MIN_SYNTHESIS_CHARS:
        synthesis = (
            f"{synthesis} Taken together, these paper-level summaries provide bounded "
            f"context for the {dimension} dimension of the related work, while avoiding "
            f"claims beyond the retrieved summaries."
        )

    return synthesis


def extract_per_paper(
    chunks: list[dict[str, Any]],
    dimension: str,
) -> dict[str, dict[str, Any]]:
    """
    Extract one dimension-specific summary per paper using Claude Haiku.

    Chunks are grouped by paper_id, concatenated, and capped at 3,000 characters
    per paper as a cost guard. N/A summaries are retained in the returned mapping
    so query outputs preserve the paper-level extraction record.
    """
    try:
        client = _make_client()
    except Exception as exc:
        print(
            f"  [Fallback] Claude Haiku unavailable ({_fallback_reason(exc)}); "
            "using retrieved context."
        )
        client = None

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
        used_fallback = client is None
        if client is None:
            summary = _context_only_summary(combined_text, dimension)
        else:
            try:
                response = client.messages.create(
                    model=HAIKU_MODEL,
                    max_tokens=300,
                    messages=[{"role": "user", "content": prompt}],
                )
                summary = _response_text(response)
            except Exception as exc:
                print(
                    f"  [Fallback] Claude Haiku extraction failed for "
                    f"{info['title'][:60]} ({_fallback_reason(exc)}); using retrieved context."
                )
                used_fallback = True
                summary = _context_only_summary(combined_text, dimension)
        if not summary:
            summary = "N/A"

        results[paper_id] = {
            "summary": summary,
            "title": info["title"],
            "authors": info["authors"],
            "year": info["year"],
        }
        if used_fallback:
            print(f"  [Fallback] Extracted '{dimension}' for: {info['title'][:60]}...")
        else:
            print(f"  [Haiku] Extracted '{dimension}' for: {info['title'][:60]}...")

    return results


def synthesize_dimension(
    paper_summaries: dict[str, dict[str, Any]],
    dimension: str,
    topic: str,
) -> str:
    """
    Synthesize one dimension-specific related-work paragraph using Claude Sonnet.

    Returns the Sprint 2 insufficient-context string when every provided summary is
    empty or N/A. Otherwise, calls Sonnet with max_tokens=600 and returns a
    paragraph constrained to the provided per-paper summaries.
    """
    valid_items = _valid_summary_items(paper_summaries)
    if not valid_items:
        return _INSUFFICIENT_CONTEXT

    summaries_block = "\n\n".join(
        (
            f"{_citation_key(info)} "
            f"{_as_non_empty_string(info.get('title'), _UNKNOWN_TITLE)}\n{summary}"
        )
        for _, info, summary in valid_items
    )

    prompt = SYNTHESIS_PROMPT_TEMPLATE.format(
        topic=topic,
        dimension=dimension,
        n_papers=len(valid_items),
        summaries_block=summaries_block,
    )

    try:
        client = _make_client()
        response = client.messages.create(
            model=SONNET_MODEL,
            max_tokens=600,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        synthesis = _response_text(response)
    except Exception as exc:
        print(
            f"  [Fallback] Claude Sonnet unavailable ({_fallback_reason(exc)}); "
            "using retrieved context."
        )
        return _fallback_synthesis(valid_items, dimension=dimension, topic=topic)

    needs_fallback = len(synthesis) < _MIN_SYNTHESIS_CHARS
    if len(valid_items) >= 2:
        needs_fallback = needs_fallback or _CITATION_RE.search(synthesis) is None

    if needs_fallback:
        return _fallback_synthesis(valid_items, dimension=dimension, topic=topic)

    return synthesis
