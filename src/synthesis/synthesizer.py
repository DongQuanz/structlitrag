"""LLM-backed synthesis helpers for StructLitRAG."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from typing import Any, TypedDict

HAIKU_MODEL = "claude-haiku-4-5-20251001"
SONNET_MODEL = "claude-sonnet-4-6"

DIMENSION_EXTRACTION_GUIDES = {
    "Problem": "research problem, motivation, gap, challenge, or stated objective",
    "Method": "named method, algorithm, architecture, core mechanism, or design purpose",
    "Dataset": "dataset, benchmark, corpus, data source, experimental setup, or evaluation data",
    "Results": "reported results, metrics, comparisons, improvements, or empirical findings",
    "Limitations": "limitations, weaknesses, failure cases, assumptions, scope, or future work",
}

SYSTEM_PROMPT = """You are an academic research assistant writing a related-work synthesis from retrieved evidence only.
Rules:
- Use only the provided summaries; never infer mechanisms, applications, datasets, metrics, or conclusions beyond them.
- Output exactly one paragraph with 4-5 sentences and 150-200 words.
- No headings, section labels, bullets, Markdown, or preamble.
- Every sentence must end with one or more permitted citation keys in strict [AuthorYear] format.
- Put citation brackets immediately before the sentence-ending punctuation, for example: claim [Smith2020].
- End each sentence with exactly one period, question mark, or exclamation point after its citation brackets.
- For multiple citations, write separate brackets like [Smith2020] [Lee2021]; never combine keys inside one bracket.
- Use only the exact citation keys listed as permitted in the user prompt.
- If evidence is insufficient, output exactly: "Insufficient context for this dimension." """

HAIKU_EXTRACTION_PROMPT_TEMPLATE = """Paper: "{title}" ({authors}, {year})
Dimension to extract: {dimension}
Focus only on the requested dimension.
For this dimension, relevant evidence includes: {dimension_guide}.

Retrieved excerpt:
{text}

Return plain text only, 1 compact paragraph of 2-3 sentences (40-80 words total).
Include only explicit, excerpt-supported information matching that guide.
Do not add a heading, citation, evaluation, background knowledge, or Markdown.
If the excerpt is not relevant to the dimension, return exactly: N/A"""
EXTRACT_PROMPT_TEMPLATE = HAIKU_EXTRACTION_PROMPT_TEMPLATE

SYNTHESIS_PROMPT_TEMPLATE = """Topic: {topic}
Dimension: {dimension}
Allowed evidence: the summaries below, each prefixed by its citation key.
Permitted citation keys: {allowed_citations}

Write exactly one related-work paragraph of 4-5 sentences and 150-200 words total.
Use only the provided summaries and compare papers only where the evidence supports the comparison.
Every sentence must end with one or more permitted citation keys in strict [AuthorYear] format.
Place every terminal citation immediately before the sentence-ending punctuation, exactly like:
Supported claim [Hassani2022] [Takagi2022].
Use exactly one period, question mark, or exclamation point after the final citation bracket.
Do not write uncited overview or framing sentences.
Each cited claim must be supported by the cited summary.
Use only the exact keys in the permitted-citation list above; do not invent or alter a key.
Do not combine citations inside one bracket; write [Hassani2022] [Takagi2022], not [Hassani2022, Takagi2022].
Do not include headings, bullets, Markdown, or unsupported claims.

---
{summaries_block}
---

Paragraph:"""

_MAX_HAIKU_INPUT_CHARS = 3000
_MIN_CROSS_PAPER_SUMMARIES = 2
_CITATION_RE = re.compile(r"\[[A-Za-z][A-Za-z0-9]*\d{4}\]")
_CITATION_FULLMATCH_RE = re.compile(r"\[[A-Za-z][A-Za-z0-9]*\d{4}\]")
_BRACKET_TOKEN_RE = re.compile(r"\[[^\]\n]+\]")
_GROUPED_CITATION_RE = re.compile(r"\[[^\]\n]*,[^\]\n]*\]")
_MARKDOWN_HEADING_RE = re.compile(r"(?m)^\s*#{1,6}\s+\S")
_TERMINAL_CITATION_RE = re.compile(r"(?:\[[A-Za-z][A-Za-z0-9]*\d{4}\][ \t]*)+[.!?]\s*$")
_NON_TERMINAL_ABBREVIATION_RE = re.compile(
    r"\b(?:e\.g|i\.e|et al|fig|eq|sec|dr|mr|ms|prof)\.",
    flags=re.IGNORECASE,
)
_UNKNOWN_TITLE = "Untitled paper"
_UNKNOWN_AUTHORS = "Unknown authors"
_UNKNOWN_YEAR = "n.d."
_INSUFFICIENT_CONTEXT = "Insufficient context for this dimension."
_DEGRADED_WARNING = (
    "Claude synthesis was unavailable or failed validation; local fallback was returned."
)


class SynthesisOutcome(TypedDict):
    """Machine-readable synthesis text, provenance, and validation state."""

    synthesis: str
    status: str
    generation_mode: str
    contract_compliant: bool
    fallback_reason: str | None
    warnings: list[str]
    citations_validated: bool
    validation_failures: list[str]
    observed_word_count: int
    observed_sentence_count: int
    observed_citations: list[str]
    unknown_citations: list[str]
    model_stages: dict[str, dict[str, Any]]


class ValidationDiagnostics(TypedDict):
    """Safe, serializable observations from deterministic synthesis validation."""

    validation_failures: list[str]
    observed_word_count: int
    observed_sentence_count: int
    observed_citations: list[str]
    unknown_citations: list[str]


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
    normalized = summary.strip().strip('"').strip("'").strip()
    return (
        re.match(
            r"^(?:n\s*/\s*a|not\s+applicable|insufficient\s+(?:evidence|context|information))"
            r"(?:\b|[.:\s-])",
            normalized,
            flags=re.IGNORECASE,
        )
        is not None
    )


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
    """Return an evidence-preserving local fallback without artificial padding."""
    sentences: list[str] = []
    for _, info, summary in valid_items:
        citation = _citation_key(info)
        title = _as_non_empty_string(info.get("title"), _UNKNOWN_TITLE)
        clean_summary = " ".join(summary.split())
        evidence_span = clean_summary.rstrip()
        sentences.append(
            f"For {topic}, {title} contributes evidence for the {dimension} dimension: "
            f"{evidence_span} {citation}."
        )

    return " ".join(sentences)


def _extract_citation_keys(text: str) -> set[str]:
    return set(_CITATION_RE.findall(text))


def _word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _is_single_paragraph(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False

    if re.search(r"\n\s*\n", stripped):
        return False

    return True


def _has_bullets_or_numbered_list(text: str) -> bool:
    return re.search(r"(?m)^\s*(?:[-*+]\s+|\d+[.)]\s+)", text) is not None


def _has_grouped_citation(text: str) -> bool:
    return _GROUPED_CITATION_RE.search(text) is not None


def _sentences_end_with_citations(text: str) -> bool:
    sentences = _split_sentences(text)
    if not sentences:
        return False

    return all(_TERMINAL_CITATION_RE.search(sentence) is not None for sentence in sentences)


def _split_sentences(text: str) -> list[str]:
    placeholder = "\u2024"
    protected = _NON_TERMINAL_ABBREVIATION_RE.sub(
        lambda match: match.group(0).replace(".", placeholder),
        text.strip(),
    )
    return [
        segment.replace(placeholder, ".").strip()
        for segment in re.split(r"(?<=[.!?])\s+", protected)
        if segment.strip()
    ]


def _normalize_synthesis_text(text: str) -> str:
    """Apply only meaning-preserving cleanup before contract validation."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()

    fenced = re.fullmatch(
        r"```(?:text|markdown)?[ \t]*\n?(.*?)\n?```",
        normalized,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced:
        normalized = fenced.group(1).strip()

    quote_pairs = (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"))
    for opening, closing in quote_pairs:
        if normalized.startswith(opening) and normalized.endswith(closing):
            normalized = normalized[len(opening) : -len(closing)].strip()
            break

    normalized = re.sub(r"\n[ \t]*\n+", "\n", normalized)
    return "\n".join(line.strip() for line in normalized.splitlines()).strip()


def _empty_validation_diagnostics(
    validation_failures: list[str] | None = None,
) -> ValidationDiagnostics:
    return {
        "validation_failures": list(validation_failures or []),
        "observed_word_count": 0,
        "observed_sentence_count": 0,
        "observed_citations": [],
        "unknown_citations": [],
    }


def _validation_failure_reason(validation_failures: list[str]) -> str | None:
    """Map detailed validation failures to the stable public fallback reason."""
    if not validation_failures:
        return None

    if "empty_response" in validation_failures:
        return "synthesis_empty_response"

    format_failures = {
        "heading_or_list_detected",
        "multiple_paragraphs_detected",
    }
    if format_failures.intersection(validation_failures):
        return "synthesis_format_validation_failed"

    word_count_failures = {
        "word_count_below_minimum",
        "word_count_above_maximum",
    }
    if word_count_failures.intersection(validation_failures):
        return "synthesis_word_count_violation"

    if "sentence_count_violation" in validation_failures:
        return "synthesis_format_validation_failed"

    citation_failures = {
        "missing_citation",
        "missing_terminal_citation",
        "unknown_citation",
        "grouped_citation_not_allowed",
        "citation_format_invalid",
    }
    if citation_failures.intersection(validation_failures):
        return "synthesis_citation_validation_failed"

    return "synthesis_format_validation_failed"


def _validate_synthesis(
    synthesis: str,
    allowed_citations: set[str],
    require_terminal: bool,
) -> tuple[str, str | None, ValidationDiagnostics]:
    """Normalize a model response and return safe, specific validation diagnostics."""
    normalized = _normalize_synthesis_text(synthesis)
    if not normalized:
        diagnostics = _empty_validation_diagnostics(["empty_response"])
        return normalized, "synthesis_empty_response", diagnostics

    validation_failures: list[str] = []

    def add_failure(failure: str) -> None:
        if failure not in validation_failures:
            validation_failures.append(failure)

    if _MARKDOWN_HEADING_RE.search(normalized) or _has_bullets_or_numbered_list(normalized):
        add_failure("heading_or_list_detected")

    if not _is_single_paragraph(normalized):
        add_failure("multiple_paragraphs_detected")

    observed_word_count = _word_count(normalized)
    if observed_word_count < 150:
        add_failure("word_count_below_minimum")
    elif observed_word_count > 200:
        add_failure("word_count_above_maximum")

    sentences = _split_sentences(normalized)
    if len(sentences) < 4 or len(sentences) > 5:
        add_failure("sentence_count_violation")

    if _has_grouped_citation(normalized):
        add_failure("grouped_citation_not_allowed")

    bracket_tokens = _BRACKET_TOKEN_RE.findall(normalized)
    invalid_citation_tokens = [
        token
        for token in bracket_tokens
        if _CITATION_FULLMATCH_RE.fullmatch(token) is None
        and _GROUPED_CITATION_RE.fullmatch(token) is None
    ]
    if invalid_citation_tokens:
        add_failure("citation_format_invalid")

    observed_citations = list(dict.fromkeys(_CITATION_RE.findall(normalized)))
    if not observed_citations and not _has_grouped_citation(normalized):
        add_failure("missing_citation")

    unknown_citations = [
        citation for citation in observed_citations if citation not in allowed_citations
    ]
    if unknown_citations:
        add_failure("unknown_citation")

    if require_terminal and (
        not sentences
        or any(_TERMINAL_CITATION_RE.search(sentence) is None for sentence in sentences)
    ):
        add_failure("missing_terminal_citation")

    diagnostics: ValidationDiagnostics = {
        "validation_failures": validation_failures,
        "observed_word_count": observed_word_count,
        "observed_sentence_count": len(sentences),
        "observed_citations": observed_citations,
        "unknown_citations": unknown_citations,
    }
    return normalized, _validation_failure_reason(validation_failures), diagnostics


def _is_synthesis_compliant(
    synthesis: str, allowed_citations: set[str], require_terminal: bool
) -> bool:
    _, reason, _ = _validate_synthesis(
        synthesis,
        allowed_citations=allowed_citations,
        require_terminal=require_terminal,
    )
    return reason is None


def _extraction_stage(
    paper_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    total = len(paper_summaries)
    usable_evidence = 0
    for info in paper_summaries.values():
        summary = _as_non_empty_string(info.get("summary"), "")
        if summary and not _is_na(summary):
            usable_evidence += 1
    successful = sum(
        info.get("extraction_status") == "success" for info in paper_summaries.values()
    )
    fallback_count = sum(
        info.get("generation_mode") == "local_fallback" for info in paper_summaries.values()
    )
    reasons = sorted(
        {
            str(info["fallback_reason"])
            for info in paper_summaries.values()
            if info.get("fallback_reason")
        }
    )

    if total == 0:
        status = "not_run"
    elif fallback_count:
        status = "degraded"
    elif successful == total:
        status = "success"
    else:
        status = "unknown"

    return {
        "status": status,
        "model": HAIKU_MODEL,
        "papers_total": total,
        "papers_with_usable_evidence": usable_evidence,
        "papers_with_unavailable_evidence": total - usable_evidence,
        "papers_completed_by_model": successful,
        "papers_using_fallback": fallback_count,
        "fallback_reasons": reasons,
    }


def _degraded_outcome(
    valid_items: list[tuple[str, dict[str, Any], str]],
    paper_summaries: dict[str, dict[str, Any]],
    dimension: str,
    topic: str,
    fallback_reason: str,
    api_completed: bool,
    error_type: str | None = None,
    validation_diagnostics: ValidationDiagnostics | None = None,
    synthesis_stage_status: str | None = None,
    warnings: list[str] | None = None,
) -> SynthesisOutcome:
    synthesis_stage: dict[str, Any] = {
        "status": synthesis_stage_status or ("validation_failed" if api_completed else "api_error"),
        "model": SONNET_MODEL,
        "api_completed": api_completed,
    }
    if error_type:
        synthesis_stage["error_type"] = error_type

    return {
        "synthesis": _fallback_synthesis(valid_items, dimension=dimension, topic=topic),
        "status": "degraded",
        "generation_mode": "local_fallback",
        "contract_compliant": False,
        "fallback_reason": fallback_reason,
        "warnings": warnings or [_DEGRADED_WARNING],
        "citations_validated": False,
        **(validation_diagnostics or _empty_validation_diagnostics()),
        "model_stages": {
            "extraction": _extraction_stage(paper_summaries),
            "synthesis": synthesis_stage,
        },
    }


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
        client_error_type = _fallback_reason(exc)
    else:
        client_error_type = None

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
    dimension_guide = DIMENSION_EXTRACTION_GUIDES.get(
        dimension, "evidence relevant to the requested dimension"
    )
    for paper_id, info in grouped.items():
        combined_text = "\n\n".join(texts_by_paper[paper_id])[:_MAX_HAIKU_INPUT_CHARS]
        if not combined_text.strip():
            continue

        prompt = HAIKU_EXTRACTION_PROMPT_TEMPLATE.format(
            title=info["title"],
            authors=info["authors"],
            year=info["year"],
            dimension=dimension,
            dimension_guide=dimension_guide,
            text=combined_text,
        )
        used_fallback = client is None
        extraction_status = "success"
        generation_mode = "claude_haiku"
        fallback_reason: str | None = None
        error_type: str | None = None
        if client is None:
            summary = _context_only_summary(combined_text, dimension)
            extraction_status = "degraded"
            generation_mode = "local_fallback"
            fallback_reason = "extraction_failure"
            error_type = client_error_type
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
                extraction_status = "degraded"
                generation_mode = "local_fallback"
                fallback_reason = "extraction_failure"
                error_type = _fallback_reason(exc)
        if not summary:
            summary = "N/A"
            extraction_status = "degraded"
            generation_mode = "none"
            fallback_reason = "extraction_empty_response"
        evidence_status = "unavailable" if _is_na(summary) else "usable"

        results[paper_id] = {
            "summary": summary,
            "title": info["title"],
            "authors": info["authors"],
            "year": info["year"],
            "extraction_status": extraction_status,
            "generation_mode": generation_mode,
            "model": HAIKU_MODEL if generation_mode == "claude_haiku" else None,
            "fallback_reason": fallback_reason,
            "error_type": error_type,
            "evidence_status": evidence_status,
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
) -> SynthesisOutcome:
    """
    Synthesize one dimension-specific related-work paragraph using Claude Sonnet.

    Returns structured provenance for either a validated Claude synthesis or an
    explicitly degraded local fallback.
    """
    valid_items = _valid_summary_items(paper_summaries)
    if not valid_items:
        diagnostics = _empty_validation_diagnostics(["insufficient_cross_paper_evidence"])
        return {
            "synthesis": _INSUFFICIENT_CONTEXT,
            "status": "failed",
            "generation_mode": "none",
            "contract_compliant": False,
            "fallback_reason": "insufficient_context",
            "warnings": ["No relevant paper summaries were available for synthesis."],
            "citations_validated": False,
            **diagnostics,
            "model_stages": {
                "extraction": _extraction_stage(paper_summaries),
                "synthesis": {
                    "status": "not_run",
                    "model": SONNET_MODEL,
                    "api_completed": False,
                },
            },
        }

    if len(valid_items) < _MIN_CROSS_PAPER_SUMMARIES:
        return _degraded_outcome(
            valid_items,
            paper_summaries,
            dimension=dimension,
            topic=topic,
            fallback_reason="insufficient_cross_paper_evidence",
            api_completed=False,
            validation_diagnostics=_empty_validation_diagnostics(
                ["insufficient_cross_paper_evidence"]
            ),
            synthesis_stage_status="not_run",
            warnings=[
                "Fewer than two usable paper summaries were available; "
                "Claude synthesis was not attempted."
            ],
        )

    summaries_block = "\n\n".join(
        (
            f"{_citation_key(info)} "
            f"{_as_non_empty_string(info.get('title'), _UNKNOWN_TITLE)}\n{summary}"
        )
        for _, info, summary in valid_items
    )
    allowed_citations = {_citation_key(info) for _, info, _ in valid_items}

    prompt = SYNTHESIS_PROMPT_TEMPLATE.format(
        topic=topic,
        dimension=dimension,
        allowed_citations=" ".join(sorted(allowed_citations)),
        summaries_block=summaries_block,
    )

    try:
        client = _make_client()
    except Exception as exc:
        return _degraded_outcome(
            valid_items,
            paper_summaries,
            dimension=dimension,
            topic=topic,
            fallback_reason="synthesis_api_error",
            api_completed=False,
            error_type=_fallback_reason(exc),
        )

    try:
        response = client.messages.create(
            model=SONNET_MODEL,
            max_tokens=600,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as exc:
        return _degraded_outcome(
            valid_items,
            paper_summaries,
            dimension=dimension,
            topic=topic,
            fallback_reason="synthesis_api_error",
            api_completed=False,
            error_type=_fallback_reason(exc),
        )

    try:
        synthesis = _response_text(response)
    except Exception as exc:
        return _degraded_outcome(
            valid_items,
            paper_summaries,
            dimension=dimension,
            topic=topic,
            fallback_reason="synthesis_parse_error",
            api_completed=True,
            error_type=_fallback_reason(exc),
        )

    normalized, validation_reason, validation_diagnostics = _validate_synthesis(
        synthesis,
        allowed_citations=allowed_citations,
        require_terminal=True,
    )
    if validation_reason:
        return _degraded_outcome(
            valid_items,
            paper_summaries,
            dimension=dimension,
            topic=topic,
            fallback_reason=validation_reason,
            api_completed=True,
            validation_diagnostics=validation_diagnostics,
        )

    extraction_stage = _extraction_stage(paper_summaries)
    warnings = []
    status = "success"
    if extraction_stage["status"] == "degraded":
        status = "partial"
        warnings.append("One or more paper summaries used local extraction fallback.")

    return {
        "synthesis": normalized,
        "status": status,
        "generation_mode": "claude_sonnet",
        "contract_compliant": True,
        "fallback_reason": None,
        "warnings": warnings,
        "citations_validated": True,
        **validation_diagnostics,
        "model_stages": {
            "extraction": extraction_stage,
            "synthesis": {
                "status": "success",
                "model": SONNET_MODEL,
                "api_completed": True,
            },
        },
    }
