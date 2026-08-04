"""LLM-backed synthesis helpers for StructLitRAG."""

from __future__ import annotations

import re
import time
from typing import Any, Callable, TypedDict

from src.application.client_policy import (
    CLIENT_UNSET,
    INTERACTIVE_CLIENT_POLICY,
    ClientContext,
    ClientPolicy,
    build_anthropic_client,
    call_messages,
    client_error_context,
    resolve_client,
)
from src.application.errors import ProviderCallError
from src.application.provenance import group_chunks_for_extraction
from src.synthesis.citation_registry import CitationRegistry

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
- Output 150-200 words as exactly one paragraph containing exactly 4 or 5 complete sentences.
- Do not use headings, section labels, bullets, numbered lists, Markdown, or a preamble.
- Every sentence must contain at least one permitted citation and end exactly like: claim [Smith2020].
- Put citation brackets immediately before the final period; do not put sentence punctuation before a terminal citation.
- For multiple citations, write separate brackets like [Smith2020] [Lee2021]; never combine keys inside one bracket.
- Use only the exact citation keys listed as permitted in the user prompt.
- Open directly with a substantive supported finding or comparison.
- Avoid formulaic openings such as "For [topic], [paper] contributes evidence".
- Vary sentence openings naturally while keeping every claim grounded.
- Do not write an introductory or concluding sentence without a citation.
- Do not place one citation after several separately punctuated sentences.
- Do not add unsupported claims or padding to reach the word target.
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

Allowed citation keys:
{allowed_citations}

Write 150-200 words as exactly one related-work paragraph containing exactly 4 or 5 complete sentences.
Use only the provided summaries and compare papers only where the evidence supports the comparison.
Every sentence must contain at least one allowed citation and end using this exact pattern:
Supported claim [Hassani2022].
The citation appears before the final period. Do not put a period before the terminal citation.
Open directly with a substantive supported finding or comparison.
Avoid formulaic openings such as "For [topic], [paper] contributes evidence".
Vary sentence openings naturally while keeping every claim grounded.
Do not write an uncited introductory, framing, transition, or concluding sentence.
Do not place one citation after several separately punctuated sentences.
Each cited claim must be supported by the cited summary.
Use only the exact keys in the permitted-citation list above; do not invent or alter a key.
When a sentence needs multiple citations, use separate brackets before the final period:
Supported comparison [Hassani2022] [Takagi2022].
Never combine citations inside one bracket.
Do not include headings, bullets, numbered lists, Markdown, unsupported claims, or padding.

---
{summaries_block}
---

Paragraph:"""

REPAIR_PROMPT_TEMPLATE = """Rewrite the synthesis to satisfy the formatting and citation contract.

Preserve the factual meaning and evidence. Do not add new claims, evidence, or citation keys.
Use only the supplied summaries.
Produce 150-200 words in one paragraph with exactly 4 or 5 complete sentences.
Every sentence must contain at least one allowed citation and end using exactly:
Supported claim [AuthorYear].
The citation must appear before the final period.
Do not put one citation after several separately punctuated sentences.
Use separate brackets for multiple citations; never group keys inside one bracket.
Do not add unsupported content or padding merely to reach the word target.
Return only the repaired paragraph.

Allowed citation keys:
{allowed_citations}

Initial validation failures: {validation_failures}
Sentence indexes missing terminal citations: {missing_terminal_citation_indexes}

Grounded paper summaries:
---
{summaries_block}
---

Original synthesis:
---
{original_synthesis}
---

Repaired paragraph:"""

_MAX_HAIKU_INPUT_CHARS = 3000
_MIN_CROSS_PAPER_SUMMARIES = 2
_MIN_REPAIRABLE_WORD_COUNT = 130
_MAX_REPAIRABLE_WORD_COUNT = 220
_MIN_REPAIRABLE_SENTENCE_COUNT = 3
_MAX_REPAIRABLE_SENTENCE_COUNT = 6
_REPAIRABLE_VALIDATION_FAILURES = frozenset(
    {
        "missing_terminal_citation",
        "citation_format_invalid",
        "sentence_count_violation",
        "word_count_below_minimum",
        "word_count_above_maximum",
        "multiple_paragraphs_detected",
    }
)
_CITATION_TOKEN_PATTERN = r"[A-Za-z][A-Za-z0-9]*(?:\d{4}[a-z]*|nd[a-z]*)"
_CITATION_RE = re.compile(rf"\[{_CITATION_TOKEN_PATTERN}\]")
_CITATION_FULLMATCH_RE = re.compile(rf"\[{_CITATION_TOKEN_PATTERN}\]")
_BRACKET_TOKEN_RE = re.compile(r"\[[^\]\n]+\]")
_GROUPED_CITATION_RE = re.compile(r"\[[^\]\n]*,[^\]\n]*\]")
_MARKDOWN_HEADING_RE = re.compile(r"(?m)^\s*#{1,6}\s+\S")
_TERMINAL_CITATION_RE = re.compile(rf"(?:\[{_CITATION_TOKEN_PATTERN}\][ \t]*)+\.\s*$")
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
_CLIENT_UNSET = CLIENT_UNSET


class CitationSentenceDiagnostic(TypedDict):
    """Citation observations for one sanitized sentence boundary."""

    index: int
    has_recognized_citation: bool
    has_terminal_citation: bool
    observed_citations: list[str]


class CitationValidationDetails(TypedDict):
    """Sentence-level citation diagnostics without retaining model prose."""

    sentences: list[CitationSentenceDiagnostic]
    missing_terminal_citation_indexes: list[int]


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
    citation_validation_details: CitationValidationDetails
    citation_registry: list[dict[str, str | int]]
    model_stages: dict[str, dict[str, Any]]
    provider_diagnostics: list[dict[str, Any]]


class ValidationDiagnostics(TypedDict):
    """Safe, serializable observations from deterministic synthesis validation."""

    validation_failures: list[str]
    observed_word_count: int
    observed_sentence_count: int
    observed_citations: list[str]
    unknown_citations: list[str]
    citation_validation_details: CitationValidationDetails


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
    """Create one explicit interactive-policy client for direct legacy callers."""
    return build_anthropic_client(INTERACTIVE_CLIENT_POLICY)


def _resolve_model_client(
    *,
    client: Any,
    client_policy: ClientPolicy,
    client_context: ClientContext | None,
    api_key: str | None,
    client_factory: Callable[..., Any] | None,
) -> ClientContext:
    if client_context is not None:
        if client_context.policy != client_policy:
            raise ValueError("client_context policy does not match client_policy")
        return client_context
    if client is not _CLIENT_UNSET:
        return ClientContext(policy=client_policy, client=client)
    if client_policy == INTERACTIVE_CLIENT_POLICY and api_key is None and client_factory is None:
        started = time.monotonic()
        try:
            resolved = _make_client()
        except Exception as exc:
            return client_error_context(
                client_policy,
                exc,
                latency_ms=max(0, round((time.monotonic() - started) * 1000)),
            )
        return ClientContext(policy=client_policy, client=resolved)
    return resolve_client(
        client_policy,
        api_key=api_key,
        client_factory=client_factory,
    )


def _report_status(
    callback: Callable[[str], None] | None,
    message: str,
) -> None:
    if callback is not None:
        callback(message)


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
    citation_registry: CitationRegistry | None = None,
) -> str:
    """Return an evidence-preserving local fallback without artificial padding."""
    if citation_registry is None:
        citation_registry = CitationRegistry.from_paper_summaries(
            {paper_id: info for paper_id, info, _ in valid_items}
        )
    del topic
    dimension_leads = {
        "Problem": "frames the research problem through the following evidence",
        "Method": "uses the following methodological approach",
        "Dataset": "describes the data and evaluation setting as follows",
        "Results": "reports the following findings",
        "Limitations": "identifies the following boundary or limitation",
    }
    lead = dimension_leads.get(
        dimension,
        f"reports the following evidence for {dimension.lower()}",
    )

    sentences: list[str] = []
    for index, (paper_id, info, summary) in enumerate(valid_items):
        citation = citation_registry.citation_for(paper_id)
        title = _as_non_empty_string(info.get("title"), _UNKNOWN_TITLE)
        evidence_span = " ".join(summary.split()).rstrip().rstrip(".")
        transition = "" if index == 0 else "By comparison, "
        sentences.append(
            f"{transition}{title} {lead}: {evidence_span} {citation}."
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
        "citation_validation_details": {
            "sentences": [],
            "missing_terminal_citation_indexes": [],
        },
    }


def _citation_validation_details(
    sentences: list[str],
    allowed_citations: set[str],
) -> CitationValidationDetails:
    sentence_details: list[CitationSentenceDiagnostic] = []
    missing_terminal_indexes: list[int] = []

    for index, sentence in enumerate(sentences, start=1):
        observed_citations = list(dict.fromkeys(_CITATION_RE.findall(sentence)))
        has_terminal_citation = _TERMINAL_CITATION_RE.search(sentence) is not None
        if not has_terminal_citation:
            missing_terminal_indexes.append(index)

        sentence_details.append(
            {
                "index": index,
                "has_recognized_citation": any(
                    citation in allowed_citations for citation in observed_citations
                ),
                "has_terminal_citation": has_terminal_citation,
                "observed_citations": observed_citations,
            }
        )

    return {
        "sentences": sentence_details,
        "missing_terminal_citation_indexes": missing_terminal_indexes,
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

    citation_validation_details = _citation_validation_details(
        sentences,
        allowed_citations=allowed_citations,
    )
    if require_terminal and (
        not sentences or citation_validation_details["missing_terminal_citation_indexes"]
    ):
        add_failure("missing_terminal_citation")

    diagnostics: ValidationDiagnostics = {
        "validation_failures": validation_failures,
        "observed_word_count": observed_word_count,
        "observed_sentence_count": len(sentences),
        "observed_citations": observed_citations,
        "unknown_citations": unknown_citations,
        "citation_validation_details": citation_validation_details,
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


def _is_repair_eligible(
    diagnostics: ValidationDiagnostics,
    extraction_stage: dict[str, Any],
    usable_paper_count: int,
) -> bool:
    failures = set(diagnostics["validation_failures"])
    if not failures or not failures.issubset(_REPAIRABLE_VALIDATION_FAILURES):
        return False

    if usable_paper_count < _MIN_CROSS_PAPER_SUMMARIES:
        return False

    if extraction_stage["status"] != "success":
        return False

    if diagnostics["unknown_citations"] or not diagnostics["observed_citations"]:
        return False

    word_count = diagnostics["observed_word_count"]
    if "word_count_below_minimum" in failures and word_count < _MIN_REPAIRABLE_WORD_COUNT:
        return False
    if "word_count_above_maximum" in failures and word_count > _MAX_REPAIRABLE_WORD_COUNT:
        return False

    sentence_count = diagnostics["observed_sentence_count"]
    if "sentence_count_violation" in failures and not (
        _MIN_REPAIRABLE_SENTENCE_COUNT <= sentence_count <= _MAX_REPAIRABLE_SENTENCE_COUNT
    ):
        return False

    return True


def _repair_synthesis(
    client: Any,
    client_policy: ClientPolicy,
    original_synthesis: str,
    summaries_block: str,
    allowed_citations: set[str],
    diagnostics: ValidationDiagnostics,
) -> tuple[str, dict[str, Any]]:
    """Make exactly one grounded Sonnet rewrite request for repairable surface failures."""
    prompt = REPAIR_PROMPT_TEMPLATE.format(
        allowed_citations="\n".join(f"- {citation}" for citation in sorted(allowed_citations)),
        validation_failures=", ".join(diagnostics["validation_failures"]),
        missing_terminal_citation_indexes=", ".join(
            str(index)
            for index in diagnostics["citation_validation_details"][
                "missing_terminal_citation_indexes"
            ]
        )
        or "none",
        summaries_block=summaries_block,
        original_synthesis=original_synthesis,
    )
    call = call_messages(
        client,
        client_policy,
        stage="repair",
        model=SONNET_MODEL,
        max_tokens=600,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return _response_text(call.response), call.diagnostic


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
    synthesis_attempts: int = 1,
    repair_attempted: bool = False,
    initial_validation_diagnostics: ValidationDiagnostics | None = None,
    repair_validation_diagnostics: ValidationDiagnostics | None = None,
    repair_api_completed: bool | None = None,
    provider_diagnostics: list[dict[str, Any]] | None = None,
) -> SynthesisOutcome:
    citation_registry = CitationRegistry.from_paper_summaries(paper_summaries)
    synthesis_stage: dict[str, Any] = {
        "status": synthesis_stage_status or ("validation_failed" if api_completed else "api_error"),
        "model": SONNET_MODEL,
        "api_completed": api_completed,
        "attempts": synthesis_attempts,
        "repair_attempted": repair_attempted,
        "initial_validation_failures": (
            initial_validation_diagnostics["validation_failures"]
            if initial_validation_diagnostics
            else []
        ),
        "repair_validation_failures": (
            repair_validation_diagnostics["validation_failures"]
            if repair_validation_diagnostics
            else []
        ),
        "initial_missing_terminal_citation_indexes": (
            initial_validation_diagnostics["citation_validation_details"][
                "missing_terminal_citation_indexes"
            ]
            if initial_validation_diagnostics
            else []
        ),
        "repair_missing_terminal_citation_indexes": (
            repair_validation_diagnostics["citation_validation_details"][
                "missing_terminal_citation_indexes"
            ]
            if repair_validation_diagnostics
            else []
        ),
    }
    if repair_api_completed is not None:
        synthesis_stage["repair_api_completed"] = repair_api_completed
    if error_type:
        synthesis_stage["error_type"] = error_type

    return {
        "synthesis": _fallback_synthesis(
            valid_items,
            dimension=dimension,
            topic=topic,
            citation_registry=citation_registry,
        ),
        "status": "degraded",
        "generation_mode": "local_fallback",
        "contract_compliant": False,
        "fallback_reason": fallback_reason,
        "warnings": warnings or [_DEGRADED_WARNING],
        "citations_validated": False,
        "citation_registry": citation_registry.to_list(),
        **(validation_diagnostics or _empty_validation_diagnostics()),
        "model_stages": {
            "extraction": _extraction_stage(paper_summaries),
            "synthesis": synthesis_stage,
        },
        "provider_diagnostics": list(provider_diagnostics or []),
    }


def extract_per_paper(
    chunks: list[dict[str, Any]],
    dimension: str,
    retrieval_snapshot: list[dict[str, Any]] | None = None,
    *,
    client: Any = _CLIENT_UNSET,
    client_policy: ClientPolicy = INTERACTIVE_CLIENT_POLICY,
    client_context: ClientContext | None = None,
    api_key: str | None = None,
    client_factory: Callable[..., Any] | None = None,
    status_callback: Callable[[str], None] | None = print,
) -> dict[str, dict[str, Any]]:
    """
    Extract one dimension-specific summary per paper using Claude Haiku.

    Chunks are grouped by paper_id, concatenated, and capped at 3,000 characters
    per paper as a cost guard. N/A summaries are retained in the returned mapping
    so query outputs preserve the paper-level extraction record.
    """
    context = _resolve_model_client(
        client=client,
        client_policy=client_policy,
        client_context=client_context,
        api_key=api_key,
        client_factory=client_factory,
    )
    client = context.client
    if context.error is not None:
        _report_status(
            status_callback,
            f"  [Fallback] Claude Haiku unavailable ({context.source_type}); "
            "using retrieved context.",
        )
    client_error_type = context.source_type

    extraction_inputs = group_chunks_for_extraction(
        chunks,
        max_chars=_MAX_HAIKU_INPUT_CHARS,
        retrieval_snapshot=retrieval_snapshot,
    )

    results: dict[str, dict[str, Any]] = {}
    dimension_guide = DIMENSION_EXTRACTION_GUIDES.get(
        dimension, "evidence relevant to the requested dimension"
    )
    for paper_id, extraction_input in extraction_inputs.items():
        info = {
            "title": _as_non_empty_string(extraction_input.get("title"), _UNKNOWN_TITLE),
            "authors": _format_authors(extraction_input.get("authors")),
            "year": (
                extraction_input.get("year")
                if extraction_input.get("year") is not None
                else _UNKNOWN_YEAR
            ),
        }
        combined_text = str(extraction_input["text"])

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
        provider_diagnostic: dict[str, Any] | None = context.error_diagnostic
        if client is None:
            summary = _context_only_summary(combined_text, dimension)
            extraction_status = "degraded"
            generation_mode = "local_fallback"
            fallback_reason = "extraction_failure"
            error_type = client_error_type
        else:
            try:
                call = call_messages(
                    client,
                    client_policy,
                    stage="extraction",
                    model=HAIKU_MODEL,
                    max_tokens=300,
                    messages=[{"role": "user", "content": prompt}],
                )
                provider_diagnostic = call.diagnostic
                summary = _response_text(call.response)
            except ProviderCallError as exc:
                _report_status(
                    status_callback,
                    f"  [Fallback] Claude Haiku extraction failed for "
                    f"{info['title'][:60]} ({exc.source_type}); "
                    "using retrieved context.",
                )
                used_fallback = True
                summary = _context_only_summary(combined_text, dimension)
                extraction_status = "degraded"
                generation_mode = "local_fallback"
                fallback_reason = "extraction_failure"
                error_type = exc.source_type
                provider_diagnostic = exc.diagnostic
        if not summary:
            summary = "N/A"
            extraction_status = "degraded"
            generation_mode = "none"
            fallback_reason = "extraction_empty_response"
        evidence_status = "unavailable" if _is_na(summary) else "usable"

        results[paper_id] = {
            "paper_id": paper_id,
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
            "provenance_status": extraction_input["provenance_status"],
            "source_chunk_ids": list(extraction_input["source_chunk_ids"]),
            "retrieval_refs": list(extraction_input["retrieval_refs"]),
            "provider_diagnostic": provider_diagnostic,
        }
        if used_fallback:
            _report_status(
                status_callback,
                f"  [Fallback] Extracted '{dimension}' for: {info['title'][:60]}...",
            )
        else:
            _report_status(
                status_callback,
                f"  [Haiku] Extracted '{dimension}' for: {info['title'][:60]}...",
            )

    citation_registry = CitationRegistry.from_paper_summaries(results)
    for entry in citation_registry.entries:
        results[entry.paper_id]["grounding_key"] = entry.grounding_key
        results[entry.paper_id]["citation_render_number"] = entry.render_number

    return results


def synthesize_dimension(
    paper_summaries: dict[str, dict[str, Any]],
    dimension: str,
    topic: str,
    *,
    client: Any = _CLIENT_UNSET,
    client_policy: ClientPolicy = INTERACTIVE_CLIENT_POLICY,
    client_context: ClientContext | None = None,
    api_key: str | None = None,
    client_factory: Callable[..., Any] | None = None,
) -> SynthesisOutcome:
    """
    Synthesize one dimension-specific related-work paragraph using Claude Sonnet.

    Returns structured provenance for either a validated Claude synthesis or an
    explicitly degraded local fallback.
    """
    citation_registry = CitationRegistry.from_paper_summaries(paper_summaries)
    valid_items = sorted(_valid_summary_items(paper_summaries), key=lambda item: item[0])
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
            "citation_registry": citation_registry.to_list(),
            **diagnostics,
            "model_stages": {
                "extraction": _extraction_stage(paper_summaries),
                "synthesis": {
                    "status": "not_run",
                    "model": SONNET_MODEL,
                    "api_completed": False,
                    "attempts": 0,
                    "repair_attempted": False,
                    "initial_validation_failures": [],
                    "repair_validation_failures": [],
                    "initial_missing_terminal_citation_indexes": [],
                    "repair_missing_terminal_citation_indexes": [],
                },
            },
            "provider_diagnostics": [],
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
            synthesis_attempts=0,
            warnings=[
                "Fewer than two usable paper summaries were available; "
                "Claude synthesis was not attempted."
            ],
        )

    summaries_block = "\n\n".join(
        (
            f"{citation_registry.citation_for(paper_id)} "
            f"{_as_non_empty_string(info.get('title'), _UNKNOWN_TITLE)}\n{summary}"
        )
        for paper_id, info, summary in valid_items
    )
    allowed_citations = citation_registry.allowed_citations(
        {paper_id for paper_id, _, _ in valid_items}
    )

    prompt = SYNTHESIS_PROMPT_TEMPLATE.format(
        topic=topic,
        dimension=dimension,
        allowed_citations="\n".join(f"- {citation}" for citation in sorted(allowed_citations)),
        summaries_block=summaries_block,
    )

    context = _resolve_model_client(
        client=client,
        client_policy=client_policy,
        client_context=client_context,
        api_key=api_key,
        client_factory=client_factory,
    )
    client = context.client
    if context.error is not None:
        return _degraded_outcome(
            valid_items,
            paper_summaries,
            dimension=dimension,
            topic=topic,
            fallback_reason="synthesis_api_error",
            api_completed=False,
            error_type=context.source_type,
            synthesis_attempts=0,
            provider_diagnostics=[context.error_diagnostic]
            if context.error_diagnostic is not None
            else [],
        )

    provider_diagnostics: list[dict[str, Any]] = []
    try:
        call = call_messages(
            client,
            client_policy,
            stage="synthesis",
            model=SONNET_MODEL,
            max_tokens=600,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        provider_diagnostics.append(call.diagnostic)
    except ProviderCallError as exc:
        provider_diagnostics.append(exc.diagnostic)
        return _degraded_outcome(
            valid_items,
            paper_summaries,
            dimension=dimension,
            topic=topic,
            fallback_reason="synthesis_api_error",
            api_completed=False,
            error_type=exc.source_type,
            synthesis_attempts=1,
            provider_diagnostics=provider_diagnostics,
        )

    synthesis = _response_text(call.response)

    normalized, validation_reason, validation_diagnostics = _validate_synthesis(
        synthesis,
        allowed_citations=allowed_citations,
        require_terminal=True,
    )
    extraction_stage = _extraction_stage(paper_summaries)
    if validation_reason:
        if _is_repair_eligible(
            validation_diagnostics,
            extraction_stage=extraction_stage,
            usable_paper_count=len(valid_items),
        ):
            try:
                repaired_synthesis, repair_diagnostic = _repair_synthesis(
                    client,
                    client_policy,
                    original_synthesis=normalized,
                    summaries_block=summaries_block,
                    allowed_citations=allowed_citations,
                    diagnostics=validation_diagnostics,
                )
                provider_diagnostics.append(repair_diagnostic)
            except ProviderCallError as exc:
                provider_diagnostics.append(exc.diagnostic)
                return _degraded_outcome(
                    valid_items,
                    paper_summaries,
                    dimension=dimension,
                    topic=topic,
                    fallback_reason="synthesis_repair_api_error",
                    api_completed=True,
                    error_type=exc.source_type,
                    validation_diagnostics=validation_diagnostics,
                    synthesis_stage_status="repair_api_error",
                    synthesis_attempts=2,
                    repair_attempted=True,
                    initial_validation_diagnostics=validation_diagnostics,
                    repair_api_completed=False,
                    provider_diagnostics=provider_diagnostics,
                )

            repaired_normalized, repair_reason, repair_diagnostics = _validate_synthesis(
                repaired_synthesis,
                allowed_citations=allowed_citations,
                require_terminal=True,
            )
            if repair_reason:
                return _degraded_outcome(
                    valid_items,
                    paper_summaries,
                    dimension=dimension,
                    topic=topic,
                    fallback_reason=repair_reason,
                    api_completed=True,
                    validation_diagnostics=repair_diagnostics,
                    synthesis_stage_status="validation_failed_after_repair",
                    synthesis_attempts=2,
                    repair_attempted=True,
                    initial_validation_diagnostics=validation_diagnostics,
                    repair_validation_diagnostics=repair_diagnostics,
                    repair_api_completed=True,
                    provider_diagnostics=provider_diagnostics,
                )

            return {
                "synthesis": repaired_normalized,
                "status": "success",
                "generation_mode": "claude_sonnet",
                "contract_compliant": True,
                "fallback_reason": None,
                "warnings": [],
                "citations_validated": True,
                "citation_registry": citation_registry.to_list(),
                **repair_diagnostics,
                "model_stages": {
                    "extraction": extraction_stage,
                    "synthesis": {
                        "status": "success_after_repair",
                        "model": SONNET_MODEL,
                        "api_completed": True,
                        "attempts": 2,
                        "repair_attempted": True,
                        "repair_api_completed": True,
                        "initial_validation_failures": validation_diagnostics[
                            "validation_failures"
                        ],
                        "repair_validation_failures": [],
                        "initial_missing_terminal_citation_indexes": (
                            validation_diagnostics["citation_validation_details"][
                                "missing_terminal_citation_indexes"
                            ]
                        ),
                        "repair_missing_terminal_citation_indexes": [],
                    },
                },
                "provider_diagnostics": provider_diagnostics,
            }

        return _degraded_outcome(
            valid_items,
            paper_summaries,
            dimension=dimension,
            topic=topic,
            fallback_reason=validation_reason,
            api_completed=True,
            validation_diagnostics=validation_diagnostics,
            synthesis_attempts=1,
            initial_validation_diagnostics=validation_diagnostics,
            provider_diagnostics=provider_diagnostics,
        )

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
        "citation_registry": citation_registry.to_list(),
        **validation_diagnostics,
        "model_stages": {
            "extraction": extraction_stage,
            "synthesis": {
                "status": "success",
                "model": SONNET_MODEL,
                "api_completed": True,
                "attempts": 1,
                "repair_attempted": False,
                "initial_validation_failures": [],
                "repair_validation_failures": [],
                "initial_missing_terminal_citation_indexes": [],
                "repair_missing_terminal_citation_indexes": [],
            },
        },
        "provider_diagnostics": provider_diagnostics,
    }
