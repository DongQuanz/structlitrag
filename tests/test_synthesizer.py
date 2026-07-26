from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pytest

from src.synthesis import synthesizer


@dataclass
class _TextBlock:
    text: str


class _FakeMessages:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return type("Response", (), {"content": [_TextBlock(self.text)]})()


class _FakeClient:
    def __init__(self, text: str) -> None:
        self.messages = _FakeMessages(text)


class _FailingMessages:
    def create(self, **_kwargs: Any) -> Any:
        raise OSError("network unavailable")


class _FailingClient:
    def __init__(self) -> None:
        self.messages = _FailingMessages()


_VALID_SYNTHESIS = (
    "The summaries indicate that Attention for Vision centers its method on self-attention "
    "blocks that model patch-level representations, and it frames this mechanism as the "
    "core architectural basis for image understanding within the reported scope [Smith2020]. "
    "The Hierarchical Vision Models summary describes a method variant that organizes visual "
    "processing into layered stages, presenting hierarchy as the key design decision for "
    "balancing representation depth and efficient modeling behavior [Lee2021]. "
    "Read together, the evidence supports a focused methodological contrast between a "
    "single-stream attention-centric design and a staged hierarchical design, with both "
    "claims grounded directly in extracted paper summaries rather than external interpretation "
    "[Smith2020] [Lee2021]. "
    "This synthesis therefore stays bounded to explicit method evidence, compares only "
    "reported architectural intentions, and avoids uncited generalization or unsupported "
    "performance framing in the final paragraph-level conclusion while preserving alignment "
    "with each paper's stated mechanism, scope, and intended design rationale across the "
    "retrieved summaries [Smith2020] [Lee2021]."
)


def _paper_summaries() -> dict[str, dict[str, Any]]:
    return {
        "paper-1": {
            "summary": "Uses self-attention blocks for image representation.",
            "title": "Attention for Vision",
            "authors": "Smith, Jane",
            "year": 2020,
        },
        "paper-2": {
            "summary": "Introduces a hierarchical visual modeling variant.",
            "title": "Hierarchical Vision Models",
            "authors": "Lee, Kai",
            "year": "2021",
        },
    }


def test_synthesize_dimension_returns_insufficient_context_for_all_na(monkeypatch: Any) -> None:
    def fail_make_client() -> Any:
        raise AssertionError("client should not be created without valid summaries")

    monkeypatch.setattr(synthesizer, "_make_client", fail_make_client)

    result = synthesizer.synthesize_dimension(
        {
            "paper-1": {"summary": "N/A", "title": "A", "authors": "Smith", "year": 2020},
            "paper-2": {"summary": " n/a. ", "title": "B", "authors": "Jones", "year": 2021},
        },
        dimension="Method",
        topic="vision transformer",
    )

    assert result["synthesis"] == "Insufficient context for this dimension."
    assert result["status"] == "failed"
    assert result["generation_mode"] == "none"
    assert result["contract_compliant"] is False
    assert result["fallback_reason"] == "insufficient_context"
    assert result["citations_validated"] is False
    assert result["validation_failures"] == ["insufficient_cross_paper_evidence"]
    assert result["observed_word_count"] == 0
    assert result["observed_sentence_count"] == 0
    assert result["observed_citations"] == []
    assert result["unknown_citations"] == []
    assert result["model_stages"]["synthesis"]["status"] == "not_run"
    assert result["model_stages"]["extraction"]["papers_with_usable_evidence"] == 0
    assert result["model_stages"]["extraction"]["papers_with_unavailable_evidence"] == 2


@pytest.mark.parametrize(
    "summary",
    [
        "N/A",
        "N/A.",
        " N/A \n\n",
        "n/a\n\nThe excerpt contains methodology rather than results.",
        "n/A",
        "Insufficient evidence",
        "insufficient EVIDENCE because the excerpt has no reported metric.",
        "Not applicable",
        "NOT APPLICABLE: only a method is described.",
    ],
)
def test_unavailable_summary_variants_are_normalized(summary: str) -> None:
    assert synthesizer._is_na(summary)


def test_valid_summary_with_ordinary_text_is_not_unavailable() -> None:
    assert not synthesizer._is_na(
        "The evaluation reports a valid N/A handling rate and a measured accuracy gain."
    )


def test_one_usable_paper_skips_sonnet_and_excludes_unavailable_fallback(
    monkeypatch: Any,
) -> None:
    def fail_make_client() -> Any:
        raise AssertionError("Sonnet must not be called for one usable paper")

    monkeypatch.setattr(synthesizer, "_make_client", fail_make_client)
    result = synthesizer.synthesize_dimension(
        {
            "paper-1": {
                "summary": "Reports 83.1% accuracy, above the compared baselines.",
                "title": "Measured Study",
                "authors": "Smith",
                "year": 2020,
            },
            "paper-2": {
                "summary": " N/A\n\nThe excerpt only describes the architecture.",
                "title": "Method-only Study",
                "authors": "Lee",
                "year": 2021,
            },
        },
        dimension="Results",
        topic="vision transformer",
    )

    assert result["status"] == "degraded"
    assert result["generation_mode"] == "local_fallback"
    assert result["fallback_reason"] == "insufficient_cross_paper_evidence"
    assert result["contract_compliant"] is False
    assert result["validation_failures"] == ["insufficient_cross_paper_evidence"]
    assert result["model_stages"]["synthesis"]["status"] == "not_run"
    assert result["model_stages"]["synthesis"]["api_completed"] is False
    assert result["model_stages"]["extraction"]["papers_with_usable_evidence"] == 1
    assert "Reports 83.1% accuracy" in result["synthesis"]
    assert "only describes the architecture" not in result["synthesis"]
    assert "[Smith2020]" in result["synthesis"]
    assert "[Lee2021]" not in result["synthesis"]


def test_extract_per_paper_retains_na_summaries(monkeypatch: Any) -> None:
    fake_client = _FakeClient("N/A")
    monkeypatch.setattr(synthesizer, "_make_client", lambda: fake_client)

    result = synthesizer.extract_per_paper(
        [
            {
                "paper_id": "paper-1",
                "title": "Unrelated Paper",
                "authors": ["Jane Smith"],
                "year": 2020,
                "text": "This chunk does not discuss the requested dimension.",
            }
        ],
        dimension="Method",
    )

    assert result["paper-1"]["summary"] == "N/A"
    assert result["paper-1"]["extraction_status"] == "success"
    assert result["paper-1"]["generation_mode"] == "claude_haiku"
    assert result["paper-1"]["fallback_reason"] is None
    assert result["paper-1"]["evidence_status"] == "unavailable"


@pytest.mark.parametrize(
    ("dimension", "guide"),
    [
        (
            "Problem",
            "research problem, motivation, gap, challenge, or stated objective",
        ),
        (
            "Method",
            "named method, algorithm, architecture, core mechanism, or design purpose",
        ),
        (
            "Dataset",
            "dataset, benchmark, corpus, data source, experimental setup, or evaluation data",
        ),
        (
            "Results",
            "reported results, metrics, comparisons, improvements, or empirical findings",
        ),
        (
            "Limitations",
            "limitations, weaknesses, failure cases, assumptions, scope, or future work",
        ),
    ],
)
def test_extract_per_paper_injects_dimension_guide_in_prompt(
    monkeypatch: Any, dimension: str, guide: str
) -> None:
    fake_client = _FakeClient("N/A")
    monkeypatch.setattr(synthesizer, "_make_client", lambda: fake_client)

    synthesizer.extract_per_paper(
        [
            {
                "paper_id": "paper-1",
                "title": "Dimension Paper",
                "authors": ["Kai Lee"],
                "year": 2021,
                "text": "Dimension-specific details appear in this excerpt.",
            }
        ],
        dimension=dimension,
    )

    prompt = fake_client.messages.calls[0]["messages"][0]["content"]
    assert "Focus only on the requested dimension." in prompt
    assert f"For this dimension, relevant evidence includes: {guide}." in prompt


def test_extract_per_paper_falls_back_when_client_creation_fails(monkeypatch: Any) -> None:
    monkeypatch.setattr(
        synthesizer,
        "_make_client",
        lambda: (_ for _ in ()).throw(EnvironmentError("ANTHROPIC_API_KEY not set.")),
    )

    result = synthesizer.extract_per_paper(
        [
            {
                "paper_id": "paper-1",
                "title": "Transformer Attention",
                "authors": ["Jane Smith"],
                "year": 2020,
                "text": "The method applies self-attention over token representations.",
            }
        ],
        dimension="Method",
    )

    assert "paper-1" in result
    assert result["paper-1"]["summary"] != "N/A"
    assert "self-attention" in result["paper-1"]["summary"]
    assert result["paper-1"]["extraction_status"] == "degraded"
    assert result["paper-1"]["generation_mode"] == "local_fallback"
    assert result["paper-1"]["fallback_reason"] == "extraction_failure"
    assert result["paper-1"]["error_type"] == "OSError"


def test_extract_per_paper_falls_back_when_message_creation_fails(monkeypatch: Any) -> None:
    monkeypatch.setattr(synthesizer, "_make_client", lambda: _FailingClient())

    result = synthesizer.extract_per_paper(
        [
            {
                "paper_id": "paper-1",
                "title": "Transformer Attention",
                "authors": ["Jane Smith"],
                "year": 2020,
                "text": "The method applies self-attention over token representations.",
            }
        ],
        dimension="Method",
    )

    assert result["paper-1"]["summary"] != "N/A"
    assert "self-attention" in result["paper-1"]["summary"]
    assert result["paper-1"]["extraction_status"] == "degraded"
    assert result["paper-1"]["generation_mode"] == "local_fallback"
    assert result["paper-1"]["fallback_reason"] == "extraction_failure"
    assert result["paper-1"]["error_type"] == "OSError"


def test_synthesize_dimension_calls_sonnet_with_sprint2_prompt(monkeypatch: Any) -> None:
    fake_client = _FakeClient(_VALID_SYNTHESIS)
    monkeypatch.setattr(synthesizer, "_make_client", lambda: fake_client)

    result = synthesizer.synthesize_dimension(
        _paper_summaries(),
        dimension="Method",
        topic="vision transformer",
    )

    call = fake_client.messages.calls[0]
    assert result["synthesis"] == _VALID_SYNTHESIS
    assert result["status"] == "success"
    assert result["generation_mode"] == "claude_sonnet"
    assert result["contract_compliant"] is True
    assert result["fallback_reason"] is None
    assert result["warnings"] == []
    assert result["citations_validated"] is True
    assert result["validation_failures"] == []
    assert result["observed_word_count"] == 153
    assert result["observed_sentence_count"] == 4
    assert result["observed_citations"] == ["[Smith2020]", "[Lee2021]"]
    assert result["unknown_citations"] == []
    assert result["model_stages"]["synthesis"] == {
        "status": "success",
        "model": synthesizer.SONNET_MODEL,
        "api_completed": True,
    }
    assert len(fake_client.messages.calls) == 1
    assert call["model"] == synthesizer.SONNET_MODEL
    assert call["max_tokens"] == 600
    assert call["system"] == synthesizer.SYSTEM_PROMPT
    assert "Output exactly one paragraph with 4-5 sentences and 150-200 words." in call["system"]
    assert (
        "Put citation brackets immediately before the sentence-ending punctuation" in call["system"]
    )
    assert "End each sentence with exactly one period" in call["system"]
    assert (
        "For multiple citations, write separate brackets like [Smith2020] [Lee2021]; "
        "never combine keys inside one bracket." in call["system"]
    )
    prompt = call["messages"][0]["content"]
    assert "[Smith2020]" in prompt
    assert "[Lee2021]" in prompt
    assert "Permitted citation keys: [Lee2021] [Smith2020]" in prompt
    assert "Dimension: Method" in prompt
    assert (
        "Write exactly one related-work paragraph of 4-5 sentences and 150-200 words total."
        in prompt
    )
    assert (
        "Use only the provided summaries and compare papers only where the evidence supports "
        "the comparison." in prompt
    )
    assert "Every sentence must end with one or more permitted citation keys" in prompt
    assert (
        "Place every terminal citation immediately before the sentence-ending punctuation" in prompt
    )
    assert "Supported claim [Hassani2022] [Takagi2022]." in prompt
    assert "Use exactly one period, question mark, or exclamation point" in prompt
    assert "Do not write uncited overview or framing sentences." in prompt
    assert "Do not combine citations inside one bracket" in prompt
    assert "Do not include headings, bullets, Markdown, or unsupported claims." in prompt
    assert "Sentence 1 must describe PersAM" not in prompt


def test_synthesize_dimension_normalizes_harmless_code_fence(monkeypatch: Any) -> None:
    fake_client = _FakeClient(f"```text\n{_VALID_SYNTHESIS}\n```")
    monkeypatch.setattr(synthesizer, "_make_client", lambda: fake_client)

    result = synthesizer.synthesize_dimension(
        _paper_summaries(),
        dimension="Method",
        topic="vision transformer",
    )

    assert result["synthesis"] == _VALID_SYNTHESIS
    assert result["status"] == "success"
    assert result["generation_mode"] == "claude_sonnet"
    assert result["contract_compliant"] is True


def test_synthesize_dimension_handles_empty_sonnet_response(monkeypatch: Any) -> None:
    fake_client = _FakeClient("")
    monkeypatch.setattr(synthesizer, "_make_client", lambda: fake_client)

    result = synthesizer.synthesize_dimension(
        _paper_summaries(),
        dimension="Method",
        topic="vision transformer",
    )

    assert result["status"] == "degraded"
    assert result["generation_mode"] == "local_fallback"
    assert result["contract_compliant"] is False
    assert result["fallback_reason"] == "synthesis_empty_response"
    assert result["validation_failures"] == ["empty_response"]
    assert result["observed_word_count"] == 0
    assert result["observed_sentence_count"] == 0
    assert result["observed_citations"] == []
    assert result["unknown_citations"] == []
    assert result["model_stages"]["synthesis"]["api_completed"] is True


def test_synthesize_dimension_falls_back_when_response_is_too_short(monkeypatch: Any) -> None:
    fake_client = _FakeClient("Too short.")
    monkeypatch.setattr(synthesizer, "_make_client", lambda: fake_client)

    result = synthesizer.synthesize_dimension(
        {
            "paper-1": {
                "summary": "Uses a transformer encoder to model image patches.",
                "title": "Patch Models",
                "authors": "Smith",
                "year": 2020,
            },
            "paper-2": {
                "summary": "Reports that deeper attention layers improve recognition.",
                "title": "Deep Attention",
                "authors": "Lee",
                "year": 2021,
            },
        },
        dimension="Results",
        topic="vision transformer",
    )

    assert result["status"] == "degraded"
    assert result["generation_mode"] == "local_fallback"
    assert result["contract_compliant"] is False
    assert result["fallback_reason"] == "synthesis_word_count_violation"
    assert result["citations_validated"] is False
    assert "word_count_below_minimum" in result["validation_failures"]
    assert "sentence_count_violation" in result["validation_failures"]
    assert "missing_citation" in result["validation_failures"]
    assert "missing_terminal_citation" in result["validation_failures"]
    assert result["observed_word_count"] == 2
    assert result["observed_sentence_count"] == 1
    assert result["model_stages"]["synthesis"]["api_completed"] is True
    assert "[Smith2020]" in result["synthesis"]
    assert "[Lee2021]" in result["synthesis"]
    assert json.loads(json.dumps(result)) == result


def test_synthesize_dimension_falls_back_when_message_creation_fails(monkeypatch: Any) -> None:
    monkeypatch.setattr(synthesizer, "_make_client", lambda: _FailingClient())

    result = synthesizer.synthesize_dimension(
        {
            "paper-1": {
                "summary": "The retrieved chunk states that attention weights align token features.",
                "title": "Attention Methods",
                "authors": "Smith",
                "year": 2020,
            },
            "paper-2": {
                "summary": "The second paper describes a different attention alignment mechanism.",
                "title": "Alignment Mechanisms",
                "authors": "Lee",
                "year": 2021,
            },
        },
        dimension="Method",
        topic="attention mechanism transformer",
    )

    assert result["status"] == "degraded"
    assert result["generation_mode"] == "local_fallback"
    assert result["fallback_reason"] == "synthesis_api_error"
    assert result["contract_compliant"] is False
    assert result["model_stages"]["synthesis"]["error_type"] == "OSError"
    assert result["validation_failures"] == []
    assert result["observed_word_count"] == 0
    assert "network unavailable" not in json.dumps(result)
    assert "attention weights align token features" in result["synthesis"]
    assert "[Smith2020]" in result["synthesis"]


def test_synthesize_dimension_falls_back_when_two_papers_have_no_citation(
    monkeypatch: Any,
) -> None:
    long_uncited_response = _VALID_SYNTHESIS.replace(
        "[Smith2020]", "from the Smith source"
    ).replace(
        "[Lee2021]",
        "from the Lee source",
    )
    fake_client = _FakeClient(long_uncited_response)
    monkeypatch.setattr(synthesizer, "_make_client", lambda: fake_client)

    result = synthesizer.synthesize_dimension(
        _paper_summaries(),
        dimension="Results",
        topic="vision transformer",
    )

    assert result["synthesis"] != long_uncited_response
    assert result["status"] == "degraded"
    assert result["generation_mode"] == "local_fallback"
    assert result["fallback_reason"] == "synthesis_citation_validation_failed"
    assert result["citations_validated"] is False
    assert "missing_citation" in result["validation_failures"]
    assert "missing_terminal_citation" in result["validation_failures"]
    assert result["observed_citations"] == []
    assert "[Smith2020]" in result["synthesis"]
    assert "[Lee2021]" in result["synthesis"]


def test_synthesize_dimension_falls_back_on_grouped_citation(monkeypatch: Any) -> None:
    grouped = _VALID_SYNTHESIS.replace(
        "[Smith2020] [Lee2021]",
        "[Smith2020, Lee2021]",
    )
    fake_client = _FakeClient(grouped)
    monkeypatch.setattr(synthesizer, "_make_client", lambda: fake_client)

    result = synthesizer.synthesize_dimension(
        _paper_summaries(),
        dimension="Results",
        topic="vision transformer",
    )

    assert result["synthesis"] != grouped
    assert result["status"] == "degraded"
    assert result["fallback_reason"] == "synthesis_citation_validation_failed"
    assert "grouped_citation_not_allowed" in result["validation_failures"]
    assert result["unknown_citations"] == []
    assert "[Smith2020]" in result["synthesis"]
    assert "[Lee2021]" in result["synthesis"]


def test_synthesize_dimension_falls_back_on_unknown_citation_key(monkeypatch: Any) -> None:
    unknown_key = _VALID_SYNTHESIS.replace("[Lee2021]", "[Garcia2024]")
    fake_client = _FakeClient(unknown_key)
    monkeypatch.setattr(synthesizer, "_make_client", lambda: fake_client)

    result = synthesizer.synthesize_dimension(
        _paper_summaries(),
        dimension="Results",
        topic="vision transformer",
    )

    assert result["synthesis"] != unknown_key
    assert result["status"] == "degraded"
    assert result["fallback_reason"] == "synthesis_citation_validation_failed"
    assert "unknown_citation" in result["validation_failures"]
    assert result["unknown_citations"] == ["[Garcia2024]"]
    assert "[Garcia2024]" in result["observed_citations"]
    assert "[Smith2020]" in result["synthesis"]
    assert "[Lee2021]" in result["synthesis"]
    assert "[Garcia2024]" not in result["synthesis"]


def test_synthesize_dimension_falls_back_when_multi_paper_sentence_not_terminal_cited(
    monkeypatch: Any,
) -> None:
    non_terminal = _VALID_SYNTHESIS.replace(
        "[Smith2020].",
        "[Smith2020] with no terminal citation.",
        1,
    )
    fake_client = _FakeClient(non_terminal)
    monkeypatch.setattr(synthesizer, "_make_client", lambda: fake_client)

    result = synthesizer.synthesize_dimension(
        _paper_summaries(),
        dimension="Results",
        topic="vision transformer",
    )

    assert result["synthesis"] != non_terminal
    assert result["status"] == "degraded"
    assert result["fallback_reason"] == "synthesis_citation_validation_failed"
    assert "missing_terminal_citation" in result["validation_failures"]
    assert "[Smith2020]" in result["synthesis"]
    assert "[Lee2021]" in result["synthesis"]


def test_synthesize_dimension_reports_malformed_citation_format(monkeypatch: Any) -> None:
    malformed = _VALID_SYNTHESIS.replace("[Lee2021]", "[Lee-2021]")
    fake_client = _FakeClient(malformed)
    monkeypatch.setattr(synthesizer, "_make_client", lambda: fake_client)

    result = synthesizer.synthesize_dimension(
        _paper_summaries(),
        dimension="Method",
        topic="vision transformer",
    )

    assert result["status"] == "degraded"
    assert result["fallback_reason"] == "synthesis_citation_validation_failed"
    assert "citation_format_invalid" in result["validation_failures"]
    assert "[Lee-2021]" not in result["observed_citations"]
    assert result["unknown_citations"] == []


def test_synthesize_dimension_rejects_punctuation_before_terminal_citation(
    monkeypatch: Any,
) -> None:
    punctuation_before = _VALID_SYNTHESIS.replace(
        "scope [Smith2020].",
        "scope. [Smith2020]",
        1,
    )
    fake_client = _FakeClient(punctuation_before)
    monkeypatch.setattr(synthesizer, "_make_client", lambda: fake_client)

    result = synthesizer.synthesize_dimension(
        _paper_summaries(),
        dimension="Method",
        topic="vision transformer",
    )

    assert result["status"] == "degraded"
    assert result["fallback_reason"] == "synthesis_citation_validation_failed"
    assert "missing_terminal_citation" in result["validation_failures"]


def test_sentence_splitter_does_not_split_common_abbreviation() -> None:
    text = (
        "The study reports several metrics, e.g. accuracy and recall [Smith2020]. "
        "The comparison remains evidence-grounded [Lee2021]."
    )

    assert synthesizer._split_sentences(text) == [
        "The study reports several metrics, e.g. accuracy and recall [Smith2020].",
        "The comparison remains evidence-grounded [Lee2021].",
    ]


def test_validation_diagnostics_report_heading_and_overlong_output() -> None:
    heading_text = f"# Results\n{_VALID_SYNTHESIS}"
    _, heading_reason, heading_diagnostics = synthesizer._validate_synthesis(
        heading_text,
        allowed_citations={"[Smith2020]", "[Lee2021]"},
        require_terminal=True,
    )
    overlong_text = _VALID_SYNTHESIS.replace(
        "The summaries indicate",
        " ".join(["Additional"] * 60) + " The summaries indicate",
        1,
    )
    _, overlong_reason, overlong_diagnostics = synthesizer._validate_synthesis(
        overlong_text,
        allowed_citations={"[Smith2020]", "[Lee2021]"},
        require_terminal=True,
    )

    assert heading_reason == "synthesis_format_validation_failed"
    assert "heading_or_list_detected" in heading_diagnostics["validation_failures"]
    assert overlong_reason == "synthesis_word_count_violation"
    assert "word_count_above_maximum" in overlong_diagnostics["validation_failures"]
    assert overlong_diagnostics["observed_word_count"] == 213


def test_synthesis_compliance_rejects_multi_paragraph_output() -> None:
    synthesis = (
        "This sentence includes a valid citation [Smith2020].\n\n"
        "This second paragraph also has a citation [Lee2021]."
    )
    assert not synthesizer._is_synthesis_compliant(
        synthesis,
        allowed_citations={"[Smith2020]", "[Lee2021]"},
        require_terminal=True,
    )


def test_synthesis_compliance_rejects_bullet_list_output() -> None:
    synthesis = "- First cited item [Smith2020].\n- Second cited item [Lee2021]."
    assert not synthesizer._is_synthesis_compliant(
        synthesis,
        allowed_citations={"[Smith2020]", "[Lee2021]"},
        require_terminal=True,
    )


def test_synthesis_compliance_rejects_plus_bullet_list_output() -> None:
    synthesis = "+ First cited item [Smith2020].\n+ Second cited item [Lee2021]."
    assert not synthesizer._is_synthesis_compliant(
        synthesis,
        allowed_citations={"[Smith2020]", "[Lee2021]"},
        require_terminal=True,
    )


def test_synthesis_compliance_rejects_word_count_outside_bounds() -> None:
    short = "Too short but cited [Smith2020]."
    long = " ".join(["word"] * 201) + " [Smith2020]."

    assert not synthesizer._is_synthesis_compliant(
        short,
        allowed_citations={"[Smith2020]"},
        require_terminal=True,
    )
    assert not synthesizer._is_synthesis_compliant(
        long,
        allowed_citations={"[Smith2020]"},
        require_terminal=True,
    )


def test_synthesis_compliance_accepts_single_newlines_without_blank_line() -> None:
    synthesis = (
        "The synthesis compares one paper's explicit architectural framing against another paper's "
        "reported adaptation strategy while preserving strict evidence scope and citation grounding "
        "for each claim in the paragraph [Smith2020].\n"
        "It also notes where summaries support contrastive interpretation about mechanism choices, "
        "design rationale, and practical tradeoffs, but avoids adding unsupported context or "
        "unretrieved assumptions beyond the provided text evidence [Lee2021].\n"
        "Across both summaries, the paragraph maintains bounded language, links each descriptive "
        "statement to available paper-level support, and keeps comparison language conservative so "
        "that every sentence remains verifiable from extracted content only, while explicitly "
        "mapping claims to named mechanisms, stated objectives, and described implementation "
        "scope from the source excerpts rather than inferred context [Smith2020] [Lee2021].\n"
        "The closing sentence reinforces methodological alignment and divergence strictly within "
        "source summaries, preserving sentence-final citations and meeting formatting constraints "
        "without introducing headings, bullets, or uncited framing statements, and it keeps the "
        "paragraph focused on explicit comparative evidence with no unsupported extensions to "
        "datasets, metrics, or broader claims not present in the summaries [Smith2020] [Lee2021]."
    )

    assert synthesizer._is_synthesis_compliant(
        synthesis,
        allowed_citations={"[Smith2020]", "[Lee2021]"},
        require_terminal=True,
    )


def test_fallback_preserves_decimal_and_abbreviation_text() -> None:
    valid_items = [
        (
            "paper-1",
            {
                "title": "Metrics Study",
                "authors": "Smith",
                "year": 2020,
            },
            "The method reports 92.5% F1, e.g. under shift conditions. Additional sentence.",
        )
    ]

    result = synthesizer._fallback_synthesis(
        valid_items,
        dimension="Results",
        topic="vision transformer",
    )

    assert "92.5%" in result
    assert "e.g." in result
    assert "under shift conditions" in result
