from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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

    assert result == "Insufficient context for this dimension."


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


def test_synthesize_dimension_calls_sonnet_with_sprint2_prompt(monkeypatch: Any) -> None:
    synthesis = (
        "The method summaries indicate that one paper frames the approach around "
        "self-attention for image representation, while another emphasizes a "
        "hierarchical variant for efficient visual modeling [Smith2020]. Together, "
        "the provided context supports a method-focused comparison that stays within "
        "the extracted evidence and links claims to the cited papers [Lee2021]."
    )
    fake_client = _FakeClient(synthesis)
    monkeypatch.setattr(synthesizer, "_make_client", lambda: fake_client)

    result = synthesizer.synthesize_dimension(
        {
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
        },
        dimension="Method",
        topic="vision transformer",
    )

    call = fake_client.messages.calls[0]
    assert result == synthesis
    assert call["model"] == synthesizer.SONNET_MODEL
    assert call["max_tokens"] == 600
    assert call["system"] == synthesizer.SYSTEM_PROMPT
    assert "Output exactly one paragraph with 4-5 sentences and 150-200 words." in call["system"]
    assert (
        "The final sentence must end exactly with separate citation keys and no words after them."
        in call["system"]
    )
    assert (
        "For multiple citations, write separate brackets like [Smith2020] [Lee2021]; "
        "never combine keys inside one bracket." in call["system"]
    )
    prompt = call["messages"][0]["content"]
    assert "[Smith2020]" in prompt
    assert "[Lee2021]" in prompt
    assert "Dimension: Method" in prompt
    assert (
        "Write exactly one related-work paragraph of 4-5 sentences and 150-200 words total."
        in prompt
    )
    assert (
        "Use only the provided summaries and compare papers only where the evidence supports "
        "the comparison." in prompt
    )
    assert "Every sentence must end with one or more separate citation keys" in prompt
    assert (
        "The final sentence must end with citation brackets only; do not put words after "
        "the final citation key." in prompt
    )
    assert "Do not write uncited overview or framing sentences." in prompt
    assert "Do not combine citations inside one bracket" in prompt
    assert "Do not include headings, bullets, Markdown, or unsupported claims." in prompt
    assert "Sentence 1 must describe PersAM" not in prompt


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

    assert len(result) >= 200
    assert "[Smith2020]" in result
    assert "[Lee2021]" in result


def test_synthesize_dimension_falls_back_when_two_papers_have_no_citation(
    monkeypatch: Any,
) -> None:
    long_uncited_response = (
        "The retrieved summaries describe complementary findings for the requested "
        "dimension, including one paper that introduces a transformer-based modeling "
        "approach and another that reports performance improvements from deeper "
        "attention layers. The synthesis is long enough to satisfy the character "
        "threshold, but it intentionally omits bracketed author-year citations."
    )
    fake_client = _FakeClient(long_uncited_response)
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

    assert result != long_uncited_response
    assert len(result) >= 200
    assert "[Smith2020]" in result
    assert "[Lee2021]" in result


def test_synthesize_dimension_falls_back_on_grouped_citation(monkeypatch: Any) -> None:
    grouped = (
        "The summaries describe complementary method adaptations in transformer systems "
        "for vision and recognition pipelines [Smith2020]. Together they show a progression "
        "from baseline self-attention to layered hierarchical designs that improve context "
        "aggregation and modeling breadth [Smith2020, Lee2021]."
    )
    fake_client = _FakeClient(grouped)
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

    assert result != grouped
    assert "[Smith2020]" in result
    assert "[Lee2021]" in result


def test_synthesize_dimension_falls_back_on_unknown_citation_key(monkeypatch: Any) -> None:
    unknown_key = (
        "One paper frames attention as the principal representation mechanism for image patches "
        "and hierarchical refinement [Smith2020]. Another paper extends this line with deeper "
        "stacks and stronger recognition outcomes while preserving transformer structure "
        "[Garcia2024]."
    )
    fake_client = _FakeClient(unknown_key)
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

    assert result != unknown_key
    assert "[Smith2020]" in result
    assert "[Lee2021]" in result
    assert "[Garcia2024]" not in result


def test_synthesize_dimension_falls_back_when_multi_paper_sentence_not_terminal_cited(
    monkeypatch: Any,
) -> None:
    non_terminal = (
        "Attention method A is summarized with a linked citation [Smith2020]. "
        "A second sentence compares both papers but ends without citation. "
        "A final sentence resumes strict citation placement [Lee2021]."
    )
    fake_client = _FakeClient(non_terminal)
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

    assert result != non_terminal
    assert "[Smith2020]" in result
    assert "[Lee2021]" in result
