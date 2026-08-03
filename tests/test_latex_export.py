"""Deterministic bounded LaTeX export regressions."""

from __future__ import annotations

import hashlib
import unicodedata

import pytest

from src.output import (
    MAX_LATEX_FIELD_CHARACTERS,
    LatexExportError,
    LatexReviewDocument,
    LatexReviewSection,
    escape_latex,
    render_review_latex,
    review_latex_bytes,
)


def _document() -> LatexReviewDocument:
    return LatexReviewDocument(
        topic="RAG & attention_100%",
        sections=(
            LatexReviewSection(
                heading="Method #1",
                narrative=r"Uses $x$, {braces}, a backslash \, tilde ~, and caret ^.",
            ),
        ),
        selected_titles=("Paper_A & Paper_B", "Caf\u0065\u0301 systems"),
        references=('[1] A. Author. "Paper_A." 2024.',),
        quality_notice="Verify 100% of claims.",
        disclaimer="Human verification is required.",
    )


def test_latex_bytes_are_deterministic_nfc_lf_and_hash_stable() -> None:
    first = review_latex_bytes(_document())
    second = review_latex_bytes(_document())

    assert first == second
    assert b"\r" not in first
    assert first.endswith(b"\n") and not first.endswith(b"\n\n")
    assert unicodedata.is_normalized("NFC", first.decode("utf-8"))
    assert hashlib.sha256(first).hexdigest() == (
        "9fe1d4a4ec0d014096f7f9b4bbe473cac2df0f89cfe959540920ae2b4526ae5b"
    )


def test_latex_escapes_every_reserved_plain_text_character_exactly_once() -> None:
    assert escape_latex(r"\{}$&#%_~^") == (
        r"\textbackslash{}\{\}\$\&\#\%\_\textasciitilde{}\textasciicircum{}"
    )
    rendered = render_review_latex(_document())
    assert r"RAG \& attention\_100\%" in rendered
    assert r"Uses \$x\$, \{braces\}, a backslash \textbackslash{}" in rendered
    assert r"Café systems" in rendered


@pytest.mark.parametrize(
    "factory",
    [
        lambda: LatexReviewSection("", "narrative"),
        lambda: LatexReviewSection("heading", "x" * (MAX_LATEX_FIELD_CHARACTERS + 1)),
        lambda: LatexReviewDocument(
            topic="topic",
            sections=(LatexReviewSection("Method", "narrative"),),
            selected_titles=(),
            references=("reference",),
            quality_notice=None,
            disclaimer="disclaimer",
        ),
    ],
)
def test_latex_contract_rejects_empty_or_oversized_authority(factory: object) -> None:
    with pytest.raises(LatexExportError):
        factory()  # type: ignore[operator]


def test_latex_renderer_requires_exact_narrow_contract() -> None:
    with pytest.raises(TypeError, match="exact LatexReviewDocument"):
        render_review_latex(object())  # type: ignore[arg-type]
