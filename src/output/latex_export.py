"""Deterministic, model-free LaTeX export for a validated public review projection."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

LATEX_EXPORT_FORMAT_VERSION = 1
MAX_LATEX_FIELD_CHARACTERS = 50_000
MAX_LATEX_DOCUMENT_CHARACTERS = 500_000

_ESCAPES = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "%": r"\%",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


class LatexExportError(ValueError):
    """Stable content-free rejection from the bounded LaTeX boundary."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"LaTeX export failed: {code}")


@dataclass(frozen=True, slots=True)
class LatexReviewSection:
    heading: str
    narrative: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "heading",
            _bounded_text(self.heading, "section_heading_invalid"),
        )
        object.__setattr__(
            self,
            "narrative",
            _bounded_text(self.narrative, "section_narrative_invalid"),
        )


@dataclass(frozen=True, slots=True)
class LatexReviewDocument:
    """Narrow exporter-only contract derived from validated canonical result data."""

    topic: str
    sections: tuple[LatexReviewSection, ...]
    selected_titles: tuple[str, ...]
    references: tuple[str, ...]
    quality_notice: str | None
    disclaimer: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "topic", _bounded_text(self.topic, "topic_invalid"))
        object.__setattr__(
            self,
            "disclaimer",
            _bounded_text(self.disclaimer, "disclaimer_invalid"),
        )
        sections = tuple(self.sections)
        if not sections or any(type(item) is not LatexReviewSection for item in sections):
            raise LatexExportError("sections_invalid")
        if len({item.heading for item in sections}) != len(sections):
            raise LatexExportError("sections_invalid")
        object.__setattr__(self, "sections", sections)
        object.__setattr__(
            self,
            "selected_titles",
            _bounded_sequence(self.selected_titles, "selected_titles_invalid"),
        )
        object.__setattr__(
            self,
            "references",
            _bounded_sequence(self.references, "references_invalid"),
        )
        if not self.selected_titles or not self.references:
            raise LatexExportError("source_authority_invalid")
        if self.quality_notice is not None:
            object.__setattr__(
                self,
                "quality_notice",
                _bounded_text(self.quality_notice, "quality_notice_invalid"),
            )


def _bounded_text(value: object, code: str) -> str:
    if not isinstance(value, str):
        raise LatexExportError(code)
    normalized = unicodedata.normalize("NFC", value).replace("\r\n", "\n").replace("\r", "\n")
    normalized = " ".join(normalized.splitlines()).strip()
    if not normalized or len(normalized) > MAX_LATEX_FIELD_CHARACTERS or "\x00" in normalized:
        raise LatexExportError(code)
    return normalized


def _bounded_sequence(value: Sequence[str], code: str) -> tuple[str, ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise LatexExportError(code)
    return tuple(_bounded_text(item, code) for item in value)


def escape_latex(value: str) -> str:
    """Escape one bounded plain-text value exactly once for LaTeX text mode."""
    text = _bounded_text(value, "latex_text_invalid")
    return "".join(_ESCAPES.get(character, character) for character in text)


def render_review_latex(document: LatexReviewDocument) -> str:
    """Render deterministic UTF-8 LaTeX without retrieval, model, I/O, or compilation."""
    if type(document) is not LatexReviewDocument:
        raise TypeError("document must be an exact LatexReviewDocument")
    validated = LatexReviewDocument(
        topic=document.topic,
        sections=document.sections,
        selected_titles=document.selected_titles,
        references=document.references,
        quality_notice=document.quality_notice,
        disclaimer=document.disclaimer,
    )
    lines = [
        r"\documentclass{article}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[hidelinks]{hyperref}",
        r"\title{" + escape_latex(f"Literature Review: {validated.topic}") + "}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
        "",
    ]
    for section in validated.sections:
        lines.extend(
            [
                r"\section*{" + escape_latex(section.heading) + "}",
                escape_latex(section.narrative),
                "",
            ]
        )
    if validated.quality_notice is not None:
        lines.extend(
            [
                r"\paragraph{Quality notice}",
                escape_latex(validated.quality_notice),
                "",
            ]
        )
    lines.extend([r"\section*{Selected papers}", r"\begin{enumerate}"])
    lines.extend(r"\item " + escape_latex(title) for title in validated.selected_titles)
    lines.extend([r"\end{enumerate}", "", r"\section*{References}", r"\begin{enumerate}"])
    lines.extend(r"\item " + escape_latex(reference) for reference in validated.references)
    lines.extend(
        [
            r"\end{enumerate}",
            "",
            r"\paragraph{Human verification}",
            escape_latex(validated.disclaimer),
            "",
            r"\end{document}",
        ]
    )
    rendered = unicodedata.normalize("NFC", "\n".join(lines).rstrip("\n") + "\n")
    if len(rendered) > MAX_LATEX_DOCUMENT_CHARACTERS:
        raise LatexExportError("document_too_large")
    return rendered


def review_latex_bytes(document: LatexReviewDocument) -> bytes:
    """Return exact NFC UTF-8 bytes with LF line endings and one terminal newline."""
    return render_review_latex(document).encode("utf-8")


__all__ = [
    "LATEX_EXPORT_FORMAT_VERSION",
    "MAX_LATEX_DOCUMENT_CHARACTERS",
    "MAX_LATEX_FIELD_CHARACTERS",
    "LatexExportError",
    "LatexReviewDocument",
    "LatexReviewSection",
    "escape_latex",
    "render_review_latex",
    "review_latex_bytes",
]
