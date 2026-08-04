"""Top-bar presentation helpers."""

from __future__ import annotations


def brand_html(_locale: str) -> str:
    return '<div class="slr-wordmark"><span>StructLitRAG</span></div>'


def locale_choices() -> tuple[tuple[str, str], ...]:
    return (("EN", "en"), ("VI", "vi"))


def appearance_choices() -> tuple[tuple[str, str], ...]:
    return (("☀", "light"), ("☾", "dark"))


__all__ = ["appearance_choices", "brand_html", "locale_choices"]
