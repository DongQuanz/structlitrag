"""Top-bar presentation helpers."""

from __future__ import annotations

import html

from app.ui.copy import text


def brand_html(locale: str) -> str:
    return f'<div class="slr-brand"><h1>{html.escape(text(locale, "app.name"))}</h1></div>'


def locale_choices() -> tuple[tuple[str, str], ...]:
    return (("EN", "en"), ("VI", "vi"))


def appearance_choices() -> tuple[tuple[str, str], ...]:
    return (("☀", "light"), ("☾", "dark"))


__all__ = ["appearance_choices", "brand_html", "locale_choices"]
