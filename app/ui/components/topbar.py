"""Top-bar presentation helpers."""

from __future__ import annotations

import html

from app.ui.copy import text


def brand_html(locale: str) -> str:
    return (
        '<div class="slr-brand">'
        f'<h1><span class="slr-brand-mark"></span>{html.escape(text(locale, "app.name"))}</h1>'
        f'<p>{html.escape(text(locale, "app.tagline"))}</p>'
        "</div>"
    )


def locale_choices() -> tuple[tuple[str, str], ...]:
    return (("English", "en"), ("Tiếng Việt", "vi"))


def appearance_choices(locale: str) -> tuple[tuple[str, str], ...]:
    return tuple(
        (text(locale, f"appearance.{mode}"), mode)
        for mode in ("system", "light", "dark")
    )


__all__ = ["appearance_choices", "brand_html", "locale_choices"]
