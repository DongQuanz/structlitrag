from __future__ import annotations

from string import Formatter

import pytest

from app.i18n import (
    CATALOGS,
    SUPPORTED_LOCALES,
    appearance_choices,
    locale_choices,
    message,
    validate_catalogs,
)
from app.theme import APPEARANCE_MODES, THEME_TOKENS, appearance_style, validate_theme_tokens


def test_english_and_vietnamese_catalogs_are_complete_and_stable() -> None:
    validate_catalogs()
    assert SUPPORTED_LOCALES == ("en", "vi")
    assert set(CATALOGS["en"]) == set(CATALOGS["vi"])
    assert len(CATALOGS["en"]) == 112
    assert all(key == key.strip() and "." in key for key in CATALOGS["en"])
    assert all(value.strip() for catalog in CATALOGS.values() for value in catalog.values())


@pytest.mark.parametrize("locale", SUPPORTED_LOCALES)
def test_every_shell_message_resolves_for_every_locale(locale: str) -> None:
    for key in CATALOGS[locale]:
        fields = {
            field_name
            for _, field_name, _, _ in Formatter().parse(CATALOGS[locale][key])
            if field_name is not None
        }
        values = {
            "current": 1,
            "total": 3,
            "name": "Papers",
            "count": 2,
            "minimum": 2,
            "maximum": 10,
        }
        rendered = message(locale, key, **{field: values[field] for field in fields})
        assert rendered
        assert "{" not in rendered


def test_localized_choices_keep_stable_machine_values() -> None:
    assert tuple(value for _, value in locale_choices("en")) == SUPPORTED_LOCALES
    assert tuple(value for _, value in locale_choices("vi")) == SUPPORTED_LOCALES
    assert tuple(value for _, value in appearance_choices("en")) == APPEARANCE_MODES
    assert tuple(value for _, value in appearance_choices("vi")) == APPEARANCE_MODES
    assert locale_choices("en") != locale_choices("vi")
    assert appearance_choices("en") != appearance_choices("vi")


def test_unknown_locale_or_key_fails_closed() -> None:
    with pytest.raises(ValueError):
        message("fr", "app.title")
    with pytest.raises(KeyError):
        message("en", "missing.key")


def test_theme_tokens_are_central_complete_and_deterministic() -> None:
    validate_theme_tokens()
    assert set(THEME_TOKENS["light"]) == set(THEME_TOKENS["dark"])
    assert appearance_style("light") == appearance_style("light")
    assert appearance_style("light") != appearance_style("dark")
    system_css = appearance_style("system")
    assert "prefers-color-scheme: dark" in system_css
    for key in THEME_TOKENS["light"]:
        assert f"--slr-{key}" in system_css


def test_unknown_appearance_fails_closed() -> None:
    with pytest.raises(ValueError):
        appearance_style("sepia")
