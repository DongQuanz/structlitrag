from __future__ import annotations

import re

import pytest

from app.theme import APPEARANCE_MODES, THEME_TOKENS, appearance_style, validate_theme_tokens


def _rgb(value: str) -> tuple[float, float, float]:
    channels = tuple(int(value[index : index + 2], 16) / 255 for index in (1, 3, 5))
    return tuple(
        channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
        for channel in channels
    )


def _contrast(first: str, second: str) -> float:
    first_luminance = sum(
        weight * value for weight, value in zip((0.2126, 0.7152, 0.0722), _rgb(first))
    )
    second_luminance = sum(
        weight * value for weight, value in zip((0.2126, 0.7152, 0.0722), _rgb(second))
    )
    lighter, darker = sorted((first_luminance, second_luminance), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


@pytest.mark.parametrize("palette", ["light", "dark"])
def test_text_action_warning_and_code_tokens_have_adequate_contrast(palette: str) -> None:
    validate_theme_tokens()
    tokens = THEME_TOKENS[palette]
    assert _contrast(tokens["text"], tokens["background"]) >= 7
    assert _contrast(tokens["text"], tokens["surface"]) >= 7
    assert _contrast(tokens["muted"], tokens["background"]) >= 4.5
    assert _contrast(tokens["accent_text"], tokens["accent"]) >= 4.5
    assert _contrast(tokens["warning_text"], tokens["warning_background"]) >= 4.5
    assert _contrast(tokens["code_text"], tokens["code_background"]) >= 7
    assert _contrast(tokens["focus"], tokens["background"]) >= 3
    assert _contrast(tokens["focus"], tokens["surface"]) >= 3


@pytest.mark.parametrize("appearance", APPEARANCE_MODES)
def test_every_appearance_styles_content_actions_focus_warnings_and_responsive_layout(
    appearance: str,
) -> None:
    css = appearance_style(appearance)
    for selector in (
        ".slr-pane",
        ".slr-paper-card",
        ".slr-status",
        ".slr-warning",
        ".slr-download",
        ":focus-visible",
        "pre, .slr-shell code",
    ):
        assert selector in css
    assert "@media (max-width: 900px)" in css
    assert "@media (max-width: 680px)" in css
    assert "prefers-reduced-motion" in css
    assert re.search(r"min-height:\s*44px", css)


def test_system_appearance_tracks_both_operating_system_palettes() -> None:
    system = appearance_style("system")
    assert "color-scheme: light" in system
    assert "@media (prefers-color-scheme: dark)" in system
    assert "color-scheme: dark" in system
    for palette in THEME_TOKENS.values():
        for key, value in palette.items():
            assert f"--slr-{key}: {value}" in system


@pytest.mark.parametrize("appearance", APPEARANCE_MODES)
def test_every_referenced_custom_property_is_declared(appearance: str) -> None:
    css = appearance_style(appearance)
    declarations = set(re.findall(r"(--slr-[a-z_]+)\s*:", css))
    references = set(re.findall(r"var\((--slr-[a-z_]+)\)", css))
    assert references <= declarations


def test_appearance_style_uses_a_unique_non_component_dom_id() -> None:
    css = appearance_style("dark")
    assert 'id="structlitrag-appearance-css"' in css
    assert 'id="structlitrag-appearance"' not in css


def test_dark_mode_overrides_gradio_surface_and_text_defaults() -> None:
    css = appearance_style("dark")
    assert ".slr-pane, .slr-pane > .styler { background: var(--slr-surface) !important" in css
    assert ".slr-pane :is(.block, .wrap, fieldset)" in css
    assert ".slr-pane fieldset label.selected" in css
    assert ".slr-shell .block > span" in css
    assert ".slr-shell .label-text" in css
    assert "#structlitrag-locale .wrap" in css
    assert ".slr-shell :is(label, legend, p, li, h1, h2, h3)" in css
    assert "#structlitrag-locale, #structlitrag-appearance" in css
    assert ".slr-shell button.secondary" in css
    assert ".slr-shell a:not(.slr-download)" in css
    assert ".slr-skip-link:focus-visible" in css
