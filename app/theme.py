"""Central app-owned appearance tokens for the Gradio adapter."""

from __future__ import annotations

from types import MappingProxyType

APPEARANCE_MODES = ("system", "light", "dark")

_LIGHT = {
    "background": "#f7f8fc",
    "surface": "#ffffff",
    "text": "#172033",
    "muted": "#58657a",
    "accent": "#3157d5",
    "accent_text": "#ffffff",
    "border": "#d8deea",
    "focus": "#6f8df0",
}

_DARK = {
    "background": "#111521",
    "surface": "#1b2232",
    "text": "#f4f6fb",
    "muted": "#b2bdd0",
    "accent": "#89a3ff",
    "accent_text": "#101522",
    "border": "#354056",
    "focus": "#adc0ff",
}

THEME_TOKENS = MappingProxyType(
    {
        "light": MappingProxyType(_LIGHT),
        "dark": MappingProxyType(_DARK),
    }
)


def validate_theme_tokens() -> None:
    """Require complete synchronized light/dark token registries."""
    if set(THEME_TOKENS) != {"light", "dark"}:
        raise ValueError("theme token registry must define light and dark")
    if set(THEME_TOKENS["light"]) != set(THEME_TOKENS["dark"]):
        raise ValueError("light and dark theme token keys differ")
    for mode, tokens in THEME_TOKENS.items():
        for key, value in tokens.items():
            if not key or not isinstance(value, str) or not value.startswith("#"):
                raise ValueError(f"invalid {mode} theme token {key}")


def _variables(mode: str) -> str:
    return "\n".join(f"  --slr-{key}: {value};" for key, value in THEME_TOKENS[mode].items())


def appearance_style(appearance: str) -> str:
    """Return fixed CSS for one appearance value; no runtime input is interpolated."""
    if appearance not in APPEARANCE_MODES:
        raise ValueError("unsupported appearance")
    if appearance == "system":
        variables = _variables("light")
        dark_override = (
            f"\n@media (prefers-color-scheme: dark) {{\n  :root {{\n{_variables('dark')}\n  }}\n}}"
        )
    else:
        variables = _variables(appearance)
        dark_override = ""
    return (
        '<style id="structlitrag-appearance">\n'
        f":root {{\n{variables}\n}}\n"
        ".gradio-container { background: var(--slr-background) !important; color: var(--slr-text) !important; }\n"
        ".slr-shell { max-width: 980px; margin: 0 auto; }\n"
        ".slr-pane { background: var(--slr-surface); border: 1px solid var(--slr-border); border-radius: 16px; padding: 1.25rem; }\n"
        ".slr-muted { color: var(--slr-muted); }\n"
        ".slr-step { color: var(--slr-accent); font-weight: 700; }\n"
        ".slr-shell button.primary { background: var(--slr-accent) !important; color: var(--slr-accent-text) !important; }\n"
        ".slr-shell :focus-visible { outline: 3px solid var(--slr-focus) !important; outline-offset: 2px; }\n"
        f"{dark_override}\n"
        "</style>"
    )


validate_theme_tokens()

__all__ = [
    "APPEARANCE_MODES",
    "THEME_TOKENS",
    "appearance_style",
    "validate_theme_tokens",
]
