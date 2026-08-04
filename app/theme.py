"""Central app-owned appearance tokens for the Gradio adapter."""

from __future__ import annotations

from types import MappingProxyType

APPEARANCE_MODES = ("system", "light", "dark")

_LIGHT = {
    "background": "#f5f7fb",
    "surface": "#ffffff",
    "surface_alt": "#edf1f7",
    "text": "#172033",
    "muted": "#526177",
    "accent": "#2448b8",
    "accent_hover": "#193895",
    "accent_text": "#ffffff",
    "border": "#c8d0df",
    "focus": "#0f6cbd",
    "link": "#1b4db1",
    "warning_background": "#fff4d6",
    "warning_text": "#5f4100",
    "warning_border": "#a96800",
    "code_background": "#e8edf5",
    "code_text": "#172033",
}

_DARK = {
    "background": "#0f1420",
    "surface": "#182131",
    "surface_alt": "#202c40",
    "text": "#f7f9fc",
    "muted": "#bac4d6",
    "accent": "#a9bbff",
    "accent_hover": "#c7d2ff",
    "accent_text": "#101522",
    "border": "#43516b",
    "focus": "#ffd166",
    "link": "#b7c5ff",
    "warning_background": "#352a12",
    "warning_text": "#ffe3a3",
    "warning_border": "#d6a646",
    "code_background": "#111827",
    "code_text": "#f7f9fc",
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
        variables = "  color-scheme: light;\n" + _variables("light")
        dark_override = (
            "\n@media (prefers-color-scheme: dark) {\n  :root {\n"
            f"  color-scheme: dark;\n{_variables('dark')}\n  }}\n}}"
        )
    else:
        variables = f"  color-scheme: {appearance};\n" + _variables(appearance)
        dark_override = ""
    return (
        '<style id="structlitrag-appearance-css">\n'
        f":root {{\n{variables}\n}}\n"
        "html, body, .gradio-container { background: var(--slr-background) !important; color: var(--slr-text) !important; }\n"
        ".gradio-container { min-height: 100vh; }\n"
        ".slr-shell { width: min(100%, 1100px); margin: 0 auto; padding: 0.75rem; }\n"
        ".slr-shell, .slr-shell :is(label, legend, p, li, h1, h2, h3) { color: var(--slr-text) !important; }\n"
        ".slr-pane, .slr-pane > .styler { background: var(--slr-surface) !important; border-color: var(--slr-border) !important; }\n"
        ".slr-pane { border: 1px solid var(--slr-border) !important; border-radius: 16px; padding: clamp(1rem, 2vw, 1.5rem); box-shadow: 0 8px 30px rgb(15 20 32 / 8%); }\n"
        ".slr-pane :is(.block, .wrap, fieldset) { background: var(--slr-surface) !important; border-color: var(--slr-border) !important; }\n"
        ".slr-pane fieldset label { background: var(--slr-surface_alt) !important; border-color: var(--slr-border) !important; color: var(--slr-text) !important; }\n"
        ".slr-pane fieldset label.selected { background: var(--slr-accent) !important; color: var(--slr-accent_text) !important; }\n"
        ".slr-muted, .slr-shell .info { color: var(--slr-muted) !important; }\n"
        ".slr-shell .block > span { color: var(--slr-muted) !important; }\n"
        ".slr-shell .label-text { color: var(--slr-text) !important; }\n"
        ".slr-step { color: var(--slr-link); font-weight: 700; }\n"
        ".slr-shell a:not(.slr-download) { color: var(--slr-link) !important; text-decoration-thickness: 0.12em; text-underline-offset: 0.16em; }\n"
        ".slr-shell button { min-height: 44px; border-color: var(--slr-border) !important; }\n"
        ".slr-shell button.primary, .slr-download { background: var(--slr-accent) !important; color: var(--slr-accent_text) !important; border-color: var(--slr-accent) !important; }\n"
        ".slr-shell button.primary:hover, .slr-download:hover { background: var(--slr-accent_hover) !important; }\n"
        ".slr-shell button.secondary { background: var(--slr-surface_alt) !important; color: var(--slr-text) !important; }\n"
        "#structlitrag-locale, #structlitrag-appearance, #structlitrag-locale .wrap { background: var(--slr-surface) !important; border-color: var(--slr-border) !important; }\n"
        "#structlitrag-appearance label { background: var(--slr-surface_alt) !important; border-color: var(--slr-border) !important; color: var(--slr-text) !important; }\n"
        "#structlitrag-appearance label.selected { background: var(--slr-accent) !important; color: var(--slr-accent_text) !important; }\n"
        ".slr-shell input, .slr-shell textarea, .slr-shell [role='listbox'] { background: var(--slr-surface) !important; color: var(--slr-text) !important; border-color: var(--slr-border) !important; }\n"
        ".slr-paper-card { background: var(--slr-surface_alt) !important; border: 1px solid var(--slr-border) !important; border-radius: 12px; margin-block: 0.75rem; padding: 1rem; }\n"
        ".slr-status, .slr-progress { background: var(--slr-surface_alt) !important; border-inline-start: 4px solid var(--slr-link); border-radius: 8px; color: var(--slr-text); padding: 0.75rem 1rem; }\n"
        ".slr-warning { background: var(--slr-warning_background); border: 1px solid var(--slr-warning_border); border-radius: 10px; color: var(--slr-warning_text) !important; padding: 0.875rem 1rem; }\n"
        ".slr-warning p { color: var(--slr-warning_text) !important; margin: 0; }\n"
        ".slr-shell pre, .slr-shell code { background: var(--slr-code_background) !important; color: var(--slr-code_text) !important; border-radius: 6px; }\n"
        ".slr-downloads { display: flex; flex-wrap: wrap; gap: 0.75rem; margin-block: 1rem; }\n"
        ".slr-download { border: 1px solid; border-radius: 8px; display: inline-flex; align-items: center; min-height: 44px; padding: 0.625rem 1rem; text-decoration: none !important; }\n"
        ".slr-shell :is(a, button, input, textarea, select, [role='button'], [tabindex]):focus-visible { outline: 3px solid var(--slr-focus) !important; outline-offset: 3px !important; box-shadow: none !important; }\n"
        ".slr-skip-link { background: var(--slr-accent); color: var(--slr-accent_text) !important; left: 1rem; padding: 0.75rem 1rem; position: fixed; top: -5rem; z-index: 10000; }\n"
        ".slr-skip-link:focus { top: 1rem; }\n"
        ".slr-skip-link:focus-visible { outline: 3px solid var(--slr-focus) !important; outline-offset: 3px !important; }\n"
        ".slr-action-row { align-items: stretch; }\n"
        "@media (max-width: 900px) { .slr-shell { padding: 0.5rem; } .slr-action-row { flex-wrap: wrap !important; } .slr-action-row > * { min-width: min(100%, 15rem) !important; flex: 1 1 15rem !important; } }\n"
        "@media (max-width: 680px) { .slr-pane { border-radius: 10px; padding: 0.875rem; } .slr-action-row > * { flex-basis: 100% !important; } .slr-downloads { flex-direction: column; } .slr-download { justify-content: center; width: 100%; } }\n"
        "@media (prefers-reduced-motion: reduce) { .slr-shell *, .slr-shell *::before, .slr-shell *::after { scroll-behavior: auto !important; transition-duration: 0.01ms !important; } }\n"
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
