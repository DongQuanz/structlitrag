"""Visual system for the minimal public workspace."""

from __future__ import annotations

BASE_CSS = r"""
:root {
  --slr-gradient: linear-gradient(135deg, #6d5dfb 0%, #4f8ef7 52%, #25c2d8 100%);
  --slr-page-start: #f7f7ff;
  --slr-page-end: #eef8ff;
  --slr-surface: rgba(255, 255, 255, 0.88);
  --slr-surface-solid: #ffffff;
  --slr-text: #171a26;
  --slr-muted: #687085;
  --slr-border: rgba(105, 116, 145, 0.20);
  --slr-shadow: 0 20px 55px rgba(42, 48, 86, 0.10);
  --slr-radius-workspace: 28px;
  --slr-radius-card: 20px;
  --slr-radius-input: 16px;
  --slr-radius-button: 999px;
}

body,
.gradio-container {
  color: var(--slr-text) !important;
  background:
    radial-gradient(circle at 12% 8%, rgba(109, 93, 251, 0.13), transparent 32rem),
    radial-gradient(circle at 88% 2%, rgba(37, 194, 216, 0.12), transparent 30rem),
    linear-gradient(150deg, var(--slr-page-start), var(--slr-page-end)) !important;
  min-height: 100vh;
}

.gradio-container {
  max-width: 1180px !important;
  margin: 0 auto !important;
  padding: 20px 24px 48px !important;
}

.slr-topbar {
  position: sticky;
  top: 12px;
  z-index: 20;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
  padding: 14px 18px;
  margin-bottom: 18px;
  border: 1px solid var(--slr-border);
  border-radius: 22px;
  background: var(--slr-surface);
  box-shadow: 0 10px 30px rgba(42, 48, 86, 0.08);
  backdrop-filter: blur(18px);
}

.slr-brand h1 {
  margin: 0 !important;
  font-size: 1.15rem !important;
  line-height: 1.2;
}

.slr-brand p {
  margin: 3px 0 0 !important;
  color: var(--slr-muted);
  font-size: 0.86rem;
}

.slr-brand-mark {
  display: inline-block;
  width: 10px;
  height: 10px;
  margin-right: 8px;
  border-radius: 999px;
  background: var(--slr-gradient);
  box-shadow: 0 0 0 5px rgba(79, 142, 247, 0.10);
}

.slr-topbar-controls {
  align-items: end !important;
  gap: 10px !important;
}

.slr-topbar-controls .form {
  min-width: 140px;
}

.slr-stepper {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin: 0 2px 18px;
}

.slr-step {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 42px;
  border: 1px solid var(--slr-border);
  border-radius: 999px;
  background: color-mix(in srgb, var(--slr-surface-solid) 88%, transparent);
  color: var(--slr-muted);
  font-size: 0.9rem;
  font-weight: 600;
}

.slr-step-active {
  border-color: transparent;
  background: var(--slr-gradient);
  color: #ffffff;
  box-shadow: 0 9px 24px rgba(79, 142, 247, 0.20);
}

.slr-step-complete {
  border-color: rgba(79, 142, 247, 0.32);
  color: var(--slr-text);
}

.slr-workspace {
  border: 1px solid var(--slr-border) !important;
  border-radius: var(--slr-radius-workspace) !important;
  background: var(--slr-surface) !important;
  box-shadow: var(--slr-shadow) !important;
  backdrop-filter: blur(18px);
  overflow: hidden;
}

.slr-pane {
  padding: 24px !important;
}

.slr-pane-header h2 {
  margin: 0 0 6px !important;
  font-size: clamp(1.35rem, 2vw, 1.8rem) !important;
}

.slr-pane-header p {
  margin: 0 0 18px !important;
  color: var(--slr-muted);
}

.slr-search-row {
  align-items: end !important;
}

.slr-search-row > :first-child {
  flex: 1 1 auto !important;
}

.slr-primary-button button,
button.slr-primary-button {
  min-height: 44px !important;
  padding-inline: 22px !important;
  border: 0 !important;
  border-radius: var(--slr-radius-button) !important;
  background: var(--slr-gradient) !important;
  color: #ffffff !important;
  font-weight: 650 !important;
  box-shadow: 0 10px 25px rgba(79, 142, 247, 0.22) !important;
}

.slr-secondary-button button,
button.slr-secondary-button {
  min-height: 42px !important;
  border: 1px solid var(--slr-border) !important;
  border-radius: var(--slr-radius-button) !important;
  background: transparent !important;
  color: var(--slr-text) !important;
}

.slr-primary-button button:hover,
.slr-secondary-button button:hover {
  transform: translateY(-1px);
}

input,
textarea,
.gr-input,
.gr-box,
.wrap,
.form {
  border-radius: var(--slr-radius-input) !important;
}

.slr-paper-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
  margin: 8px 0 14px;
}

.slr-paper-card {
  min-width: 0;
  padding: 16px;
  border: 1px solid var(--slr-border);
  border-radius: var(--slr-radius-card);
  background: color-mix(in srgb, var(--slr-surface-solid) 94%, transparent);
}

.slr-paper-card h3 {
  margin: 0 0 8px !important;
  font-size: 1rem !important;
  line-height: 1.4;
}

.slr-paper-card p {
  margin: 6px 0 !important;
  color: var(--slr-muted);
  font-size: 0.88rem;
}

.slr-paper-card a {
  color: inherit;
  text-decoration-thickness: 1px;
  text-underline-offset: 3px;
}

.slr-chip {
  display: inline-flex;
  align-items: center;
  margin: 5px 5px 0 0;
  padding: 4px 9px;
  border-radius: 999px;
  background: rgba(79, 142, 247, 0.10);
  color: var(--slr-text);
  font-size: 0.76rem;
}

.slr-basket {
  display: grid;
  gap: 9px;
  margin: 8px 0;
}

.slr-basket-item {
  display: flex;
  gap: 10px;
  align-items: baseline;
  padding: 12px 14px;
  border: 1px solid var(--slr-border);
  border-radius: 16px;
  background: color-mix(in srgb, var(--slr-surface-solid) 92%, transparent);
}

.slr-basket-index {
  flex: 0 0 auto;
  color: #4f8ef7;
  font-weight: 700;
}

.slr-basket-item span:last-child {
  min-width: 0;
  overflow-wrap: anywhere;
}

.slr-status {
  margin: 10px 0;
  padding: 11px 14px;
  border: 1px solid var(--slr-border);
  border-radius: 16px;
  background: rgba(79, 142, 247, 0.07);
  color: var(--slr-text);
}

.slr-status-warning {
  background: rgba(245, 158, 11, 0.10);
}

.slr-status-error {
  background: rgba(239, 68, 68, 0.09);
}

.slr-segmented .wrap {
  border-radius: 999px !important;
  padding: 4px !important;
  border: 1px solid var(--slr-border) !important;
  background: color-mix(in srgb, var(--slr-surface-solid) 88%, transparent) !important;
}

.slr-matrix-wrap {
  width: 100%;
  overflow-x: auto;
  border: 1px solid var(--slr-border);
  border-radius: 20px;
  background: var(--slr-surface-solid);
}

.slr-matrix {
  width: 100%;
  min-width: 900px;
  border-collapse: collapse;
  table-layout: fixed;
}

.slr-matrix th,
.slr-matrix td {
  padding: 14px;
  border-bottom: 1px solid var(--slr-border);
  border-right: 1px solid var(--slr-border);
  text-align: left;
  vertical-align: top;
  font-size: 0.86rem;
  line-height: 1.5;
}

.slr-matrix thead th {
  position: sticky;
  top: 0;
  z-index: 2;
  background: var(--slr-surface-solid);
  font-weight: 700;
}

.slr-matrix tbody th {
  position: sticky;
  left: 0;
  z-index: 1;
  width: 230px;
  background: var(--slr-surface-solid);
}

.slr-matrix tbody th strong,
.slr-matrix tbody th small {
  display: block;
}

.slr-matrix tbody th small {
  margin-top: 6px;
  color: var(--slr-muted);
  font-weight: 400;
}

.slr-citation {
  display: inline-block;
  margin-right: 6px;
  color: #4f8ef7;
}

.slr-result-toolbar {
  align-items: end !important;
}

.slr-download {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-height: 42px;
  padding: 0 18px;
  border-radius: 999px;
  background: var(--slr-gradient);
  color: #ffffff !important;
  font-weight: 650;
  text-decoration: none !important;
}

.slr-muted {
  color: var(--slr-muted) !important;
}

:focus-visible {
  outline: 3px solid rgba(79, 142, 247, 0.55) !important;
  outline-offset: 3px !important;
}

@media (max-width: 760px) {
  .gradio-container {
    padding: 12px 12px 36px !important;
  }

  .slr-topbar {
    position: static;
    flex-direction: column;
    align-items: stretch;
  }

  .slr-topbar-controls {
    width: 100%;
  }

  .slr-stepper {
    grid-template-columns: 1fr;
  }

  .slr-paper-grid {
    grid-template-columns: 1fr;
  }

  .slr-pane {
    padding: 16px !important;
  }
}

@media (prefers-reduced-motion: reduce) {
  *,
  *::before,
  *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
    scroll-behavior: auto !important;
  }
}
"""


def appearance_style(appearance: str) -> str:
    if appearance not in {"system", "light", "dark"}:
        raise ValueError("appearance is invalid")

    light = """
      --slr-page-start: #f7f7ff;
      --slr-page-end: #eef8ff;
      --slr-surface: rgba(255, 255, 255, 0.88);
      --slr-surface-solid: #ffffff;
      --slr-text: #171a26;
      --slr-muted: #687085;
      --slr-border: rgba(105, 116, 145, 0.20);
      --slr-shadow: 0 20px 55px rgba(42, 48, 86, 0.10);
    """
    dark = """
      --slr-page-start: #090d18;
      --slr-page-end: #11182a;
      --slr-surface: rgba(18, 24, 43, 0.88);
      --slr-surface-solid: #141b2d;
      --slr-text: #f6f7fb;
      --slr-muted: #a9b2c7;
      --slr-border: rgba(157, 170, 204, 0.20);
      --slr-shadow: 0 20px 55px rgba(0, 0, 0, 0.30);
    """

    if appearance == "light":
        rules = f":root {{ {light} }}"
    elif appearance == "dark":
        rules = f":root {{ {dark} }}"
    else:
        rules = (
            f":root {{ {light} }}"
            "@media (prefers-color-scheme: dark) {"
            f":root {{ {dark} }}"
            "}"
        )
    return f"<style id=\"structlitrag-appearance\">{rules}</style>"


__all__ = ["BASE_CSS", "appearance_style"]
