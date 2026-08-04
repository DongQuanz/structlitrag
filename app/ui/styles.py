"""Responsive full-screen visual system for StructLitRAG."""

from __future__ import annotations

BASE_CSS = r"""
:root {
  --slr-gradient: linear-gradient(135deg, #6d5dfb 0%, #4f8ef7 52%, #25c2d8 100%);
  --slr-page-start: #f7f7ff;
  --slr-page-end: #eef8ff;
  --slr-surface: rgba(255, 255, 255, 0.90);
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

html,
body,
#root {
  width: 100%;
  min-width: 0;
  min-height: 100%;
  margin: 0;
}

body,
.gradio-container {
  color: var(--slr-text) !important;
  background:
    radial-gradient(circle at 10% 6%, rgba(109, 93, 251, 0.14), transparent 34rem),
    radial-gradient(circle at 92% 4%, rgba(37, 194, 216, 0.13), transparent 32rem),
    linear-gradient(150deg, var(--slr-page-start), var(--slr-page-end)) !important;
}

.gradio-container {
  width: 100% !important;
  max-width: none !important;
  min-height: 100vh !important;
  margin: 0 !important;
  padding: 0 clamp(12px, 2.2vw, 34px) clamp(18px, 3vw, 42px) !important;
}

.slr-topbar {
  position: sticky;
  top: 0;
  z-index: 30;
  width: 100%;
  min-height: 72px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 20px;
  padding: 12px clamp(4px, 1vw, 12px);
  margin-bottom: clamp(12px, 2vw, 24px);
  background: color-mix(in srgb, var(--slr-surface) 82%, transparent);
  backdrop-filter: blur(22px);
}

.slr-brand h1 {
  margin: 0 !important;
  font-size: clamp(1.1rem, 1.5vw, 1.35rem) !important;
  font-weight: 760;
  letter-spacing: -0.025em;
}

.slr-topbar-controls {
  width: auto !important;
  flex: 0 0 auto !important;
  align-items: center !important;
  justify-content: flex-end !important;
  gap: 8px !important;
}

.slr-toggle {
  width: auto !important;
  min-width: 0 !important;
  flex: 0 0 auto !important;
}

.slr-toggle > div,
.slr-toggle .wrap,
.slr-toggle .form {
  min-width: 0 !important;
  width: auto !important;
  margin: 0 !important;
}

.slr-toggle .wrap {
  display: inline-flex !important;
  gap: 3px !important;
  padding: 3px !important;
  border: 1px solid var(--slr-border) !important;
  border-radius: 999px !important;
  background: color-mix(in srgb, var(--slr-surface-solid) 86%, transparent) !important;
}

.slr-toggle label {
  min-width: 42px !important;
  min-height: 34px !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  margin: 0 !important;
  padding: 0 10px !important;
  border-radius: 999px !important;
  color: var(--slr-muted) !important;
  font-size: 0.82rem !important;
  font-weight: 720 !important;
  cursor: pointer;
}

.slr-theme-toggle label {
  min-width: 38px !important;
  padding: 0 8px !important;
  font-size: 1rem !important;
}

.slr-toggle label:has(input:checked) {
  background: var(--slr-gradient) !important;
  color: #fff !important;
  box-shadow: 0 6px 16px rgba(79, 142, 247, 0.22);
}

.slr-workspace {
  width: 100%;
  min-height: calc(100vh - 112px);
  border: 1px solid var(--slr-border) !important;
  border-radius: var(--slr-radius-workspace) !important;
  background: var(--slr-surface) !important;
  box-shadow: var(--slr-shadow) !important;
  backdrop-filter: blur(18px);
  overflow: hidden;
}

.slr-pane {
  width: 100%;
  min-width: 0;
  min-height: calc(100vh - 114px);
  padding: clamp(18px, 3vw, 42px) !important;
}

.slr-pane-header h2 {
  margin: 0 0 clamp(16px, 2vw, 28px) !important;
  font-size: clamp(1.45rem, 2.4vw, 2.25rem) !important;
  line-height: 1.12;
  letter-spacing: -0.03em;
}

.slr-search-row {
  width: 100%;
  align-items: end !important;
  gap: 10px !important;
}

.slr-search-row > :first-child {
  min-width: 0 !important;
  flex: 1 1 auto !important;
}

.slr-primary-button button,
button.slr-primary-button {
  min-height: 46px !important;
  padding-inline: 24px !important;
  border: 0 !important;
  border-radius: var(--slr-radius-button) !important;
  background: var(--slr-gradient) !important;
  color: #fff !important;
  font-weight: 680 !important;
  box-shadow: 0 10px 25px rgba(79, 142, 247, 0.22) !important;
}

.slr-secondary-button button,
button.slr-secondary-button {
  min-height: 44px !important;
  border: 1px solid var(--slr-border) !important;
  border-radius: var(--slr-radius-button) !important;
  background: transparent !important;
  color: var(--slr-text) !important;
}

.slr-primary-button button:hover,
.slr-secondary-button button:hover,
.slr-download:hover {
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

.slr-search-results {
  margin-top: clamp(18px, 2.5vw, 30px);
}

.slr-paper-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(360px, 100%), 1fr));
  gap: clamp(12px, 1.5vw, 20px);
  margin: 8px 0 14px;
}

.slr-paper-card {
  min-width: 0;
  height: 100%;
  padding: clamp(15px, 1.6vw, 21px);
  border: 1px solid var(--slr-border);
  border-radius: var(--slr-radius-card);
  background: color-mix(in srgb, var(--slr-surface-solid) 94%, transparent);
}

.slr-paper-card h3 {
  margin: 0 0 8px !important;
  font-size: clamp(0.98rem, 1.15vw, 1.08rem) !important;
  line-height: 1.42;
}

.slr-paper-card p {
  margin: 7px 0 !important;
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

.slr-empty,
.slr-error {
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 150px;
  padding: 24px;
  border: 1px dashed var(--slr-border);
  border-radius: var(--slr-radius-card);
  color: var(--slr-muted);
  text-align: center;
}

.slr-error {
  border-style: solid;
  background: rgba(239, 68, 68, 0.07);
  color: var(--slr-text);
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

.slr-segmented .wrap {
  border-radius: 999px !important;
  padding: 4px !important;
  border: 1px solid var(--slr-border) !important;
  background: color-mix(in srgb, var(--slr-surface-solid) 88%, transparent) !important;
}

.slr-matrix-wrap {
  width: 100%;
  max-width: 100%;
  overflow-x: auto;
  border: 1px solid var(--slr-border);
  border-radius: 20px;
  background: var(--slr-surface-solid);
}

.slr-matrix {
  width: max(100%, 900px);
  border-collapse: collapse;
  table-layout: fixed;
}

.slr-matrix th,
.slr-matrix td {
  padding: clamp(10px, 1.2vw, 15px);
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
}

.slr-matrix tbody th {
  position: sticky;
  left: 0;
  z-index: 1;
  width: 230px;
  background: var(--slr-surface-solid);
}

.slr-result-toolbar {
  width: 100%;
  align-items: end !important;
}

.slr-download {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-height: 44px;
  padding: 0 20px;
  border-radius: 999px;
  background: var(--slr-gradient);
  color: #fff !important;
  font-weight: 680;
  text-decoration: none !important;
}

.slr-muted {
  color: var(--slr-muted) !important;
}

:focus-visible {
  outline: 3px solid rgba(79, 142, 247, 0.55) !important;
  outline-offset: 3px !important;
}

@media (max-width: 720px) {
  .gradio-container {
    padding-inline: 10px !important;
  }

  .slr-topbar {
    min-height: 62px;
    padding-inline: 2px;
  }

  .slr-toggle label {
    min-width: 36px !important;
    padding: 0 7px !important;
  }

  .slr-workspace,
  .slr-pane {
    min-height: calc(100vh - 88px);
  }

  .slr-search-row,
  .slr-result-toolbar {
    flex-direction: column !important;
    align-items: stretch !important;
  }

  .slr-search-row > *,
  .slr-result-toolbar > * {
    width: 100% !important;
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
    if appearance not in {"light", "dark"}:
        raise ValueError("appearance is invalid")

    light = """
      --slr-page-start: #f7f7ff;
      --slr-page-end: #eef8ff;
      --slr-surface: rgba(255, 255, 255, 0.90);
      --slr-surface-solid: #ffffff;
      --slr-text: #171a26;
      --slr-muted: #687085;
      --slr-border: rgba(105, 116, 145, 0.20);
      --slr-shadow: 0 20px 55px rgba(42, 48, 86, 0.10);
      color-scheme: light;
    """
    dark = """
      --slr-page-start: #090d18;
      --slr-page-end: #11182a;
      --slr-surface: rgba(18, 24, 43, 0.90);
      --slr-surface-solid: #141b2d;
      --slr-text: #f6f7fb;
      --slr-muted: #a9b2c7;
      --slr-border: rgba(157, 170, 204, 0.20);
      --slr-shadow: 0 20px 55px rgba(0, 0, 0, 0.30);
      color-scheme: dark;
    """
    rules = light if appearance == "light" else dark
    return f'<style id="structlitrag-appearance">:root {{ {rules} }}</style>'


__all__ = ["BASE_CSS", "appearance_style"]
