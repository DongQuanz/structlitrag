"""Responsive full-screen visual system for StructLitRAG."""

from __future__ import annotations

BASE_CSS = r"""
:root {
  --slr-gradient: linear-gradient(135deg, #6d5dfb 0%, #4f8ef7 52%, #25c2d8 100%);
  --slr-page: #f4f7fb;
  --slr-page-accent: #edf5ff;
  --slr-surface: #ffffff;
  --slr-surface-soft: #f7f9fc;
  --slr-control: #ffffff;
  --slr-control-track: #edf1f7;
  --slr-text: #101828;
  --slr-muted: #667085;
  --slr-border: #d8e0eb;
  --slr-border-strong: #c6d0de;
  --slr-danger-soft: #fff1f2;
  --slr-danger-border: #fecdd3;
  --slr-shadow: 0 18px 50px rgba(44, 62, 92, 0.10);
  --slr-radius-workspace: 24px;
  --slr-radius-card: 18px;
  --slr-radius-input: 14px;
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

html {
  overflow-x: hidden;
  overflow-y: auto;
  scroll-behavior: smooth;
}

body {
  min-height: 100dvh;
  overflow-x: hidden;
  overflow-y: auto;
}

body,
.gradio-container,
.gradio-container button,
.gradio-container input,
.gradio-container textarea,
.gradio-container select {
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}

body,
.gradio-container {
  color: var(--slr-text) !important;
  background:
    radial-gradient(circle at 8% 0%, rgba(109, 93, 251, 0.12), transparent 32rem),
    radial-gradient(circle at 95% 2%, rgba(37, 194, 216, 0.11), transparent 31rem),
    linear-gradient(145deg, var(--slr-page), var(--slr-page-accent)) !important;
}

.gradio-container {
  box-sizing: border-box !important;
  display: flex !important;
  flex-direction: column !important;
  gap: 10px !important;
  width: 100% !important;
  max-width: none !important;
  min-height: 100dvh !important;
  height: auto !important;
  margin: 0 !important;
  padding: 0 14px 18px !important;
  overflow: visible !important;
}

.gradio-container .block,
.gradio-container .form,
.gradio-container .panel {
  border-color: var(--slr-border) !important;
  color: var(--slr-text) !important;
}

.gradio-container input,
.gradio-container textarea,
.gradio-container select,
.gradio-container .gr-input,
.gradio-container .form {
  color: var(--slr-text) !important;
  background: var(--slr-control) !important;
  border-color: var(--slr-border) !important;
}

.gradio-container input::placeholder,
.gradio-container textarea::placeholder {
  color: var(--slr-muted) !important;
  opacity: 0.82;
}

.slr-topbar {
  flex: 0 0 64px !important;
  width: 100%;
  min-width: 0;
  min-height: 64px;
  display: flex !important;
  align-items: center !important;
  justify-content: space-between !important;
  gap: 16px !important;
  padding: 0 8px !important;
  margin: 0 !important;
  position: sticky !important;
  top: 0;
  z-index: 20;
  border: 0 !important;
  background: color-mix(in srgb, var(--slr-page) 88%, transparent) !important;
  backdrop-filter: blur(16px);
  box-shadow: none !important;
}

.slr-brand-wrap,
.slr-brand-wrap > div {
  width: auto !important;
  min-width: 0 !important;
  flex: 0 0 auto !important;
  margin: 0 !important;
  padding: 0 !important;
  border: 0 !important;
  background: transparent !important;
}

.slr-wordmark {
  color: var(--slr-text);
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: clamp(1.15rem, 1.45vw, 1.38rem);
  font-weight: 760;
  font-variant-ligatures: none;
  font-feature-settings: "liga" 0, "kern" 1;
  letter-spacing: -0.025em;
  line-height: 1;
  text-rendering: geometricPrecision;
}

.slr-topbar-controls {
  width: auto !important;
  min-width: 0 !important;
  flex: 0 0 auto !important;
  align-items: center !important;
  justify-content: flex-end !important;
  gap: 8px !important;
  padding: 0 !important;
  margin: 0 !important;
  border: 0 !important;
  background: transparent !important;
}

.slr-switch {
  width: auto !important;
  min-width: 0 !important;
  flex: 0 0 auto !important;
  margin: 0 !important;
  padding: 0 !important;
}

.slr-switch > div,
.slr-switch fieldset,
.slr-switch .wrap,
.slr-switch .form {
  width: auto !important;
  min-width: 0 !important;
  margin: 0 !important;
}

.slr-switch fieldset,
.slr-switch .wrap {
  display: grid !important;
  grid-template-columns: repeat(2, minmax(38px, 1fr)) !important;
  gap: 0 !important;
  padding: 3px !important;
  border: 1px solid var(--slr-border-strong) !important;
  border-radius: 999px !important;
  background: var(--slr-control-track) !important;
  box-shadow: inset 0 1px 2px rgba(16, 24, 40, 0.06) !important;
}

/* Gradio renders the two choices inside .wrap. The shared pseudo-element is
   the slider thumb; labels remain stable while the thumb moves underneath. */
.slr-switch .wrap {
  position: relative !important;
  isolation: isolate;
}

.slr-switch .wrap::before {
  content: "";
  position: absolute;
  z-index: 0;
  top: 3px;
  bottom: 3px;
  left: 3px;
  width: calc(50% - 3px);
  border-radius: 999px;
  background: var(--slr-gradient);
  box-shadow: 0 5px 14px rgba(79, 142, 247, 0.24);
  transform: translateX(0);
  transition: transform 170ms cubic-bezier(0.2, 0.8, 0.2, 1);
}

.slr-switch .wrap:has(label:nth-of-type(2) input:checked)::before {
  transform: translateX(100%);
}

.slr-switch label {
  position: relative !important;
  z-index: 1;
  min-width: 40px !important;
  min-height: 34px !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 0 !important;
  margin: 0 !important;
  padding: 0 10px !important;
  border: 0 !important;
  border-radius: 999px !important;
  color: var(--slr-muted) !important;
  background: transparent !important;
  box-shadow: none !important;
  font-size: 0.78rem !important;
  font-weight: 760 !important;
  line-height: 1 !important;
  cursor: pointer !important;
  user-select: none;
  transition: color 140ms ease;
}

.slr-theme-switch label {
  min-width: 38px !important;
  padding: 0 8px !important;
  font-size: 1.02rem !important;
}

.slr-switch input[type="radio"] {
  position: absolute !important;
  width: 1px !important;
  height: 1px !important;
  margin: -1px !important;
  padding: 0 !important;
  overflow: hidden !important;
  clip: rect(0 0 0 0) !important;
  clip-path: inset(50%) !important;
  white-space: nowrap !important;
  border: 0 !important;
  opacity: 0 !important;
  pointer-events: none !important;
}

.slr-switch label.selected,
.slr-switch label:has(input:checked) {
  color: #ffffff !important;
  background: transparent !important;
  border-color: transparent !important;
  box-shadow: none !important;
}

.slr-workspace {
  flex: 1 0 auto !important;
  width: 100%;
  min-width: 0;
  min-height: calc(100dvh - 92px) !important;
  height: auto !important;
  margin: 0 !important;
  padding: 0 !important;
  border: 1px solid var(--slr-border) !important;
  border-radius: var(--slr-radius-workspace) !important;
  background: var(--slr-surface) !important;
  box-shadow: var(--slr-shadow) !important;
  overflow: visible !important;
}

.slr-pane {
  width: 100%;
  min-width: 0;
  min-height: calc(100dvh - 92px);
  padding: clamp(20px, 3vw, 46px) !important;
  border: 0 !important;
  background: transparent !important;
}

.slr-pane-header h2 {
  margin: 0 0 clamp(18px, 2vw, 28px) !important;
  color: var(--slr-text) !important;
  font-size: clamp(1.55rem, 2.35vw, 2.35rem) !important;
  font-weight: 680 !important;
  line-height: 1.12;
  letter-spacing: -0.035em;
}

.slr-search-row {
  width: 100%;
  align-items: end !important;
  gap: 12px !important;
}

.slr-search-row > :first-child {
  min-width: 0 !important;
  flex: 1 1 auto !important;
}

.slr-primary-button button,
button.slr-primary-button,
.slr-export-link {
  min-height: 46px !important;
  padding-inline: 24px !important;
  border: 0 !important;
  border-radius: var(--slr-radius-button) !important;
  color: #ffffff !important;
  background: var(--slr-gradient) !important;
  font-weight: 700 !important;
  box-shadow: 0 10px 24px rgba(79, 142, 247, 0.21) !important;
}

.slr-secondary-button button,
button.slr-secondary-button {
  min-height: 44px !important;
  border: 1px solid var(--slr-border-strong) !important;
  border-radius: var(--slr-radius-button) !important;
  color: var(--slr-text) !important;
  background: var(--slr-control) !important;
  box-shadow: none !important;
}

.slr-primary-button button:disabled,
.slr-secondary-button button:disabled {
  opacity: 0.44 !important;
  transform: none !important;
  box-shadow: none !important;
  cursor: not-allowed !important;
}

.slr-primary-button button:hover:not(:disabled),
.slr-secondary-button button:hover:not(:disabled),
.slr-export-link:hover {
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
  grid-template-columns: repeat(auto-fit, minmax(min(330px, 100%), 1fr));
  gap: clamp(12px, 1.5vw, 20px);
  margin: 8px 0 14px;
}

.slr-paper-card,
.slr-basket-item {
  border: 1px solid var(--slr-border);
  background: var(--slr-surface-soft);
}

.slr-paper-card {
  min-width: 0;
  height: 100%;
  padding: clamp(15px, 1.6vw, 21px);
  border-radius: var(--slr-radius-card);
}

.slr-paper-card h3 {
  margin: 0 0 8px !important;
  color: var(--slr-text) !important;
  font-size: clamp(0.98rem, 1.15vw, 1.08rem) !important;
  line-height: 1.42;
}

.slr-paper-card p {
  margin: 7px 0 !important;
  color: var(--slr-muted) !important;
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
  color: var(--slr-text);
  background: rgba(79, 142, 247, 0.11);
  font-size: 0.76rem;
}

.slr-empty,
.slr-error,
.slr-loading-shell {
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 170px;
  padding: 24px;
  border-radius: var(--slr-radius-card);
  text-align: center;
}

.slr-empty {
  border: 1px dashed var(--slr-border-strong);
  color: var(--slr-muted);
  background: var(--slr-surface-soft);
}

.slr-error {
  border: 1px solid var(--slr-danger-border);
  color: var(--slr-text);
  background: var(--slr-danger-soft);
}

.slr-loading-shell {
  min-height: min(56vh, 520px);
  flex-direction: column;
  gap: 18px;
  color: var(--slr-muted);
  background: transparent;
}

.slr-loader {
  width: 48px;
  height: 48px;
  border: 4px solid color-mix(in srgb, var(--slr-border-strong) 74%, transparent);
  border-top-color: #4f8ef7;
  border-right-color: #25c2d8;
  border-radius: 50%;
  animation: slr-spin 0.85s linear infinite;
}

.slr-loading-shell strong {
  color: var(--slr-text);
  font-size: 1rem;
}

@keyframes slr-spin {
  to { transform: rotate(360deg); }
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
  border-radius: 15px;
}

.slr-basket-index {
  flex: 0 0 auto;
  color: #4f8ef7;
  font-weight: 700;
}

.slr-segmented fieldset,
.slr-segmented .wrap {
  display: flex !important;
  gap: 4px !important;
  padding: 4px !important;
  border: 1px solid var(--slr-border) !important;
  border-radius: 999px !important;
  background: var(--slr-control-track) !important;
}

.slr-segmented input[type="radio"] {
  position: absolute !important;
  opacity: 0 !important;
}

.slr-segmented label {
  border-radius: 999px !important;
}

.slr-result-content {
  width: 100%;
  min-width: 0;
  border: 0 !important;
  background: transparent !important;
}

.slr-matrix-wrap {
  width: 100%;
  max-width: 100%;
  overflow-x: auto;
  border: 1px solid var(--slr-border);
  border-radius: 18px;
  background: var(--slr-control);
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
  color: var(--slr-text);
  text-align: left;
  vertical-align: top;
  font-size: 0.86rem;
  line-height: 1.5;
}

.slr-matrix thead th,
.slr-matrix tbody th {
  background: var(--slr-control);
}

.slr-matrix thead th {
  position: sticky;
  top: 0;
  z-index: 2;
}

.slr-matrix tbody th {
  position: sticky;
  left: 0;
  z-index: 1;
  width: 230px;
}

.slr-result-actions {
  width: 100%;
  align-items: end !important;
  gap: 10px !important;
  margin-top: 18px !important;
}

.slr-result-actions > :first-child {
  min-width: 240px !important;
  flex: 1 1 auto !important;
}

.slr-export-link {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 132px;
  text-decoration: none !important;
}

.slr-failure-actions {
  justify-content: center !important;
  margin-top: 14px !important;
}

.slr-muted {
  color: var(--slr-muted) !important;
}

:focus-visible {
  outline: 3px solid rgba(79, 142, 247, 0.50) !important;
  outline-offset: 3px !important;
}

@media (max-width: 760px) {
  .gradio-container {
    padding: 0 8px 8px !important;
  }

  .slr-topbar {
    flex-basis: 58px !important;
    min-height: 58px;
    padding-inline: 2px !important;
  }

  .slr-wordmark {
    font-size: 1.08rem;
  }

  .slr-switch label {
    min-width: 35px !important;
    min-height: 31px !important;
    padding-inline: 7px !important;
  }

  .slr-pane {
    padding: 16px !important;
  }

  .slr-search-row,
  .slr-result-actions {
    flex-direction: column !important;
    align-items: stretch !important;
  }

  .slr-search-row > *,
  .slr-result-actions > * {
    width: 100% !important;
    min-width: 0 !important;
  }

  .slr-export-link {
    width: 100%;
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

    if appearance == "light":
        rules = """
          --slr-page: #f4f7fb;
          --slr-page-accent: #edf5ff;
          --slr-surface: #ffffff;
          --slr-surface-soft: #f7f9fc;
          --slr-control: #ffffff;
          --slr-control-track: #edf1f7;
          --slr-text: #101828;
          --slr-muted: #667085;
          --slr-border: #d8e0eb;
          --slr-border-strong: #c6d0de;
          --slr-danger-soft: #fff1f2;
          --slr-danger-border: #fecdd3;
          --slr-shadow: 0 18px 50px rgba(44, 62, 92, 0.10);
          --body-background-fill: #f4f7fb;
          --background-fill-primary: #ffffff;
          --background-fill-secondary: #f7f9fc;
          --block-background-fill: #ffffff;
          --block-border-color: #d8e0eb;
          --block-label-background-fill: #ffffff;
          --block-label-text-color: #344054;
          --body-text-color: #101828;
          --body-text-color-subdued: #667085;
          --input-background-fill: #ffffff;
          --input-border-color: #d8e0eb;
          --input-placeholder-color: #98a2b3;
          --button-secondary-background-fill: #ffffff;
          --button-secondary-text-color: #101828;
          --button-secondary-border-color: #c6d0de;
          --checkbox-label-background-fill: #ffffff;
          --checkbox-label-background-fill-selected: #edf4ff;
          --checkbox-label-border-color: #d8e0eb;
          --checkbox-label-border-color-selected: #4f8ef7;
          --panel-background-fill: #ffffff;
          color-scheme: light;
        """
    else:
        rules = """
          --slr-page: #080d18;
          --slr-page-accent: #0d1b2b;
          --slr-surface: #111827;
          --slr-surface-soft: #182235;
          --slr-control: #0f1726;
          --slr-control-track: #1d293d;
          --slr-text: #f5f7fb;
          --slr-muted: #a8b3c7;
          --slr-border: #2b3850;
          --slr-border-strong: #3a4860;
          --slr-danger-soft: #311b24;
          --slr-danger-border: #6f3346;
          --slr-shadow: 0 20px 56px rgba(0, 0, 0, 0.34);
          --body-background-fill: #080d18;
          --background-fill-primary: #111827;
          --background-fill-secondary: #182235;
          --block-background-fill: #111827;
          --block-border-color: #2b3850;
          --block-label-background-fill: #111827;
          --block-label-text-color: #d9e1ee;
          --body-text-color: #f5f7fb;
          --body-text-color-subdued: #a8b3c7;
          --input-background-fill: #0f1726;
          --input-border-color: #3a4860;
          --input-placeholder-color: #7f8ba0;
          --button-secondary-background-fill: #111827;
          --button-secondary-text-color: #f5f7fb;
          --button-secondary-border-color: #3a4860;
          --checkbox-label-background-fill: #111827;
          --checkbox-label-background-fill-selected: #1e3153;
          --checkbox-label-border-color: #3a4860;
          --checkbox-label-border-color-selected: #4f8ef7;
          --panel-background-fill: #111827;
          color-scheme: dark;
        """

    return (
        '<style id="structlitrag-appearance">'
        f":root, .gradio-container {{ {rules} }}"
        "</style>"
    )


__all__ = ["BASE_CSS", "appearance_style"]
