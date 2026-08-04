"""Responsive visual system for the StructLitRAG public workspace."""

from __future__ import annotations

BASE_CSS = r"""
:root {
  --slr-gradient: linear-gradient(135deg, #7357ff 0%, #4e8df7 52%, #20bdd1 100%);
  --slr-page: #f7f9fc;
  --slr-page-accent: #eef5ff;
  --slr-surface: rgba(255, 255, 255, 0.92);
  --slr-surface-solid: #ffffff;
  --slr-surface-soft: #f7f9fc;
  --slr-control: #ffffff;
  --slr-control-track: #edf1f7;
  --slr-text: #172033;
  --slr-brand: #5669f2;
  --slr-muted: #667085;
  --slr-border: #e2e8f0;
  --slr-border-strong: #cbd5e1;
  --slr-danger-soft: #fff1f2;
  --slr-danger-border: #fecdd3;
  --slr-shadow: 0 22px 70px rgba(31, 44, 70, 0.11);
  --slr-radius-pane: 30px;
  --slr-radius-card: 18px;
  --slr-radius-input: 15px;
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
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont,
    "Segoe UI", sans-serif !important;
}

body,
.gradio-container {
  color: var(--slr-text) !important;
  background:
    radial-gradient(circle at 10% -8%, rgba(115, 87, 255, 0.13), transparent 32rem),
    radial-gradient(circle at 100% 0%, rgba(32, 189, 209, 0.12), transparent 34rem),
    linear-gradient(145deg, var(--slr-page), var(--slr-page-accent)) !important;
}

.gradio-container {
  box-sizing: border-box !important;
  width: 100% !important;
  max-width: none !important;
  min-height: 100dvh !important;
  height: auto !important;
  margin: 0 !important;
  padding: 0 clamp(12px, 2vw, 28px) 28px !important;
  overflow: visible !important;
}

/* Gradio adds runtime block/form/panel canvases around components. The
   rounded pane is the only large surface; component roots and operational
   wrappers must remain visually transparent in both themes. */
.gradio-container .slr-workspace,
.gradio-container .slr-workspace > div,
.gradio-container .slr-pane > div,
.gradio-container .slr-pane .block,
.gradio-container .slr-pane .form,
.gradio-container .slr-pane .panel,
.gradio-container .slr-pane .wrap,
.gradio-container .slr-pane fieldset,
.gradio-container .slr-pane .container,
.gradio-container .slr-pane .prose,
.gradio-container .slr-pane .markdown,
.gradio-container .slr-pane .html-container {
  --block-background-fill: transparent !important;
  --panel-background-fill: transparent !important;
  --background-fill-secondary: transparent !important;
  border-color: transparent !important;
  background: transparent !important;
  background-color: transparent !important;
  box-shadow: none !important;
}

/* Keep only the actual rounded switch track and actual button visible.
   Every Gradio ancestor is flattened; the single visible outline belongs to
   .slr-switch .wrap so no square/blur canvas can surround the pill. */
.slr-switch,
.slr-switch.block,
.slr-switch > div,
.slr-switch .block,
.slr-switch .form,
.slr-switch .panel,
.slr-switch fieldset,
.slr-primary-button,
.slr-primary-button > div,
.slr-primary-button .block,
.slr-primary-button .form,
.slr-primary-button .wrap,
.slr-secondary-button,
.slr-secondary-button > div,
.slr-secondary-button .block,
.slr-secondary-button .form,
.slr-secondary-button .wrap {
  border: 0 !important;
  background: transparent !important;
  background-color: transparent !important;
  box-shadow: none !important;
}

.gradio-container input,
.gradio-container textarea,
.gradio-container select,
.gradio-container .gr-input {
  color: var(--slr-text) !important;
  background: var(--slr-control) !important;
  border-color: var(--slr-border-strong) !important;
  border-radius: var(--slr-radius-input) !important;
  box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04) !important;
}

.gradio-container input::placeholder,
.gradio-container textarea::placeholder {
  color: var(--slr-muted) !important;
  opacity: 0.78;
}

.slr-topbar {
  width: 100%;
  min-width: 0;
  min-height: 66px;
  display: flex !important;
  align-items: center !important;
  justify-content: space-between !important;
  gap: 14px !important;
  margin: 0 !important;
  padding: 10px 2px !important;
  position: sticky !important;
  top: 0;
  z-index: 30;
  border: 0 !important;
  background: transparent !important;
  box-shadow: none !important;
}

.slr-topbar,
.slr-topbar > div,
.slr-topbar .block,
.slr-topbar .form,
.slr-topbar .panel {
  border: 0 !important;
  background: transparent !important;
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
  display: inline-flex;
  align-items: center;
  min-height: 40px;
  padding: 0 4px;
  border: 0;
  background: transparent;
  box-shadow: none;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont,
    "Segoe UI", sans-serif;
  font-size: clamp(1.08rem, 1.35vw, 1.28rem);
  font-weight: 760;
  letter-spacing: -0.018em;
  line-height: 1;
  font-variant-ligatures: none;
}

.slr-wordmark span {
  color: var(--slr-brand) !important;
  background: none !important;
  background-clip: border-box !important;
  -webkit-background-clip: border-box !important;
  -webkit-text-fill-color: var(--slr-brand) !important;
  filter: none !important;
  text-shadow:
    0 0 18px color-mix(in srgb, var(--slr-brand) 34%, transparent),
    0 1px 0 color-mix(in srgb, var(--slr-surface-solid) 70%, transparent);
}

.slr-topbar-controls {
  width: auto !important;
  min-width: 0 !important;
  flex: 0 0 auto !important;
  align-items: center !important;
  justify-content: flex-end !important;
  gap: 8px !important;
  margin: 0 !important;
  padding: 0 !important;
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
.slr-switch .form,
.slr-switch .block,
.slr-switch .panel {
  width: auto !important;
  min-width: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  border: 0 !important;
  border-radius: 999px !important;
  outline: 0 !important;
  background: transparent !important;
  background-color: transparent !important;
  box-shadow: none !important;
  filter: none !important;
  backdrop-filter: none !important;
  overflow: visible !important;
}

.slr-switch fieldset {
  width: auto !important;
  min-width: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  border: 0 !important;
  border-radius: 0 !important;
  background: transparent !important;
  background-color: transparent !important;
  box-shadow: none !important;
  backdrop-filter: none !important;
}

.slr-switch .wrap {
  position: relative !important;
  isolation: isolate;
  box-sizing: border-box !important;
  display: grid !important;
  grid-template-columns: repeat(2, 40px) !important;
  grid-template-rows: 32px !important;
  place-items: center !important;
  gap: 0 !important;
  width: 86px !important;
  min-width: 86px !important;
  height: 38px !important;
  min-height: 38px !important;
  margin: 0 !important;
  padding: 2px !important;
  border: 1px solid
    color-mix(in srgb, var(--slr-border-strong) 88%, var(--slr-brand) 12%) !important;
  border-radius: 999px !important;
  outline: 0 !important;
  background: color-mix(in srgb, var(--slr-control-track) 82%, transparent) !important;
  background-color: color-mix(in srgb, var(--slr-control-track) 82%, transparent) !important;
  box-shadow:
    inset 0 0 0 1px color-mix(in srgb, var(--slr-surface-solid) 55%, transparent),
    0 5px 14px rgba(31, 44, 70, 0.08) !important;
  backdrop-filter: none !important;
  overflow: hidden !important;
}

.slr-switch .wrap::before {
  content: "";
  position: absolute;
  z-index: 0;
  top: 2px;
  left: 2px;
  width: 40px;
  height: 32px;
  border-radius: 999px;
  background: var(--slr-gradient);
  box-shadow: 0 5px 14px rgba(79, 142, 247, 0.24);
  transform: translateX(0);
  transition: transform 180ms cubic-bezier(0.2, 0.8, 0.2, 1);
}

.slr-switch .wrap:has(label:nth-of-type(2) input:checked)::before {
  transform: translateX(40px);
}

.slr-switch label {
  position: relative !important;
  z-index: 1;
  box-sizing: border-box !important;
  width: 40px !important;
  min-width: 40px !important;
  height: 32px !important;
  min-height: 32px !important;
  display: grid !important;
  place-items: center !important;
  align-self: center !important;
  justify-self: center !important;
  gap: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  border: 0 !important;
  border-radius: 999px !important;
  color: var(--slr-muted) !important;
  background: transparent !important;
  box-shadow: none !important;
  font-size: 0.78rem !important;
  font-weight: 760 !important;
  line-height: 1 !important;
  text-align: center !important;
  cursor: pointer !important;
  user-select: none;
  transition: color 140ms ease;
}

.slr-switch label > span,
.slr-switch label .label,
.slr-switch label .label-wrap {
  box-sizing: border-box !important;
  width: 100% !important;
  height: 100% !important;
  display: grid !important;
  place-items: center !important;
  margin: 0 !important;
  padding: 0 !important;
  line-height: 1 !important;
  text-align: center !important;
  transform: none !important;
}

.slr-theme-switch label {
  width: 40px !important;
  min-width: 40px !important;
  padding: 0 !important;
  font-size: 1rem !important;
  font-family:
    "Noto Sans Symbols 2",
    "Segoe UI Symbol",
    ui-sans-serif,
    system-ui,
    sans-serif !important;
}

.slr-switch label::before,
.slr-switch label::after {
  display: none !important;
  content: none !important;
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
  width: 100%;
  min-width: 0;
  min-height: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  border: 0 !important;
  border-radius: 0 !important;
  background: transparent !important;
  box-shadow: none !important;
  overflow: visible !important;
}

.slr-pane {
  width: 100%;
  min-width: 0;
  min-height: calc(100dvh - 94px);
  margin: 0 !important;
  padding: clamp(22px, 4vw, 58px) !important;
  border: 1px solid var(--slr-border) !important;
  border-radius: var(--slr-radius-pane) !important;
  background: var(--slr-surface) !important;
  box-shadow: var(--slr-shadow) !important;
  backdrop-filter: blur(18px);
  overflow: visible !important;
}

.slr-pane > div,
.slr-pane .block:not(.slr-paper-card),
.slr-pane .form,
.slr-pane .panel {
  border-color: transparent !important;
  background: transparent !important;
  box-shadow: none !important;
}

/* Gradio wraps textboxes and choice groups in its own rectangular canvas.
   The pane is the only large surface; component roots must blend into it. */
#structlitrag-search-query,
#structlitrag-search-selection,
#structlitrag-basket-selection,
#structlitrag-review-topic,
#structlitrag-review-dimensions,
#structlitrag-result-view {
  border: 0 !important;
  background: transparent !important;
  box-shadow: none !important;
}

#structlitrag-search-query > div,
#structlitrag-search-selection > div,
#structlitrag-basket-selection > div,
#structlitrag-review-topic > div,
#structlitrag-review-dimensions > div,
#structlitrag-result-view > div {
  border-color: transparent !important;
  background: transparent !important;
  box-shadow: none !important;
}

/* Dynamic Gradio components add block/form/fieldset canvases only after they
   become visible. Flatten those runtime wrappers so paper cards and result
   content sit directly on the rounded pane surface. */
.slr-search-results,
.slr-search-results > div,
.slr-search-results .block,
.slr-search-results .form,
.slr-search-results .panel,
.slr-search-results fieldset,
.slr-search-results .wrap,
.slr-search-results .container,
.slr-search-results .prose,
.slr-search-results .markdown,
.slr-search-results .html-container,
.slr-result-content,
.slr-result-content > div,
.slr-result-content .block,
.slr-result-content .form,
.slr-result-content .panel,
.slr-result-content fieldset,
.slr-result-content .wrap,
.slr-result-content .container,
.slr-result-content .prose,
.slr-result-content .markdown,
.slr-result-content .html-container,
.slr-result-content [data-testid],
.slr-search-results [data-testid] {
  --block-background-fill: transparent !important;
  --panel-background-fill: transparent !important;
  --background-fill-secondary: transparent !important;
  border-color: transparent !important;
  border-radius: 0 !important;
  background: transparent !important;
  background-color: transparent !important;
  box-shadow: none !important;
}

.slr-search-results fieldset,
#structlitrag-search-selection fieldset,
#structlitrag-basket-selection fieldset,
#structlitrag-review-dimensions fieldset,
#structlitrag-result-view fieldset {
  padding: 0 !important;
}

.slr-pane-header h2 {
  margin: 0 0 clamp(20px, 2.4vw, 32px) !important;
  color: var(--slr-text) !important;
  font-size: clamp(1.65rem, 2.4vw, 2.42rem) !important;
  font-weight: 670 !important;
  line-height: 1.12;
  letter-spacing: -0.032em;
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
  box-shadow: 0 10px 24px rgba(79, 142, 247, 0.20) !important;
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
  opacity: 0.42 !important;
  transform: none !important;
  box-shadow: none !important;
  cursor: not-allowed !important;
}

.slr-primary-button button:hover:not(:disabled),
.slr-secondary-button button:hover:not(:disabled),
.slr-export-link:hover {
  transform: translateY(-1px);
}

#structlitrag-search-selection .wrap,
#structlitrag-basket-selection .wrap,
#structlitrag-review-dimensions .wrap {
  border: 0 !important;
  background: transparent !important;
  box-shadow: none !important;
  padding: 0 !important;
}

/* Selection is communicated by the highlighted label. Hide Gradio's second,
   redundant radio/checkbox glyph while retaining the native input for
   keyboard and screen-reader interaction. */
#structlitrag-search-selection label input,
#structlitrag-basket-selection label input,
#structlitrag-review-dimensions label input,
#structlitrag-result-view label input {
  position: absolute !important;
  width: 1px !important;
  height: 1px !important;
  margin: -1px !important;
  opacity: 0 !important;
  overflow: hidden !important;
  clip-path: inset(50%) !important;
}

#structlitrag-search-selection label svg,
#structlitrag-basket-selection label svg,
#structlitrag-review-dimensions label svg,
#structlitrag-result-view label svg,
#structlitrag-search-selection label > span:has(svg),
#structlitrag-basket-selection label > span:has(svg),
#structlitrag-review-dimensions label > span:has(svg),
#structlitrag-result-view label > span:has(svg) {
  display: none !important;
}

#structlitrag-search-selection label,
#structlitrag-basket-selection label,
#structlitrag-review-dimensions label,
#structlitrag-result-view label {
  gap: 0 !important;
}

#structlitrag-search-selection label:has(input:checked),
#structlitrag-basket-selection label:has(input:checked),
#structlitrag-review-dimensions label:has(input:checked),
#structlitrag-result-view label:has(input:checked) {
  border-color: #4f8ef7 !important;
  color: var(--slr-text) !important;
  background: color-mix(in srgb, #4f8ef7 16%, var(--slr-control)) !important;
  box-shadow: 0 5px 16px rgba(79, 142, 247, 0.13) !important;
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
  min-height: min(58vh, 560px);
  flex-direction: column;
  gap: 18px;
  color: var(--slr-muted);
  background: transparent;
}

.slr-loader {
  width: 48px;
  height: 48px;
  border: 4px solid color-mix(in srgb, var(--slr-border-strong) 72%, transparent);
  border-top-color: #4f8ef7;
  border-right-color: #20bdd1;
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
  gap: 6px !important;
  padding: 0 !important;
  border: 0 !important;
  border-radius: 0 !important;
  background: transparent !important;
  box-shadow: none !important;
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

.slr-result-note {
  margin: 0 0 14px;
  padding: 10px 14px;
  border: 1px solid color-mix(in srgb, #4f8ef7 34%, var(--slr-border));
  border-radius: 14px;
  color: var(--slr-muted);
  background: color-mix(in srgb, #4f8ef7 8%, var(--slr-surface-soft));
  font-size: 0.88rem;
}

.slr-matrix-wrap {
  width: 100%;
  max-width: 100%;
  overflow-x: auto;
  border: 1px solid var(--slr-border);
  border-radius: 18px;
  background: transparent;
  box-shadow: none;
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
  background: color-mix(in srgb, var(--slr-surface-solid) 76%, transparent);
  backdrop-filter: blur(12px);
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



/* Flatten late-mounted Gradio canvases. These wrappers appear only after
   search results or Pane 3 content is rendered and otherwise expose the
   framework's square gray background. Keep the real controls and our HTML
   cards visible while making their generated component shells transparent. */
.slr-topbar :is(.block, .form, .panel, .container, [class*="block"], [class*="panel"]),
.slr-search-results :is(.block, .form, .panel, .container, [class*="block"], [class*="panel"]),
.slr-result-content :is(.block, .form, .panel, .container, [class*="block"], [class*="panel"]),
.slr-result-actions :is(.block, .form, .panel, .container, [class*="block"], [class*="panel"]),
.slr-primary-button:is(.block, .form, .panel, .container),
.slr-secondary-button:is(.block, .form, .panel, .container),
#structlitrag-locale,
#structlitrag-appearance,
#structlitrag-search-selection,
#structlitrag-basket-selection,
#structlitrag-review-dimensions,
#structlitrag-result-view {
  --block-background-fill: transparent !important;
  --panel-background-fill: transparent !important;
  --background-fill-secondary: transparent !important;
  border: 0 !important;
  background: transparent !important;
  background-color: transparent !important;
  box-shadow: none !important;
}

.slr-search-results,
.slr-result-content,
.slr-result-actions {
  padding: 0 !important;
}

/* Action rows and dropdowns are layout-only. Their generated Gradio canvases
   blend into the pane; only the input, pill, or download link is visible. */
.slr-result-actions,
.slr-result-actions > div,
.slr-result-actions .block,
.slr-result-actions .form,
.slr-result-actions .panel,
.slr-result-actions .wrap,
.slr-search-row,
.slr-search-row > div,
.slr-search-row .block,
.slr-search-row .form,
.slr-search-row .panel,
.slr-search-row .wrap {
  border: 0 !important;
  background: transparent !important;
  background-color: transparent !important;
  box-shadow: none !important;
}



/* Runtime corrections for Gradio 6.x. The component ID can be placed
   directly on the button or on a one-element wrapper, depending on the
   mounted component version. Style both without allowing layout-only rules
   to erase the interactive surface. */
#structlitrag-search,
#structlitrag-search:is(button),
#structlitrag-search > button,
#structlitrag-search button,
button#structlitrag-search,
.slr-search-button:is(button),
.slr-search-button > button,
.slr-search-button button {
  flex: 0 0 clamp(132px, 18vw, 230px) !important;
  width: clamp(132px, 18vw, 230px) !important;
  min-width: clamp(132px, 18vw, 230px) !important;
  max-width: 230px !important;
  min-height: 46px !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  visibility: visible !important;
  opacity: 1 !important;
  margin: 0 !important;
  padding: 0 22px !important;
  border: 0 !important;
  border-radius: var(--slr-radius-button) !important;
  color: #ffffff !important;
  -webkit-text-fill-color: #ffffff !important;
  background: var(--slr-gradient) !important;
  background-color: #4f8ef7 !important;
  font-weight: 700 !important;
  box-shadow: 0 10px 24px rgba(79, 142, 247, 0.20) !important;
}

#structlitrag-search :is(span, p),
.slr-search-button :is(span, p) {
  color: #ffffff !important;
  -webkit-text-fill-color: #ffffff !important;
  background: transparent !important;
}

/* Only the rounded inner option track is visible. Gradio's outer radio,
   row, fieldset and component shells remain fully transparent. */
.slr-topbar-controls,
.slr-topbar-controls > div,
.slr-topbar-controls > div > div,
#structlitrag-locale,
#structlitrag-locale > div,
#structlitrag-locale fieldset,
#structlitrag-appearance,
#structlitrag-appearance > div,
#structlitrag-appearance fieldset {
  --block-background-fill: transparent !important;
  --panel-background-fill: transparent !important;
  --background-fill-secondary: transparent !important;
  border: 0 !important;
  border-radius: 0 !important;
  background: transparent !important;
  background-color: transparent !important;
  box-shadow: none !important;
  filter: none !important;
  backdrop-filter: none !important;
}

.slr-switch .wrap {
  filter: none !important;
  backdrop-filter: none !important;
}

/* These three panels are mounted only after generation. Recursively remove
   Gradio's Markdown/HTML/table canvases so the pane remains the sole large
   surface. The matrix keeps borders for structure, not gray cell fills. */
.slr-result-panel,
.slr-result-panel * {
  background: transparent !important;
  background-color: transparent !important;
}

#structlitrag-matrix-panel,
#structlitrag-matrix-panel *,
#structlitrag-related-work-panel,
#structlitrag-related-work-panel *,
#structlitrag-references-panel,
#structlitrag-references-panel * {
  --block-background-fill: transparent !important;
  --panel-background-fill: transparent !important;
  --background-fill-secondary: transparent !important;
  box-shadow: none !important;
}

#structlitrag-matrix-panel,
#structlitrag-matrix-panel > div,
#structlitrag-matrix,
#structlitrag-matrix > div,
#structlitrag-related-work-panel,
#structlitrag-related-work-panel > div,
#structlitrag-related-work,
#structlitrag-related-work > div,
#structlitrag-related-work .prose,
#structlitrag-related-work .markdown,
#structlitrag-related-work [data-testid],
#structlitrag-references-panel,
#structlitrag-references-panel > div,
#structlitrag-references,
#structlitrag-references > div,
#structlitrag-references .prose,
#structlitrag-references .markdown,
#structlitrag-references [data-testid] {
  border-color: transparent !important;
  color: var(--slr-text) !important;
  background: transparent !important;
  background-color: transparent !important;
}

#structlitrag-related-work :is(p, li, h1, h2, h3, h4, strong, em, a, code),
#structlitrag-references :is(p, li, h1, h2, h3, h4, strong, em, a, code) {
  color: var(--slr-text) !important;
  background: transparent !important;
  background-color: transparent !important;
}

.slr-matrix-wrap,
.slr-matrix,
.slr-matrix thead,
.slr-matrix tbody,
.slr-matrix tr,
.slr-matrix th,
.slr-matrix td {
  background: transparent !important;
  background-color: transparent !important;
  backdrop-filter: none !important;
  box-shadow: none !important;
}

@media (max-width: 760px) {
  .gradio-container {
    padding: 0 8px 12px !important;
  }

  .slr-topbar {
    min-height: 58px;
    padding-inline: 0 !important;
  }

  .slr-wordmark {
    min-height: 36px;
    padding-inline: 2px;
    font-size: 1.02rem;
  }

  .slr-switch .wrap {
    grid-template-columns: repeat(2, 36px) !important;
    grid-template-rows: 30px !important;
    width: 78px !important;
    min-width: 78px !important;
    height: 36px !important;
    min-height: 36px !important;
  }

  .slr-switch .wrap::before {
    width: 36px;
    height: 30px;
  }

  .slr-switch label {
    width: 36px !important;
    min-width: 36px !important;
    height: 30px !important;
    min-height: 30px !important;
  }

  .slr-switch .wrap:has(label:nth-of-type(2) input:checked)::before {
    transform: translateX(36px);
  }

  .slr-pane {
    min-height: calc(100dvh - 76px);
    padding: 18px !important;
    border-radius: 22px !important;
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
        variables = {
            "--slr-page": "#f8fbff",
            "--slr-page-accent": "#edf4ff",
            "--slr-surface": "rgba(255, 255, 255, 0.88)",
            "--slr-surface-solid": "#ffffff",
            "--slr-surface-soft": "rgba(247, 250, 255, 0.86)",
            "--slr-control": "#fbfdff",
            "--slr-control-track": "#edf3fb",
            "--slr-text": "#152033",
            "--slr-brand": "#4f63e8",
            "--slr-muted": "#647188",
            "--slr-border": "#dce6f2",
            "--slr-border-strong": "#c8d6e7",
            "--slr-danger-soft": "#fff1f2",
            "--slr-danger-border": "#fecdd3",
            "--slr-shadow": "0 22px 70px rgba(31, 44, 70, 0.11)",
            "--body-background-fill": "#f7f9fc",
            "--background-fill-primary": "#ffffff",
            "--background-fill-secondary": "#f7f9fc",
            "--block-background-fill": "transparent",
            "--block-border-color": "#e2e8f0",
            "--block-label-background-fill": "transparent",
            "--block-label-text-color": "#344054",
            "--body-text-color": "#172033",
            "--body-text-color-subdued": "#667085",
            "--input-background-fill": "#ffffff",
            "--input-border-color": "#cbd5e1",
            "--input-placeholder-color": "#98a2b3",
            "--button-secondary-background-fill": "#ffffff",
            "--button-secondary-text-color": "#172033",
            "--button-secondary-border-color": "#cbd5e1",
            "--checkbox-label-background-fill": "#ffffff",
            "--checkbox-label-background-fill-selected": "#eef4ff",
            "--checkbox-label-border-color": "#d8e0eb",
            "--checkbox-label-border-color-selected": "#4f8ef7",
            "--panel-background-fill": "transparent",
        }
        scheme = "light"
    else:
        variables = {
            "--slr-page": "#070c16",
            "--slr-page-accent": "#0b1a29",
            "--slr-surface": "rgba(18, 25, 40, 0.94)",
            "--slr-surface-solid": "#121928",
            "--slr-surface-soft": "#182235",
            "--slr-control": "#0f1726",
            "--slr-control-track": "#1c293d",
            "--slr-text": "#f6f8fc",
            "--slr-brand": "#a9b8ff",
            "--slr-muted": "#a8b3c7",
            "--slr-border": "#2b3850",
            "--slr-border-strong": "#3a4860",
            "--slr-danger-soft": "#311b24",
            "--slr-danger-border": "#6f3346",
            "--slr-shadow": "0 24px 76px rgba(0, 0, 0, 0.36)",
            "--body-background-fill": "#070c16",
            "--background-fill-primary": "#121928",
            "--background-fill-secondary": "#182235",
            "--block-background-fill": "transparent",
            "--block-border-color": "#2b3850",
            "--block-label-background-fill": "transparent",
            "--block-label-text-color": "#d9e1ee",
            "--body-text-color": "#f6f8fc",
            "--body-text-color-subdued": "#a8b3c7",
            "--input-background-fill": "#0f1726",
            "--input-border-color": "#3a4860",
            "--input-placeholder-color": "#7f8ba0",
            "--button-secondary-background-fill": "#121928",
            "--button-secondary-text-color": "#f6f8fc",
            "--button-secondary-border-color": "#3a4860",
            "--checkbox-label-background-fill": "#121928",
            "--checkbox-label-background-fill-selected": "#1e3153",
            "--checkbox-label-border-color": "#3a4860",
            "--checkbox-label-border-color-selected": "#4f8ef7",
            "--panel-background-fill": "transparent",
        }
        scheme = "dark"

    declarations = ";".join(f"{name}:{value} !important" for name, value in variables.items())
    return (
        '<style id="structlitrag-appearance">'
        f":root, html, body, .gradio-container, .gradio-container.dark {{{declarations};"
        f"color-scheme:{scheme} !important;}}"
        "</style>"
    )


__all__ = ["BASE_CSS", "appearance_style"]
