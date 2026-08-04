"""Three-step visual progress indicator."""

from __future__ import annotations

import html

from app.ui.copy import text
from app.ui.state import STEP_IDS


def render_stepper(*, active_step: str, locale: str) -> str:
    if active_step not in STEP_IDS:
        raise ValueError("active step is invalid")
    active_index = STEP_IDS.index(active_step)
    items = []
    for index, step in enumerate(STEP_IDS):
        classes = ["slr-step"]
        marker = str(index + 1)
        if index < active_index:
            classes.append("slr-step-complete")
            marker = "✓"
        elif index == active_index:
            classes.append("slr-step-active")
        label = text(locale, f"step.{step}")
        items.append(
            f'<div class="{" ".join(classes)}">'
            f"{html.escape(marker)}&nbsp;&nbsp;{html.escape(label)}</div>"
        )
    return f'<nav class="slr-stepper" aria-label="Progress">{"".join(items)}</nav>'


__all__ = ["render_stepper"]
