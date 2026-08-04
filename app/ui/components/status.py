"""Safe status markup."""

from __future__ import annotations

import html


def status_html(message_text: str, *, kind: str = "neutral") -> str:
    if kind not in {"neutral", "success", "warning", "error"}:
        raise ValueError("status kind is invalid")
    suffix = "" if kind in {"neutral", "success"} else f" slr-status-{kind}"
    return (
        f'<div class="slr-status{suffix}" role="status">'
        f"{html.escape(message_text)}</div>"
    )


__all__ = ["status_html"]
