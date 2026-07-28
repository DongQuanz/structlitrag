"""Typed, UI-neutral progress events for analysis services."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal, Protocol

ProgressStage = Literal["retrieval", "extraction", "synthesis", "persistence"]
ProgressState = Literal["started", "completed", "failed"]


@dataclass(frozen=True, slots=True)
class ProgressEvent:
    """One deterministic analysis lifecycle transition."""

    sequence: int
    stage: ProgressStage
    state: ProgressState
    dimension: str
    dimension_index: int = 1
    total_dimensions: int = 1
    item_count: int | None = None
    logical_run_key: str | None = None
    diagnostics: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        try:
            detached = json.loads(json.dumps(self.diagnostics, ensure_ascii=False, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise TypeError("diagnostics must contain only JSON-safe values") from exc
        if not isinstance(detached, list) or not all(isinstance(item, dict) for item in detached):
            raise TypeError("diagnostics must be a sequence of JSON objects")
        object.__setattr__(self, "diagnostics", tuple(detached))


class ProgressCallback(Protocol):
    """Callable protocol shared by CLI, UI, and evaluation adapters."""

    def __call__(self, event: ProgressEvent) -> None: ...


__all__ = [
    "ProgressCallback",
    "ProgressEvent",
    "ProgressStage",
    "ProgressState",
]
