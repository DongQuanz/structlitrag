"""Typed, UI-neutral progress events for analysis services."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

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


class ProgressCallback(Protocol):
    """Callable protocol shared by CLI, UI, and evaluation adapters."""

    def __call__(self, event: ProgressEvent) -> None: ...


__all__ = [
    "ProgressCallback",
    "ProgressEvent",
    "ProgressStage",
    "ProgressState",
]
