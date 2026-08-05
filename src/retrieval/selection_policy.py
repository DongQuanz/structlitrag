"""Deterministic paper-coverage selection shared by product and evaluation retrieval."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import TypeVar

PAPER_SELECTION_POLICY_VERSION = "coverage-first-then-ranked-fill-v1"

_Item = TypeVar("_Item")


def select_coverage_first(
    items: Sequence[_Item],
    *,
    top_k: int,
    max_items_per_paper: int,
    paper_id: Callable[[_Item], str],
    item_id: Callable[[_Item], str],
) -> tuple[_Item, ...]:
    """Select ranked items while maximizing distinct-paper coverage first."""

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if (
        isinstance(max_items_per_paper, bool)
        or not isinstance(max_items_per_paper, int)
        or max_items_per_paper < 1
    ):
        raise ValueError("max_items_per_paper must be a positive integer")

    selected: list[_Item] = []
    selected_item_ids: set[str] = set()
    per_paper: defaultdict[str, int] = defaultdict(int)

    for item in items:
        paper_key = paper_id(item)
        item_key = item_id(item)
        if not paper_key or not item_key or item_key in selected_item_ids:
            continue
        if per_paper[paper_key] != 0:
            continue
        selected.append(item)
        selected_item_ids.add(item_key)
        per_paper[paper_key] = 1
        if len(selected) >= top_k:
            return tuple(selected)

    for item in items:
        paper_key = paper_id(item)
        item_key = item_id(item)
        if not paper_key or not item_key or item_key in selected_item_ids:
            continue
        if per_paper[paper_key] >= max_items_per_paper:
            continue
        selected.append(item)
        selected_item_ids.add(item_key)
        per_paper[paper_key] += 1
        if len(selected) >= top_k:
            break

    return tuple(selected)


__all__ = ["PAPER_SELECTION_POLICY_VERSION", "select_coverage_first"]
