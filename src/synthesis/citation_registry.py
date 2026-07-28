"""Deterministic citation identities keyed by canonical paper ID."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Mapping


def _non_empty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _author_token(authors: Any) -> str:
    if isinstance(authors, (list, tuple)):
        first_author = str(authors[0]).strip() if authors else ""
    else:
        author_text = str(authors).strip() if authors is not None else ""
        first_author = re.split(r";|\band\b", author_text, maxsplit=1)[0].strip()
        if "," in first_author:
            first_author = first_author.split(",", 1)[0].strip()
    token = first_author.split()[-1] if first_author else "Unknown"
    ascii_token = unicodedata.normalize("NFKD", token).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Za-z0-9]", "", ascii_token) or "Unknown"


def _year_token(year: Any) -> str:
    match = re.search(r"\d{4}", str(year)) if year is not None else None
    return match.group(0) if match else "nd"


def _suffix(index: int) -> str:
    """Return a, b, ..., z, aa, ab for a zero-based collision index."""
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("collision index must be a non-negative integer")
    value = index
    result = ""
    while True:
        value, remainder = divmod(value, 26)
        result = chr(ord("a") + remainder) + result
        if value == 0:
            return result
        value -= 1


@dataclass(frozen=True)
class CitationRegistryEntry:
    """Separate paper identity, grounding key, and future render number."""

    paper_id: str
    grounding_key: str
    render_number: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "paper_id", _non_empty_string(self.paper_id, "paper_id"))
        grounding_key = _non_empty_string(self.grounding_key, "grounding_key")
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", grounding_key) is None:
            raise ValueError("grounding_key must contain only ASCII letters and digits")
        object.__setattr__(self, "grounding_key", grounding_key)
        if (
            isinstance(self.render_number, bool)
            or not isinstance(self.render_number, int)
            or self.render_number < 1
        ):
            raise ValueError("render_number must be a positive integer")

    @property
    def citation(self) -> str:
        return f"[{self.grounding_key}]"

    def to_dict(self) -> dict[str, str | int]:
        return {
            "paper_id": self.paper_id,
            "grounding_key": self.grounding_key,
            "render_number": self.render_number,
        }


@dataclass(frozen=True)
class CitationRegistry:
    """A sorted one-key-to-one-paper registry."""

    entries: tuple[CitationRegistryEntry, ...]

    def __post_init__(self) -> None:
        paper_ids = [entry.paper_id for entry in self.entries]
        grounding_keys = [entry.grounding_key for entry in self.entries]
        render_numbers = [entry.render_number for entry in self.entries]
        if paper_ids != sorted(paper_ids):
            raise ValueError("citation registry entries must be sorted by paper_id")
        if len(paper_ids) != len(set(paper_ids)):
            raise ValueError("citation registry contains duplicate paper_id values")
        if len(grounding_keys) != len(set(grounding_keys)):
            raise ValueError("one grounding key may map to only one paper")
        if render_numbers != list(range(1, len(self.entries) + 1)):
            raise ValueError("citation render numbers must be consecutive and one-based")

    @classmethod
    def from_paper_summaries(
        cls,
        paper_summaries: Mapping[str, Mapping[str, Any]],
    ) -> CitationRegistry:
        sorted_papers: list[tuple[str, Mapping[str, Any], str]] = []
        for paper_id_value, info in paper_summaries.items():
            paper_id = _non_empty_string(paper_id_value, "paper_id")
            if not isinstance(info, Mapping):
                raise ValueError(f"paper_summaries[{paper_id!r}] must be an object")
            embedded_id = info.get("paper_id")
            if embedded_id is not None and embedded_id != paper_id:
                raise ValueError(f"embedded paper_id does not match registry key {paper_id!r}")
            base_key = f"{_author_token(info.get('authors'))}{_year_token(info.get('year'))}"
            sorted_papers.append((paper_id, info, base_key))
        sorted_papers.sort(key=lambda item: item[0])

        collision_counts: dict[str, int] = {}
        for _, _, base_key in sorted_papers:
            collision_counts[base_key] = collision_counts.get(base_key, 0) + 1
        collision_indexes: dict[str, int] = {}
        entries: list[CitationRegistryEntry] = []
        for render_number, (paper_id, _, base_key) in enumerate(sorted_papers, start=1):
            grounding_key = base_key
            if collision_counts[base_key] > 1:
                collision_index = collision_indexes.get(base_key, 0)
                grounding_key += _suffix(collision_index)
                collision_indexes[base_key] = collision_index + 1
            entries.append(
                CitationRegistryEntry(
                    paper_id=paper_id,
                    grounding_key=grounding_key,
                    render_number=render_number,
                )
            )
        return cls(tuple(entries))

    def entry_for(self, paper_id: str) -> CitationRegistryEntry:
        for entry in self.entries:
            if entry.paper_id == paper_id:
                return entry
        raise KeyError(f"paper_id is not registered: {paper_id}")

    def citation_for(self, paper_id: str) -> str:
        return self.entry_for(paper_id).citation

    def allowed_citations(self, paper_ids: set[str] | None = None) -> set[str]:
        if paper_ids is None:
            return {entry.citation for entry in self.entries}
        return {self.entry_for(paper_id).citation for paper_id in paper_ids}

    def to_list(self) -> list[dict[str, str | int]]:
        return [entry.to_dict() for entry in self.entries]
