from __future__ import annotations

from collections import OrderedDict

import pytest

from src.synthesis.citation_registry import CitationRegistry


def _colliding_summaries(reverse: bool = False):
    items = [
        (
            "paper-b",
            {
                "paper_id": "paper-b",
                "authors": ["Jane Smith"],
                "year": 2020,
                "title": "Later canonical ID",
            },
        ),
        (
            "paper-a",
            {
                "paper_id": "paper-a",
                "authors": "Smith, John",
                "year": "2020-03-01",
                "title": "Earlier canonical ID",
            },
        ),
    ]
    if reverse:
        items.reverse()
    return OrderedDict(items)


def test_same_author_year_collisions_are_stable_and_unambiguous() -> None:
    first = CitationRegistry.from_paper_summaries(_colliding_summaries())
    second = CitationRegistry.from_paper_summaries(_colliding_summaries(reverse=True))

    assert first.to_list() == second.to_list()
    assert first.to_list() == [
        {
            "paper_id": "paper-a",
            "grounding_key": "Smith2020a",
            "render_number": 1,
        },
        {
            "paper_id": "paper-b",
            "grounding_key": "Smith2020b",
            "render_number": 2,
        },
    ]
    assert first.citation_for("paper-a") == "[Smith2020a]"
    assert first.citation_for("paper-b") == "[Smith2020b]"
    assert len(first.allowed_citations()) == 2


def test_no_collision_preserves_existing_author_year_behavior() -> None:
    registry = CitationRegistry.from_paper_summaries(
        {
            "paper-a": {"authors": "Jane Smith", "year": 2020},
            "paper-b": {"authors": "Kai Lee", "year": 2021},
        }
    )

    assert registry.citation_for("paper-a") == "[Smith2020]"
    assert registry.citation_for("paper-b") == "[Lee2021]"


def test_paper_id_grounding_key_and_render_number_remain_separate() -> None:
    registry = CitationRegistry.from_paper_summaries(_colliding_summaries())
    entry = registry.entry_for("paper-a")

    assert entry.paper_id == "paper-a"
    assert entry.grounding_key == "Smith2020a"
    assert entry.render_number == 1
    assert entry.citation == "[Smith2020a]"


def test_embedded_paper_id_must_match_the_canonical_registry_key() -> None:
    with pytest.raises(ValueError, match="embedded paper_id"):
        CitationRegistry.from_paper_summaries(
            {"paper-a": {"paper_id": "paper-b", "authors": "Smith", "year": 2020}}
        )
