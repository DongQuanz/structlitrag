from __future__ import annotations

import json

import pytest

from app.components.gradio_papers import (
    Pane1Services,
    add_discovery_papers,
    move_selected_paper,
    pane1_view,
    remove_selected_paper,
    switch_paper_source,
)
from app.gradio_app import passive_navigation_transition
from app.gradio_state import (
    MAX_SELECTED_PAPERS,
    SourceSwitchConfirmationRequired,
    add_basket_identity,
    basket_ready,
    move_basket_identity,
    new_gradio_state,
    remove_basket_identity,
    set_source_mode,
    validate_gradio_state,
)
from app.search_runtime import Pane1RuntimeRegistry
from src.application.fixed_corpus_selection import (
    FIXED_CORPUS_CATALOG_SCHEMA_VERSION,
    FixedCorpusCatalog,
    FixedCorpusCatalogPaper,
)
from src.application.models import IDENTITY_VERSION, identity_digest


def _catalog(count: int = 3) -> FixedCorpusCatalog:
    papers = tuple(
        FixedCorpusCatalogPaper(
            paper_id=f"fixed-paper-{index:02d}",
            source_version="fixture-v1",
            title=f"Fixed Paper {index}",
            authors=(f"Author {index}", "Second Author"),
            year=2020 + index,
            source="fixture",
            acquisition_url=f"https://example.org/papers/{index}",
            license_when_known="CC-BY-4.0",
            rights_status="fixture-only",
        )
        for index in range(1, count + 1)
    )
    fields = {
        "identity_type": "fixed_corpus_catalog",
        "identity_version": IDENTITY_VERSION,
        "schema_version": FIXED_CORPUS_CATALOG_SCHEMA_VERSION,
        "source_corpus_id": "c" * 64,
        "papers": [paper.to_dict() for paper in papers],
    }
    return FixedCorpusCatalog(
        schema_version=FIXED_CORPUS_CATALOG_SCHEMA_VERSION,
        catalog_id=identity_digest(fields),
        source_corpus_id="c" * 64,
        papers=papers,
    )


def _services(catalog: FixedCorpusCatalog | None = None) -> Pane1Services:
    runtime = Pane1RuntimeRegistry()
    catalog_id = runtime.register_fixed_catalog(catalog) if catalog is not None else None

    def forbidden_search(_request: object) -> object:
        raise AssertionError("fixed-corpus journey attempted search")

    return Pane1Services(runtime, forbidden_search, catalog_id)


def test_basket_transitions_are_pure_bounded_ordered_and_invalidate_result() -> None:
    state = new_gradio_state()
    state["result_reference"] = {"result_id": "a" * 64, "request_id": "b" * 64}
    original = json.loads(json.dumps(state))

    first = add_basket_identity(
        state,
        source_mode="fixed_local",
        paper_id="paper-a",
        source_version="fixture-v1",
    )
    assert state == original
    assert first["result_reference"] is None
    duplicate = add_basket_identity(
        first,
        source_mode="fixed_local",
        paper_id="paper-a",
        source_version="fixture-v1",
    )
    assert duplicate == first
    second = add_basket_identity(
        duplicate,
        source_mode="fixed_local",
        paper_id="paper-b",
        source_version="fixture-v1",
    )
    assert basket_ready(second)
    moved = move_basket_identity(second, 1, -1)
    assert [item["paper_id"] for item in moved["basket_identities"]] == [
        "paper-b",
        "paper-a",
    ]
    removed = remove_basket_identity(moved, 0)
    assert [item["paper_id"] for item in removed["basket_identities"]] == ["paper-a"]
    assert not basket_ready(removed)
    validate_gradio_state(removed)

    full = new_gradio_state()
    for index in range(MAX_SELECTED_PAPERS):
        full = add_basket_identity(
            full,
            source_mode="fixed_local",
            paper_id=f"paper-{index}",
            source_version="fixture-v1",
        )
    with pytest.raises(ValueError, match="accepted maximum"):
        add_basket_identity(
            full,
            source_mode="fixed_local",
            paper_id="paper-overflow",
            source_version="fixture-v1",
        )


def test_source_switch_requires_explicit_clear_and_never_mixes_authority() -> None:
    state = add_basket_identity(
        new_gradio_state(),
        source_mode="fixed_local",
        paper_id="fixed-paper-01",
        source_version="fixture-v1",
    )
    with pytest.raises(SourceSwitchConfirmationRequired):
        set_source_mode(state, "arxiv")
    assert state["source_mode"] == "fixed_local"
    assert len(state["basket_identities"]) == 1

    unchanged = switch_paper_source("arxiv", False, state, _services(_catalog()))
    assert unchanged["state"]["source_mode"] == "fixed_local"
    assert unchanged["state"]["basket_identities"] == state["basket_identities"]
    switched = switch_paper_source("arxiv", True, state, _services(_catalog()))
    assert switched["state"]["source_mode"] == "arxiv"
    assert switched["state"]["basket_identities"] == []


def test_fixed_catalog_cards_and_basket_are_accessible_allowlisted_and_identity_free() -> None:
    services = _services(_catalog())
    view = pane1_view(new_gradio_state(), services)
    rendered = view["discovery_markdown"]
    assert '<article class="slr-paper-card" aria-label="Fixed Paper 1">' in rendered
    assert 'target="_blank" rel="noopener noreferrer"' in rendered
    assert "Fixed Paper 1" in rendered
    assert "Author 1" in rendered
    assert "2021" in rendered
    assert "fixed-paper-01" not in rendered
    assert "fixture-v1" not in rendered
    assert "c" * 64 not in rendered
    assert "rank" not in rendered.casefold()
    assert "data/" not in rendered

    keys = [value for _, value in view["discovery_choices"][:2]]
    selected = add_discovery_papers(keys, view["state"], services)
    assert len(selected["state"]["basket_identities"]) == 2
    assert "paper-count requirement is satisfied" in selected["basket_status"]
    assert "fixed-paper" not in selected["basket_markdown"]

    moved = move_selected_paper("1", -1, selected["state"], services)
    assert moved["state"]["basket_identities"][0]["paper_id"] == "fixed-paper-02"
    removed = remove_selected_paper("0", moved["state"], services)
    assert len(removed["state"]["basket_identities"]) == 1


def test_missing_fixed_runtime_fails_safely_without_exposing_configuration() -> None:
    view = pane1_view(new_gradio_state(), _services())
    assert "Retained paper metadata is no longer available" in view["status"]
    serialized = json.dumps(view, ensure_ascii=False)
    assert "manifest" not in serialized.casefold()
    assert "chunks.json" not in serialized.casefold()
    assert "traceback" not in serialized.casefold()


def test_at_least_two_papers_are_required_before_advancing() -> None:
    state = new_gradio_state()
    blocked = passive_navigation_transition(1, state, _services(_catalog()))
    assert blocked["state"]["active_pane"] == "papers"
    assert "Select at least two papers" in blocked["papers_view"]["status"]

    for paper_id in ("fixed-paper-01", "fixed-paper-02"):
        state = add_basket_identity(
            state,
            source_mode="fixed_local",
            paper_id=paper_id,
            source_version="fixture-v1",
        )
    advanced = passive_navigation_transition(1, state, _services(_catalog()))
    assert advanced["state"]["active_pane"] == "configuration"
