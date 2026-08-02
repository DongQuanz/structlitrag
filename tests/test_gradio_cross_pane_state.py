from __future__ import annotations

from copy import deepcopy

import pytest

from app.components.gradio_configuration import configuration_view, validate_review_configuration
from app.components.gradio_papers import Pane1Services, pane1_view
from app.gradio_app import (
    build_app,
    passive_appearance_transition,
    passive_locale_transition,
    passive_navigation_transition,
)
from app.gradio_state import (
    add_basket_identity,
    move_basket_identity,
    new_gradio_state,
    set_review_configuration,
)
from app.search_runtime import Pane1RuntimeRegistry
from src.application.fixed_corpus_selection import (
    FIXED_CORPUS_CATALOG_SCHEMA_VERSION,
    FixedCorpusCatalog,
    FixedCorpusCatalogPaper,
)
from src.application.models import IDENTITY_VERSION, identity_digest


def _services() -> Pane1Services:
    papers = tuple(
        FixedCorpusCatalogPaper(
            paper_id=f"paper-{index}",
            source_version="fixture-v1",
            title=f"Public Paper {index}",
            authors=(f"Author {index}",),
            year=2020 + index,
            source="fixture",
            acquisition_url=f"https://example.org/{index}",
            license_when_known="CC-BY-4.0",
            rights_status="fixture-only",
        )
        for index in (1, 2)
    )
    fields = {
        "identity_type": "fixed_corpus_catalog",
        "identity_version": IDENTITY_VERSION,
        "schema_version": FIXED_CORPUS_CATALOG_SCHEMA_VERSION,
        "source_corpus_id": "c" * 64,
        "papers": [paper.to_dict() for paper in papers],
    }
    catalog = FixedCorpusCatalog(
        schema_version=FIXED_CORPUS_CATALOG_SCHEMA_VERSION,
        catalog_id=identity_digest(fields),
        source_corpus_id="c" * 64,
        papers=papers,
    )
    runtime = Pane1RuntimeRegistry()
    catalog_id = runtime.register_fixed_catalog(catalog)
    return Pane1Services(runtime, lambda _request: pytest.fail("unexpected search"), catalog_id)


def _configured_state() -> dict[str, object]:
    state = new_gradio_state()
    for index in (1, 2):
        state = add_basket_identity(
            state,
            source_mode="fixed_local",
            paper_id=f"paper-{index}",
            source_version="fixture-v1",
        )
    return set_review_configuration(
        state,
        topic="Compare the selected papers",
        dimensions=["Problem", "Results"],
    )


def test_read_only_basket_summary_and_direct_cross_pane_navigation() -> None:
    services = _services()
    state = _configured_state()
    papers = pane1_view(state, services)
    configuration = configuration_view(
        state,
        basket_markdown=papers["basket_markdown"],
        basket_runtime_ready=papers["basket_runtime_ready"],
    )
    assert configuration["ready"] is True
    assert "Public Paper 1" in configuration["basket_markdown"]
    assert "paper-1" not in configuration["basket_markdown"]
    assert "fixture-v1" not in configuration["basket_markdown"]

    pane2 = passive_navigation_transition(1, state, services)
    assert pane2["state"]["active_pane"] == "configuration"
    pane3 = passive_navigation_transition(1, pane2["state"], services)
    assert pane3["state"]["active_pane"] == "review"
    returned = passive_navigation_transition(-1, pane2["state"], services)
    assert returned["state"]["active_pane"] == "papers"


def test_pane2_component_surface_contains_only_public_configuration_controls() -> None:
    demo = build_app(_configured_state(), paper_services=_services())
    components = demo.config["components"]
    by_id = {
        component.get("props", {}).get("elem_id"): component
        for component in components
        if component.get("props", {}).get("elem_id")
    }
    assert by_id["structlitrag-review-topic"]["type"] == "textbox"
    assert by_id["structlitrag-review-dimensions"]["type"] == "checkboxgroup"
    assert by_id["structlitrag-configuration-basket"]["type"] == "markdown"
    assert by_id["structlitrag-return-to-papers"]["type"] == "button"
    labels = " ".join(
        str(component.get("props", {}).get("label", "")) for component in components
    ).casefold()
    for hidden in (
        "provider",
        "model",
        "top-k",
        "chunk",
        "embedding",
        "retrieval",
        "index",
        "prompt",
        "backend",
    ):
        assert hidden not in labels


def test_invalid_configuration_blocks_progression_with_actionable_localized_state() -> None:
    services = _services()
    state = set_review_configuration(_configured_state(), topic="", dimensions=[])
    state["active_pane"] = "configuration"
    english = passive_navigation_transition(1, state, services)
    assert english["state"]["active_pane"] == "configuration"
    assert english["next_interactive"] is False
    assert english["configuration_view"]["status"] == (
        "Enter the main review topic or research question."
    )

    vietnamese = passive_locale_transition("vi", english["state"], services)
    assert vietnamese["configuration_view"]["status"] == (
        "Hãy nhập chủ đề chính hoặc câu hỏi nghiên cứu."
    )


def test_locale_theme_navigation_preserve_configuration_and_result_reference() -> None:
    services = _services()
    state = _configured_state()
    state["result_reference"] = {"result_id": "a" * 64, "request_id": "b" * 64}
    original = deepcopy(state)
    localized = passive_locale_transition("vi", state, services)["state"]
    themed = passive_appearance_transition("dark", localized, services)["state"]
    pane2 = passive_navigation_transition(1, themed, services)["state"]
    pane3 = passive_navigation_transition(1, pane2, services)["state"]

    assert pane3["review_configuration"] == original["review_configuration"]
    assert pane3["basket_identities"] == original["basket_identities"]
    assert pane3["result_reference"] == original["result_reference"]
    assert pane3["locale"] == "vi"
    assert pane3["appearance"] == "dark"


def test_basket_reorder_changes_request_authority_and_invalidates_stale_result() -> None:
    state = _configured_state()
    state["result_reference"] = {"result_id": "a" * 64, "request_id": "b" * 64}
    before = validate_review_configuration(state).authority
    moved = move_basket_identity(state, 1, -1)
    after = validate_review_configuration(moved).authority
    assert before is not None and after is not None
    assert before.request_authority_id != after.request_authority_id
    assert moved["result_reference"] is None


def test_configuration_and_passive_cross_pane_work_perform_zero_operations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import discovery, index_service, orchestrator, review_generation
    from src.ingestion import pdf_downloader, pdf_parser
    from src.retrieval import retriever

    counts = {
        name: 0
        for name in ("search", "download", "parse", "index", "retrieve", "analyze", "generate")
    }

    def tripwire(name: str):
        def counted(*_args: object, **_kwargs: object) -> None:
            counts[name] += 1
            raise AssertionError(f"configuration invoked {name}")

        return counted

    monkeypatch.setattr(discovery, "search_literature", tripwire("search"))
    monkeypatch.setattr(pdf_downloader, "download_pdfs", tripwire("download"))
    monkeypatch.setattr(pdf_parser, "parse_pdf", tripwire("parse"))
    monkeypatch.setattr(index_service, "build_or_load_index", tripwire("index"))
    monkeypatch.setattr(retriever, "retrieve", tripwire("retrieve"))
    monkeypatch.setattr(orchestrator, "analyze", tripwire("analyze"))
    monkeypatch.setattr(review_generation, "generate_review", tripwire("generate"))

    services = _services()
    state = _configured_state()
    state = passive_locale_transition("vi", state, services)["state"]
    state = passive_appearance_transition("dark", state, services)["state"]
    state = passive_navigation_transition(1, state, services)["state"]
    build_app(state, paper_services=services)
    assert counts == {key: 0 for key in counts}


def test_missing_runtime_authority_blocks_request_without_recovery_work() -> None:
    state = _configured_state()
    missing = pane1_view(state, Pane1Services(Pane1RuntimeRegistry(), lambda _request: None))
    validation = validate_review_configuration(
        state,
        basket_runtime_ready=missing["basket_runtime_ready"],
    )
    assert not validation.valid
    assert validation.message_key == "configuration.validation.runtime"
