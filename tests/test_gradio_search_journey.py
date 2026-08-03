from __future__ import annotations

import json
from collections.abc import Mapping

import pytest

from app.components.gradio_papers import (
    Pane1Services,
    add_discovery_papers,
    pane1_view,
    submit_arxiv_search,
    switch_paper_source,
)
from app.gradio_app import (
    build_app,
    passive_appearance_transition,
    passive_locale_transition,
    passive_navigation_transition,
)
from app.gradio_state import new_gradio_state, validate_gradio_state
from app.search_runtime import Pane1RuntimeRegistry
from src.application.discovery import LiteratureSearchRequest, search_literature


def _paper(
    paper_id: str,
    *,
    title: str,
    year: int,
    categories: tuple[str, ...] = ("cs.IR", "cs.CL", "cs.AI", "cs.LG"),
) -> dict[str, object]:
    return {
        "paper_id": paper_id,
        "title": title,
        "authors": [f"{title} Author", "Second Author"],
        "year": year,
        "abstract": (f"Abstract for {title}. " * 80).strip(),
        "categories": list(categories),
        "source_url": f"https://arxiv.org/abs/{paper_id}",
        "pdf_url": f"https://arxiv.org/pdf/{paper_id}.pdf",
    }


def _services() -> tuple[Pane1Services, dict[str, int]]:
    rows: dict[str, tuple[Mapping[str, object], ...]] = {
        "first discovery topic": (
            _paper("2401.00001v1", title="First Paper", year=2024),
            _paper("2401.00002v2", title="Shared Paper", year=2023),
        ),
        "second discovery topic": (
            _paper("2401.00002v2", title="Shared Paper", year=2023),
            _paper("2401.00003v1", title="Third Paper", year=2022),
        ),
    }
    calls = {"search": 0}

    def service(request: LiteratureSearchRequest):
        calls["search"] += 1
        return search_literature(
            request,
            search_backend=lambda topic, _limit: rows.get(topic, ()),
        )

    return Pane1Services(Pane1RuntimeRegistry(), service), calls


def _arxiv_state(services: Pane1Services) -> dict[str, object]:
    return switch_paper_source("arxiv", False, new_gradio_state(), services)["state"]


def test_repeated_explicit_queries_accumulate_exact_cross_query_basket() -> None:
    services, calls = _services()
    state = _arxiv_state(services)

    first = submit_arxiv_search("first discovery topic", state, services)
    assert calls == {"search": 1}
    assert " — " in first["discovery_choices"][0][0]
    assert "â€”" not in first["discovery_choices"][0][0]
    first_key = first["discovery_choices"][0][1]
    selected_first = add_discovery_papers([first_key], first["state"], services)
    assert [item["paper_id"] for item in selected_first["state"]["basket_identities"]] == [
        "2401.00001v1"
    ]

    second = submit_arxiv_search("second discovery topic", selected_first["state"], services)
    assert calls == {"search": 2}
    third_key = next(
        value for label, value in second["discovery_choices"] if "Third Paper" in label
    )
    accumulated = add_discovery_papers([third_key], second["state"], services)
    assert [item["paper_id"] for item in accumulated["state"]["basket_identities"]] == [
        "2401.00001v1",
        "2401.00003v1",
    ]
    assert len(accumulated["state"]["search_summaries"]) == 2
    assert "paper-count requirement is satisfied" in accumulated["basket_status"]
    assert "2401.00001v1" not in accumulated["basket_markdown"]
    assert "2401.00003v1" not in accumulated["basket_markdown"]
    validate_gradio_state(accumulated["state"])


def test_cross_query_exact_versioned_duplicate_is_retained_only_once() -> None:
    services, calls = _services()
    first = submit_arxiv_search("first discovery topic", _arxiv_state(services), services)
    shared_first = next(
        value for label, value in first["discovery_choices"] if "Shared Paper" in label
    )
    selected = add_discovery_papers([shared_first], first["state"], services)
    second = submit_arxiv_search("second discovery topic", selected["state"], services)
    shared_second = next(
        value for label, value in second["discovery_choices"] if "Shared Paper" in label
    )
    duplicate = add_discovery_papers([shared_second], second["state"], services)

    assert calls == {"search": 2}
    assert duplicate["state"]["basket_identities"] == [
        {"paper_id": "2401.00002v2", "source_version": "v2"}
    ]


def test_duplicate_callback_delivery_executes_search_exactly_once() -> None:
    services, calls = _services()
    before = _arxiv_state(services)
    first = submit_arxiv_search("first discovery topic", before, services)
    replay = submit_arxiv_search("first discovery topic", before, services)
    assert calls == {"search": 1}
    assert replay["state"] == first["state"]
    assert services.runtime.inventory() == {
        "catalog_count": 0,
        "search_result_count": 1,
        "search_event_count": 1,
    }


def test_same_query_can_run_again_only_as_a_new_explicit_stateful_submission() -> None:
    services, calls = _services()
    before = _arxiv_state(services)
    first = submit_arxiv_search("first discovery topic", before, services)
    second = submit_arxiv_search("first discovery topic", first["state"], services)
    assert calls == {"search": 2}
    assert second["state"]["search_summaries"] == first["state"]["search_summaries"]
    assert services.runtime.inventory()["search_event_count"] == 2


def test_locale_theme_navigation_and_app_construction_preserve_authority_without_search() -> None:
    services, calls = _services()
    searched = submit_arxiv_search("first discovery topic", _arxiv_state(services), services)
    selected = add_discovery_papers(
        [value for _, value in searched["discovery_choices"]],
        searched["state"],
        services,
    )
    state = passive_locale_transition("vi", selected["state"], services)["state"]
    state = passive_appearance_transition("dark", state, services)["state"]
    state = passive_navigation_transition(1, state, services)["state"]
    demo = build_app(state, paper_services=services)

    assert calls == {"search": 1}
    assert state["locale"] == "vi"
    assert state["appearance"] == "dark"
    assert state["active_pane"] == "configuration"
    assert len(state["basket_identities"]) == 2
    assert len(demo.config["dependencies"]) == 17


def test_lost_runtime_authority_fails_safely_and_never_silently_researches() -> None:
    services, calls = _services()
    before = _arxiv_state(services)
    searched = submit_arxiv_search("first discovery topic", before, services)
    result_id = searched["state"]["search_summaries"][0]["search_id"]
    services.runtime.forget_search_result(result_id)

    passive = pane1_view(searched["state"], services)
    assert "Retained paper metadata is no longer available" in passive["status"]
    replay = submit_arxiv_search("first discovery topic", before, services)
    assert calls == {"search": 1}
    assert replay["state"]["search_summaries"][0]["status"] == "failed"
    serialized = json.dumps(replay, ensure_ascii=False)
    assert "traceback" not in serialized.casefold()
    assert "exception" not in serialized.casefold()


def test_search_cards_are_bounded_safe_and_hide_backend_authority() -> None:
    services, _calls = _services()
    view = submit_arxiv_search("first discovery topic", _arxiv_state(services), services)
    rendered = view["discovery_markdown"]
    assert '<article class="slr-paper-card"' in rendered
    assert 'href="https://arxiv.org/abs/2401.00001v1"' in rendered
    assert "cs.AI, cs.CL, cs.IR" in rendered
    assert "cs.LG" not in rendered
    assert "…" in rendered
    for hidden in (
        "metadata_id",
        "request_id",
        "result_id",
        "query_plan_id",
        "fused_score",
        "relevance_rank",
        "recent_rank",
        "pdf_url",
    ):
        assert hidden not in rendered


def test_pane1_actions_trigger_no_download_index_or_model_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.application import index_service, orchestrator, review_generation
    from src.ingestion import pdf_downloader, pdf_parser
    from src.retrieval import retriever

    counts = {name: 0 for name in ("download", "parse", "index", "retrieve", "analyze", "generate")}

    def tripwire(name: str):
        def counted(*_args: object, **_kwargs: object) -> None:
            counts[name] += 1
            raise AssertionError(f"Pane 1 invoked {name}")

        return counted

    monkeypatch.setattr(pdf_downloader, "download_pdfs", tripwire("download"))
    monkeypatch.setattr(pdf_parser, "parse_pdf", tripwire("parse"))
    monkeypatch.setattr(index_service, "build_or_load_index", tripwire("index"))
    monkeypatch.setattr(retriever, "retrieve", tripwire("retrieve"))
    monkeypatch.setattr(orchestrator, "analyze", tripwire("analyze"))
    monkeypatch.setattr(review_generation, "generate_review", tripwire("generate"))

    services, calls = _services()
    searched = submit_arxiv_search("first discovery topic", _arxiv_state(services), services)
    selected = add_discovery_papers(
        [searched["discovery_choices"][0][1]], searched["state"], services
    )
    pane1_view(selected["state"], services)
    passive_locale_transition("vi", selected["state"], services)
    passive_appearance_transition("dark", selected["state"], services)
    passive_navigation_transition(1, selected["state"], services)

    assert calls == {"search": 1}
    assert counts == {key: 0 for key in counts}
