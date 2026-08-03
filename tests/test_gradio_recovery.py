from __future__ import annotations

from typing import Any

from app.components.gradio_papers import (
    Pane1Services,
    retry_arxiv_search,
    submit_arxiv_search,
    switch_paper_source,
)
from app.components.gradio_result import Pane3Services, generate_result
from app.gradio_app import passive_appearance_transition, passive_locale_transition
from app.gradio_state import new_gradio_state, reset_guided_review
from app.search_runtime import Pane1RuntimeRegistry
from src.application.discovery import LiteratureSearchRequest, search_literature
from tests.test_gradio_generation import _generation_services, _paper_services


def test_failed_search_retries_only_after_explicit_action_and_at_most_once_per_intent() -> None:
    calls = {"search": 0}

    def flaky(request: LiteratureSearchRequest) -> Any:
        calls["search"] += 1
        if calls["search"] == 1:
            raise RuntimeError("PRIVATE provider payload")
        return search_literature(
            request,
            search_backend=lambda *_args: (
                {
                    "paper_id": "2401.00001v1",
                    "title": "Recovery Paper",
                    "authors": ["Fixture Author"],
                    "year": 2024,
                    "abstract": "Sanitized fixture abstract.",
                    "categories": ["cs.IR"],
                    "source_url": "https://arxiv.org/abs/2401.00001v1",
                    "pdf_url": "https://arxiv.org/pdf/2401.00001v1.pdf",
                },
            ),
        )

    services = Pane1Services(Pane1RuntimeRegistry(), flaky)
    state = switch_paper_source("arxiv", False, new_gradio_state(), services)["state"]
    failed = submit_arxiv_search("recovery topic", state, services)
    assert failed["state"]["search_summaries"][-1]["status"] == "failed"
    assert failed["retry_visible"] is True

    passive_locale_transition("vi", failed["state"], services)
    passive_appearance_transition("dark", failed["state"], services)
    assert calls == {"search": 1}

    recovered = retry_arxiv_search(failed["state"], services)
    replayed = retry_arxiv_search(failed["state"], services)
    assert recovered["state"]["search_summaries"][-1]["status"] == "success"
    assert replayed["state"] == recovered["state"]
    assert calls == {"search": 2}


def test_failed_generation_retries_only_after_explicit_generate_action(tmp_path: object) -> None:
    papers, state = _paper_services("fixed_local")
    accepted, accepted_calls = _generation_services(tmp_path)  # type: ignore[arg-type]
    calls = {"generate": 0}

    def flaky(*args: Any) -> Any:
        calls["generate"] += 1
        if calls["generate"] == 1:
            raise RuntimeError("PRIVATE C:\\secret\\trace")
        return accepted.generate(*args)

    services = Pane3Services(accepted.runtime, flaky)
    failed = generate_result(state, papers, services)
    assert failed["has_result"] is False
    assert failed["generate_label"] == "Retry review generation"

    localized = passive_locale_transition("vi", failed["state"], papers, services)
    passive_appearance_transition("dark", failed["state"], papers, services)
    assert localized["result_view"]["generate_label"] == "Thử tạo lại bản tổng quan"
    assert localized["result_view"]["state"]["result_status"] == "generation_failed"
    assert calls == {"generate": 1}
    assert accepted_calls == {"generate": 0}

    recovered = generate_result(failed["state"], papers, services)
    assert recovered["has_result"] is True
    assert calls == {"generate": 2}
    assert accepted_calls == {"generate": 1}


def test_start_another_review_clears_guided_authority_without_clearing_runtime_or_artifacts(
    tmp_path: object,
) -> None:
    papers, state = _paper_services("fixed_local")
    results, _calls = _generation_services(tmp_path)  # type: ignore[arg-type]
    generated = generate_result(state, papers, results)
    paper_inventory = dict(papers.runtime.inventory())
    result_inventory = dict(results.runtime.inventory())

    reset = reset_guided_review(generated["state"])

    assert reset["locale"] == generated["state"]["locale"]
    assert reset["appearance"] == generated["state"]["appearance"]
    assert reset["active_pane"] == "papers"
    assert reset["search_summaries"] == []
    assert reset["basket_identities"] == []
    assert reset["review_configuration"]["topic"] == ""
    assert reset["result_reference"] is None
    assert reset["result_status"] == "empty"
    assert dict(papers.runtime.inventory()) == paper_inventory
    assert dict(results.runtime.inventory()) == result_inventory
