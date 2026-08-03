"""Offline Pane 3 generation, cache, projection, and dual-source regressions."""

from __future__ import annotations

import base64
import hashlib
import re
from pathlib import Path
from typing import Any

import pytest

from app.components.gradio_papers import Pane1Services
from app.components.gradio_result import (
    Pane3RuntimeRegistry,
    Pane3Services,
    generate_result,
    result_view,
)
from app.gradio_app import (
    passive_appearance_transition,
    passive_locale_transition,
    passive_navigation_transition,
)
from app.gradio_state import new_gradio_state, validate_gradio_state
from app.review_result import (
    BIBTEX_FILENAME,
    BIBTEX_MIME,
    LATEX_FILENAME,
    LATEX_MIME,
    REVIEW_MARKDOWN_FILENAME,
    REVIEW_MARKDOWN_MIME,
    build_public_review_result,
)
from app.search_runtime import Pane1RuntimeRegistry
from src.application.discovery import LiteratureSearchRequest, search_literature
from src.application.fixed_corpus_selection import (
    FIXED_CORPUS_CATALOG_SCHEMA_VERSION,
    FixedCorpusCatalog,
    FixedCorpusCatalogPaper,
)
from src.application.models import IDENTITY_VERSION, identity_digest
from tests.test_review_generation_service import PAPER_IDENTITIES, TOPIC, _harness, _request

EXPECTED_REVIEW_SHA256 = "15351a10f0a85493a57ff63ceef14ac3f96ce8c3d2762c9ee87ef29de701e718"
EXPECTED_BIBTEX_SHA256 = "fc77b0e0de1929c3dd415f73eb1782428031ee0f88dfca401ee25bccc1db0249"


def _fixed_catalog() -> FixedCorpusCatalog:
    papers = (
        FixedCorpusCatalogPaper(
            paper_id="1809.04281v3",
            source_version="v3",
            title="Synthetic Attention Study",
            authors=("A. Smith",),
            year=2018,
            source="synthetic-fixture",
            acquisition_url="https://arxiv.org/abs/1809.04281v3",
            license_when_known=None,
            rights_status="synthetic-test-fixture",
        ),
        FixedCorpusCatalogPaper(
            paper_id="2002.00741v1",
            source_version="v1",
            title="Synthetic Temporal Study",
            authors=("B. Lee",),
            year=2020,
            source="synthetic-fixture",
            acquisition_url="https://arxiv.org/abs/2002.00741v1",
            license_when_known=None,
            rights_status="synthetic-test-fixture",
        ),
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


def _paper_rows() -> tuple[dict[str, Any], ...]:
    return (
        {
            "paper_id": "1809.04281v3",
            "title": "Synthetic Attention Study",
            "authors": ["A. Smith"],
            "year": 2018,
            "abstract": "Synthetic attention evidence.",
            "categories": ["cs.CL"],
            "source_url": "https://arxiv.org/abs/1809.04281v3",
            "pdf_url": "https://arxiv.org/pdf/1809.04281v3.pdf",
        },
        {
            "paper_id": "2002.00741v1",
            "title": "Synthetic Temporal Study",
            "authors": ["B. Lee"],
            "year": 2020,
            "abstract": "Synthetic temporal evidence.",
            "categories": ["cs.CL"],
            "source_url": "https://arxiv.org/abs/2002.00741v1",
            "pdf_url": "https://arxiv.org/pdf/2002.00741v1.pdf",
        },
    )


def _paper_services(source_mode: str) -> tuple[Pane1Services, dict[str, Any]]:
    runtime = Pane1RuntimeRegistry()
    state = new_gradio_state()
    state.update(
        {
            "active_pane": "review",
            "source_mode": source_mode,
            "basket_identities": [
                {
                    "paper_id": paper.paper_id,
                    "source_version": paper.source_version,
                }
                for paper in PAPER_IDENTITIES
            ],
            "review_configuration": {"topic": TOPIC, "dimensions": ["Method"]},
        }
    )
    if source_mode == "fixed_local":
        catalog_id = runtime.register_fixed_catalog(_fixed_catalog())
        services = Pane1Services(
            runtime,
            lambda _request: pytest.fail("fixed path attempted discovery"),
            catalog_id,
        )
    else:
        request = LiteratureSearchRequest.create(topic="synthetic discovery", result_limit=10)
        result = search_literature(request, search_backend=lambda *_: _paper_rows())
        runtime.register_search_result(result)
        state["search_summaries"] = [
            {
                "search_id": result.result_id,
                "query": request.topic,
                "status": result.status.value,
                "result_count": len(result.papers),
            }
        ]
        services = Pane1Services(
            runtime,
            lambda _request: pytest.fail("result path attempted discovery"),
        )
    validate_gradio_state(state)
    return services, state


def _generation_services(
    tmp_path: Path,
    *,
    statuses: dict[str, str] | None = None,
) -> tuple[Pane3Services, dict[str, int]]:
    harness = _harness(tmp_path, statuses=statuses)
    calls = {"generate": 0}

    def generate(authority: Any, _papers: Pane1Services, progress: Any) -> Any:
        calls["generate"] += 1
        request = _request(authority.source_mode, dimensions=authority.dimensions)
        return harness.service.generate(
            request,
            client=object(),
            progress_callback=progress,
        )

    return Pane3Services(Pane3RuntimeRegistry(), generate), calls


def _downloads(view: dict[str, Any]) -> dict[tuple[str, str], bytes]:
    pattern = re.compile(r'download="([^"]+)" href="data:([^;]+);base64,([A-Za-z0-9+/=]+)"')
    return {
        (filename, mime): base64.b64decode(payload)
        for filename, mime, payload in pattern.findall(view["downloads_html"])
    }


@pytest.mark.parametrize("source_mode", ["fixed_local", "arxiv"])
def test_explicit_generation_uses_one_unified_call_and_same_export_path(
    tmp_path: Path,
    source_mode: str,
) -> None:
    papers, state = _paper_services(source_mode)
    services, calls = _generation_services(tmp_path / source_mode)
    visible_progress: list[str] = []

    view = generate_result(
        state,
        papers,
        services,
        progress_sink=visible_progress.append,
    )

    assert calls == {"generate": 1}
    assert view["has_result"] is True
    assert view["progress"].splitlines() == [
        "- Preparing papers",
        "- Preparing search index",
        "- Analyzing dimensions",
        "- Writing review",
    ]
    assert visible_progress == [line.removeprefix("- ") for line in view["progress"].splitlines()]
    assert view["warning_visible"] is False
    assert view["disclaimer"].count("human verification") == 1
    assert "Synthetic Attention Study" in view["selected_markdown"]
    assert "Synthetic Temporal Study" in view["selected_markdown"]
    assert "1809.04281v3" not in view["review_markdown"]
    assert "Smith2018" not in view["review_markdown"]

    retained = services.runtime.result(view["state"]["result_reference"]["result_id"])
    public = build_public_review_result(retained)
    downloads = _downloads(view)
    assert downloads == {
        (REVIEW_MARKDOWN_FILENAME, REVIEW_MARKDOWN_MIME): public.review_markdown_bytes,
        (BIBTEX_FILENAME, BIBTEX_MIME): public.bibtex_bytes,
        (LATEX_FILENAME, LATEX_MIME): public.latex_bytes,
    }
    assert hashlib.sha256(public.review_markdown_bytes).hexdigest() == EXPECTED_REVIEW_SHA256
    assert hashlib.sha256(public.bibtex_bytes).hexdigest() == EXPECTED_BIBTEX_SHA256


def test_quality_warning_is_conditional_and_rendered_exactly_once(tmp_path: Path) -> None:
    papers, state = _paper_services("fixed_local")
    services, calls = _generation_services(tmp_path, statuses={"Method": "partial"})

    view = generate_result(state, papers, services)

    assert calls == {"generate": 1}
    assert view["warning_visible"] is True
    assert view["warning"].count("Some selected dimensions were incomplete") == 1
    assert "Some selected dimensions were incomplete" not in view["review_markdown"]


def test_duplicate_delivery_replays_exact_cache_and_passive_actions_never_generate(
    tmp_path: Path,
) -> None:
    papers, state = _paper_services("fixed_local")
    services, calls = _generation_services(tmp_path)
    generated = generate_result(state, papers, services)
    replay = generate_result(state, papers, services)

    assert calls == {"generate": 1}
    assert replay["state"]["result_reference"] == generated["state"]["result_reference"]
    assert replay["review_markdown"] == generated["review_markdown"]
    assert result_view(generated["state"], services)["has_result"] is True
    localized = passive_locale_transition("vi", generated["state"], papers, services)
    themed = passive_appearance_transition("dark", localized["state"], papers, services)
    passive_navigation_transition(-1, themed["state"], papers, services)
    assert _downloads(localized["result_view"]) == _downloads(generated)
    assert "Tải bản tổng quan Markdown" in localized["result_view"]["downloads_html"]
    assert localized["state"]["result_status"] == "ready"
    assert themed["state"]["result_status"] == "ready"
    assert calls == {"generate": 1}


def test_lost_runtime_generation_and_projection_failures_are_localized_and_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    papers, state = _paper_services("fixed_local")
    services, calls = _generation_services(tmp_path)
    generated = generate_result(state, papers, services)
    result_id = generated["state"]["result_reference"]["result_id"]
    services.runtime.forget_result(result_id)

    lost = result_view(generated["state"], services)
    assert lost["state"]["result_reference"] is None
    assert lost["status"] == (
        "The saved review is no longer available in this session. Click Generate again."
    )
    assert calls == {"generate": 1}

    failing = Pane3Services(
        Pane3RuntimeRegistry(),
        lambda *_args: (_ for _ in ()).throw(RuntimeError("PRIVATE C:\\secret\\trace")),
    )
    failed = generate_result(state, papers, failing)
    assert failed["has_result"] is False
    assert "PRIVATE" not in failed["status"] and "secret" not in failed["status"]

    projected_services, _ = _generation_services(tmp_path / "projection")
    projected = generate_result(state, papers, projected_services)
    monkeypatch.setattr(
        "app.components.gradio_result.build_public_review_result",
        lambda _result: (_ for _ in ()).throw(ValueError("PRIVATE projection")),
    )
    projection_failure = result_view(projected["state"], projected_services)
    assert projection_failure["has_result"] is False
    assert projection_failure["status"] == (
        "The review result could not be displayed safely. Return to Review configuration "
        "before generating again."
    )
