"""Offline AppTest coverage for the T04 three-step guided review UI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

import app.runtime_cache as runtime_cache
from app.review_result import QUALITY_NOTICE
from app.simple_review import (
    ARXIV_SOURCE,
    FIXED_SOURCE,
    SIMPLE_REVIEW_SESSION_KEY,
    SimpleReviewServices,
    clear_simple_review_runtime,
    drop_simple_review_runtime,
    generate_review,
    initialize_simple_review_state,
    new_simple_review_state,
    progress_label,
    resolve_arxiv_search,
    resolve_fixed_catalog,
    resolve_review_result,
    search_arxiv_papers,
    set_simple_review_services_for_testing,
    start_another_review,
    validate_simple_review_state,
)
from src.application.client_policy import INTERACTIVE_CLIENT_POLICY
from src.application.discovery import LiteratureSearchRequest, search_literature
from src.application.fixed_corpus_selection import _catalog_from_validated
from src.application.review_generation import (
    GenerateReviewProgressEvent,
    GenerateReviewProgressState,
    GenerateReviewStage,
    ReviewGenerationService,
)
from src.dimensions import CANONICAL_DIMENSIONS
from tests.test_review_generation_service import (
    TOPIC,
    _analysis_policy,
    _harness,
    _index_policy,
)

REPO_ROOT = Path(__file__).parents[1]
APP_PATH = REPO_ROOT / "app" / "streamlit_app.py"
RAW_FAILURE = "private failure at /home/example/secret/provider-payload.json"
SAFE_TITLES = ("Synthetic Attention Study", "Synthetic Temporal Study")
TECHNICAL_LABELS = (
    "Load and inspect fixed/local corpus",
    "Build compatible index",
    "Rebuild index",
    "Prepare corpus",
    "Confirm plan",
    "Activate corpus",
    "Prepare analysis",
    "Confirm analysis",
    "Run one dimension",
    "Run all dimensions",
    "top_k",
    "top-k",
    "chunk size",
    "overlap",
    "corpus ID",
    "index ID",
    "run ID",
    "plan ID",
    "index generation",
    "retrieval snapshot",
    "evidence panel",
    "matrix controls",
    "provider diagnostics",
    "canonical JSON",
)


@dataclass
class GuidedFixture:
    catalog: Any
    calls: dict[str, Any]
    services: SimpleReviewServices


class _BoundArxivFixtureAdapter:
    def __init__(self, search_result: Any, delegate: Any) -> None:
        self.search_result = search_result
        self._delegate = delegate

    def prepare(self, request: Any) -> Any:
        return self._delegate.prepare(request)


class _CodedFailure(RuntimeError):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(RAW_FAILURE)


@pytest.fixture(autouse=True)
def _isolated_guided_runtime() -> Any:
    set_simple_review_services_for_testing(None)
    clear_simple_review_runtime()
    runtime_cache.clear_topic_resource_cache()
    yield
    set_simple_review_services_for_testing(None)
    clear_simple_review_runtime()
    runtime_cache.clear_topic_resource_cache()


def _raw_search_records() -> list[dict[str, Any]]:
    return [
        {
            "id": "1809.04281v3",
            "title": SAFE_TITLES[0],
            "authors": ["A. Smith"],
            "year": 2018,
            "abstract": "Synthetic attention evidence.",
            "pdf_url": "https://arxiv.org/pdf/1809.04281v3.pdf",
            "categories": ["cs.CL"],
        },
        {
            "id": "2002.00741v1",
            "title": SAFE_TITLES[1],
            "authors": ["B. Lee"],
            "year": 2020,
            "abstract": "Synthetic temporal evidence.",
            "pdf_url": "https://arxiv.org/pdf/2002.00741v1.pdf",
            "categories": ["cs.LG"],
        },
    ]


def _guided_fixture(
    tmp_path: Path,
    *,
    statuses: dict[str, str] | None = None,
    generation_failure: Exception | None = None,
) -> GuidedFixture:
    harness = _harness(tmp_path / "generation", statuses=statuses)
    catalog = _catalog_from_validated(harness.fixed.corpus)
    calls: dict[str, Any] = {
        "catalog": 0,
        "search": 0,
        "generation": 0,
        "requests": [],
        "service_authorities": [],
        "service_selections": [],
        "search_results": [],
        "progress": [],
    }

    def fixed_catalog_loader() -> Any:
        calls["catalog"] += 1
        return catalog

    def search_service(topic: str, result_limit: int) -> Any:
        calls["search"] += 1
        request = LiteratureSearchRequest.create(topic=topic, result_limit=result_limit)
        result = search_literature(
            request,
            search_backend=lambda _topic, _limit: _raw_search_records(),
        )
        calls["search_results"].append(result)
        return result

    def counted(service: ReviewGenerationService) -> ReviewGenerationService:
        original_generate = service.generate

        def counted_generate(request: Any, **kwargs: Any) -> Any:
            calls["generation"] += 1
            calls["requests"].append(request)
            if generation_failure is not None:
                raise generation_failure
            callback = kwargs.get("progress_callback")

            def capture_progress(event: Any) -> None:
                calls["progress"].append(event)
                if callback is not None:
                    callback(event)

            kwargs["progress_callback"] = capture_progress
            return original_generate(request, **kwargs)

        service.generate = counted_generate  # type: ignore[method-assign]
        return service

    fixed_service: ReviewGenerationService | None = None

    def service_factory(
        *,
        source_mode: str,
        authority: Any,
        selected_papers: tuple[Any, ...],
    ) -> ReviewGenerationService:
        nonlocal fixed_service
        calls["service_authorities"].append(authority)
        calls["service_selections"].append(selected_papers)
        if source_mode == FIXED_SOURCE:
            if fixed_service is None:
                fixed_service = counted(harness.service)
            return fixed_service
        bound = _BoundArxivFixtureAdapter(authority, harness.arxiv)
        service = ReviewGenerationService(
            {
                FIXED_SOURCE: harness.fixed,
                ARXIV_SOURCE: bound,
            },
            index_builder=harness.operations.build_index,
            analysis_executor=harness.operations.analyze,
        )
        return counted(service)

    services = SimpleReviewServices(
        fixed_catalog_loader=fixed_catalog_loader,
        search_service=search_service,
        policy_factory=lambda: (
            _index_policy(),
            _analysis_policy(),
            INTERACTIVE_CLIENT_POLICY,
        ),
        service_factory=service_factory,
    )
    return GuidedFixture(catalog=catalog, calls=calls, services=services)


def _start_app(fixture: GuidedFixture) -> AppTest:
    set_simple_review_services_for_testing(fixture.services)
    app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
    assert not app.exception, [item.value for item in app.exception]
    return app


def _element(group: Any, label: str) -> Any:
    return next(item for item in group if item.label == label)


def _rendered_text(app: AppTest) -> str:
    groups = (
        app.title,
        app.header,
        app.markdown,
        app.caption,
        app.info,
        app.warning,
        app.error,
        app.success,
    )
    return "\n".join(str(item.value) for group in groups for item in group)


def _inventory(app: AppTest) -> dict[str, Any]:
    return {
        "page_title": [item.value for item in app.title],
        "headings": [item.value for item in app.header],
        "inputs": {
            "radio": [item.label for item in app.radio],
            "text_input": [item.label for item in app.text_input],
            "checkbox": [item.label for item in app.checkbox],
            "multiselect": [item.label for item in app.multiselect],
        },
        "actions": [item.label for item in app.button],
        "captions": [item.value for item in app.caption],
        "status": [item.label for item in app.status],
        "tabs": len(app.tabs),
        "expanders": len(app.expander),
        "sidebar_children": len(app.sidebar.children),
    }


def _choose_two_papers(app: AppTest) -> None:
    app.checkbox[0].check().run()
    assert not app.exception
    app.checkbox[1].check().run()
    assert not app.exception


def _switch_to_arxiv_and_search(app: AppTest, topic: str = TOPIC) -> None:
    _element(app.radio, "Source").set_value(ARXIV_SOURCE).run()
    assert not app.exception
    _element(app.text_input, "Topic").input(topic).run()
    assert not app.exception
    _element(app.button, "Search papers").click().run()
    assert not app.exception


def _assert_portable_state(app: AppTest) -> None:
    state = app.session_state[SIMPLE_REVIEW_SESSION_KEY]
    validate_simple_review_state(state)
    encoded = json.dumps(state, ensure_ascii=False, sort_keys=True)
    assert json.loads(encoded) == state
    forbidden = (
        "api_key",
        "client",
        "service",
        "adapter",
        "handle",
        "chunks",
        "provider_payload",
        "pdf_path",
        "/home/",
    )
    assert not any(item in encoded.casefold() for item in forbidden)


def test_visible_three_step_inventory_and_technical_workspace_absence(tmp_path: Path) -> None:
    fixture = _guided_fixture(tmp_path)
    app = _start_app(fixture)
    inventory = _inventory(app)

    assert inventory["page_title"] == ["StructLitRAG"]
    assert inventory["headings"] == [
        "1. Choose source and topic",
        "2. Choose papers",
        "3. Choose dimensions and generate",
        "Literature review",
    ]
    assert app.radio[0].options == ["Fixed corpus", "arXiv"]
    assert inventory["inputs"]["radio"] == ["Source"]
    assert inventory["inputs"]["text_input"] == ["Topic"]
    assert inventory["inputs"]["multiselect"] == ["Canonical dimensions"]
    assert app.multiselect[0].options == list(CANONICAL_DIMENSIONS)
    assert app.multiselect[0].value == list(CANONICAL_DIMENSIONS)
    assert inventory["actions"] == ["Generate literature review"]
    assert inventory["tabs"] == inventory["expanders"] == 0
    assert inventory["sidebar_children"] == 0

    structural = json.dumps(inventory, ensure_ascii=False).casefold()
    assert not any(label.casefold() in structural for label in TECHNICAL_LABELS)
    assert not app.selectbox
    assert not app.number_input
    assert fixture.calls["generation"] == fixture.calls["search"] == 0


def test_arxiv_adds_only_the_explicit_search_action(tmp_path: Path) -> None:
    fixture = _guided_fixture(tmp_path)
    app = _start_app(fixture)

    _element(app.radio, "Source").set_value(ARXIV_SOURCE).run()

    assert [item.label for item in app.button] == [
        "Search papers",
        "Generate literature review",
    ]
    assert fixture.calls["search"] == fixture.calls["generation"] == 0
    assert not app.tabs and not app.expander and not app.sidebar.children


def test_fixed_corpus_journey_uses_exact_selection_and_unified_service(tmp_path: Path) -> None:
    fixture = _guided_fixture(tmp_path)
    app = _start_app(fixture)

    assert fixture.calls["catalog"] == 1
    assert fixture.calls["search"] == fixture.calls["generation"] == 0
    assert [item.label for item in app.checkbox] == list(SAFE_TITLES)
    assert "A. Smith · 2018" in _rendered_text(app)
    assert "B. Lee · 2020" in _rendered_text(app)
    assert _element(app.button, "Generate literature review").disabled

    _element(app.text_input, "Topic").input(TOPIC).run()
    app.checkbox[0].check().run()
    assert _element(app.button, "Generate literature review").disabled
    app.checkbox[1].check().run()
    assert not _element(app.button, "Generate literature review").disabled
    assert app.multiselect[0].value == list(CANONICAL_DIMENSIONS)

    app.multiselect[0].set_value(["Problem", "Results"]).run()
    assert app.session_state[SIMPLE_REVIEW_SESSION_KEY]["dimensions"] == [
        "Problem",
        "Results",
    ]
    _element(app.button, "Generate literature review").click().run()

    assert not app.exception, [item.value for item in app.exception]
    assert fixture.calls["generation"] == 1
    request = fixture.calls["requests"][0]
    assert request.source_mode.value == FIXED_SOURCE
    assert [paper.paper_id for paper in request.selected_papers] == [
        "1809.04281v3",
        "2002.00741v1",
    ]
    assert request.dimensions == ("Problem", "Results")
    assert fixture.calls["service_authorities"] == [fixture.catalog]
    assert fixture.calls["service_selections"][0] == request.selected_papers
    labels = tuple(dict.fromkeys(filter(None, map(progress_label, fixture.calls["progress"]))))
    assert labels == (
        "Preparing papers",
        "Preparing search index",
        "Analyzing dimensions",
        "Writing review",
    )
    public_progress = [
        item.value
        for item in app.markdown
        if item.value
        in {
            "Preparing papers",
            "Preparing search index",
            "Analyzing dimensions",
            "Writing review",
        }
    ]
    assert public_progress == list(labels)
    assert len(app.status) == 1
    assert app.status[0].label == "Writing review"
    assert "## Problem" in _rendered_text(app)
    assert "## Results" in _rendered_text(app)
    assert app.session_state[SIMPLE_REVIEW_SESSION_KEY]["result_ref"] is not None
    _assert_portable_state(app)

    app.run()
    assert not app.exception
    assert fixture.calls["generation"] == 1
    assert fixture.calls["catalog"] == 1


def test_arxiv_journey_searches_only_on_click_and_keeps_exact_authority(tmp_path: Path) -> None:
    fixture = _guided_fixture(tmp_path)
    app = _start_app(fixture)

    _element(app.radio, "Source").set_value(ARXIV_SOURCE).run()
    assert fixture.calls["search"] == 0
    _element(app.text_input, "Topic").input(TOPIC).run()
    assert fixture.calls["search"] == 0
    app.run()
    assert fixture.calls["search"] == 0

    _element(app.button, "Search papers").click().run()
    assert fixture.calls["search"] == 1
    retained = fixture.calls["search_results"][0]
    assert [item.label for item in app.checkbox] == [SAFE_TITLES[0], SAFE_TITLES[1]]
    app.run()
    assert fixture.calls["search"] == 1

    _choose_two_papers(app)
    assert fixture.calls["generation"] == 0
    _element(app.button, "Generate literature review").click().run()

    assert not app.exception, [item.value for item in app.exception]
    assert fixture.calls["search"] == 1
    assert fixture.calls["generation"] == 1
    request = fixture.calls["requests"][0]
    assert request.source_mode.value == ARXIV_SOURCE
    assert request.dimensions == CANONICAL_DIMENSIONS
    assert fixture.calls["service_authorities"][0] is retained
    assert fixture.calls["service_selections"][0] == request.selected_papers
    assert "## Problem" in _rendered_text(app)
    _assert_portable_state(app)

    app.run()
    assert not app.exception
    assert fixture.calls["search"] == fixture.calls["generation"] == 1


def test_control_changes_passively_invalidate_results_and_search(tmp_path: Path) -> None:
    fixture = _guided_fixture(tmp_path)
    app = _start_app(fixture)
    _switch_to_arxiv_and_search(app)
    _choose_two_papers(app)
    _element(app.button, "Generate literature review").click().run()
    state = app.session_state[SIMPLE_REVIEW_SESSION_KEY]
    assert state["result_ref"] is not None

    app.checkbox[0].uncheck().run()
    assert state["result_ref"] is None
    assert fixture.calls["search"] == fixture.calls["generation"] == 1

    app.checkbox[0].check().run()
    _element(app.button, "Generate literature review").click().run()
    assert fixture.calls["generation"] == 2
    app.multiselect[0].unselect("Limitations").run()
    assert state["result_ref"] is None
    assert state["dimensions"] == list(CANONICAL_DIMENSIONS[:-1])
    assert fixture.calls["search"] == 1
    assert fixture.calls["generation"] == 2

    _element(app.text_input, "Topic").input("changed topic").run()
    assert state["search"] is None
    assert state["selected_paper_ids"] == []
    assert state["result_ref"] is None
    assert fixture.calls["search"] == 1
    assert fixture.calls["generation"] == 2

    _element(app.radio, "Source").set_value(FIXED_SOURCE).run()
    assert state["source_mode"] == FIXED_SOURCE
    assert state["search"] is None
    assert state["selected_paper_ids"] == []
    assert fixture.calls["search"] == 1
    assert fixture.calls["generation"] == 2


def test_empty_dimensions_and_insufficient_selection_never_generate(tmp_path: Path) -> None:
    fixture = _guided_fixture(tmp_path)
    app = _start_app(fixture)
    _element(app.text_input, "Topic").input(TOPIC).run()
    _choose_two_papers(app)

    app.multiselect[0].set_value([]).run()

    state = app.session_state[SIMPLE_REVIEW_SESSION_KEY]
    assert state["dimensions"] == []
    assert _element(app.button, "Generate literature review").disabled
    assert "Select at least one canonical dimension." in _rendered_text(app)
    assert generate_review(state) is None
    assert fixture.calls["generation"] == 0

    app.multiselect[0].set_value(["Method"]).run()
    app.checkbox[0].uncheck().run()
    assert _element(app.button, "Generate literature review").disabled
    assert "Select at least two papers." in _rendered_text(app)
    assert fixture.calls["generation"] == 0


def test_missing_runtime_result_and_search_require_explicit_recovery(tmp_path: Path) -> None:
    fixture = _guided_fixture(tmp_path)
    app = _start_app(fixture)
    _switch_to_arxiv_and_search(app)
    _choose_two_papers(app)
    _element(app.button, "Generate literature review").click().run()
    state = app.session_state[SIMPLE_REVIEW_SESSION_KEY]
    result_id = state["result_ref"]["result_id"]

    drop_simple_review_runtime("result", result_id)
    app.run()
    assert state["result_ref"] is None
    assert "Click Generate again." in _rendered_text(app)
    assert fixture.calls["search"] == fixture.calls["generation"] == 1

    search_id = state["search"]["result_id"]
    drop_simple_review_runtime("search", search_id)
    app.run()
    assert state["search"] is None
    assert state["selected_paper_ids"] == []
    assert "Run Search again." in _rendered_text(app)
    assert fixture.calls["search"] == fixture.calls["generation"] == 1


def test_partial_review_renders_one_safe_warning(tmp_path: Path) -> None:
    fixture = _guided_fixture(tmp_path, statuses={"Method": "degraded"})
    app = _start_app(fixture)
    _element(app.text_input, "Topic").input(TOPIC).run()
    _choose_two_papers(app)
    app.multiselect[0].set_value(["Method"]).run()
    _element(app.button, "Generate literature review").click().run()

    assert fixture.calls["generation"] == 1
    warnings = [item.value for item in app.warning]
    assert warnings == [QUALITY_NOTICE]
    rendered = _rendered_text(app)
    assert RAW_FAILURE not in rendered
    assert "provider" not in "\n".join(warnings).casefold()


def test_fixed_catalog_and_search_failures_are_concise_and_safe(tmp_path: Path) -> None:
    del tmp_path

    def fail_catalog() -> Any:
        raise RuntimeError(RAW_FAILURE)

    set_simple_review_services_for_testing(SimpleReviewServices(fixed_catalog_loader=fail_catalog))
    app = AppTest.from_file(str(APP_PATH), default_timeout=10).run()
    assert not app.exception
    rendered = _rendered_text(app)
    assert "Check the local corpus configuration." in rendered
    assert RAW_FAILURE not in rendered
    assert "/home/" not in rendered

    clear_simple_review_runtime()

    def fail_search(_topic: str, _limit: int) -> Any:
        raise RuntimeError(RAW_FAILURE)

    set_simple_review_services_for_testing(
        SimpleReviewServices(
            fixed_catalog_loader=fail_catalog,
            search_service=fail_search,
        )
    )
    app = AppTest.from_file(str(APP_PATH), default_timeout=10).run()
    _element(app.radio, "Source").set_value(ARXIV_SOURCE).run()
    _element(app.text_input, "Topic").input(TOPIC).run()
    _element(app.button, "Search papers").click().run()
    rendered = _rendered_text(app)
    assert "Search is unavailable right now. Run Search again." in rendered
    assert RAW_FAILURE not in rendered
    assert "/home/" not in rendered


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (
            _CodedFailure("download_failed"),
            "Some selected papers could not be prepared. Choose different papers and try again.",
        ),
        (RuntimeError(RAW_FAILURE), "Click Generate again."),
        (_CodedFailure("analysis_failed"), "Click Generate again."),
    ],
    ids=("preparation", "index", "analysis"),
)
def test_generation_stage_failures_do_not_expose_diagnostics(
    tmp_path: Path,
    failure: Exception,
    expected: str,
) -> None:
    fixture = _guided_fixture(tmp_path, generation_failure=failure)
    app = _start_app(fixture)
    _element(app.text_input, "Topic").input(TOPIC).run()
    _choose_two_papers(app)
    _element(app.button, "Generate literature review").click().run()

    rendered = _rendered_text(app)
    assert fixture.calls["generation"] == 1
    assert expected in rendered
    assert RAW_FAILURE not in rendered
    assert "/home/" not in rendered
    assert app.session_state[SIMPLE_REVIEW_SESSION_KEY]["result_ref"] is None


def test_stale_search_and_unavailable_selection_fail_closed(tmp_path: Path) -> None:
    fixture = _guided_fixture(tmp_path)
    app = _start_app(fixture)
    _switch_to_arxiv_and_search(app)
    state = app.session_state[SIMPLE_REVIEW_SESSION_KEY]
    state["search"]["request"]["topic"] = "other topic"

    assert resolve_arxiv_search(state) is None
    assert state["search"] is None
    assert state["notice"]["message"] == "The topic changed. Run Search again."

    clear_simple_review_runtime()
    set_simple_review_services_for_testing(fixture.services)
    state = {
        **app.session_state[SIMPLE_REVIEW_SESSION_KEY],
        "source_mode": FIXED_SOURCE,
        "topic": TOPIC,
        "fixed_catalog": None,
        "search": None,
        "selected_paper_ids": [],
        "dimensions": ["Method"],
        "result_ref": None,
        "notice": None,
    }
    catalog = resolve_fixed_catalog(state)
    assert catalog is fixture.catalog
    state["selected_paper_ids"] = [paper.paper_id for paper in catalog.papers]
    state["selected_paper_ids"][0] = "missing-paper"
    assert generate_review(state) is None
    assert state["notice"]["message"] == (
        "A selected paper is no longer available. Choose papers again."
    )
    assert fixture.calls["generation"] == 0


def test_progress_mapping_exposes_only_four_public_labels() -> None:
    events = [
        GenerateReviewProgressEvent(
            sequence=index,
            stage=stage,
            state=GenerateReviewProgressState.STARTED,
            total_dimensions=5,
        )
        for index, stage in enumerate(GenerateReviewStage, start=1)
    ]
    labels = tuple(dict.fromkeys(filter(None, map(progress_label, events))))
    assert labels == (
        "Preparing papers",
        "Preparing search index",
        "Analyzing dimensions",
        "Writing review",
    )
    completed = GenerateReviewProgressEvent(
        sequence=6,
        stage=GenerateReviewStage.ANALYSIS,
        state=GenerateReviewProgressState.COMPLETED,
        completed_dimensions=5,
        total_dimensions=5,
    )
    assert progress_label(completed) is None
    assert not any(
        token in " ".join(labels).casefold()
        for token in ("id", "path", "cache", "chunk", "model", "provider")
    )


def test_guided_state_rejects_runtime_handles_and_paths() -> None:
    state = new_simple_review_state()
    state["result_ref"] = {"service": object()}
    with pytest.raises((TypeError, ValueError), match="runtime|sensitive|forbidden"):
        validate_simple_review_state(state)

    state = new_simple_review_state()
    state["notice"] = {
        "level": "error",
        "code": "unsafe",
        "message": RAW_FAILURE,
    }
    with pytest.raises(ValueError, match="absolute path|safe"):
        validate_simple_review_state(state)


def test_guided_state_rejects_posix_path_in_result_reference() -> None:
    for unsafe_path in (
        "/home/user/private/result.json",
        "/tmp/workspace/chunks.json",
    ):
        state = new_simple_review_state()
        state["result_ref"] = {"result_id": unsafe_path}

        with pytest.raises(ValueError, match="unsafe local path.*result_id"):
            validate_simple_review_state(state)


@pytest.mark.parametrize(
    "unsafe_path",
    (r"C:\Users\private\catalog.json", "C:/Users/private/catalog.json"),
)
def test_guided_state_rejects_windows_path_in_fixed_catalog(unsafe_path: str) -> None:
    state = new_simple_review_state()
    state["fixed_catalog"] = {"catalog_id": unsafe_path, "papers": []}

    with pytest.raises(ValueError, match="unsafe local path.*catalog_id"):
        validate_simple_review_state(state)


@pytest.mark.parametrize(
    "unsafe_path",
    (r"\\server\share\search.json", "//server/share/search.json"),
)
def test_guided_state_rejects_unc_path_in_retained_search(unsafe_path: str) -> None:
    state = new_simple_review_state()
    state["search"] = {"papers": [{"extensions": {"source_ref": unsafe_path}}]}

    with pytest.raises(ValueError, match="unsafe local path.*source_ref"):
        validate_simple_review_state(state)


@pytest.mark.parametrize(
    "unsafe_uri",
    ("file:///home/user/private/paper.pdf", "file://C:/Users/private/paper.pdf"),
)
def test_guided_state_rejects_file_uri_in_paper_metadata(unsafe_uri: str) -> None:
    state = new_simple_review_state()
    state["fixed_catalog"] = {"papers": [{"source_uri": unsafe_uri}]}

    with pytest.raises(ValueError, match="unsafe local path.*source_uri"):
        validate_simple_review_state(state)


def test_guided_state_rejects_path_in_deep_mapping_and_list() -> None:
    state = new_simple_review_state()
    state["search"] = {
        "papers": [
            {
                "extensions": {
                    "debug": [{"artifact_ref": "safe-id"}, {"artifact_ref": "/tmp/private.json"}]
                }
            }
        ]
    }

    with pytest.raises(ValueError, match=r"unsafe local path.*debug\[1\]\.artifact_ref"):
        validate_simple_review_state(state)


def test_guided_state_accepts_urls_identifiers_and_portable_strings() -> None:
    digest = "a" * 64
    state = new_simple_review_state()
    state["topic"] = "ordinary review topics"
    state["selected_paper_ids"] = ["1809.04281v3", "hep-th/9901001v3"]
    state["fixed_catalog"] = {
        "catalog_id": digest,
        "papers": [
            {
                "title": "A paper title",
                "authors": ["A. Author"],
                "source_version": "1809.04281v3",
                "abstract_url": "https://arxiv.org/abs/1809.04281v3",
                "pdf_url": "https://arxiv.org/pdf/1809.04281v3.pdf",
            },
            {
                "title": "Another paper title",
                "authors": ["B. Author"],
                "source_version": "hep-th/9901001v3",
            },
        ],
    }
    state["search"] = {
        "request_id": "portable-request-id",
        "source_version": "canonical-source-version",
    }
    state["result_ref"] = {
        "result_id": "portable-result-id",
        "request_id": "portable-request-id",
        "digest": digest,
    }
    state["notice"] = {
        "level": "info",
        "code": "safe_status",
        "message": "Safe status messages remain portable.",
    }

    validate_simple_review_state(state)


@pytest.mark.parametrize(
    "forbidden_key",
    ("service", "client", "handle", "chunks", "provider_payload"),
)
def test_guided_state_retains_forbidden_key_rejection(forbidden_key: str) -> None:
    state = new_simple_review_state()
    state["result_ref"] = {forbidden_key: "portable-looking-value"}

    with pytest.raises(ValueError, match="runtime or sensitive key is forbidden"):
        validate_simple_review_state(state)


def test_guided_state_retains_runtime_object_rejection_under_permitted_key() -> None:
    state = new_simple_review_state()
    state["result_ref"] = {"runtime_value": object()}

    with pytest.raises(TypeError, match="runtime value is forbidden"):
        validate_simple_review_state(state)


def test_unsafe_preexisting_state_resets_without_operations_or_disclosure(
    tmp_path: Path,
) -> None:
    fixture = _guided_fixture(tmp_path)
    unsafe_path = "/home/user/private/result.json"
    unsafe_state = new_simple_review_state()
    unsafe_state["result_ref"] = {
        "result_id": "portable-result-id",
        "metadata": {"private_ref": unsafe_path},
    }

    direct_session: dict[str, Any] = {SIMPLE_REVIEW_SESSION_KEY: unsafe_state}
    initialized = initialize_simple_review_state(direct_session)
    validate_simple_review_state(initialized)
    assert initialized == new_simple_review_state()
    assert unsafe_path not in json.dumps(direct_session, sort_keys=True)
    assert initialized["notice"] is None

    set_simple_review_services_for_testing(fixture.services)
    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.session_state[SIMPLE_REVIEW_SESSION_KEY] = unsafe_state
    app.run()

    assert not app.exception, [item.value for item in app.exception]
    recovered = app.session_state[SIMPLE_REVIEW_SESSION_KEY]
    validate_simple_review_state(recovered)
    assert unsafe_path not in json.dumps(recovered, sort_keys=True)
    assert unsafe_path not in _rendered_text(app)
    assert fixture.calls["search"] == 0
    assert fixture.calls["generation"] == 0


def test_start_another_review_clears_only_guided_authority_and_widgets(tmp_path: Path) -> None:
    fixture = _guided_fixture(tmp_path)
    set_simple_review_services_for_testing(fixture.services)
    state = new_simple_review_state()
    state["source_mode"] = ARXIV_SOURCE
    state["topic"] = TOPIC
    search = search_arxiv_papers(state)
    assert search is not None
    state["selected_paper_ids"] = [paper.paper_id for paper in search.papers]
    state["dimensions"] = ["Method"]
    result = generate_review(state)
    assert result is not None
    retained_state = deepcopy(state)
    search_id = state["search"]["result_id"]
    retained_plan_id = "b" * 64
    retained_plan = object()
    runtime_cache.cache_topic_resource("plan", retained_plan_id, retained_plan)
    marker = tmp_path / "persistent-artifact.txt"
    marker.write_text("preserve", encoding="utf-8")
    session: dict[str, Any] = {
        SIMPLE_REVIEW_SESSION_KEY: state,
        "simple_review_source": ARXIV_SOURCE,
        "simple_review_topic": TOPIC,
        "simple_review_dimensions": ["Method"],
        "simple_review_paper_old_0": True,
        "simple_review_download_markdown": False,
        "simple_review_download_bibtex": False,
        "simple_review_start_another": False,
        "unrelated_state": {"keep": True},
    }
    before = (fixture.calls["search"], fixture.calls["generation"])

    start_another_review(session)

    assert SIMPLE_REVIEW_SESSION_KEY not in session
    assert not any(key.startswith("simple_review_") for key in session)
    assert session["unrelated_state"] == {"keep": True}
    assert marker.read_text(encoding="utf-8") == "preserve"
    assert before == (fixture.calls["search"], fixture.calls["generation"])
    assert runtime_cache.get_cached_topic_resource("search", search_id) is None
    assert runtime_cache.get_cached_topic_resource("plan", retained_plan_id) is retained_plan
    assert resolve_review_result(retained_state) is None
    fresh = initialize_simple_review_state(session)
    assert fresh == new_simple_review_state()


def test_cold_fresh_process_and_passive_controls_hit_no_operation_tripwire() -> None:
    script = f"""
import importlib.abc
import json
import socket
import sys

from streamlit.testing.v1 import AppTest

blocked = (
    "anthropic",
    "faiss",
    "sentence_transformers",
    "src.application.corpus_preparation",
    "src.application.index_service",
    "src.application.orchestrator",
    "src.indexing.chunker",
    "src.ingestion.arxiv_search",
    "src.ingestion.pdf_downloader",
    "src.ingestion.pdf_parser",
)

class RejectOperationalImport(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        del path, target
        if any(fullname == item or fullname.startswith(item + ".") for item in blocked):
            raise AssertionError("passive operational import: " + fullname)
        return None

sys.meta_path.insert(0, RejectOperationalImport())

def reject(*args, **kwargs):
    del args, kwargs
    raise AssertionError("passive operation attempted")

socket.socket = reject
socket.create_connection = reject
socket.getaddrinfo = reject

import src.application.fixed_corpus_selection as fixed
import src.application.index_manifest as manifest
import src.application.client_policy as client_policy

fixed.derive_selected_subcorpus = reject
fixed.persist_selected_subcorpus = reject
fixed.prepare_selected_subcorpus = reject
manifest.persist_corpus_manifest = reject
manifest.persist_index_manifest = reject
client_policy.build_anthropic_client = reject
client_policy.call_messages = reject
client_policy.resolve_client = reject

unsafe_path = "/home/user/private/result.json"
app = AppTest.from_file({str(APP_PATH)!r}, default_timeout=10)
app.session_state[{SIMPLE_REVIEW_SESSION_KEY!r}] = {{
    "schema_version": 1,
    "source_mode": "fixed_local",
    "topic": "",
    "fixed_catalog": None,
    "search": None,
    "selected_paper_ids": [],
    "dimensions": ["Problem", "Method", "Dataset", "Results", "Limitations"],
    "result_ref": {{"result_id": "portable-id", "metadata": {{"ref": unsafe_path}}}},
    "notice": None,
}}
app.run()
assert not app.exception, [item.value for item in app.exception]
app.run()
assert not app.exception, [item.value for item in app.exception]
app.radio[0].set_value("arxiv").run()
app.text_input[0].input("passive topic edit").run()
app.multiselect[0].set_value(["Method"]).run()
app.run()
assert not app.exception, [item.value for item in app.exception]
state = app.session_state[{SIMPLE_REVIEW_SESSION_KEY!r}]
json.dumps(state, ensure_ascii=False, sort_keys=True)
assert unsafe_path not in json.dumps(state, ensure_ascii=False, sort_keys=True)
assert state["search"] is None
assert state["result_ref"] is None
assert not app.tabs and not app.expander and not app.sidebar.children
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, (
        f"cold AppTest tripwire failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
