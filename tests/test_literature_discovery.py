from __future__ import annotations

import json

import pytest

from src.application.discovery import (
    LiteratureSearchRequest,
    SearchStatus,
    canonical_arxiv_id,
    resolve_literature_search,
    search_literature,
)


def _paper(
    paper_id: str,
    *,
    title: str = "Portable metadata",
    year: int = 2025,
) -> dict[str, object]:
    return {
        "id": paper_id,
        "title": title,
        "authors": ["A. Author", "B. Author"],
        "year": year,
        "abstract": "A bounded abstract for offline discovery tests.",
        "categories": ["cs.IR", "cs.AI"],
        "pdf_url": f"https://arxiv.org/pdf/{paper_id}",
    }


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2501.01234v2", "2501.01234v2"),
        ("arXiv:2501.01234v02", "2501.01234v2"),
        ("https://arxiv.org/abs/2501.01234v2", "2501.01234v2"),
        ("https://arxiv.org/pdf/hep-th/9901001v3.pdf", "hep-th/9901001v3"),
    ],
)
def test_canonical_arxiv_id_requires_and_preserves_version(value: str, expected: str) -> None:
    assert canonical_arxiv_id(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "2501.01234",
        "https://example.test/abs/2501.01234v1",
        "https://arxiv.org/list/cs.AI/recent",
        "../../private",
    ],
)
def test_canonical_arxiv_id_rejects_ambiguous_or_non_arxiv_values(value: str) -> None:
    with pytest.raises(ValueError):
        canonical_arxiv_id(value)


def test_request_is_nfc_normalized_bounded_and_deterministic() -> None:
    first = LiteratureSearchRequest.create(topic="  Cafe\u0301 retrieval  ", result_limit=7)
    second = LiteratureSearchRequest.create(topic="Café retrieval", result_limit=7)

    assert first == second
    assert first.topic == "Café retrieval"
    assert json.loads(json.dumps(first.to_dict())) == first.to_dict()
    with pytest.raises(ValueError):
        LiteratureSearchRequest.create(topic="topic", result_limit=101)


def test_search_normalizes_orders_and_deduplicates_without_side_effect_boundaries() -> None:
    calls: list[tuple[str, int]] = []

    def backend(topic: str, limit: int):
        calls.append((topic, limit))
        return [
            _paper("2501.00002v1", year=2024),
            _paper("2501.00001v2", year=2025),
            _paper("2501.00001v2", year=2025),
        ]

    request = LiteratureSearchRequest.create(topic="retrieval", result_limit=5)
    result = search_literature(request, search_backend=backend)

    assert calls == [("retrieval", 5)]
    assert result.status is SearchStatus.PARTIAL
    assert [paper.paper_id for paper in result.papers] == ["2501.00001v2", "2501.00002v1"]
    assert result.duplicate_paper_ids == ("2501.00001v2",)
    assert result.conflicting_paper_ids == ()
    assert "local" not in json.dumps(result.to_dict()).casefold()


def test_conflicting_identity_is_excluded_deterministically() -> None:
    request = LiteratureSearchRequest.create(topic="topic", result_limit=5)
    values = [
        _paper("2501.00001v1", title="First"),
        _paper("2501.00002v1", title="Kept"),
        _paper("2501.00001v1", title="Conflict"),
    ]

    forward = search_literature(request, search_backend=lambda *_: values)
    reverse = search_literature(request, search_backend=lambda *_: list(reversed(values)))

    assert forward.result_id == reverse.result_id
    assert [paper.paper_id for paper in forward.papers] == ["2501.00002v1"]
    assert forward.conflicting_paper_ids == ("2501.00001v1",)
    assert forward.status is SearchStatus.PARTIAL


def test_unavailable_and_failed_results_use_safe_structured_diagnostics() -> None:
    request = LiteratureSearchRequest.create(topic="topic", result_limit=2)

    def unavailable(*_):
        raise TimeoutError("token=do-not-serialize")

    def failed(*_):
        raise RuntimeError("private payload")

    unavailable_result = search_literature(request, search_backend=unavailable)
    failed_result = search_literature(request, search_backend=failed)

    assert unavailable_result.status is SearchStatus.UNAVAILABLE
    assert unavailable_result.error_code == "search_unavailable"
    assert failed_result.status is SearchStatus.FAILED
    serialized = json.dumps([unavailable_result.to_dict(), failed_result.to_dict()])
    assert "do-not-serialize" not in serialized
    assert "private payload" not in serialized


def test_invalid_metadata_fails_closed_without_raw_backend_values() -> None:
    request = LiteratureSearchRequest.create(topic="topic", result_limit=2)
    result = search_literature(
        request,
        search_backend=lambda *_: [{"id": "unversioned", "title": "bad", "secret": "x"}],
    )

    assert result.status is SearchStatus.FAILED
    assert result.error_code == "no_valid_results"
    assert result.papers == ()
    assert "secret" not in json.dumps(result.to_dict())


def test_passive_reruns_and_repeated_render_do_not_call_backend_again() -> None:
    calls = 0

    def backend(*_):
        nonlocal calls
        calls += 1
        return [_paper("2501.00001v1")]

    request = LiteratureSearchRequest.create(topic="topic", result_limit=2)
    first = resolve_literature_search(
        request,
        explicit_search=True,
        prior_result=None,
        search_backend=backend,
    )
    assert first is not None

    for _ in range(5):
        retained = resolve_literature_search(
            request,
            explicit_search=False,
            prior_result=first,
            search_backend=backend,
        )
        assert retained is first

    changed = LiteratureSearchRequest.create(topic="changed", result_limit=2)
    assert (
        resolve_literature_search(
            changed,
            explicit_search=False,
            prior_result=first,
            search_backend=backend,
        )
        is None
    )
    assert calls == 1


def test_search_does_not_import_acquisition_or_analysis_modules(monkeypatch) -> None:
    forbidden = {
        "src.ingestion.pdf_downloader",
        "src.ingestion.pdf_parser",
        "src.indexing.chunker",
        "src.application.index_service",
        "src.application.orchestrator",
    }
    imported: list[str] = []
    original_import = __import__

    def guarded_import(name, *args, **kwargs):
        if name in forbidden:
            imported.append(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", guarded_import)
    request = LiteratureSearchRequest.create(topic="topic", result_limit=2)
    result = search_literature(
        request,
        search_backend=lambda *_: [_paper("2501.00001v1")],
    )

    assert result.status is SearchStatus.SUCCESS
    assert imported == []
