from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import arxiv
import pytest

from src.application.discovery import (
    LiteratureSearchRequest,
    LiteratureSearchResult,
    SearchPool,
    SearchStatus,
    arxiv_pool_backend,
    canonical_arxiv_id,
    resolve_literature_search,
    search_literature,
)
from src.application.search_policy import SEARCH_POLICY_VERSION, build_query_plan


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
    assert [paper.paper_id for paper in result.papers] == ["2501.00002v1", "2501.00001v2"]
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
    assert unavailable_result.error_code == "search_temporarily_unavailable"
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
    assert result.error_code == "search_metadata_invalid"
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


def test_backend_relevance_order_is_not_replaced_by_publication_year() -> None:
    request = LiteratureSearchRequest.create(topic="ranked retrieval", result_limit=5)
    result = search_literature(
        request,
        search_backend=lambda *_: [
            _paper("2501.00001v1", year=2020),
            _paper("2501.00002v1", year=2025),
        ],
    )

    assert [paper.paper_id for paper in result.papers] == [
        "2501.00001v1",
        "2501.00002v1",
    ]


def test_empty_search_is_distinct_from_general_failure() -> None:
    request = LiteratureSearchRequest.create(topic="no matching papers", result_limit=5)
    result = search_literature(request, search_backend=lambda *_: [])

    assert result.status is SearchStatus.NO_RESULTS
    assert result.error_code == "no_results"


@pytest.mark.parametrize(
    "raised",
    [
        arxiv.HTTPError("https://export.arxiv.org/api/query", 1, 429),
        arxiv.UnexpectedEmptyPageError(
            "https://export.arxiv.org/api/query",
            1,
            object(),
        ),
    ],
)
def test_exact_transient_arxiv_errors_are_temporarily_unavailable(raised: Exception) -> None:
    request = LiteratureSearchRequest.create(topic="rate limited topic", result_limit=5)

    def backend(*_):
        raise raised

    result = search_literature(request, search_backend=backend)

    assert result.status is SearchStatus.UNAVAILABLE
    assert result.error_code == "search_temporarily_unavailable"


def test_natural_language_query_plan_is_safe_versioned_and_deterministic() -> None:
    topic = 'How do "RAG" AND cat:cs.AI systems cite evidence?'
    first = build_query_plan(topic)
    second = build_query_plan(topic)

    assert first == second
    assert first.policy_version == SEARCH_POLICY_VERSION
    assert first.plan_id == second.plan_id
    assert first.primary.query != topic
    assert "cat:" not in first.primary.query.casefold()
    assert first.primary.query.count("ti:") == len(first.terms)
    assert first.primary.query.count("abs:") == len(first.terms)
    assert first.relaxed is not None
    assert json.loads(json.dumps(first.to_dict())) == first.to_dict()


def test_request_policy_identity_and_schema_one_migration_are_explicit() -> None:
    current = LiteratureSearchRequest.create(topic="grounded retrieval", result_limit=7)
    migrated = LiteratureSearchRequest.from_dict(
        {
            "schema_version": 1,
            "request_id": "legacy-id-is-not-current-authority",
            "topic": "grounded retrieval",
            "result_limit": 7,
        }
    )

    assert current == migrated
    assert current.schema_version == 2
    assert current.policy_version == SEARCH_POLICY_VERSION
    assert current.query_plan_id == build_query_plan(current.topic).plan_id
    tampered = current.to_dict()
    tampered["policy_version"] = "other-policy"
    with pytest.raises(ValueError, match="policy identity"):
        LiteratureSearchRequest.from_dict(tampered)


def test_relevance_and_recent_ranks_both_drive_deterministic_fusion() -> None:
    request = LiteratureSearchRequest.create(topic="balanced ranking", result_limit=4)

    def backend(_query: str, _limit: int, pool: SearchPool):
        if pool is SearchPool.RELEVANCE:
            return [
                _paper("2501.00001v1", year=2020),
                _paper("2501.00002v1", year=2021),
                _paper("2501.00003v1", year=2022),
            ]
        return [
            _paper("2501.00003v1", year=2022),
            _paper("2501.00002v1", year=2021),
            _paper("2501.00004v1", year=2025),
        ]

    first = search_literature(request, pool_backend=backend)
    second = search_literature(request, pool_backend=backend)

    assert first.result_id == second.result_id
    assert [paper.paper_id for paper in first.papers] == [
        "2501.00003v1",
        "2501.00002v1",
        "2501.00001v1",
        "2501.00004v1",
    ]
    assert [item.to_dict() for item in first.rank_contributions] == [
        {
            "paper_id": "2501.00003v1",
            "relevance_rank": 3,
            "recent_rank": 1,
            "fused_score": "124/3843",
        },
        {
            "paper_id": "2501.00002v1",
            "relevance_rank": 2,
            "recent_rank": 2,
            "fused_score": "1/31",
        },
        {
            "paper_id": "2501.00001v1",
            "relevance_rank": 1,
            "recent_rank": None,
            "fused_score": "1/61",
        },
        {
            "paper_id": "2501.00004v1",
            "relevance_rank": None,
            "recent_rank": 3,
            "fused_score": "1/63",
        },
    ]


def test_relaxed_fallback_runs_once_only_below_two_usable_papers() -> None:
    request = LiteratureSearchRequest.create(topic="grounded citation retrieval", result_limit=5)
    plan = build_query_plan(request.topic)
    assert plan.relaxed is not None
    calls: list[tuple[str, SearchPool]] = []

    def backend(query: str, _limit: int, pool: SearchPool):
        calls.append((query, pool))
        if query == plan.primary.query:
            return [_paper("2501.00001v1", year=2020)]
        return [
            _paper("2501.00002v1", year=2024),
            _paper("2501.00003v1", year=2025),
        ]

    result = search_literature(request, pool_backend=backend)

    assert result.fallback_used is True
    assert result.attempted_query_ids == (plan.primary.query_id, plan.relaxed.query_id)
    assert result.pool_attempt_count == 4
    assert calls == [
        (plan.primary.query, SearchPool.RELEVANCE),
        (plan.primary.query, SearchPool.RECENT),
        (plan.relaxed.query, SearchPool.RELEVANCE),
        (plan.relaxed.query, SearchPool.RECENT),
    ]


def test_relaxed_query_does_not_run_after_enough_results_or_temporary_failure() -> None:
    request = LiteratureSearchRequest.create(
        topic="grounded citation retrieval",
        result_limit=5,
    )
    calls: list[SearchPool] = []

    def complete(_query: str, _limit: int, pool: SearchPool):
        calls.append(pool)
        return [
            _paper("2501.00001v1", year=2024),
            _paper("2501.00002v1", year=2025),
        ]

    complete_result = search_literature(
        request,
        pool_backend=complete,
    )

    assert complete_result.fallback_used is False
    assert calls == [
        SearchPool.RELEVANCE,
        SearchPool.RECENT,
    ]

    rate_limited_calls: list[SearchPool] = []

    def rate_limited(_query: str, _limit: int, pool: SearchPool):
        rate_limited_calls.append(pool)

        if pool is SearchPool.RELEVANCE:
            raise arxiv.HTTPError("safe-url", 1, 429)

        return [_paper("2501.00003v1", year=2025)]

    unavailable = search_literature(
        request,
        pool_backend=rate_limited,
    )

    assert unavailable.status is SearchStatus.UNAVAILABLE
    assert unavailable.error_code == "search_temporarily_unavailable"
    assert unavailable.fallback_used is False
    assert unavailable.pool_attempt_count == 1
    assert unavailable.pool_failure_count == 1
    assert rate_limited_calls == [SearchPool.RELEVANCE]


def test_current_result_round_trip_and_schema_one_result_migration() -> None:
    request = LiteratureSearchRequest.create(topic="portable ranking", result_limit=2)
    current = search_literature(
        request,
        search_backend=lambda *_: [
            _paper("2501.00001v1", year=2024),
            _paper("2501.00002v1", year=2025),
        ],
    )

    assert LiteratureSearchResult.from_dict(current.to_dict()) == current
    legacy = {
        "schema_version": 1,
        "result_id": "legacy-result-id",
        "request": {
            "schema_version": 1,
            "request_id": "legacy-request-id",
            "topic": request.topic,
            "result_limit": request.result_limit,
        },
        "status": "success",
        "papers": [paper.to_dict() for paper in current.papers],
        "duplicate_paper_ids": [],
        "conflicting_paper_ids": [],
        "excluded_result_count": 0,
        "error_code": None,
        "message": None,
    }
    migrated = LiteratureSearchResult.from_dict(legacy)

    assert migrated.schema_version == 2
    assert migrated.request == request
    assert [paper.paper_id for paper in migrated.papers] == [
        "2501.00001v1",
        "2501.00002v1",
    ]
    assert migrated.result_id != legacy["result_id"]


@patch("src.ingestion.arxiv_search.search_papers")
@patch("src.ingestion.arxiv_search.get_shared_arxiv_client")
def test_pool_backend_uses_one_client_exact_sort_and_no_raw_overfetch(
    mock_shared_client,
    mock_search_papers,
) -> None:
    client = MagicMock()
    mock_shared_client.return_value = client
    mock_search_papers.return_value = []

    arxiv_pool_backend("safe query", 10, SearchPool.RELEVANCE)
    arxiv_pool_backend("safe query", 10, SearchPool.RECENT)

    assert mock_shared_client.call_count == 2
    assert [call.kwargs["client"] for call in mock_search_papers.call_args_list] == [
        client,
        client,
    ]
    assert [call.kwargs["sort_by"] for call in mock_search_papers.call_args_list] == [
        arxiv.SortCriterion.Relevance,
        arxiv.SortCriterion.SubmittedDate,
    ]
    assert [call.kwargs["raw_result_limit"] for call in mock_search_papers.call_args_list] == [
        10,
        10,
    ]
