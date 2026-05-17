"""
tests/test_arxiv_search.py — Unit Tests for SCRUM-7 (task P1)

Run: pytest tests/test_arxiv_search.py -v
"""

import os
import sys
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ingestion.arxiv_search import (  # noqa: E402
    ARXIV_MAX_RESULTS,
    EXTRA_RESULTS_BUFFER,
    EXTRA_RESULTS_MULTIPLIER,
    MAX_RETRIES,
    REQUIRED_KEYS,
    SLEEP_BETWEEN_CALLS,
    _compute_raw_fetch_limit,
    search_papers,
    validate_metadata_list,
)


# ─── Fixture: create mock paper ─────────────────────────────────────────────


def make_mock_paper(arxiv_id="2010.11929", title="Attention Is All You Need"):
    """Create a mock arxiv.Result to use in tests."""
    mock = MagicMock()
    mock.entry_id = f"http://arxiv.org/abs/{arxiv_id}"
    mock.title = title
    mock.authors = [MagicMock(__str__=lambda self: "Vaswani et al.")]
    mock.published = datetime(2017, 6, 12)
    mock.summary = (
        "The dominant sequence transduction models are based on complex recurrent neural networks."
    )
    mock.pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
    mock.categories = ["cs.LG", "cs.AI"]
    mock.get_short_id = MagicMock(return_value=arxiv_id)
    return mock


# ─── Test 1: returns exactly 7 keys ─────────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_returns_7_required_keys(mock_sleep, mock_client_class):
    """The result must contain exactly the 7 required keys."""
    mock_client = MagicMock()
    mock_client.results.return_value = iter([make_mock_paper()])
    mock_client_class.return_value = mock_client

    results = search_papers(query="attention transformer", max_results=1)

    assert len(results) == 1
    assert set(results[0].keys()) == set(REQUIRED_KEYS)


# ─── Test 2: max_results is respected ───────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_max_results_respected(mock_sleep, mock_client_class):
    """len(results) must not exceed max_results."""
    max_results = 3
    mock_client = MagicMock()
    mock_client.results.return_value = iter(
        [make_mock_paper(arxiv_id=f"200{i}.1111{i}") for i in range(10)]
    )
    mock_client_class.return_value = mock_client

    results = search_papers(query="deep learning", max_results=max_results)

    assert len(results) == max_results


# ─── Test 3: no empty abstract in results ───────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_no_empty_abstract_in_results(mock_sleep, mock_client_class):
    """No paper with an empty abstract should be in the returned results."""
    empty_abstract = make_mock_paper(arxiv_id="1111.1111", title="No Abstract")
    empty_abstract.summary = "   "

    good = make_mock_paper(arxiv_id="2010.11929", title="Good Paper")

    mock_client = MagicMock()
    mock_client.results.return_value = iter([empty_abstract, good])
    mock_client_class.return_value = mock_client

    results = search_papers(query="BERT", max_results=5)

    assert len(results) == 1
    assert results[0]["title"] == "Good Paper"
    assert results[0]["abstract"].strip() != ""


# ─── Test 4: pdf_url format is https://arxiv.org/pdf/... ────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_pdf_url_format(mock_sleep, mock_client_class):
    """pdf_url must be constructed from get_short_id(), not paper.pdf_url."""
    paper = make_mock_paper(arxiv_id="2010.11929v2")
    paper.pdf_url = "https://old-url.arxiv.org/something/else"
    paper.get_short_id = MagicMock(return_value="2010.11929v2")

    mock_client = MagicMock()
    mock_client.results.return_value = iter([paper])
    mock_client_class.return_value = mock_client

    results = search_papers(query="ViT", max_results=1)

    assert results[0]["pdf_url"] == "https://arxiv.org/pdf/2010.11929v2"
    assert results[0]["pdf_url"] != paper.pdf_url


# ─── Test 5: uses arxiv.Client() ────────────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_uses_arxiv_client(mock_sleep, mock_client_class):
    """Must use arxiv.Client()."""
    mock_client = MagicMock()
    mock_client.results.return_value = iter([make_mock_paper()])
    mock_client_class.return_value = mock_client

    search_papers(query="vision transformer", max_results=1)

    mock_client_class.assert_called_once()
    mock_client.results.assert_called_once()


# ─── Test 6: delay_seconds is configured in Client ──────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_client_uses_delay_seconds(mock_sleep, mock_client_class):
    """Must configure arxiv.Client with delay_seconds=SLEEP_BETWEEN_CALLS."""
    mock_client = MagicMock()
    mock_client.results.return_value = iter([make_mock_paper() for _ in range(3)])
    mock_client_class.return_value = mock_client

    search_papers(query="BERT", max_results=3)

    call_kwargs = mock_client_class.call_args[1]
    assert call_kwargs.get("delay_seconds") == SLEEP_BETWEEN_CALLS


# ─── Test 7: constants ──────────────────────────────────────────────────────


def test_sleep_constant_value():
    """SLEEP_BETWEEN_CALLS must be 0.4 as per spec."""
    assert SLEEP_BETWEEN_CALLS == 0.4


def test_raw_fetch_limit_gets_extra_results():
    """Fetch more raw results than requested to compensate for filtering."""
    max_results = 50
    raw_fetch_limit = _compute_raw_fetch_limit(max_results)

    assert raw_fetch_limit > max_results
    assert raw_fetch_limit == max(
        max_results + EXTRA_RESULTS_BUFFER,
        max_results * EXTRA_RESULTS_MULTIPLIER,
    )


def test_raw_fetch_limit_never_exceeds_arxiv_limit():
    """max_results near 2000 must not exceed arXiv's hard limit."""
    assert _compute_raw_fetch_limit(2000) == ARXIV_MAX_RESULTS


# ─── Test 8: ValueError on invalid input ────────────────────────────────────


def test_raises_on_empty_query():
    with pytest.raises(ValueError, match="query"):
        search_papers(query="", max_results=5)


def test_raises_on_whitespace_query():
    with pytest.raises(ValueError, match="query"):
        search_papers(query="   ", max_results=5)


def test_raises_on_invalid_max_results_zero():
    with pytest.raises(ValueError, match="max_results"):
        search_papers(query="transformer", max_results=0)


def test_raises_on_invalid_max_results_negative():
    with pytest.raises(ValueError, match="max_results"):
        search_papers(query="transformer", max_results=-1)


def test_raises_on_max_results_over_2000():
    """arXiv does not support more than 2000 results."""
    with pytest.raises(ValueError, match="2000"):
        search_papers(query="transformer", max_results=2001)


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_accepts_max_results_exactly_limit(mock_sleep, mock_client_class):
    """max_results = 2000 must be accepted."""
    mock_client = MagicMock()
    mock_client.results.return_value = iter([])
    mock_client_class.return_value = mock_client

    results = search_papers(query="transformer", max_results=2000)

    assert isinstance(results, list)


# ─── Test 9: Filter withdrawn papers ────────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_filters_withdrawn_papers(mock_sleep, mock_client_class):
    """Papers with [WITHDRAWN] in abstract must be ignored."""
    withdrawn = make_mock_paper(arxiv_id="0000.0000", title="Withdrawn Paper")
    withdrawn.summary = "[WITHDRAWN] This paper has been withdrawn by the authors."

    good = make_mock_paper(arxiv_id="2010.11929", title="Good Paper")

    mock_client = MagicMock()
    mock_client.results.return_value = iter([withdrawn, good])
    mock_client_class.return_value = mock_client

    results = search_papers(query="transformer", max_results=5)

    assert len(results) == 1
    assert results[0]["id"] == "2010.11929"


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_filters_withdrawn_case_insensitive(mock_sleep, mock_client_class):
    """[withdrawn] lowercase must also be filtered."""
    withdrawn = make_mock_paper(arxiv_id="0001.0001")
    withdrawn.summary = "[withdrawn] paper removed."

    mock_client = MagicMock()
    mock_client.results.return_value = iter([withdrawn])
    mock_client_class.return_value = mock_client

    results = search_papers(query="test", max_results=5)

    assert results == []


# ─── Test 10: skip missing published date ───────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_skips_paper_without_published_date(mock_sleep, mock_client_class):
    """year must remain int, so papers without published date are skipped."""
    no_date = make_mock_paper(arxiv_id="0001.0001", title="No Date")
    no_date.published = None

    good = make_mock_paper(arxiv_id="2010.11929", title="Good Paper")

    mock_client = MagicMock()
    mock_client.results.return_value = iter([no_date, good])
    mock_client_class.return_value = mock_client

    results = search_papers(query="transformer", max_results=5)

    assert len(results) == 1
    assert isinstance(results[0]["year"], int)
    assert results[0]["title"] == "Good Paper"


# ─── Test 11: fetches extra results after filtering ─────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Search")
@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_fetches_extra_results_after_filtering(mock_sleep, mock_client_class, mock_search_class):
    """Search should request extra raw results, then stop after enough valid papers."""
    withdrawn = make_mock_paper(arxiv_id="0001.0001")
    withdrawn.summary = "[WITHDRAWN]"

    empty = make_mock_paper(arxiv_id="0002.0002")
    empty.summary = "   "

    good_1 = make_mock_paper(arxiv_id="1001.0001")
    good_2 = make_mock_paper(arxiv_id="1002.0002")

    mock_client = MagicMock()
    mock_client.results.return_value = iter([withdrawn, empty, good_1, good_2])
    mock_client_class.return_value = mock_client

    results = search_papers(query="transformer", max_results=2)

    search_kwargs = mock_search_class.call_args[1]
    assert search_kwargs["max_results"] > 2
    assert len(results) == 2
    assert [paper["id"] for paper in results] == ["1001.0001", "1002.0002"]


# ─── Test 12: metadata field values ─────────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_metadata_values_correct(mock_sleep, mock_client_class):
    """Check each field has the correct type and value."""
    mock_paper = make_mock_paper(arxiv_id="2010.11929", title="Vision Transformer")
    mock_client = MagicMock()
    mock_client.results.return_value = iter([mock_paper])
    mock_client_class.return_value = mock_client

    results = search_papers(query="ViT", max_results=1)
    paper = results[0]

    assert paper["id"] == "2010.11929"
    assert paper["title"] == "Vision Transformer"
    assert isinstance(paper["authors"], list)
    assert paper["year"] == 2017
    assert isinstance(paper["abstract"], str) and len(paper["abstract"]) > 0
    assert paper["pdf_url"].startswith("https://")
    assert isinstance(paper["categories"], list)


# ─── Test 13: validate_metadata_list ────────────────────────────────────────


def test_validate_metadata_list_valid():
    """validate_metadata_list passes with correctly formatted data."""
    valid_data = [
        {
            "id": "2010.11929",
            "title": "Test Paper",
            "authors": ["Alice", "Bob"],
            "year": 2021,
            "abstract": "An abstract.",
            "pdf_url": "https://arxiv.org/pdf/2010.11929",
            "categories": ["cs.AI"],
        }
    ]

    is_valid, errors = validate_metadata_list(valid_data)

    assert is_valid, f"Unexpected errors: {errors}"
    assert errors == []


def test_validate_metadata_list_missing_key():
    """validate_metadata_list fails when a key is missing."""
    bad_data = [{"id": "123", "title": "Only two keys"}]

    is_valid, errors = validate_metadata_list(bad_data)

    assert not is_valid
    assert len(errors) > 0


def test_validate_metadata_list_extra_key():
    """validate_metadata_list fails when a key outside REQUIRED_KEYS appears."""
    bad_data = [
        {
            "id": "2010.11929",
            "title": "Test Paper",
            "authors": ["Alice"],
            "year": 2021,
            "abstract": "An abstract.",
            "pdf_url": "https://arxiv.org/pdf/2010.11929",
            "categories": ["cs.AI"],
            "extra": "not allowed",
        }
    ]

    is_valid, errors = validate_metadata_list(bad_data)

    assert not is_valid
    assert any("extra" in error for error in errors)


def test_validate_metadata_list_rejects_none_year():
    """year must be int, not None."""
    bad_data = [
        {
            "id": "2010.11929",
            "title": "Test Paper",
            "authors": ["Alice"],
            "year": None,
            "abstract": "An abstract.",
            "pdf_url": "https://arxiv.org/pdf/2010.11929",
            "categories": ["cs.AI"],
        }
    ]

    is_valid, errors = validate_metadata_list(bad_data)

    assert not is_valid
    assert any("year" in error for error in errors)


# ─── Test 14: Retry on network timeout ──────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_retries_on_network_error(mock_sleep, mock_client_class):
    """On network error, must retry up to MAX_RETRIES times."""
    mock_client = MagicMock()
    mock_client.results.side_effect = [
        TimeoutError("Connection timeout"),
        iter([make_mock_paper()]),
    ]
    mock_client_class.return_value = mock_client

    results = search_papers(query="transformer", max_results=1)

    assert len(results) == 1
    assert mock_sleep.call_count >= 1


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_raises_after_max_retries(mock_sleep, mock_client_class):
    """After MAX_RETRIES failures, must raise exception."""
    mock_client = MagicMock()
    mock_client.results.side_effect = ConnectionError("Persistent network error")
    mock_client_class.return_value = mock_client

    with pytest.raises(ConnectionError, match="Persistent network error"):
        search_papers(query="transformer", max_results=1)

    assert mock_client.results.call_count == MAX_RETRIES


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_exponential_backoff_on_retry(mock_sleep, mock_client_class):
    """Sleep time increases exponentially (2**attempt) on retry."""
    mock_client = MagicMock()
    mock_client.results.side_effect = [
        TimeoutError("Timeout"),
        TimeoutError("Timeout"),
        iter([make_mock_paper()]),
    ]
    mock_client_class.return_value = mock_client

    results = search_papers(query="transformer", max_results=1)

    sleep_values = [call[0][0] for call in mock_sleep.call_args_list]
    assert len(results) == 1
    assert 1 in sleep_values
    assert 2 in sleep_values


# ─── Test 15: category_filter ───────────────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Search")
@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_category_filter_appended_to_query(mock_sleep, mock_client_class, mock_search_class):
    """category_filter must be appended to query as 'AND cat:...'"""
    mock_client = MagicMock()
    mock_client.results.return_value = iter([make_mock_paper()])
    mock_client_class.return_value = mock_client

    search_papers(query="transformer", max_results=1, category_filter="cs.AI")

    search_kwargs = mock_search_class.call_args[1]
    assert search_kwargs["query"] == "transformer AND cat:cs.AI"
