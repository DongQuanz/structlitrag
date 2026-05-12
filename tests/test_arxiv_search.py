"""
tests/test_arxiv_search.py — Unit Tests for SCRUM-7 (task P1)

Run: pytest tests/test_arxiv_search.py -v
"""

import os
import sys
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ingestion.arxiv_search import (
    MAX_RETRIES,
    REQUIRED_KEYS,
    SLEEP_BETWEEN_CALLS,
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
    paper = results[0]
    assert set(paper.keys()) == set(REQUIRED_KEYS), (
        f"Missing keys: {set(REQUIRED_KEYS) - set(paper.keys())}"
    )


# ─── Test 2: max_results is respected (len(results) <= max_results) ─────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_max_results_respected(mock_sleep, mock_client_class):
    """len(results) must not exceed max_results."""
    max_results = 3
    mock_client = MagicMock()
    # Return more than max_results to test the guard
    mock_client.results.return_value = iter(
        [make_mock_paper(arxiv_id=f"200{i}.1111{i}") for i in range(10)]
    )
    mock_client_class.return_value = mock_client

    results = search_papers(query="deep learning", max_results=max_results)

    assert len(results) <= max_results, (
        f"Results length ({len(results)}) exceeds max_results ({max_results})"
    )


# ─── Test 3: no empty abstract in results ───────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_no_empty_abstract_in_results(mock_sleep, mock_client_class):
    """No paper with an empty abstract should be in the returned results."""
    empty_abstract = make_mock_paper(arxiv_id="1111.1111", title="No Abstract")
    empty_abstract.summary = "   "  # whitespace only

    good = make_mock_paper(arxiv_id="2010.11929", title="Good Paper")

    mock_client = MagicMock()
    mock_client.results.return_value = iter([empty_abstract, good])
    mock_client_class.return_value = mock_client

    results = search_papers(query="BERT", max_results=5)

    for paper in results:
        assert paper["abstract"].strip() != "", "Result contains a paper with an empty abstract"


# ─── Test 4: pdf_url format is https://arxiv.org/pdf/... ────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_pdf_url_format(mock_sleep, mock_client_class):
    """pdf_url must have the format https://arxiv.org/pdf/<id>"""
    paper = make_mock_paper(arxiv_id="2010.11929v2")
    paper.pdf_url = "https://old-url.arxiv.org/something/else"  # Old URL should be ignored
    paper.get_short_id = MagicMock(return_value="2010.11929v2")

    mock_client = MagicMock()
    mock_client.results.return_value = iter([paper])
    mock_client_class.return_value = mock_client

    results = search_papers(query="ViT", max_results=1)

    assert results[0]["pdf_url"].startswith("https://arxiv.org/pdf/"), (
        f"pdf_url format is incorrect: {results[0]['pdf_url']}"
    )
    assert results[0]["pdf_url"] == "https://arxiv.org/pdf/2010.11929v2"
    # Must construct from ID, do not use the old paper.pdf_url
    assert results[0]["pdf_url"] != "https://old-url.arxiv.org/something/else"


# ─── Test 5: uses arxiv.Client() ────────────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_uses_arxiv_client(mock_sleep, mock_client_class):
    """Must use arxiv.Client(), not arxiv.Search() directly."""
    mock_client = MagicMock()
    mock_client.results.return_value = iter([make_mock_paper()])
    mock_client_class.return_value = mock_client

    search_papers(query="vision transformer", max_results=1)

    mock_client_class.assert_called_once()  # Client is initialized
    mock_client.results.assert_called_once()  # client.results() is called


# ─── Test 6: delay_seconds is configured in Client ──────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_client_uses_delay_seconds(mock_sleep, mock_client_class):
    """Must configure arxiv.Client with delay_seconds=SLEEP_BETWEEN_CALLS to avoid rate limit."""
    mock_client = MagicMock()
    mock_client.results.return_value = iter([make_mock_paper() for _ in range(3)])
    mock_client_class.return_value = mock_client

    search_papers(query="BERT", max_results=3)

    # Check if Client was instantiated with delay_seconds=0.4
    call_kwargs = mock_client_class.call_args[1]
    assert call_kwargs.get("delay_seconds") == SLEEP_BETWEEN_CALLS, (
        f"Expected delay_seconds={SLEEP_BETWEEN_CALLS}, got {call_kwargs.get('delay_seconds')}"
    )


# ─── Test 7: SLEEP_BETWEEN_CALLS = 0.4 ──────────────────────────────────────


def test_sleep_constant_value():
    """SLEEP_BETWEEN_CALLS must be 0.4 as per spec."""
    assert SLEEP_BETWEEN_CALLS == 0.4


# ─── Test 8: ValueError on empty query ──────────────────────────────────────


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


# ─── Test 9: max_results > 2000 → ValueError ────────────────────────────────


def test_raises_on_max_results_over_2000():
    """arXiv does not support more than 2000 results — must raise ValueError early."""
    with pytest.raises(ValueError, match="2000"):
        search_papers(query="transformer", max_results=2001)


def test_raises_on_max_results_exactly_limit():
    """max_results = 2000 must be accepted (no raise)."""
    # Only check validation, do not actually call API
    with (
        patch("src.ingestion.arxiv_search.arxiv.Client") as mock_client_class,
        patch("src.ingestion.arxiv_search.time.sleep"),
    ):
        mock_client = MagicMock()
        mock_client.results.return_value = iter([])
        mock_client_class.return_value = mock_client

        # Passing without raising is a success
        results = search_papers(query="transformer", max_results=2000)
        assert isinstance(results, list)


# ─── Test 10: Filter [WITHDRAWN] papers ─────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_filters_withdrawn_papers(mock_sleep, mock_client_class):
    """Papers with [WITHDRAWN] in abstract must be completely ignored."""
    withdrawn = make_mock_paper(arxiv_id="0000.0000", title="Withdrawn Paper")
    withdrawn.summary = "[WITHDRAWN] This paper has been withdrawn by the authors."

    good = make_mock_paper(arxiv_id="2010.11929", title="Good Paper")

    mock_client = MagicMock()
    mock_client.results.return_value = iter([withdrawn, good])
    mock_client_class.return_value = mock_client

    results = search_papers(query="transformer", max_results=5)

    assert len(results) == 1
    assert results[0]["id"] != "0000.0000"
    assert results[0]["title"] == "Good Paper"


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_filters_withdrawn_case_insensitive(mock_sleep, mock_client_class):
    """[withdrawn] (lowercase) must also be filtered."""
    withdrawn = make_mock_paper(arxiv_id="0001.0001")
    withdrawn.summary = "[withdrawn] paper removed."

    mock_client = MagicMock()
    mock_client.results.return_value = iter([withdrawn])
    mock_client_class.return_value = mock_client

    results = search_papers(query="test", max_results=5)
    assert results == []


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_all_withdrawn_returns_empty(mock_sleep, mock_client_class):
    """If all papers are withdrawn, return empty list (no crash)."""
    w1 = make_mock_paper(arxiv_id="0001.0001")
    w1.summary = "[WITHDRAWN]"
    w2 = make_mock_paper(arxiv_id="0002.0002")
    w2.summary = ""

    mock_client = MagicMock()
    mock_client.results.return_value = iter([w1, w2])
    mock_client_class.return_value = mock_client

    results = search_papers(query="withdrawn only", max_results=5)
    assert results == []


# ─── Test 11: metadata field values ─────────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_metadata_values_correct(mock_sleep, mock_client_class):
    """Check that each field has the correct type and value."""
    mock_paper = make_mock_paper(arxiv_id="2010.11929", title="Vision Transformer")
    mock_client = MagicMock()
    mock_client.results.return_value = iter([mock_paper])
    mock_client_class.return_value = mock_client

    results = search_papers(query="ViT", max_results=1)
    p = results[0]

    assert p["id"] == "2010.11929"
    assert p["title"] == "Vision Transformer"
    assert isinstance(p["authors"], list)
    assert p["year"] == 2017
    assert isinstance(p["abstract"], str) and len(p["abstract"]) > 0
    assert p["pdf_url"].startswith("https://")
    assert isinstance(p["categories"], list)


# ─── Test 12: validate_metadata_list ────────────────────────────────────────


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


def test_validate_metadata_list_none_value():
    """validate_metadata_list fails when an important field is None."""
    bad_data = [
        {
            "id": None,  # None is invalid
            "title": "Test",
            "authors": [],
            "year": 2021,
            "abstract": "Some text",
            "pdf_url": "https://arxiv.org/pdf/test",
            "categories": [],
        }
    ]
    is_valid, errors = validate_metadata_list(bad_data)
    assert not is_valid


# ─── Test 13: Retry on network timeout ──────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_retries_on_network_error(mock_sleep, mock_client_class):
    """On network error, must retry up to MAX_RETRIES times."""
    mock_client = MagicMock()
    # SỬA Ở ĐÂY: Ném TimeoutError thay vì Exception
    mock_client.results.side_effect = [
        TimeoutError("Connection timeout"),
        iter([make_mock_paper()]),
    ]
    mock_client_class.return_value = mock_client

    results = search_papers(query="transformer", max_results=1)

    # Must have results after retry
    assert len(results) == 1
    # Sleep must be called (for exponential backoff)
    assert mock_sleep.call_count >= 1


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_raises_after_max_retries(mock_sleep, mock_client_class):
    """After MAX_RETRIES failures, must raise exception."""
    mock_client = MagicMock()
    # SỬA Ở ĐÂY: Ném ConnectionError thay vì Exception
    mock_client.results.side_effect = ConnectionError("Persistent network error")
    mock_client_class.return_value = mock_client

    # SỬA Ở ĐÂY: Bắt ConnectionError thay vì Exception
    with pytest.raises(ConnectionError, match="Persistent network error"):
        search_papers(query="transformer", max_results=1)

    # Client.results must be called exactly MAX_RETRIES times
    assert mock_client.results.call_count == MAX_RETRIES


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_exponential_backoff_on_retry(mock_sleep, mock_client_class):
    """Sleep time increases exponentially (2**attempt) on retry."""
    mock_client = MagicMock()
    # SỬA Ở ĐÂY: Ném TimeoutError thay vì Exception
    mock_client.results.side_effect = [
        TimeoutError("Timeout"),
        TimeoutError("Timeout"),
        iter([make_mock_paper()]),
    ]
    mock_client_class.return_value = mock_client

    results = search_papers(query="transformer", max_results=1)
    assert len(results) == 1

    # Extract backoff sleeps (2**0=1, 2**1=2)
    sleep_values = [call[0][0] for call in mock_sleep.call_args_list]
    assert 1 in sleep_values, f"Missing backoff sleep(1): {sleep_values}"  # 2**0
    assert 2 in sleep_values, f"Missing backoff sleep(2): {sleep_values}"  # 2**1


# ─── Test 14: category_filter ───────────────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Search")
@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_category_filter_appended_to_query(mock_sleep, mock_client_class, mock_search_class):
    """category_filter must be appended to query as 'AND cat:...'"""
    mock_client = MagicMock()
    mock_client.results.return_value = iter([make_mock_paper()])
    mock_client_class.return_value = mock_client

    mock_search_instance = MagicMock()
    mock_search_class.return_value = mock_search_instance

    search_papers(query="transformer", max_results=1, category_filter="cs.AI")

    # Check the query passed to arxiv.Search
    call_kwargs = mock_search_class.call_args
    actual_query = call_kwargs[1].get("query") or call_kwargs[0][0]
    assert "cs.AI" in actual_query
    assert "AND cat:cs.AI" in actual_query


# ─── Test 15: correct number of papers returned ─────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_returns_correct_number_of_papers(mock_sleep, mock_client_class):
    """Return the exact number of papers specified by max_results."""
    n = 5
    mock_client = MagicMock()
    mock_client.results.return_value = iter(
        [make_mock_paper(arxiv_id=f"200{i}.1111{i}") for i in range(n)]
    )
    mock_client_class.return_value = mock_client

    results = search_papers(query="deep learning", max_results=n)
    assert len(results) == n