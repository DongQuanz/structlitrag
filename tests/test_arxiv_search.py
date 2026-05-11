"""
tests/test_arxiv_search.py — Unit Tests cho SCRUM-7 (task P1)

Chạy: pytest tests/test_arxiv_search.py -v
"""

import os
import sys
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

# Thêm src vào path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ingestion.arxiv_search import (
    MAX_RETRIES,
    REQUIRED_KEYS,
    SLEEP_BETWEEN_CALLS,
    search_papers,
    validate_metadata_list,
)

# ─── Fixture: tạo mock paper ────────────────────────────────────────────────


def make_mock_paper(arxiv_id="2010.11929", title="Attention Is All You Need"):
    """Tạo một mock arxiv.Result để dùng trong test."""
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


# ─── Test 1: trả về đúng 7 keys ─────────────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_returns_7_required_keys(mock_sleep, mock_client_class):
    """Kết quả phải có đúng 7 keys bắt buộc."""
    mock_client = MagicMock()
    mock_client.results.return_value = iter([make_mock_paper()])
    mock_client_class.return_value = mock_client

    results = search_papers(query="attention transformer", max_results=1)

    assert len(results) == 1
    paper = results[0]
    assert set(paper.keys()) == set(REQUIRED_KEYS), (
        f"Thiếu keys: {set(REQUIRED_KEYS) - set(paper.keys())}"
    )


# ─── Test 2: max_results được tôn trọng (len(results) <= max_results) ────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_max_results_respected(mock_sleep, mock_client_class):
    """len(results) không được vượt quá max_results."""
    max_results = 3
    mock_client = MagicMock()
    # Trả về nhiều hơn max_results để kiểm tra guard
    mock_client.results.return_value = iter(
        [make_mock_paper(arxiv_id=f"200{i}.1111{i}") for i in range(10)]
    )
    mock_client_class.return_value = mock_client

    results = search_papers(query="deep learning", max_results=max_results)

    assert len(results) <= max_results, (
        f"Kết quả ({len(results)}) vượt quá max_results ({max_results})"
    )


# ─── Test 3: không có abstract rỗng trong kết quả ───────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_no_empty_abstract_in_results(mock_sleep, mock_client_class):
    """Không có paper nào với abstract rỗng trong kết quả trả về."""
    empty_abstract = make_mock_paper(arxiv_id="1111.1111", title="No Abstract")
    empty_abstract.summary = "   "  # whitespace only

    good = make_mock_paper(arxiv_id="2010.11929", title="Good Paper")

    mock_client = MagicMock()
    mock_client.results.return_value = iter([empty_abstract, good])
    mock_client_class.return_value = mock_client

    results = search_papers(query="BERT", max_results=5)

    for paper in results:
        assert paper["abstract"].strip() != "", "Kết quả chứa paper có abstract rỗng"


# ─── Test 4: pdf_url có dạng https://arxiv.org/pdf/... ──────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_pdf_url_format(mock_sleep, mock_client_class):
    """pdf_url phải có format https://arxiv.org/pdf/<id>"""
    paper = make_mock_paper(arxiv_id="2010.11929v2")
    paper.pdf_url = "https://old-url.arxiv.org/something/else"  # URL cũ bị bỏ qua
    paper.get_short_id = MagicMock(return_value="2010.11929v2")

    mock_client = MagicMock()
    mock_client.results.return_value = iter([paper])
    mock_client_class.return_value = mock_client

    results = search_papers(query="ViT", max_results=1)

    assert results[0]["pdf_url"].startswith("https://arxiv.org/pdf/"), (
        f"pdf_url không đúng format: {results[0]['pdf_url']}"
    )
    assert results[0]["pdf_url"] == "https://arxiv.org/pdf/2010.11929v2"
    # Phải dùng construct từ ID, không dùng paper.pdf_url cũ
    assert results[0]["pdf_url"] != "https://old-url.arxiv.org/something/else"


# ─── Test 5: dùng arxiv.Client() ────────────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_uses_arxiv_client(mock_sleep, mock_client_class):
    """Phải dùng arxiv.Client(), không dùng arxiv.Search() trực tiếp."""
    mock_client = MagicMock()
    mock_client.results.return_value = iter([make_mock_paper()])
    mock_client_class.return_value = mock_client

    search_papers(query="vision transformer", max_results=1)

    mock_client_class.assert_called_once()  # Client được khởi tạo
    mock_client.results.assert_called_once()  # client.results() được gọi


# ─── Test 6: time.sleep(0.4) được gọi ──────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_has_sleep_between_calls(mock_sleep, mock_client_class):
    """Phải có time.sleep(SLEEP_BETWEEN_CALLS) để tránh rate limit."""
    mock_client = MagicMock()
    mock_client.results.return_value = iter([make_mock_paper() for _ in range(3)])
    mock_client_class.return_value = mock_client

    search_papers(query="BERT", max_results=3)

    assert mock_sleep.call_count >= 1
    # Ít nhất một lần sleep phải là SLEEP_BETWEEN_CALLS (0.4)
    sleep_values = [call[0][0] for call in mock_sleep.call_args_list]
    assert SLEEP_BETWEEN_CALLS in sleep_values, (
        f"Không tìm thấy sleep({SLEEP_BETWEEN_CALLS}) trong {sleep_values}"
    )


# ─── Test 7: SLEEP_BETWEEN_CALLS = 0.4 ──────────────────────────────────────


def test_sleep_constant_value():
    """SLEEP_BETWEEN_CALLS phải là 0.4 theo spec."""
    assert SLEEP_BETWEEN_CALLS == 0.4


# ─── Test 8: ValueError khi query rỗng ──────────────────────────────────────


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
    """arXiv không hỗ trợ quá 2000 kết quả — phải raise ValueError sớm."""
    with pytest.raises(ValueError, match="2000"):
        search_papers(query="transformer", max_results=2001)


def test_raises_on_max_results_exactly_limit():
    """max_results = 2000 phải được chấp nhận (không raise)."""
    # Chỉ kiểm tra validation, không thực sự call API
    with (
        patch("src.ingestion.arxiv_search.arxiv.Client") as mock_client_class,
        patch("src.ingestion.arxiv_search.time.sleep"),
    ):
        mock_client = MagicMock()
        mock_client.results.return_value = iter([])
        mock_client_class.return_value = mock_client

        # Không raise là pass
        results = search_papers(query="transformer", max_results=2000)
        assert isinstance(results, list)


# ─── Test 10: Lọc paper [WITHDRAWN] ─────────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_filters_withdrawn_papers(mock_sleep, mock_client_class):
    """Paper có [WITHDRAWN] trong abstract phải bị bỏ qua hoàn toàn."""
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
    """[withdrawn] (lowercase) cũng phải bị lọc."""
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
    """Nếu tất cả paper đều bị withdrawn, trả về list rỗng (không crash)."""
    w1 = make_mock_paper(arxiv_id="0001.0001")
    w1.summary = "[WITHDRAWN]"
    w2 = make_mock_paper(arxiv_id="0002.0002")
    w2.summary = ""

    mock_client = MagicMock()
    mock_client.results.return_value = iter([w1, w2])
    mock_client_class.return_value = mock_client

    results = search_papers(query="withdrawn only", max_results=5)
    assert results == []


# ─── Test 11: giá trị các fields ────────────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_metadata_values_correct(mock_sleep, mock_client_class):
    """Kiểm tra từng field có giá trị đúng kiểu."""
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
    """validate_metadata_list pass với data đúng format."""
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
    assert is_valid, f"Lỗi không mong đợi: {errors}"
    assert errors == []


def test_validate_metadata_list_missing_key():
    """validate_metadata_list fail khi thiếu key."""
    bad_data = [{"id": "123", "title": "Only two keys"}]
    is_valid, errors = validate_metadata_list(bad_data)
    assert not is_valid
    assert len(errors) > 0


def test_validate_metadata_list_none_value():
    """validate_metadata_list fail khi field quan trọng là None."""
    bad_data = [
        {
            "id": None,  # None không hợp lệ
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


# ─── Test 13: Retry khi network timeout ─────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_retries_on_network_error(mock_sleep, mock_client_class):
    """Khi gặp lỗi network, phải retry tối đa MAX_RETRIES lần."""
    mock_client = MagicMock()
    # Lần đầu raise exception, lần sau trả về kết quả bình thường
    mock_client.results.side_effect = [
        Exception("Connection timeout"),
        iter([make_mock_paper()]),
    ]
    mock_client_class.return_value = mock_client

    results = search_papers(query="transformer", max_results=1)

    # Sau khi retry, phải có kết quả
    assert len(results) == 1
    # Sleep phải được gọi (bao gồm cả backoff sleep)
    assert mock_sleep.call_count >= 1


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_raises_after_max_retries(mock_sleep, mock_client_class):
    """Sau MAX_RETRIES lần thất bại, phải raise exception."""
    mock_client = MagicMock()
    mock_client.results.side_effect = Exception("Persistent network error")
    mock_client_class.return_value = mock_client

    with pytest.raises(Exception, match="Persistent network error"):
        search_papers(query="transformer", max_results=1)

    # Client.results phải được gọi đúng MAX_RETRIES lần
    assert mock_client.results.call_count == MAX_RETRIES


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_exponential_backoff_on_retry(mock_sleep, mock_client_class):
    """Sleep thời gian tăng dần theo 2**attempt khi retry."""
    mock_client = MagicMock()
    mock_client.results.side_effect = [
        Exception("Timeout"),
        Exception("Timeout"),
        iter([make_mock_paper()]),
    ]
    mock_client_class.return_value = mock_client

    results = search_papers(query="transformer", max_results=1)
    assert len(results) == 1

    # Tách các backoff sleep (2**0=1, 2**1=2) khỏi rate-limit sleep (0.4)
    sleep_values = [call[0][0] for call in mock_sleep.call_args_list]
    assert 1 in sleep_values, f"Thiếu backoff sleep(1): {sleep_values}"  # 2**0
    assert 2 in sleep_values, f"Thiếu backoff sleep(2): {sleep_values}"  # 2**1


# ─── Test 14: category_filter ───────────────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Search")
@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_category_filter_appended_to_query(mock_sleep, mock_client_class, mock_search_class):
    """category_filter phải được append vào query dưới dạng 'AND cat:...'"""
    mock_client = MagicMock()
    mock_client.results.return_value = iter([make_mock_paper()])
    mock_client_class.return_value = mock_client

    mock_search_instance = MagicMock()
    mock_search_class.return_value = mock_search_instance

    search_papers(query="transformer", max_results=1, category_filter="cs.AI")

    # Kiểm tra query được truyền vào arxiv.Search
    call_kwargs = mock_search_class.call_args
    actual_query = call_kwargs[1].get("query") or call_kwargs[0][0]
    assert "cs.AI" in actual_query
    assert "AND cat:cs.AI" in actual_query


# ─── Test 15: n papers đúng số lượng ────────────────────────────────────────


@patch("src.ingestion.arxiv_search.arxiv.Client")
@patch("src.ingestion.arxiv_search.time.sleep")
def test_returns_correct_number_of_papers(mock_sleep, mock_client_class):
    """Trả về đúng số paper theo max_results."""
    n = 5
    mock_client = MagicMock()
    mock_client.results.return_value = iter(
        [make_mock_paper(arxiv_id=f"200{i}.1111{i}") for i in range(n)]
    )
    mock_client_class.return_value = mock_client

    results = search_papers(query="deep learning", max_results=n)
    assert len(results) == n
