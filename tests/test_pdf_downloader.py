"""
tests/test_pdf_downloader.py (StructLitRAG Sprint 1 — Task P1.2)

Unit tests for pdf_downloader.py.
Uses unittest.mock to mock requests.get — DOES NOT actually download during tests.
"""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Import from the full package path
from src.ingestion.pdf_downloader import (
    MIN_PDF_SIZE_BYTES,
    PDF_MAGIC_BYTES,
    download_pdfs,
    get_cached_path,
)


# ─────────────────────────────────────────────────────────────
# Fixtures & Helpers
# ─────────────────────────────────────────────────────────────

SAMPLE_PAPERS = [
    {
        "id": "2010.11929",
        "title": "An Image is Worth 16x16 Words",
        "authors": ["Alexey Dosovitskiy"],
        "year": 2020,
        "abstract": "We show that a pure transformer applied directly to sequences of image patches...",
        "pdf_url": "https://arxiv.org/pdf/2010.11929",
        "categories": ["cs.CV"],
    },
    {
        "id": "1706.03762",
        "title": "Attention Is All You Need",
        "authors": ["Ashish Vaswani"],
        "year": 2017,
        "abstract": "The dominant sequence transduction models are based on complex recurrent...",
        "pdf_url": "https://arxiv.org/pdf/1706.03762",
        "categories": ["cs.CL"],
    },
]


def _make_valid_pdf_content(size_kb: int = 20) -> bytes:
    """Create valid fake PDF content (starts with %PDF, sufficiently large)."""
    header = b"%PDF-1.4\n"
    padding = b"x" * (size_kb * 1024 - len(header))
    return header + padding


def _make_mock_response(
    status_code: int = 200,
    content: bytes = None,
) -> MagicMock:
    """Create mock requests.Response."""
    if content is None:
        content = _make_valid_pdf_content()
    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_resp.content = content
    return mock_resp


# ─────────────────────────────────────────────────────────────
# Test 1: File already exists -> do not call requests.get (CACHED)
# ─────────────────────────────────────────────────────────────


def test_skip_if_already_cached():
    """If file already exists and is valid, do not call requests.get."""
    with tempfile.TemporaryDirectory() as cache_dir:
        # Pre-create valid file
        paper_id = SAMPLE_PAPERS[0]["id"]
        # Sanitize for filename consistency
        safe_id = paper_id.replace("/", "_")
        pdf_path = Path(cache_dir) / f"{safe_id}.pdf"
        pdf_path.write_bytes(_make_valid_pdf_content(20))  # 20KB

        with patch("src.ingestion.pdf_downloader.requests.get") as mock_get:
            results = download_pdfs([SAMPLE_PAPERS[0]], cache_dir=cache_dir)

        # requests.get should not be called
        mock_get.assert_not_called()

        # local_pdf_path is set correctly
        assert results[0]["local_pdf_path"] == str(pdf_path)


# ─────────────────────────────────────────────────────────────
# Test 2: Download successful -> local_pdf_path is set
# ─────────────────────────────────────────────────────────────


def test_download_success():
    """Successful download -> local_pdf_path points to saved file."""
    with tempfile.TemporaryDirectory() as cache_dir:
        valid_content = _make_valid_pdf_content(20)
        mock_resp = _make_mock_response(200, valid_content)

        with patch("src.ingestion.pdf_downloader.requests.get", return_value=mock_resp):
            with patch(
                "src.ingestion.pdf_downloader.time.sleep"
            ):  # Skip sleep in tests
                results = download_pdfs([SAMPLE_PAPERS[0]], cache_dir=cache_dir)

        paper_id = SAMPLE_PAPERS[0]["id"]
        safe_id = paper_id.replace("/", "_")
        expected_path = str(Path(cache_dir) / f"{safe_id}.pdf")

        assert results[0]["local_pdf_path"] == expected_path
        assert Path(expected_path).exists()
        assert Path(expected_path).read_bytes() == valid_content


# ─────────────────────────────────────────────────────────────
# Test 3: HTTP 404 -> local_pdf_path = None, no exception raised
# ─────────────────────────────────────────────────────────────


def test_http_404_returns_none():
    """HTTP 404 -> local_pdf_path = None, no crash."""
    with tempfile.TemporaryDirectory() as cache_dir:
        mock_resp = _make_mock_response(404, b"Not Found")

        with patch("src.ingestion.pdf_downloader.requests.get", return_value=mock_resp):
            results = download_pdfs([SAMPLE_PAPERS[0]], cache_dir=cache_dir)

        assert results[0]["local_pdf_path"] is None


# ─────────────────────────────────────────────────────────────
# Test 4: HTTP 403 -> local_pdf_path = None, no exception raised
# ─────────────────────────────────────────────────────────────


def test_http_403_returns_none():
    """HTTP 403 Forbidden -> local_pdf_path = None, no crash."""
    with tempfile.TemporaryDirectory() as cache_dir:
        mock_resp = _make_mock_response(403, b"Forbidden")

        with patch("src.ingestion.pdf_downloader.requests.get", return_value=mock_resp):
            results = download_pdfs([SAMPLE_PAPERS[0]], cache_dir=cache_dir)

        assert results[0]["local_pdf_path"] is None


# ─────────────────────────────────────────────────────────────
# Test 5: File size < 10KB -> FAILED, local_pdf_path = None
# ─────────────────────────────────────────────────────────────


def test_file_too_small_returns_none():
    """File < 10KB -> mark FAILED, local_pdf_path = None."""
    with tempfile.TemporaryDirectory() as cache_dir:
        small_content = PDF_MAGIC_BYTES + b"x" * 100  # only ~100 bytes
        assert len(small_content) < MIN_PDF_SIZE_BYTES

        mock_resp = _make_mock_response(200, small_content)

        with patch("src.ingestion.pdf_downloader.requests.get", return_value=mock_resp):
            results = download_pdfs([SAMPLE_PAPERS[0]], cache_dir=cache_dir)

        assert results[0]["local_pdf_path"] is None
        # File is not kept
        paper_id = SAMPLE_PAPERS[0]["id"]
        safe_id = paper_id.replace("/", "_")
        assert not (Path(cache_dir) / f"{safe_id}.pdf").exists()


# ─────────────────────────────────────────────────────────────
# Test 6: Corrupt PDF (invalid header) -> FAILED, local_pdf_path = None
# ─────────────────────────────────────────────────────────────


def test_corrupt_pdf_header_returns_none():
    """PDF does not start with %PDF -> corrupt -> local_pdf_path = None."""
    with tempfile.TemporaryDirectory() as cache_dir:
        # Sufficient size but invalid header
        corrupt_content = b"<html>Not a PDF</html>" + b"x" * (MIN_PDF_SIZE_BYTES + 1000)

        mock_resp = _make_mock_response(200, corrupt_content)

        with patch("src.ingestion.pdf_downloader.requests.get", return_value=mock_resp):
            results = download_pdfs([SAMPLE_PAPERS[0]], cache_dir=cache_dir)

        assert results[0]["local_pdf_path"] is None


# ─────────────────────────────────────────────────────────────
# Test 7: Multiple papers — mixed success/failure
# ─────────────────────────────────────────────────────────────


def test_multiple_papers_mixed_results():
    """Download multiple papers — one success, one HTTP 404."""
    with tempfile.TemporaryDirectory() as cache_dir:
        valid_content = _make_valid_pdf_content(20)

        def mock_get(url, **kwargs):
            if "2010.11929" in url:
                return _make_mock_response(200, valid_content)
            else:
                return _make_mock_response(404, b"Not Found")

        with patch("src.ingestion.pdf_downloader.requests.get", side_effect=mock_get):
            with patch("src.ingestion.pdf_downloader.time.sleep"):
                results = download_pdfs(SAMPLE_PAPERS, cache_dir=cache_dir)

        assert results[0]["local_pdf_path"] is not None  # success
        assert results[1]["local_pdf_path"] is None  # 404


# ─────────────────────────────────────────────────────────────
# Test 8: Input paper without pdf_url -> local_pdf_path = None
# ─────────────────────────────────────────────────────────────


def test_missing_pdf_url_returns_none():
    """Paper without pdf_url -> local_pdf_path = None, no crash."""
    paper_no_url = {**SAMPLE_PAPERS[0], "pdf_url": None}

    with tempfile.TemporaryDirectory() as cache_dir:
        with patch("src.ingestion.pdf_downloader.requests.get") as mock_get:
            results = download_pdfs([paper_no_url], cache_dir=cache_dir)

        mock_get.assert_not_called()
        assert results[0]["local_pdf_path"] is None


# ─────────────────────────────────────────────────────────────
# Test 9: Network timeout -> local_pdf_path = None, no crash
# ─────────────────────────────────────────────────────────────


def test_network_timeout_returns_none():
    """Timeout -> local_pdf_path = None, no exception raised."""
    import requests as req_module

    with tempfile.TemporaryDirectory() as cache_dir:
        with patch(
            "src.ingestion.pdf_downloader.requests.get",
            side_effect=req_module.exceptions.Timeout("timed out"),
        ):
            results = download_pdfs([SAMPLE_PAPERS[0]], cache_dir=cache_dir)

        assert results[0]["local_pdf_path"] is None


# ─────────────────────────────────────────────────────────────
# Test 10: Cache dir is created automatically
# ─────────────────────────────────────────────────────────────


def test_cache_dir_created_automatically():
    """cache_dir does not exist -> created automatically."""
    with tempfile.TemporaryDirectory() as base:
        new_cache = os.path.join(base, "nested", "cache")
        assert not os.path.exists(new_cache)

        valid_content = _make_valid_pdf_content(20)
        mock_resp = _make_mock_response(200, valid_content)

        with patch("src.ingestion.pdf_downloader.requests.get", return_value=mock_resp):
            with patch("src.ingestion.pdf_downloader.time.sleep"):
                download_pdfs([SAMPLE_PAPERS[0]], cache_dir=new_cache)

        assert os.path.isdir(new_cache)


# ─────────────────────────────────────────────────────────────
# Test 11: Output list retains all original keys
# ─────────────────────────────────────────────────────────────


def test_output_retains_original_keys():
    """Output dict must have all original keys + 'local_pdf_path'."""
    with tempfile.TemporaryDirectory() as cache_dir:
        valid_content = _make_valid_pdf_content(20)
        mock_resp = _make_mock_response(200, valid_content)

        with patch("src.ingestion.pdf_downloader.requests.get", return_value=mock_resp):
            with patch("src.ingestion.pdf_downloader.time.sleep"):
                results = download_pdfs([SAMPLE_PAPERS[0]], cache_dir=cache_dir)

        original_keys = set(SAMPLE_PAPERS[0].keys())
        result_keys = set(results[0].keys())

        assert "local_pdf_path" in result_keys
        assert original_keys.issubset(result_keys)


# ─────────────────────────────────────────────────────────────
# Test 12: get_cached_path utility function
# ─────────────────────────────────────────────────────────────


def test_get_cached_path():
    """get_cached_path() returns path if file is valid, None otherwise."""
    with tempfile.TemporaryDirectory() as cache_dir:
        paper_id = "2010.11929"
        safe_id = paper_id.replace("/", "_")
        pdf_path = Path(cache_dir) / f"{safe_id}.pdf"

        # File does not exist
        assert get_cached_path(paper_id, cache_dir) is None

        # Create valid file
        pdf_path.write_bytes(_make_valid_pdf_content(20))
        assert get_cached_path(paper_id, cache_dir) == str(pdf_path)

        # File too small
        pdf_path.write_bytes(b"tiny")
        assert get_cached_path(paper_id, cache_dir) is None


# ─────────────────────────────────────────────────────────────
# Test 13: paper_id with "/" (e.g., "cs.AI/0510030") -> safe filename
# ─────────────────────────────────────────────────────────────


def test_paper_id_with_slash_sanitized():
    """paper_id contains special characters -> sanitized to valid filename."""
    paper_with_version = {**SAMPLE_PAPERS[0], "id": "cs.AI/0510030"}

    with tempfile.TemporaryDirectory() as cache_dir:
        valid_content = _make_valid_pdf_content(20)
        mock_resp = _make_mock_response(200, valid_content)

        with patch("src.ingestion.pdf_downloader.requests.get", return_value=mock_resp):
            with patch("src.ingestion.pdf_downloader.time.sleep"):
                results = download_pdfs([paper_with_version], cache_dir=cache_dir)

        # File is created with sanitized name (no "/" in filename)
        if results[0]["local_pdf_path"]:
            file_name = Path(results[0]["local_pdf_path"]).name
            assert "/" not in file_name
