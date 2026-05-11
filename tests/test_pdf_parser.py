import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Path bootstrap – makes "from src.ingestion.pdf_parser import parse_pdf" work
# regardless of where pytest is invoked from.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.ingestion.pdf_parser import parse_pdf  # noqa: E402

# ---------------------------------------------------------------------------
# Fixture paths
# ---------------------------------------------------------------------------
_FIXTURES_DIR = Path(__file__).parent / "fixtures"

_TEXT_PDF = _FIXTURES_DIR / "1512.03385v1.pdf"      # ResNet – text-heavy, 2-column
_SCANNED_PDF = _FIXTURES_DIR / "0501147v2.pdf"       # Very short / scanned
_MISSING_PDF = _FIXTURES_DIR / "does_not_exist_999.pdf"

# ---------------------------------------------------------------------------
# Required output keys
# ---------------------------------------------------------------------------
_REQUIRED_KEYS = {"paper_id", "full_text", "page_count", "is_scanned", "char_count"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _assert_required_keys(result: dict) -> None:
    """Assert that every required key is present in the result dict."""
    missing = _REQUIRED_KEYS - result.keys()
    assert not missing, f"Result dict is missing required keys: {missing}"


# ---------------------------------------------------------------------------
# Fixtures – skip guards so the suite fails clearly when files are absent
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def text_pdf_path() -> Path:
    if not _TEXT_PDF.exists():
        pytest.skip(
            f"Fixture file not found: {_TEXT_PDF}. "
            "Place 1512.03385v1.pdf in tests/fixtures/ to run this test."
        )
    return _TEXT_PDF


@pytest.fixture(scope="session")
def scanned_pdf_path() -> Path:
    if not _SCANNED_PDF.exists():
        pytest.skip(
            f"Fixture file not found: {_SCANNED_PDF}. "
            "Place 0501147v2.pdf in tests/fixtures/ to run this test."
        )
    return _SCANNED_PDF


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestParseValidTextPdf:
    """Tests for a well-formed, text-based, 2-column PDF (ResNet paper)."""

    def test_returns_non_none(self, text_pdf_path: Path) -> None:
        result = parse_pdf(str(text_pdf_path))
        assert result is not None, "parse_pdf returned None for a valid text PDF"

    def test_all_required_keys_present(self, text_pdf_path: Path) -> None:
        result = parse_pdf(str(text_pdf_path))
        assert result is not None
        _assert_required_keys(result)

    def test_paper_id_matches_stem(self, text_pdf_path: Path) -> None:
        result = parse_pdf(str(text_pdf_path))
        assert result is not None
        assert result["paper_id"] == "1512.03385v1", (
            f"Expected paper_id '1512.03385v1', got '{result['paper_id']}'"
        )

    def test_is_not_scanned(self, text_pdf_path: Path) -> None:
        result = parse_pdf(str(text_pdf_path))
        assert result is not None
        assert result["is_scanned"] is False, (
            "Expected is_scanned=False for a text-based PDF"
        )

    def test_char_count_positive(self, text_pdf_path: Path) -> None:
        result = parse_pdf(str(text_pdf_path))
        assert result is not None
        assert result["char_count"] > 0, (
            "char_count should be > 0 for a text-based PDF"
        )

    def test_page_count_positive(self, text_pdf_path: Path) -> None:
        result = parse_pdf(str(text_pdf_path))
        assert result is not None
        assert result["page_count"] > 0, (
            "page_count should be > 0 for a valid PDF"
        )

    def test_full_text_non_empty(self, text_pdf_path: Path) -> None:
        result = parse_pdf(str(text_pdf_path))
        assert result is not None
        assert isinstance(result["full_text"], str)
        assert len(result["full_text"]) > 0, (
            "full_text should not be empty for a text-based PDF"
        )

    def test_char_count_consistent_with_full_text(self, text_pdf_path: Path) -> None:
        result = parse_pdf(str(text_pdf_path))
        assert result is not None
        assert result["char_count"] == len(result["full_text"]), (
            "char_count must equal len(full_text) for a non-scanned PDF"
        )

    def test_full_text_type_is_str(self, text_pdf_path: Path) -> None:
        result = parse_pdf(str(text_pdf_path))
        assert result is not None
        assert isinstance(result["full_text"], str), (
            "full_text must be a str"
        )

    def test_page_count_type_is_int(self, text_pdf_path: Path) -> None:
        result = parse_pdf(str(text_pdf_path))
        assert result is not None
        assert isinstance(result["page_count"], int), (
            "page_count must be an int"
        )


class TestParseShortOrScannedPdf:
    """Tests for a scanned / near-empty PDF that should trigger the scanned branch."""

    def test_returns_non_none(self, scanned_pdf_path: Path) -> None:
        result = parse_pdf(str(scanned_pdf_path))
        assert result is not None, "parse_pdf returned None for the scanned fixture"

    def test_all_required_keys_present(self, scanned_pdf_path: Path) -> None:
        result = parse_pdf(str(scanned_pdf_path))
        assert result is not None
        _assert_required_keys(result)

    def test_paper_id_matches_stem(self, scanned_pdf_path: Path) -> None:
        result = parse_pdf(str(scanned_pdf_path))
        assert result is not None
        assert result["paper_id"] == "0501147v2", (
            f"Expected paper_id '0501147v2', got '{result['paper_id']}'"
        )

    def test_is_scanned_true(self, scanned_pdf_path: Path) -> None:
        result = parse_pdf(str(scanned_pdf_path))
        assert result is not None
        assert result["is_scanned"] is True, (
            "Expected is_scanned=True for a scanned/short PDF"
        )

    def test_full_text_is_empty_string(self, scanned_pdf_path: Path) -> None:
        result = parse_pdf(str(scanned_pdf_path))
        assert result is not None
        assert result["full_text"] == "", (
            "full_text must be an empty string for a scanned PDF"
        )

    def test_char_count_reflects_raw_characters(self, scanned_pdf_path: Path) -> None:
        """
        For scanned PDFs the char_count returned is the raw character count
        accumulated before the scanned-detection cutoff, not len(full_text).
        It may be > 0 even though full_text is wiped.
        """
        result = parse_pdf(str(scanned_pdf_path))
        assert result is not None
        assert isinstance(result["char_count"], int), (
            "char_count must be an int"
        )
        assert result["char_count"] >= 0, (
            "char_count must not be negative"
        )

    def test_page_count_positive(self, scanned_pdf_path: Path) -> None:
        result = parse_pdf(str(scanned_pdf_path))
        assert result is not None
        assert result["page_count"] > 0, (
            "page_count should be > 0 even for a scanned PDF"
        )


class TestParseNonExistentFile:
    """Tests for graceful handling of missing / invalid paths."""

    def test_missing_file_returns_none(self) -> None:
        result = parse_pdf(str(_MISSING_PDF))
        assert result is None, (
            "parse_pdf must return None when the file does not exist"
        )

    def test_empty_string_path_returns_none(self) -> None:
        result = parse_pdf("")
        assert result is None, (
            "parse_pdf must return None for an empty path string"
        )

    def test_directory_path_returns_none(self, tmp_path: Path) -> None:
        """Passing a directory instead of a file should not crash."""
        result = parse_pdf(str(tmp_path))
        assert result is None, (
            "parse_pdf must return None when the path points to a directory"
        )

    def test_return_type_is_none_not_exception(self) -> None:
        """Verify no exception is raised - the function must swallow the error."""
        try:
            result = parse_pdf(str(_MISSING_PDF))
        except Exception as exc:  # noqa: BLE001
            pytest.fail(
                f"parse_pdf raised an unexpected exception for a missing file: {exc}"
            )
        assert result is None