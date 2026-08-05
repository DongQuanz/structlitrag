"""
Unit tests for the academic PDF parsing module.

These tests focus on PDF text extraction, scanned-document detection, output
schema stability, text-cleaning behavior, and error handling for invalid input
paths. Synthetic PDF fixtures are used because PDF parsing depends on actual
page layout, text blocks, and document structure.
"""

import json
import re
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
# Allow the tests to be executed from the project root or directly from the
# tests directory without requiring package installation.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.ingestion.pdf_parser import _clean_text, parse_pdf  # noqa: E402

# ---------------------------------------------------------------------------
# Fixture paths
# ---------------------------------------------------------------------------

_FIXTURES_DIR = Path(__file__).parent / "fixtures"

_TEXT_PDF = _FIXTURES_DIR / "synthetic_text_document.pdf"
_SCANNED_PDF = _FIXTURES_DIR / "synthetic_scanned_document.pdf"
_MISSING_PDF = _FIXTURES_DIR / "does_not_exist_999.pdf"

# ---------------------------------------------------------------------------
# Expected output schema
# ---------------------------------------------------------------------------

_REQUIRED_KEYS = {"paper_id", "full_text", "page_count", "is_scanned", "char_count"}
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHENATED_LINE_BREAK_RE = re.compile(r"[A-Za-z]-\n\s*[A-Za-z]")
_EXCESSIVE_NEWLINES_RE = re.compile(r"\n{3,}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_required_keys(result: dict) -> None:
    """Assert that the parser result contains every required output key."""
    missing = _REQUIRED_KEYS - result.keys()
    assert not missing, f"Result dict is missing required keys: {sorted(missing)}"


def _assert_common_schema(result: dict) -> None:
    """Assert stable field types shared by text-based and scanned documents."""
    _assert_required_keys(result)
    assert isinstance(result["paper_id"], str)
    assert result["paper_id"].strip(), "paper_id must be a non-empty string"
    assert isinstance(result["full_text"], str)
    assert isinstance(result["page_count"], int)
    assert result["page_count"] > 0
    assert isinstance(result["is_scanned"], bool)
    assert isinstance(result["char_count"], int)
    assert result["char_count"] >= 0


def _assert_fixture_exists(path: Path) -> None:
    """Fail clearly when a required synthetic PDF fixture is missing."""
    assert path.exists(), (
        f"Required fixture file not found: {path}. "
        "Place this file in tests/fixtures before running the parser test suite."
    )
    assert path.is_file(), f"Fixture path is not a file: {path}"


# ---------------------------------------------------------------------------
# Parsed fixture results
# ---------------------------------------------------------------------------
# The synthetic PDFs are parsed once per test session to keep the suite fast while
# still testing the parser against realistic academic document layouts.


@pytest.fixture(scope="session")
def text_pdf_path() -> Path:
    """Return the path to a synthetic text-based academic PDF fixture."""
    _assert_fixture_exists(_TEXT_PDF)
    return _TEXT_PDF


@pytest.fixture(scope="session")
def scanned_pdf_path() -> Path:
    """Return the path to a synthetic scanned or near-empty PDF fixture."""
    _assert_fixture_exists(_SCANNED_PDF)
    return _SCANNED_PDF


@pytest.fixture(scope="session")
def parsed_text_pdf(text_pdf_path: Path) -> dict:
    """Parse the text-based PDF once and reuse the result across tests."""
    result = parse_pdf(str(text_pdf_path))
    assert result is not None, "parse_pdf returned None for a valid text-based PDF"
    return result


@pytest.fixture(scope="session")
def parsed_scanned_pdf(scanned_pdf_path: Path) -> dict:
    """Parse the scanned fixture once and reuse the result across tests."""
    result = parse_pdf(str(scanned_pdf_path))
    assert result is not None, "parse_pdf returned None for the scanned PDF fixture"
    return result


# ---------------------------------------------------------------------------
# Tests for a valid text-based academic PDF
# ---------------------------------------------------------------------------


class TestParseValidTextPdf:
    """Tests for a readable, text-based academic PDF."""

    def test_result_has_required_schema(self, parsed_text_pdf: dict) -> None:
        """A valid text-based PDF should return the required parser schema."""
        _assert_common_schema(parsed_text_pdf)

    def test_paper_id_matches_filename_stem(
        self,
        text_pdf_path: Path,
        parsed_text_pdf: dict,
    ) -> None:
        """paper_id should be derived from the local PDF filename."""
        assert parsed_text_pdf["paper_id"] == text_pdf_path.stem

    def test_detects_text_based_pdf(self, parsed_text_pdf: dict) -> None:
        """A readable academic PDF should not be marked as scanned."""
        assert parsed_text_pdf["is_scanned"] is False

    def test_full_text_is_non_empty(self, parsed_text_pdf: dict) -> None:
        """A text-based PDF should produce meaningful extracted text."""
        full_text = parsed_text_pdf["full_text"]
        assert isinstance(full_text, str)
        assert len(full_text.strip()) > 1000

    def test_char_count_matches_clean_text_length(self, parsed_text_pdf: dict) -> None:
        """For non-scanned PDFs, char_count should match len(full_text)."""
        assert parsed_text_pdf["char_count"] == len(parsed_text_pdf["full_text"])

    def test_page_count_is_reasonable_for_academic_paper(self, parsed_text_pdf: dict) -> None:
        """The fixture should contain multiple pages, not just a cover or stub."""
        assert parsed_text_pdf["page_count"] >= 5

    def test_full_text_contains_expected_paper_content(self, parsed_text_pdf: dict) -> None:
        """The extracted text should contain recognizable content from the paper."""
        text = parsed_text_pdf["full_text"].lower()
        expected_terms = [
            "synthetic literature analysis",
            "evidence retrieval",
            "research method",
            "evaluation results",
        ]
        matched_terms = [term for term in expected_terms if term in text]
        assert len(matched_terms) >= 2, (
            "Extracted text does not contain enough expected content terms. "
            f"Matched terms: {matched_terms}"
        )

    def test_clean_text_has_no_control_characters(self, parsed_text_pdf: dict) -> None:
        """The cleaning pipeline should remove non-printable control characters."""
        assert _CONTROL_CHARS_RE.search(parsed_text_pdf["full_text"]) is None

    def test_clean_text_has_no_excessive_blank_lines(self, parsed_text_pdf: dict) -> None:
        """The cleaning pipeline should collapse three or more newlines."""
        assert _EXCESSIVE_NEWLINES_RE.search(parsed_text_pdf["full_text"]) is None

    def test_clean_text_has_no_hyphenated_line_breaks(self, parsed_text_pdf: dict) -> None:
        """Words split across line breaks should be rejoined during cleaning."""
        assert _HYPHENATED_LINE_BREAK_RE.search(parsed_text_pdf["full_text"]) is None

    def test_output_is_json_serializable(self, parsed_text_pdf: dict) -> None:
        """Parser output should be directly serializable for ingestion artifacts."""
        json.dumps(parsed_text_pdf, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Tests for text-cleaning behavior
# ---------------------------------------------------------------------------


class TestCleanTextBehavior:
    """Tests for parser text-cleaning behavior independent of PDF fixtures."""

    def test_clean_text_keeps_common_section_headings(self) -> None:
        """Common academic section headings should not be removed as header/footer noise."""
        raw_text = """
        ABSTRACT
        This paper proposes a method.
        INTRODUCTION
        The main problem is discussed here.
        """

        cleaned = _clean_text(raw_text)

        assert "ABSTRACT" in cleaned
        assert "INTRODUCTION" in cleaned

    def test_clean_text_keeps_method_results_and_conclusion_headings(self) -> None:
        """Other common section headings should also survive the cleaning pipeline."""
        raw_text = """
        METHOD
        We describe the proposed approach.
        RESULTS
        The method improves the reported metric.
        CONCLUSION
        We summarize the findings.
        """

        cleaned = _clean_text(raw_text)

        assert "METHOD" in cleaned
        assert "RESULTS" in cleaned
        assert "CONCLUSION" in cleaned

    def test_clean_text_removes_non_section_header_footer_noise(self) -> None:
        """Short all-caps banner-like lines should still be removable as residual noise."""
        raw_text = """
        IEEE TRANSACTIONS ON EXAMPLE JOURNAL
        ABSTRACT
        This paper proposes a method.
        1234
        """

        cleaned = _clean_text(raw_text)

        assert "IEEE TRANSACTIONS ON EXAMPLE JOURNAL" not in cleaned
        assert "1234" not in cleaned
        assert "ABSTRACT" in cleaned
        assert "This paper proposes a method." in cleaned


# ---------------------------------------------------------------------------
# Tests for scanned or near-empty PDFs
# ---------------------------------------------------------------------------


class TestParseScannedOrNearEmptyPdf:
    """Tests for documents that should be skipped by downstream processing."""

    def test_result_has_required_schema(self, parsed_scanned_pdf: dict) -> None:
        """A scanned PDF result should still use the required parser schema."""
        _assert_common_schema(parsed_scanned_pdf)

    def test_paper_id_matches_filename_stem(
        self,
        scanned_pdf_path: Path,
        parsed_scanned_pdf: dict,
    ) -> None:
        """paper_id should remain available even when the document is skipped."""
        assert parsed_scanned_pdf["paper_id"] == scanned_pdf_path.stem

    def test_detects_scanned_document(self, parsed_scanned_pdf: dict) -> None:
        """A scanned or near-empty fixture should be marked as scanned."""
        assert parsed_scanned_pdf["is_scanned"] is True

    def test_scanned_document_returns_empty_full_text(self, parsed_scanned_pdf: dict) -> None:
        """Scanned documents should not pass text to the chunking stage."""
        assert parsed_scanned_pdf["full_text"] == ""

    def test_scanned_char_count_is_raw_non_negative_count(
        self,
        parsed_scanned_pdf: dict,
    ) -> None:
        """Scanned char_count reflects raw extracted characters before skipping."""
        assert isinstance(parsed_scanned_pdf["char_count"], int)
        assert parsed_scanned_pdf["char_count"] >= 0

    def test_scanned_page_count_is_positive(self, parsed_scanned_pdf: dict) -> None:
        """Even skipped documents should report their page count."""
        assert parsed_scanned_pdf["page_count"] > 0

    def test_scanned_output_is_json_serializable(self, parsed_scanned_pdf: dict) -> None:
        """Skipped document metadata should also be serializable."""
        json.dumps(parsed_scanned_pdf, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Tests for invalid paths and malformed files
# ---------------------------------------------------------------------------


class TestParseInvalidInputs:
    """Tests for graceful handling of missing, invalid, and malformed inputs."""

    def test_missing_file_returns_none(self) -> None:
        """A missing file should return None instead of raising."""
        result = parse_pdf(str(_MISSING_PDF))
        assert result is None

    def test_empty_string_path_returns_none(self) -> None:
        """An empty path string should return None instead of raising."""
        result = parse_pdf("")
        assert result is None

    def test_directory_path_returns_none(self, tmp_path: Path) -> None:
        """A directory path should return None instead of raising."""
        result = parse_pdf(str(tmp_path))
        assert result is None

    def test_malformed_pdf_returns_none(self, tmp_path: Path) -> None:
        """A file with a PDF extension but invalid content should return None."""
        malformed_pdf = tmp_path / "malformed.pdf"
        malformed_pdf.write_text("This is not a valid PDF file.", encoding="utf-8")

        result = parse_pdf(str(malformed_pdf))

        assert result is None

    def test_empty_pdf_file_returns_none(self, tmp_path: Path) -> None:
        """An empty PDF file should return None instead of raising."""
        empty_pdf = tmp_path / "empty.pdf"
        empty_pdf.write_bytes(b"")

        result = parse_pdf(str(empty_pdf))

        assert result is None

    def test_invalid_input_does_not_raise(self) -> None:
        """Invalid paths should be handled internally by parse_pdf."""
        try:
            result = parse_pdf(str(_MISSING_PDF))
        except Exception as exc:  # noqa: BLE001
            pytest.fail(f"parse_pdf raised an unexpected exception: {exc}")
        assert result is None
