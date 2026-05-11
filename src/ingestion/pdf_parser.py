import logging
import re
import unicodedata
from pathlib import Path

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Compile regex
# ---------------------------------------------------------------------------

# Compile all regex patterns once at module level for maximum performance

# Hyphenated line-break: "infor-\nmation" -> "information"
# Handles optional trailing spaces before the newline
_RE_HYPHEN_BREAK = re.compile(r"([A-Za-z])-[ \t]*\n[ \t]*([A-Za-z])")

# Soft line-break inside a paragraph: two lines that belong together.
# A line ending without sentence-terminal punctuation followed by a lowercase
# letter or mid-sentence continuation should be joined with a space.
_RE_SOFT_BREAK = re.compile(r'(?<![.!?:—\-])\n(?=[a-z\("])')

# Isolated page numbers: a line that is only digits (possibly surrounded
# by whitespace) – catches both bare numbers and "Page N" variants.
_RE_PAGE_NUMBER = re.compile(r"^\s*(?:page\s*)?\d{1,4}\s*$", re.IGNORECASE | re.MULTILINE)

# Citation/reference noise at end of lines: "[1]", "[1,2]", "(Author, 2020)"
# We keep inline citations because they are semantically useful, but strip
# lines that are only a citation marker (common in parsed reference lists).
_RE_SOLO_CITATION = re.compile(r"^\s*\[\d+(?:[,\s]\d+)*\]\s*$", re.MULTILINE)

# Lines that look like running headers / footers:
#   - Very short lines (≤ 4 tokens) that are ALL-CAPS or title-cased – typical
#     for IEEE/ACM conference / journal banners.
#   - Lines consisting mainly of digits, dashes, or EM-dashes (arXiv footers).
_RE_HEADER_FOOTER_LINE = re.compile(
    r"^\s*(?:"
    r"[A-Z0-9][A-Z0-9 \-–—]{0,60}[A-Z0-9]"  # All-caps banners
    r"|[IVXivx]+(?:\s*[-–]\s*[IVXivx]+)+"  # Roman numerals
    r"|[-–—\s\d]{1,40}"  # Dashes/numbers
    r")\s*$",
    re.MULTILINE,
)

# Horizontal whitespace normalisation (tabs / multiple spaces -> single space)
_RE_HORIZ_WS = re.compile(r"[ \t]+")

# Collapse 3+ consecutive newlines to a paragraph break (exactly two)
_RE_EXCESS_NL = re.compile(r"\n{3,}")

# Unicode ligature / fancy-quote cleanup applied after NFKD normalisation
_RE_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _classify_column(x0: float, half_width: float) -> int:
    """Return 0 for left column, 1 for right column."""
    return 0 if x0 < half_width else 1


def _extract_page_text(page: fitz.Page, is_first_page: bool = False) -> str:
    """
    Extract text from a single page in correct reading order.

    Strategy:
    - Retrieve text as blocks (bounding-box + text + type).
    - Discard image blocks (type != 0) and header/footer margin blocks.
    - Sort surviving blocks by (column, top-y) to honour 2-column layout.
    - Give special priority to the top portion of the first page (Title/Abstract).
    """
    rect = page.rect
    half_width = rect.width / 2
    # Dynamic margins: 8 % from top, 8 % from bottom
    top_margin = rect.height * 0.08
    bottom_margin = rect.height * 0.92
    # Dynamic margin for title/abstract on the first page: 30% from top
    title_abstract_margin = rect.height * 0.30

    valid_blocks: list[tuple[int, float, str]] = []

    for b in page.get_text("blocks"):
        # b = (x0, y0, x1, y1, text, block_no, block_type)
        if b[6] != 0:  # Skip image / drawing blocks
            continue

        x0, y0, y1 = b[0], b[1], b[3]
        text = b[4].strip()

        # Drop blocks entirely inside the header or footer margins
        if not text or y1 <= top_margin or y0 >= bottom_margin:
            continue

        if is_first_page and y0 < title_abstract_margin:
            col = -1  # Assign column -1 to ensure it is sorted to the very top of the page
        else:
            col = _classify_column(x0, half_width)
        valid_blocks.append((col, y0, text))

    valid_blocks.sort(key=lambda t: (t[0], t[1]))
    return "\n".join(item[2] for item in valid_blocks)


def _clean_text(raw_text: str) -> str:
    """
    Apply the full text-cleaning pipeline to raw_text (all pages joined).

    Pipeline order matters – do not reorder without careful thought.
    """
    # 0. Unicode normalisation (resolves ligatures: ﬁ→fi, ﬂ→fl, smart-quotes…)
    text = unicodedata.normalize("NFKD", raw_text)
    
    # 1. Strip stray control characters introduced by broken font encodings
    text = _RE_CONTROL_CHARS.sub("", text)
    
    # 2. Fix hyphenated line-breaks BEFORE any newline collapsing so that we
    #    can reliably detect the newline pattern.
    text = _RE_HYPHEN_BREAK.sub(r"\1\2", text)
    
    # 3. Remove isolated page numbers and lone citation markers
    text = _RE_PAGE_NUMBER.sub("", text)
    text = _RE_SOLO_CITATION.sub("", text)
    
    # 4. Remove residual header / footer banner lines
    text = _RE_HEADER_FOOTER_LINE.sub("", text)
    
    # 5. Normalise horizontal whitespace (tabs, multiple spaces)
    text = _RE_HORIZ_WS.sub(" ", text)
    
    # 6. Join soft line-breaks (continuation lines within a paragraph)
    text = _RE_SOFT_BREAK.sub(" ", text)
    
    # 7. Collapse excessive blank lines to a single paragraph separator
    text = _RE_EXCESS_NL.sub("\n\n", text)

    return text.strip()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_pdf(pdf_path: str) -> dict | None:
    """
    Extract and clean text from an academic PDF (optimized for 2-column layouts).

    Args:
        pdf_path (str): Absolute or relative path to the target PDF file.

    Returns:
        dict | None: Returns a dictionary containing the paper's data if successful, including:
            - paper_id   (str) : Identifier of the paper (filename without extension).
            - full_text  (str) : The complete extracted and cleaned text.
            - page_count (int) : Total number of pages in the PDF document.
            - is_scanned (bool): Flag marked True if a scanned document is detected.
            - char_count (int) : Total character count of the cleaned text.

        Returns None if the file does not exist, is malformed, or cannot be opened.
    """
    path = Path(pdf_path)
    if not path.exists():
        logger.error("File not found: %s", pdf_path)
        return None

    paper_id = path.stem
    doc = None

    try:
        doc = fitz.open(str(path))
        total_pages = len(doc)

        if total_pages == 0:
            logger.warning("Empty document (0 pages): %s", pdf_path)
            return None

        # ------------------------------------------------------------------
        # PHASE 1 – Per-page extraction
        # ------------------------------------------------------------------
        pages_text: list[str] = []
        total_chars = 0

        for page_num, page in enumerate(doc):
            page_text = _extract_page_text(page, is_first_page=(page_num == 0))
            pages_text.append(page_text)
            total_chars += len(page_text)

        # ------------------------------------------------------------------
        # PHASE 2 – Scanned-PDF detection
        # ------------------------------------------------------------------
        avg_chars = total_chars / total_pages
        if avg_chars < 500:
            logger.warning("Scanned PDF detected (avg %.1f chars/page): %s", avg_chars, pdf_path)
            return {
                "paper_id": paper_id,
                "full_text": "",
                "page_count": total_pages,
                "is_scanned": True,
                "char_count": total_chars,
            }

        # ------------------------------------------------------------------
        # PHASE 3 – Text cleaning pipeline
        # ------------------------------------------------------------------
        raw_text = "\n".join(pages_text)
        clean_text = _clean_text(raw_text)

        return {
            "paper_id": paper_id,
            "full_text": clean_text,
            "page_count": total_pages,
            "is_scanned": False,
            "char_count": len(clean_text),
        }

    except Exception as exc:
        logger.exception("Parsing failed for '%s'. Reason: %s", pdf_path, exc)
        return None

    finally:
        if doc is not None:
            doc.close()