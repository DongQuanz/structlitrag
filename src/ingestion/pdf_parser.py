import fitz  # PyMuPDF
import re
import os
import logging
import unicodedata
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Compile regex 
# ---------------------------------------------------------------------------

# Compile regex patterns once to optimize performance
_RE_HYPHEN_BREAK = re.compile(r'([A-Za-z])-[ \t]*\n[ \t]*([A-Za-z])')
_RE_SOFT_BREAK = re.compile(r'(?<![.!?:—\-])\n(?=[a-z\("])')
_RE_PAGE_NUMBER = re.compile(r'^\s*(?:page\s*)?\d{1,4}\s*$', re.IGNORECASE | re.MULTILINE)
_RE_SOLO_CITATION = re.compile(r'^\s*\[\d+(?:[,\s]\d+)*\]\s*$', re.MULTILINE)
_RE_HEADER_FOOTER_LINE = re.compile(
    r'^\s*(?:'
    r'[A-Z0-9][A-Z0-9 \-–—]{0,60}[A-Z0-9]'   # All-caps banners
    r'|[IVXivx]+(?:\s*[-–]\s*[IVXivx]+)+'      # Roman numerals
    r'|[-–—\s\d]{1,40}'                         # Dashes/numbers
    r')\s*$',
    re.MULTILINE,
)
_RE_HORIZ_WS = re.compile(r'[ \t]+')
_RE_EXCESS_NL = re.compile(r'\n{3,}')
_RE_CONTROL_CHARS = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _classify_column(x0: float, half_width: float) -> int:
    return 0 if x0 < half_width else 1

def _extract_page_text(page: fitz.Page, is_first_page: bool = False) -> str:
    """Extract page text, prioritizing column-wise reading order (left-to-right, top-to-bottom)."""
    rect = page.rect
    half_width = rect.width / 2
    top_margin = rect.height * 0.08
    bottom_margin = rect.height * 0.92
    title_abstract_margin = rect.height * 0.30

    valid_blocks: list[tuple[int, float, str]] = []

    for b in page.get_text("blocks"):
        if b[6] != 0:  # Skip images/drawings
            continue
            
        x0, y0, y1 = b[0], b[1], b[3]
        text = b[4].strip()
        
        # Skip text located in header/footer regions
        if not text or y1 <= top_margin or y0 >= bottom_margin:
            continue
            
        if is_first_page and y0 < title_abstract_margin:
            col = -1  # Đánh dấu cột -1 để luôn được sort lên đầu trang
        else:
            col = _classify_column(x0, half_width)
        valid_blocks.append((col, y0, text))

    valid_blocks.sort(key=lambda t: (t[0], t[1]))
    return "\n".join(item[2] for item in valid_blocks)

def _clean_text(raw_text: str) -> str:
    """Clean text using the Regex pipeline."""
    text = unicodedata.normalize("NFKD", raw_text)
    text = _RE_CONTROL_CHARS.sub("", text)
    text = _RE_HYPHEN_BREAK.sub(r'\1\2', text)
    text = _RE_PAGE_NUMBER.sub("", text)
    text = _RE_SOLO_CITATION.sub("", text)
    text = _RE_HEADER_FOOTER_LINE.sub("", text)
    text = _RE_HORIZ_WS.sub(" ", text)
    text = _RE_SOFT_BREAK.sub(" ", text)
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

        for page_num, page in doc:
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