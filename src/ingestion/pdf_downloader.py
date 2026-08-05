"""
PDF download and cache utilities for StructLitRAG.

Task: Receive metadata list from arxiv_search -> download PDFs to data/cache/, skip if exists.

Spec:
  - Download PDF files to data/cache/
  - Skip downloading if the file already exists and is valid (>= 10KB and starts with %PDF)
  - Warn and mark as FAILED if downloaded file size < 10KB
  - Detect corrupt PDF (header does not start with %PDF) -> mark FAILED
  - HTTP 403/404: log status code clearly, mark FAILED
  - time.sleep(1.0) after every download attempt (arXiv rate limit)
  - DO NOT raise exception on download failure -> continue to next paper
  - Returns papers list with added key "local_pdf_path": str | None
"""

import logging
import os
import re
import time
from pathlib import Path
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# --- Constants ---
CACHE_DIR_DEFAULT = "data/cache"
MIN_PDF_SIZE_BYTES = 10 * 1024  # 10 KB — minimum size for a valid PDF
DOWNLOAD_SLEEP_SECONDS = 1.0  # Sleep after every download attempt (arXiv rate limit)
REQUEST_TIMEOUT = 30  # HTTP request timeout in seconds
USER_AGENT = "StructLitRAG/1.0"
PDF_MAGIC_BYTES = b"%PDF"  # Standard PDF file signature

# Modern arXiv identifiers and the historical category/number form accepted by
# the ingestion CLI. Keeping this allowlist narrow prevents a paper identifier
# from becoming a filesystem path on Windows or POSIX hosts.
_ARXIV_PAPER_ID_RE = re.compile(
    r"^(?:\d{4}\.\d{4,5}(?:v\d+)?|[A-Za-z][A-Za-z0-9.-]*/\d{7}(?:v\d+)?)$"
)
_CACHE_STEM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,159}$")


def _cache_file_path(
    paper_id: object,
    cache_dir: str | Path,
    *,
    allow_cache_stem: bool = False,
) -> Path | None:
    """Return a contained cache path for a valid arXiv ID or trusted cache stem."""
    if not isinstance(paper_id, str):
        return None

    if _ARXIV_PAPER_ID_RE.fullmatch(paper_id) is not None:
        filename_stem = paper_id.replace("/", "_")
    elif allow_cache_stem and _CACHE_STEM_RE.fullmatch(paper_id) is not None:
        filename_stem = paper_id
    else:
        return None

    try:
        cache_root = Path(cache_dir).resolve()
        candidate = (cache_root / f"{filename_stem}.pdf").resolve()
        candidate.relative_to(cache_root)
    except (OSError, ValueError):
        return None

    return candidate


def download_pdfs(
    papers: list[dict],
    cache_dir: str = CACHE_DIR_DEFAULT,
) -> list[dict]:
    """
    Download PDF files for a list of paper metadata dicts.

    For each paper:
      - If the PDF already exists in cache and is valid, skip and log "CACHED".
      - Otherwise attempt to download, validate, and save the file.
      - On any failure, log "FAILED" and set local_pdf_path to None without raising.

    Args:
        papers:    List of paper metadata dicts (output of arxiv_search.search_papers).
                   Each dict must contain at least "id" and "pdf_url" keys.
        cache_dir: Directory to save downloaded PDFs (default: "data/cache").

    Returns:
        List[dict]: Same dicts as input, each with one additional key:
            - "local_pdf_path" (str | None):
                str  -> absolute path to the downloaded/cached PDF file.
                None -> download failed or pdf_url was missing.
    """
    os.makedirs(cache_dir, exist_ok=True)
    logger.info("PDF cache directory is ready")

    results = []
    total = len(papers)

    for i, paper in enumerate(papers, 1):
        paper_id = paper.get("id", f"unknown_{i}")
        pdf_url = paper.get("pdf_url")

        logger.info("[%s/%s] Processing: %s", i, total, paper_id)

        local_path = _download_single_pdf(
            paper_id=paper_id,
            pdf_url=pdf_url,
            cache_dir=cache_dir,
        )

        updated = dict(paper)
        updated["local_pdf_path"] = local_path
        results.append(updated)

    downloaded = sum(1 for paper in results if paper["local_pdf_path"] is not None)
    failed = total - downloaded

    logger.info("Download summary: %s/%s available, %s failed", downloaded, total, failed)
    print(f"  PDF download complete: {downloaded}/{total} available, {failed} failed")

    return results


def _download_single_pdf(
    paper_id: str,
    pdf_url: Optional[str],
    cache_dir: str,
) -> Optional[str]:
    """
    Download a single PDF and save it to cache_dir.

    Validates both cached files and newly downloaded content for minimum size
    and correct PDF header. Sleeps DOWNLOAD_SLEEP_SECONDS after every HTTP
    download attempt to comply with arXiv's rate limit policy.

    Note: CACHED files do not trigger a sleep since no request is made.

    Args:
        paper_id:  arXiv paper ID (used as the filename base).
        pdf_url:   URL to download the PDF from.
        cache_dir: Directory to save the PDF file.

    Returns:
        str  -> absolute path to the saved PDF file on success.
        None -> on any failure (missing URL, HTTP error, invalid content, etc.).
    """
    file_path = _cache_file_path(paper_id, cache_dir)
    if file_path is None:
        logger.warning("  Ignoring unsafe paper identifier for PDF cache")
        return None

    # Missing URL — nothing to download.
    if not pdf_url:
        logger.warning("  [%s] Missing pdf_url -> FAILED", paper_id)
        return None

    # --- Check cache: skip download only if the cached file is truly valid ---
    if file_path.exists():
        if _is_valid_pdf(file_path):
            file_size = file_path.stat().st_size
            logger.info("  [%s] CACHED (%s bytes)", paper_id, f"{file_size:,}")
            print(f"  [{paper_id}] CACHED")
            # No sleep needed here — no HTTP request was made.
            return str(file_path.resolve())

        logger.warning("  [%s] Invalid cached PDF -> deleting and re-downloading", paper_id)
        _cleanup_partial_file(file_path)

    # --- Attempt download ---
    # Always sleep after this block via finally, regardless of outcome.
    try:
        logger.info("  [%s] Downloading selected PDF", paper_id)

        response = requests.get(
            pdf_url,
            timeout=REQUEST_TIMEOUT,
            headers={"User-Agent": USER_AGENT},
        )

        # Handle specific HTTP error codes with clear log messages.
        if response.status_code == 403:
            logger.warning("  [%s] HTTP 403 Forbidden -> FAILED", paper_id)
            print(f"  [{paper_id}] FAILED (HTTP 403)")
            return None

        if response.status_code == 404:
            logger.warning("  [%s] HTTP 404 Not Found -> FAILED", paper_id)
            print(f"  [{paper_id}] FAILED (HTTP 404)")
            return None

        if response.status_code != 200:
            logger.warning("  [%s] HTTP %s -> FAILED", paper_id, response.status_code)
            print(f"  [{paper_id}] FAILED (HTTP {response.status_code})")
            return None

        content = response.content

        if not _is_valid_pdf_content(content):
            logger.warning("  [%s] Invalid PDF content -> FAILED", paper_id)
            print(f"  [{paper_id}] FAILED (invalid PDF)")
            _cleanup_partial_file(file_path)
            return None

        # All validations passed — write to disk.
        file_path.write_bytes(content)
        file_size = file_path.stat().st_size

        logger.info("  [%s] DOWNLOADED (%s bytes)", paper_id, f"{file_size:,}")
        print(f"  [{paper_id}] DOWNLOADED ({file_size / 1024:.1f} KB)")

        return str(file_path.resolve())

    except requests.exceptions.Timeout:
        logger.warning("  [%s] Request timed out -> FAILED", paper_id)
        print(f"  [{paper_id}] FAILED (timeout)")
        _cleanup_partial_file(file_path)
        return None

    except requests.exceptions.ConnectionError as e:
        logger.warning("  [%s] Connection error: %s -> FAILED", paper_id, e)
        print(f"  [{paper_id}] FAILED (connection error)")
        _cleanup_partial_file(file_path)
        return None

    except Exception as e:
        logger.error("  [%s] Unexpected error: %s -> FAILED", paper_id, e)
        print(f"  [{paper_id}] FAILED (unexpected: {type(e).__name__})")
        _cleanup_partial_file(file_path)
        return None

    finally:
        # Always sleep after each download attempt to respect arXiv rate limits.
        # This applies even on failure to prevent hammering the server.
        time.sleep(DOWNLOAD_SLEEP_SECONDS)


def _is_valid_pdf_content(content: bytes) -> bool:
    """Return True only if bytes look like a valid PDF for this pipeline."""
    if len(content) < MIN_PDF_SIZE_BYTES:
        logger.warning(
            "  File too small (%s bytes < 10KB) -> invalid PDF",
            len(content),
        )
        return False

    if not content.startswith(PDF_MAGIC_BYTES):
        logger.warning(
            "  Invalid PDF header (first bytes: %r) -> corrupt file",
            content[:10],
        )
        return False

    return True


def _is_valid_pdf(file_path: Path) -> bool:
    """
    Return True only if a cached file exists, is large enough, and starts with %PDF.

    This prevents cached HTML/error pages from being accepted just because they
    are larger than 10KB.
    """
    try:
        if not file_path.exists():
            return False

        if file_path.stat().st_size < MIN_PDF_SIZE_BYTES:
            return False

        with file_path.open("rb") as file:
            return file.read(len(PDF_MAGIC_BYTES)) == PDF_MAGIC_BYTES

    except OSError:
        return False


def _cleanup_partial_file(file_path: Path) -> None:
    """
    Delete a partially written or corrupt file if it exists on disk.

    Called after a failed download to prevent stale files from being
    mistakenly treated as valid cached PDFs on the next run.
    """
    try:
        if file_path.exists():
            file_path.unlink()
            logger.debug("  Cleaned up partial cached file")
    except OSError:
        pass  # Best-effort cleanup; ignore filesystem errors.


def get_cached_path(paper_id: str, cache_dir: str = CACHE_DIR_DEFAULT) -> Optional[str]:
    """
    Return the absolute path to a cached PDF if it exists and is valid.

    Utility for external callers (e.g. ingest.py) to check whether a paper
    is already downloaded without triggering a new download.

    Args:
        paper_id:  arXiv paper ID (e.g. "2010.11929v2").
        cache_dir: Directory where PDFs are cached.

    Returns:
        str if a valid cached file exists, None otherwise.
    """
    file_path = _cache_file_path(paper_id, cache_dir, allow_cache_stem=True)
    if file_path is None:
        return None

    if _is_valid_pdf(file_path):
        return str(file_path.resolve())

    return None


# ---------------------------------------------------------------------------
# CLI interface — for quick manual testing from the terminal
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    import json

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    parser = argparse.ArgumentParser(description="Download and cache arXiv PDFs for StructLitRAG")
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="JSON file containing paper metadata list (output of arxiv_search)",
    )
    parser.add_argument(
        "--cache-dir",
        "-d",
        default=CACHE_DIR_DEFAULT,
        help=f"Directory to save PDFs (default: {CACHE_DIR_DEFAULT})",
    )
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as file:
        papers = json.load(file)

    print(f"\nDownloading {len(papers)} papers -> '{args.cache_dir}'")
    print("-" * 50)

    updated_papers = download_pdfs(papers=papers, cache_dir=args.cache_dir)

    downloaded = [paper for paper in updated_papers if paper["local_pdf_path"] is not None]
    failed = [paper for paper in updated_papers if paper["local_pdf_path"] is None]

    print(f"\nSuccess: {len(downloaded)}/{len(updated_papers)}")
    print(f"Failed : {len(failed)}/{len(updated_papers)}")

    if failed:
        print("\nFailed papers:")
        for paper in failed:
            print(f"  - {paper['id']}: {paper.get('pdf_url', 'no url')}")
