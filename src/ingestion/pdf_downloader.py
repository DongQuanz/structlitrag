"""
pdf_downloader.py (StructLitRAG Sprint 1 — Task P1.2)

Task: Receive metadata list from arxiv_search -> download PDFs to data/cache/, skip if exists.

Spec:
  - Download PDF files to data/cache/
  - Skip downloading if the file already exists and is valid (>= 10KB) -> log "CACHED"
  - Warn and mark as FAILED if downloaded file size < 10KB
  - Detect corrupt PDF (header does not start with %PDF) -> mark FAILED
  - HTTP 403/404: log status code clearly, mark FAILED
  - time.sleep(1.0) after every download attempt (arXiv rate limit)
  - DO NOT raise exception on download failure -> continue to next paper
  - Returns papers list with added key "local_pdf_path": str | None
"""

import logging
import os
import time
from pathlib import Path
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# --- Constants ---
CACHE_DIR_DEFAULT = "data/cache"
MIN_PDF_SIZE_BYTES = 10 * 1024       # 10 KB — minimum size for a valid PDF
DOWNLOAD_SLEEP_SECONDS = 1.0         # Sleep after every download (arXiv rate limit)
REQUEST_TIMEOUT = 30                 # HTTP request timeout in seconds
USER_AGENT = "StructLitRAG/1.0"
PDF_MAGIC_BYTES = b"%PDF"            # Standard PDF file signature


def download_pdfs(
    papers: list[dict],
    cache_dir: str = CACHE_DIR_DEFAULT,
) -> list[dict]:
    """
    Download PDF files for a list of paper metadata dicts.

    For each paper:
      - If the PDF already exists in cache and is valid (>= 10KB), skip and log "CACHED".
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
    logger.info(f"PDF cache directory: '{cache_dir}'")

    results = []
    total = len(papers)

    for i, paper in enumerate(papers, 1):
        paper_id = paper.get("id", f"unknown_{i}")
        pdf_url = paper.get("pdf_url")

        logger.info(f"[{i}/{total}] Processing: {paper_id}")

        local_path = _download_single_pdf(
            paper_id=paper_id,
            pdf_url=pdf_url,
            cache_dir=cache_dir,
        )

        updated = dict(paper)
        updated["local_pdf_path"] = local_path
        results.append(updated)

    downloaded = sum(1 for p in results if p["local_pdf_path"] is not None)
    failed = total - downloaded

    logger.info(f"Download summary: {downloaded}/{total} available, {failed} failed")
    print(f"  PDF download complete: {downloaded}/{total} available, {failed} failed")

    return results


def _download_single_pdf(
    paper_id: str,
    pdf_url: Optional[str],
    cache_dir: str,
) -> Optional[str]:
    """
    Download a single PDF and save it to cache_dir.

    Validates the downloaded content for minimum size and correct PDF header.
    Sleeps DOWNLOAD_SLEEP_SECONDS in a finally block after every download
    attempt (successful or failed) to comply with arXiv's rate limit policy.

    Note: CACHED files do not trigger a sleep since no request is made.

    Args:
        paper_id:  arXiv paper ID (used as the filename base).
        pdf_url:   URL to download the PDF from.
        cache_dir: Directory to save the PDF file.

    Returns:
        str  -> absolute path to the saved PDF file on success.
        None -> on any failure (missing URL, HTTP error, invalid content, etc.).
    """
    # Missing URL — nothing to download
    if not pdf_url:
        logger.warning(f"  [{paper_id}] Missing pdf_url -> FAILED")
        return None

    # Sanitize paper ID for a safe filename (replace "/" with "_")
    safe_id = paper_id.replace("/", "_")
    file_path = Path(cache_dir) / f"{safe_id}.pdf"

    # --- Check cache: skip download if a valid file already exists ---
    if file_path.exists():
        file_size = file_path.stat().st_size
        if file_size < MIN_PDF_SIZE_BYTES:
            # Cached file is too small — delete and re-download
            logger.warning(
                f"  [{paper_id}] CACHED but too small ({file_size} bytes < 10KB) "
                f"-> deleting and re-downloading"
            )
            file_path.unlink()
        else:
            logger.info(f"  [{paper_id}] CACHED -> {file_path} ({file_size:,} bytes)")
            print(f"  [{paper_id}] CACHED")
            # No sleep needed here — no HTTP request was made
            return str(file_path)

    # --- Attempt download ---
    # Always sleep after this block via finally, regardless of outcome
    try:
        logger.info(f"  [{paper_id}] Downloading from {pdf_url}")

        response = requests.get(
            pdf_url,
            timeout=REQUEST_TIMEOUT,
            headers={"User-Agent": USER_AGENT},
        )

        # Handle specific HTTP error codes with clear log messages
        if response.status_code == 403:
            logger.warning(f"  [{paper_id}] HTTP 403 Forbidden -> FAILED")
            print(f"  [{paper_id}] FAILED (HTTP 403)")
            return None

        if response.status_code == 404:
            logger.warning(f"  [{paper_id}] HTTP 404 Not Found -> FAILED")
            print(f"  [{paper_id}] FAILED (HTTP 404)")
            return None

        if response.status_code != 200:
            logger.warning(f"  [{paper_id}] HTTP {response.status_code} -> FAILED")
            print(f"  [{paper_id}] FAILED (HTTP {response.status_code})")
            return None

        content = response.content

        # --- Validate: minimum file size ---
        file_size = len(content)
        if file_size < MIN_PDF_SIZE_BYTES:
            logger.warning(
                f"  [{paper_id}] File too small ({file_size} bytes < 10KB) "
                f"-> invalid PDF -> FAILED"
            )
            print(f"  [{paper_id}] FAILED (file < 10KB)")
            return None

        # --- Validate: PDF magic bytes header ---
        if not content.startswith(PDF_MAGIC_BYTES):
            actual_header = content[:10]
            logger.warning(
                f"  [{paper_id}] Invalid PDF header "
                f"(first bytes: {actual_header!r}) -> corrupt file -> FAILED"
            )
            print(f"  [{paper_id}] FAILED (corrupt PDF)")
            return None

        # All validations passed — write to disk
        file_path.write_bytes(content)
        logger.info(f"  [{paper_id}] DOWNLOADED -> {file_path} ({file_size:,} bytes)")
        print(f"  [{paper_id}] DOWNLOADED ({file_size / 1024:.1f} KB)")

        return str(file_path)

    except requests.exceptions.Timeout:
        logger.warning(f"  [{paper_id}] Request timed out -> FAILED")
        print(f"  [{paper_id}] FAILED (timeout)")
        _cleanup_partial_file(file_path)
        return None

    except requests.exceptions.ConnectionError as e:
        logger.warning(f"  [{paper_id}] Connection error: {e} -> FAILED")
        print(f"  [{paper_id}] FAILED (connection error)")
        _cleanup_partial_file(file_path)
        return None

    except Exception as e:
        logger.error(f"  [{paper_id}] Unexpected error: {e} -> FAILED")
        print(f"  [{paper_id}] FAILED (unexpected: {type(e).__name__})")
        _cleanup_partial_file(file_path)
        return None

    finally:
        # Always sleep after each download attempt to respect arXiv rate limits.
        # This applies even on failure to prevent hammering the server.
        time.sleep(DOWNLOAD_SLEEP_SECONDS)


def _cleanup_partial_file(file_path: Path) -> None:
    """
    Delete a partially written or corrupt file if it exists on disk.

    Called after a failed download to prevent stale files from being
    mistakenly treated as valid cached PDFs on the next run.
    """
    try:
        if file_path.exists():
            file_path.unlink()
            logger.debug(f"  Cleaned up partial file: {file_path}")
    except OSError:
        pass  # Best-effort cleanup; ignore filesystem errors


def get_cached_path(paper_id: str, cache_dir: str = CACHE_DIR_DEFAULT) -> Optional[str]:
    """
    Return the path to a cached PDF if it exists and is valid (>= 10KB).

    Utility for external callers (e.g. ingest.py) to check whether a paper
    is already downloaded without triggering a new download.

    Args:
        paper_id:  arXiv paper ID (e.g. "2010.11929v2").
        cache_dir: Directory where PDFs are cached.

    Returns:
        str if a valid cached file exists, None otherwise.
    """
    safe_id = paper_id.replace("/", "_")
    file_path = Path(cache_dir) / f"{safe_id}.pdf"
    if file_path.exists() and file_path.stat().st_size >= MIN_PDF_SIZE_BYTES:
        return str(file_path)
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

    parser = argparse.ArgumentParser(
        description="PDF Downloader — StructLitRAG Sprint 1"
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="JSON file containing paper metadata list (output of arxiv_search)",
    )
    parser.add_argument(
        "--cache-dir", "-d", default=CACHE_DIR_DEFAULT,
        help=f"Directory to save PDFs (default: {CACHE_DIR_DEFAULT})",
    )
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        papers = json.load(f)

    print(f"\nDownloading {len(papers)} papers -> '{args.cache_dir}'")
    print("-" * 50)

    updated_papers = download_pdfs(papers=papers, cache_dir=args.cache_dir)

    downloaded = [p for p in updated_papers if p["local_pdf_path"] is not None]
    failed = [p for p in updated_papers if p["local_pdf_path"] is None]

    print(f"\nSuccess: {len(downloaded)}/{len(updated_papers)}")
    print(f"Failed : {len(failed)}/{len(updated_papers)}")

    if failed:
        print("\nFailed papers:")
        for p in failed:
            print(f"  - {p['id']}: {p.get('pdf_url', 'no url')}")