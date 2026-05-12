"""
arxiv_search.py (StructLitRAG Sprint 1 — Task P1)

Task: Receive a keyword -> return a list of N paper metadata from arXiv.

Spec:
  - Use arxiv.Client() + arxiv.Search(), sort by Relevance
  - Return a list of metadata with exactly 7 required keys
  - pdf_url constructed from get_short_id() — do NOT use result.pdf_url
  - Filter out [WITHDRAWN] papers and papers with empty abstracts
  - time.sleep(0.4) handled by Client's delay_seconds (not inside the loop)
  - Guard max_results > 2000 -> raise ValueError
  - Retry up to MAX_RETRIES times on network-related errors only, exponential backoff 2**attempt
"""

import logging
import time
import urllib.error
from typing import Optional

import arxiv
import requests.exceptions

logger = logging.getLogger(__name__)

# Exactly 7 required keys as per spec
REQUIRED_KEYS = ["id", "title", "authors", "year", "abstract", "pdf_url", "categories"]

# arXiv Terms of Service: max 3 requests/second -> use 0.4s delay between pages
SLEEP_BETWEEN_CALLS = 0.4
MAX_RETRIES = 3
ARXIV_MAX_RESULTS = 2000  # arXiv API hard limit


def search_papers(
    query: str,
    max_results: int = 50,
    sort_by: arxiv.SortCriterion = arxiv.SortCriterion.Relevance,
    category_filter: Optional[str] = None,
) -> list[dict]:
    """
    Search for papers on arXiv and return a list of metadata dicts.

    Args:
        query:           Search keyword (e.g. "vision transformer attention").
        max_results:     Maximum number of valid papers to retrieve (default 50, max 2000).
        sort_by:         Sort criterion (Relevance, SubmittedDate, LastUpdatedDate).
        category_filter: Optional arXiv category filter (e.g. "cs.AI"). None = no filter.

    Returns:
        List[dict], each dict contains exactly 7 keys:
            - id          (str)  : arXiv ID, e.g. "2010.11929v2"
            - title       (str)  : paper title
            - authors     (list) : list of author name strings
            - year        (int)  : publication year (from published date)
            - abstract    (str)  : paper abstract (non-empty, non-withdrawn)
            - pdf_url     (str)  : PDF URL — "https://arxiv.org/pdf/{id}"
            - categories  (list) : list of arXiv category strings

    Raises:
        ValueError: if query is empty, max_results <= 0, or max_results > 2000.
        Exception:  re-raised after MAX_RETRIES exhausted on network errors.
    """
    # --- Input validation ---
    if not query or not query.strip():
        raise ValueError("query cannot be empty")

    if max_results <= 0:
        raise ValueError(f"max_results must be > 0, received: {max_results}")

    if max_results > ARXIV_MAX_RESULTS:
        raise ValueError(
            f"max_results cannot exceed {ARXIV_MAX_RESULTS} (arXiv limit), "
            f"received: {max_results}"
        )

    # Append category filter to query string if provided
    search_query = query.strip()
    if category_filter:
        search_query = f"{search_query} AND cat:{category_filter}"

    logger.info(f"Searching arXiv: query='{search_query}', max_results={max_results}")

    # Use Client with built-in rate limiting via delay_seconds.
    # Set num_retries=0 so the outer retry loop has full control over backoff.
    client = arxiv.Client(
        page_size=min(max_results, 100),  # arXiv API page limit is 100
        delay_seconds=SLEEP_BETWEEN_CALLS,
        num_retries=0,
    )

    search = arxiv.Search(
        query=search_query,
        max_results=max_results,
        sort_by=sort_by,
    )

    results: list[dict] = []
    skipped = 0

    # Retry only on network-related errors with exponential backoff.
    for attempt in range(MAX_RETRIES):
        try:
            for paper in client.results(search):
                abstract_text = paper.summary.strip()

                # Skip papers with empty abstract or marked as withdrawn
                if not abstract_text or "[WITHDRAWN]" in abstract_text.upper():
                    logger.warning(
                        f"  Skipping withdrawn/empty-abstract paper: {paper.get_short_id()}"
                    )
                    skipped += 1
                    continue

                metadata = _extract_metadata(paper)
                results.append(metadata)

                count = len(results)
                logger.debug(
                    f"  [{count}/{max_results}] {metadata['id']}: {metadata['title'][:60]}..."
                )
                if count % 10 == 0:
                    logger.info(
                        f"  Retrieved {count} papers "
                        f"(skipped {skipped} withdrawn/empty), continuing..."
                    )

                # Stop early once we have enough valid papers
                if count >= max_results:
                    break

            # Successful iteration — exit retry loop
            break

        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            OSError,
        ) as e:
            if attempt < MAX_RETRIES - 1:
                wait_time = 2**attempt
                logger.warning(
                    f"  Network error (attempt {attempt + 1}/{MAX_RETRIES}): {e}. "
                    f"Retrying from scratch in {wait_time}s..."
                )
                time.sleep(wait_time)
                # Reset and retry from scratch
                results = []
                skipped = 0
            else:
                logger.error(f"  Failed after {MAX_RETRIES} retries: {e}")
                raise

    if skipped:
        logger.info(f"  Total skipped: {skipped} withdrawn/empty-abstract papers")
    logger.info(
        f"Retrieved {len(results)}/{max_results} requested papers "
        f"(skipped {skipped} withdrawn)"
    )
    print(
        f"  Retrieved {len(results)}/{max_results} requested papers "
        f"(skipped {skipped} withdrawn)"
    )
    return results


def _extract_metadata(paper: arxiv.Result) -> dict:
    """
    Extract exactly 7 required keys from an arxiv.Result object.

    Constructs pdf_url from get_short_id() instead of paper.pdf_url
    to avoid stale or version-mismatched URLs returned by the API.

    Args:
        paper: A result object from the arXiv API.

    Returns:
        dict with exactly the 7 keys defined in REQUIRED_KEYS.

    Raises:
        AssertionError: if the resulting dict is missing any required key.
    """
    arxiv_id = paper.get_short_id()  # e.g. "2010.11929v2"
    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"

    metadata = {
        "id": arxiv_id,
        "title": paper.title.strip().replace("\n", " "),
        "authors": [str(a) for a in paper.authors],
        "year": paper.published.year if paper.published else None,
        "abstract": paper.summary.strip().replace("\n", " "),
        "pdf_url": pdf_url,
        "categories": paper.categories,
    }

    # Sanity check: ensure exactly the 7 required keys are present
    assert set(metadata.keys()) == set(REQUIRED_KEYS), (
        f"Metadata key mismatch! Got: {set(metadata.keys())}, "
        f"expected: {set(REQUIRED_KEYS)}"
    )

    return metadata


def validate_metadata_list(results: list[dict]) -> tuple[bool, list[str]]:
    """
    Validate that every dict in a results list has all 7 required keys
    and that critical string fields are non-None.

    Used by unit tests and integration tests.

    Args:
        results: List of metadata dicts returned by search_papers().

    Returns:
        (is_valid, errors): True and an empty list if valid;
                            False and a list of error strings otherwise.
    """
    errors = []
    for i, item in enumerate(results):
        missing = set(REQUIRED_KEYS) - set(item.keys())
        if missing:
            errors.append(f"Paper[{i}] missing keys: {missing}")
        # Critical fields must not be None
        for key in ["id", "title", "abstract", "pdf_url"]:
            if item.get(key) is None:
                errors.append(f"Paper[{i}].{key} is None")

    return len(errors) == 0, errors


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

    parser = argparse.ArgumentParser(description="arXiv Search Module — StructLitRAG Sprint 1")
    parser.add_argument(
        "--query",
        "-q",
        required=True,
        help='Search keyword, e.g., "vision transformer"',
    )
    parser.add_argument(
        "--n",
        type=int,
        default=5,
        help="Number of papers to retrieve (default: 5)",
    )
    parser.add_argument(
        "--category",
        "-c",
        default=None,
        help='Optional category filter, e.g., "cs.AI"',
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Save results as JSON to this file path (optional)",
    )
    args = parser.parse_args()

    print(f"\nSearching: '{args.query}' (n={args.n})")
    print("-" * 50)

    papers = search_papers(
        query=args.query,
        max_results=args.n,
        category_filter=args.category,
    )

    is_valid, errors = validate_metadata_list(papers)
    if not is_valid:
        print("❌ Validation failed:\n" + "\n".join(errors))
    else:
        print(f"✅ Validation passed — {len(papers)} papers, exactly 7 keys each")

    for i, p in enumerate(papers, 1):
        print(f"\n[{i}] {p['id']} ({p['year']})")
        print(f"    Title   : {p['title'][:80]}{'...' if len(p['title']) > 80 else ''}")
        print(
            f"    Authors : {', '.join(p['authors'][:3])}{'...' if len(p['authors']) > 3 else ''}"
        )
        print(f"    Category: {', '.join(p['categories'][:3])}")
        print(f"    PDF URL : {p['pdf_url']}")
        print(f"    Abstract: {p['abstract'][:100]}...")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(papers, f, ensure_ascii=False, indent=2)
        print(f"\nSaved {len(papers)} papers -> {args.output}")