"""
arXiv metadata search utilities for StructLitRAG.

Task: Receive a keyword -> return a list of N paper metadata from arXiv.

Spec:
  - Use arxiv.Client() + arxiv.Search(), sort by Relevance
  - Return a list of metadata with exactly 7 required keys
  - pdf_url constructed from get_short_id() — do NOT use result.pdf_url
  - Filter out [WITHDRAWN] papers and papers with empty abstracts
  - One shared arxiv 4.0.0 Client owns conservative request spacing and retry
  - Guard max_results > 2000 -> raise ValueError
  - Exact package exceptions propagate after the client's sole bounded retry
"""

import logging
import sys
import threading
from typing import Optional

import arxiv

logger = logging.getLogger(__name__)

# Exactly 7 required keys as per spec
REQUIRED_KEYS = ["id", "title", "authors", "year", "abstract", "pdf_url", "categories"]

# arxiv 4.0.0 defaults to a conservative three-second delay. One retry remains
# inside the stateful package client so there is exactly one retry authority.
SLEEP_BETWEEN_CALLS = 3.0
MAX_RETRIES = 1
ARXIV_MAX_RESULTS = 2000  # arXiv API hard limit
ARXIV_PAGE_SIZE = 100

# Fetch extra raw results so filtering withdrawn/empty papers still has a chance
# to return the requested number of valid papers.
EXTRA_RESULTS_BUFFER = 20
EXTRA_RESULTS_MULTIPLIER = 2

_SHARED_CLIENT: arxiv.Client | None = None
_SHARED_CLIENT_LOCK = threading.Lock()


def _configure_console_output() -> None:
    """Keep CLI output printable when a Windows console uses a legacy encoding."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(errors="backslashreplace")


def get_shared_arxiv_client() -> arxiv.Client:
    """Return the process-wide stateful client that owns spacing and retry."""
    global _SHARED_CLIENT
    with _SHARED_CLIENT_LOCK:
        if _SHARED_CLIENT is None:
            _SHARED_CLIENT = arxiv.Client(
                page_size=ARXIV_PAGE_SIZE,
                delay_seconds=SLEEP_BETWEEN_CALLS,
                num_retries=MAX_RETRIES,
            )
        return _SHARED_CLIENT


def _reset_shared_arxiv_client_for_tests() -> None:
    """Reset only the lazy process client; tests inject no external state."""
    global _SHARED_CLIENT
    with _SHARED_CLIENT_LOCK:
        _SHARED_CLIENT = None


def search_papers(
    query: str,
    max_results: int = 50,
    sort_by: arxiv.SortCriterion = arxiv.SortCriterion.Relevance,
    category_filter: Optional[str] = None,
    *,
    client: arxiv.Client | None = None,
    raw_result_limit: int | None = None,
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
            - id          (str)       : arXiv ID, e.g. "2010.11929v2"
            - title       (str)       : paper title
            - authors     (list[str]) : list of author name strings
            - year        (int)       : publication year (from published date)
            - abstract    (str)       : paper abstract (non-empty, non-withdrawn)
            - pdf_url     (str)       : PDF URL — "https://arxiv.org/pdf/{id}"
            - categories  (list[str]) : list of arXiv category strings

    Raises:
        ValueError: if query is empty, max_results <= 0, or max_results > 2000.
        Exception:  re-raised after MAX_RETRIES exhausted on network errors.
    """
    _validate_search_input(query=query, max_results=max_results)

    search_query = query.strip()
    if category_filter:
        search_query = f"{search_query} AND cat:{category_filter}"

    raw_fetch_limit = (
        _compute_raw_fetch_limit(max_results)
        if raw_result_limit is None
        else _validate_raw_result_limit(raw_result_limit, max_results=max_results)
    )

    logger.info(
        "Searching arXiv: query='%s', target_valid_results=%s, raw_fetch_limit=%s",
        search_query,
        max_results,
        raw_fetch_limit,
    )

    effective_client = client if client is not None else get_shared_arxiv_client()

    search = arxiv.Search(
        query=search_query,
        max_results=raw_fetch_limit,
        sort_by=sort_by,
    )

    # The installed client's exact package retry implementation is the sole
    # transport retry authority. Package exceptions propagate for safe service
    # classification after its bounded retry is exhausted.
    results, skipped = _collect_valid_papers(
        client=effective_client,
        search=search,
        max_results=max_results,
    )

    if skipped:
        logger.info("  Total skipped: %s invalid papers", skipped)

    logger.info(
        "Retrieved %s/%s requested papers (skipped %s invalid papers)",
        len(results),
        max_results,
        skipped,
    )
    return results


def _validate_search_input(query: str, max_results: int) -> None:
    """Validate search_papers() input arguments early."""
    if not query or not query.strip():
        raise ValueError("query cannot be empty")

    if max_results <= 0:
        raise ValueError(f"max_results must be > 0, received: {max_results}")

    if max_results > ARXIV_MAX_RESULTS:
        raise ValueError(
            f"max_results cannot exceed {ARXIV_MAX_RESULTS} (arXiv limit), received: {max_results}"
        )


def _compute_raw_fetch_limit(max_results: int) -> int:
    """
    Compute how many raw arXiv results to fetch before filtering.

    arXiv returns raw results. Since the pipeline filters papers with empty
    abstracts, withdrawn papers, and missing published dates, fetching only
    `max_results` raw papers may return fewer than requested valid papers.
    """
    fetch_with_buffer = max_results + EXTRA_RESULTS_BUFFER
    fetch_with_multiplier = max_results * EXTRA_RESULTS_MULTIPLIER
    return min(ARXIV_MAX_RESULTS, max(fetch_with_buffer, fetch_with_multiplier))


def _validate_raw_result_limit(raw_result_limit: int, *, max_results: int) -> int:
    if isinstance(raw_result_limit, bool) or not isinstance(raw_result_limit, int):
        raise ValueError("raw_result_limit must be an integer")
    if not max_results <= raw_result_limit <= ARXIV_MAX_RESULTS:
        raise ValueError(f"raw_result_limit must be between max_results and {ARXIV_MAX_RESULTS}")
    return raw_result_limit


def _collect_valid_papers(
    client: arxiv.Client,
    search: arxiv.Search,
    max_results: int,
) -> tuple[list[dict], int]:
    """Iterate through arXiv results and collect valid paper metadata."""
    results: list[dict] = []
    skipped = 0

    for paper in client.results(search):
        if _should_skip_paper(paper):
            skipped += 1
            continue

        metadata = _extract_metadata(paper)
        results.append(metadata)

        count = len(results)
        logger.debug(
            "  [%s/%s] %s: %s...",
            count,
            max_results,
            metadata["id"],
            metadata["title"][:60],
        )

        if count % 10 == 0:
            logger.info(
                "  Retrieved %s valid papers (skipped %s invalid), continuing...",
                count,
                skipped,
            )

        # Stop early once we have enough valid papers.
        if count >= max_results:
            break

    return results, skipped


def _should_skip_paper(paper: arxiv.Result) -> bool:
    """
    Return True when a paper should not be included in ingestion.

    Skipped cases:
      - Empty abstract
      - Abstract contains [WITHDRAWN]
      - Missing published date, because the metadata contract requires an integer year
    """
    paper_id = paper.get_short_id()

    abstract_text = (paper.summary or "").strip()
    if not abstract_text:
        logger.warning("  Skipping empty-abstract paper: %s", paper_id)
        return True

    if "[WITHDRAWN]" in abstract_text.upper():
        logger.warning("  Skipping withdrawn paper: %s", paper_id)
        return True

    if paper.published is None:
        logger.warning("  Skipping paper without published date: %s", paper_id)
        return True

    return False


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

    # _should_skip_paper() ensures paper.published is not None.
    published_year = paper.published.year

    metadata = {
        "id": arxiv_id,
        "title": paper.title.strip().replace("\n", " "),
        "authors": [str(author) for author in paper.authors],
        "year": published_year,
        "abstract": paper.summary.strip().replace("\n", " "),
        "pdf_url": pdf_url,
        "categories": list(paper.categories),
    }

    # Sanity check: ensure exactly the 7 required keys are present.
    assert set(metadata.keys()) == set(REQUIRED_KEYS), (
        f"Metadata key mismatch! Got: {set(metadata.keys())}, expected: {set(REQUIRED_KEYS)}"
    )

    return metadata


def validate_metadata_list(results: list[dict]) -> tuple[bool, list[str]]:
    """
    Validate that every dict in a results list has exactly 7 required keys
    and that important fields match the ingestion metadata contract.

    Used by unit tests and integration tests.

    Args:
        results: List of metadata dicts returned by search_papers().

    Returns:
        (is_valid, errors): True and an empty list if valid;
                            False and a list of error strings otherwise.
    """
    errors = []

    for i, item in enumerate(results):
        item_keys = set(item.keys())
        required_keys = set(REQUIRED_KEYS)

        missing = required_keys - item_keys
        extra = item_keys - required_keys

        if missing:
            errors.append(f"Paper[{i}] missing keys: {missing}")

        if extra:
            errors.append(f"Paper[{i}] has extra keys: {extra}")

        for key in ["id", "title", "abstract", "pdf_url"]:
            value = item.get(key)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"Paper[{i}].{key} must be a non-empty string")

        if not isinstance(item.get("authors"), list):
            errors.append(f"Paper[{i}].authors must be a list")

        if not isinstance(item.get("year"), int):
            errors.append(f"Paper[{i}].year must be int")

        if not isinstance(item.get("categories"), list):
            errors.append(f"Paper[{i}].categories must be a list")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# CLI interface — for quick manual testing from the terminal
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    import json

    _configure_console_output()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    parser = argparse.ArgumentParser(description="Search arXiv metadata for StructLitRAG")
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
        print("Validation failed:\n" + "\n".join(errors))
    else:
        print(f"Validation passed: {len(papers)} papers, exactly 7 keys each")

    for i, paper in enumerate(papers, 1):
        print(f"\n[{i}] {paper['id']} ({paper['year']})")
        print(f"    Title   : {paper['title'][:80]}{'...' if len(paper['title']) > 80 else ''}")
        print(
            f"    Authors : {', '.join(paper['authors'][:3])}"
            f"{'...' if len(paper['authors']) > 3 else ''}"
        )
        print(f"    Category: {', '.join(paper['categories'][:3])}")
        print(f"    PDF URL : {paper['pdf_url']}")
        print(f"    Abstract: {paper['abstract'][:100]}...")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            json.dump(papers, file, ensure_ascii=False, indent=2)
        print(f"\nSaved {len(papers)} papers -> {args.output}")
