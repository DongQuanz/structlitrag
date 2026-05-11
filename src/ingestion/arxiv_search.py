"""
arxiv_search.py (StructLitRAG Sprint 1 — Task P1)

Task: Receive a keyword → return a list of N paper metadata from arXiv.

Criteria:
  - Use arxiv.Client() + arxiv.Search(), sort by Relevance
  - Return a list of metadata with exactly 7 required keys
  - pdf_url constructed from get_short_id() — do NOT use result.pdf_url
  - Filter out [WITHDRAWN] papers and papers with empty abstracts
  - time.sleep(0.4) handled by Client's delay_seconds (not inside the loop)
  - Guard max_results > 2000 → raise ValueError
  - Retry up to 3 times on network timeout, exponential backoff 2**attempt
"""

import time
import logging
from typing import Optional
import arxiv

logger = logging.getLogger(__name__)

# 7 required keys as per spec
REQUIRED_KEYS = ["id", "title", "authors", "year", "abstract", "pdf_url", "categories"]

SLEEP_BETWEEN_CALLS = 0.4   # seconds — comply with arXiv rate limit (max 3 req/s)
MAX_RETRIES = 3             # number of retries on network timeout
ARXIV_MAX_RESULTS = 2000    # arXiv does not support more than 2000 results


def search_papers(
    query: str,
    max_results: int = 50,
    sort_by: arxiv.SortCriterion = arxiv.SortCriterion.Relevance,
    category_filter: Optional[str] = None,
) -> list[dict]:
    """
    Search for papers on arXiv and return a list of metadata.

    Args:
        query:           Search keyword (e.g. "vision transformer attention")
        max_results:     Maximum number of papers to retrieve (default 50, max 2000)
        sort_by:         Sort criterion (Relevance, SubmittedDate, LastUpdatedDate)
        category_filter: Filter by arXiv category (e.g. "cs.AI", "cs.LG"). None = no filter.

    Returns:
        List[dict], each dict contains exactly 7 keys:
            - id          (str)  : arXiv ID, e.g. "2010.11929"
            - title       (str)  : paper title
            - authors     (list) : list of author names
            - year        (int)  : publication year (from published date)
            - abstract    (str)  : paper abstract
            - pdf_url     (str)  : PDF download URL — f"https://arxiv.org/pdf/{id}"
            - categories  (list) : list of arXiv categories

    Raises:
        ValueError: if query is empty, max_results <= 0, or max_results > 2000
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
    

    # Apply category filter to query if provided
    search_query = query.strip()
    if category_filter:
        search_query = f"{search_query} AND cat:{category_filter}"

    logger.info(f"Searching arXiv: query='{search_query}', max_results={max_results}")

    # Use arxiv.Client() as per spec
    client = arxiv.Client(
        page_size=min(max_results, 100),  # API limit is 100/page
        delay_seconds=SLEEP_BETWEEN_CALLS,
        num_retries=0,  # Disable library-level retries; retries handled by outer loop
    )

    search = arxiv.Search(
        query=search_query,
        max_results=max_results,
        sort_by=sort_by,
    )

    results = []
    skipped = 0

    # Retry with exponential backoff on network timeout
    for attempt in range(MAX_RETRIES):
        try:
            for paper in client.results(search):
                abstract_text = paper.summary.strip()

                # Filter out invalid papers: empty abstract or withdrawn
                if not abstract_text or "[WITHDRAWN]" in abstract_text.upper():
                    logger.warning(
                        f"  Skipping withdrawn/empty abstract paper: {paper.get_short_id()}"
                    )
                    skipped += 1
                    continue

                metadata = _extract_metadata(paper)
                results.append(metadata)

                count = len(results)
                logger.debug(
                    f"  [{count}/{max_results}] {metadata['id']}: "
                    f"{metadata['title'][:60]}..."
                )
                if count % 10 == 0:
                    logger.info(
                        f"  Retrieved {count} papers (skipped {skipped} withdrawn), continuing..."
                    )

                # Stop early when enough valid papers are retrieved
                if count >= max_results:
                    break

            # Exit retry loop if successful
            break

        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                wait_time = 2 ** attempt
                logger.warning(
                    f"  Connection error (attempt {attempt + 1}/{MAX_RETRIES}): {e}. "
                    f"Retrying in {wait_time}s..."
                )
                time.sleep(wait_time)
                # Reset results to retry from scratch
                results = []
                skipped = 0
            else:
                logger.error(f"  Failed after {MAX_RETRIES} retries: {e}")
                raise

    if skipped:
        logger.info(f"  Total skipped: {skipped} withdrawn/empty abstract papers")
    logger.info(f"Retrieved {len(results)}/{max_results} requested papers (skipped {skipped} withdrawn)")
    print(f"  Retrieved {len(results)}/{max_results} requested papers (skipped {skipped} withdrawn)")
    return results


def _extract_metadata(paper: arxiv.Result) -> dict:
    """
    Extract exactly 7 required keys from an arxiv.Result object.

    Args:
        paper: A result object from the arXiv API

    Returns:
        dict with exactly 7 keys as per spec
    """
    # get_short_id() returns the standard ID (e.g., "2010.11929v2")
    arxiv_id = paper.get_short_id()

    # Construct pdf_url from ID instead of paper.pdf_url — as per spec
    # because paper.pdf_url sometimes points to an old URL or unwanted version
    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"

    metadata = {
        "id":         arxiv_id,
        "title":      paper.title.strip().replace("\n", " "),
        "authors":    [str(a) for a in paper.authors],
        "year":       paper.published.year if paper.published else None,
        "abstract":   paper.summary.strip().replace("\n", " "),
        "pdf_url":    pdf_url,
        "categories": paper.categories,
    }

    # Validation: ensure all 7 keys are present
    assert set(metadata.keys()) == set(REQUIRED_KEYS), (
        f"Metadata missing keys! Got: {set(metadata.keys())}, need: {set(REQUIRED_KEYS)}"
    )

    return metadata


def validate_metadata_list(results: list[dict]) -> tuple[bool, list[str]]:
    """
    Validate that a list of metadata dicts contains all 7 required keys.
    Used in unit tests and integration tests.

    Returns:
        (is_valid, errors): tuple of bool and list of error messages (empty if valid)
    """
    errors = []
    for i, item in enumerate(results):
        missing = set(REQUIRED_KEYS) - set(item.keys())
        if missing:
            errors.append(f"Paper[{i}] missing keys: {missing}")
        # Check for None values in important fields
        for key in ["id", "title", "abstract", "pdf_url"]:
            if item.get(key) is None:
                errors.append(f"Paper[{i}].{key} is None")

    return len(errors) == 0, errors


# ──────────────────────────────────────────────────────────────
# CLI interface (for quick testing from terminal)
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    import json

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="arXiv Search Module — StructLitRAG Sprint 1"
    )
    parser.add_argument("--query", "-q", required=True, help='Search keyword, e.g., "vision transformer"')
    parser.add_argument("--n", type=int, default=5, help="Number of papers to retrieve (default: 5)")
    parser.add_argument("--category", "-c", default=None, help='Filter by category, e.g., "cs.AI"')
    parser.add_argument("--output", "-o", default=None, help="Save JSON to file (optional)")
    args = parser.parse_args()

    print(f"\n🔍 Searching: '{args.query}' (n={args.n})")
    print("─" * 50)

    papers = search_papers(query=args.query, max_results=args.n, category_filter=args.category)

    # Validate
    is_valid, errors = validate_metadata_list(papers)
    if not is_valid:
        print(f"❌ Validation failed:\n" + "\n".join(errors))
    else:
        print(f"✅ Validation passed — {len(papers)} papers, exactly 7 keys")

    # Print results
    for i, p in enumerate(papers, 1):
        print(f"\n[{i}] {p['id']} ({p['year']})")
        print(f"    Title   : {p['title'][:80]}{'...' if len(p['title']) > 80 else ''}")
        print(f"    Authors : {', '.join(p['authors'][:3])}{'...' if len(p['authors']) > 3 else ''}")
        print(f"    Category: {', '.join(p['categories'][:3])}")
        print(f"    PDF URL : {p['pdf_url']}")
        print(f"    Abstract: {p['abstract'][:100]}...")

    # Save to file if --output is provided
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(papers, f, ensure_ascii=False, indent=2)
        print(f"\n💾 Saved {len(papers)} papers → {args.output}")