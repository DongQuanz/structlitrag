"""
arxiv_search.py (StructLitRAG Sprint 1 — Task P1)

Nhiệm vụ: Nhận keyword → trả về list metadata của N paper từ arXiv.

Tiêu chí:
  - Dùng arxiv.Client() + arxiv.Search(), sort by Relevance
  - Trả về list metadata đủ 7 keys
  - pdf_url construct từ get_short_id() — KHÔNG dùng result.pdf_url
  - Lọc paper [WITHDRAWN] và abstract rỗng
  - time.sleep(0.4) sau mỗi batch (rate limit arXiv)
  - Guard max_results > 2000 → raise ValueError
  - Retry tối đa 3 lần khi network timeout, exponential backoff 2**attempt
"""

import time
import logging
from typing import Optional
import arxiv

logger = logging.getLogger(__name__)

# 7 keys bắt buộc theo spec
REQUIRED_KEYS = ["id", "title", "authors", "year", "abstract", "pdf_url", "categories"]

SLEEP_BETWEEN_CALLS = 0.4  # giây — tuân thủ arXiv rate limit (max 3 req/s)
MAX_RETRIES = 3  # số lần retry khi network timeout
ARXIV_MAX_RESULTS = 2000  # arXiv không hỗ trợ quá 2000 kết quả


def search_papers(
    query: str,
    max_results: int = 50,
    sort_by: arxiv.SortCriterion = arxiv.SortCriterion.Relevance,
    category_filter: Optional[str] = None,
) -> list[dict]:
    """
    Tìm kiếm paper trên arXiv và trả về list metadata.

    Args:
        query:           Từ khóa tìm kiếm (ví dụ: "vision transformer attention")
        max_results:     Số paper tối đa cần lấy (default 50, tối đa 2000)
        sort_by:         Tiêu chí sắp xếp (Relevance, SubmittedDate, LastUpdatedDate)
        category_filter: Lọc theo category arXiv (ví dụ: "cs.AI", "cs.LG"). None = không lọc.

    Returns:
        List[dict], mỗi dict có đúng 7 keys:
            - id          (str)  : arXiv ID, ví dụ "2010.11929"
            - title       (str)  : tiêu đề paper
            - authors     (list) : danh sách tên tác giả
            - year        (int)  : năm xuất bản (từ published date)
            - abstract    (str)  : tóm tắt paper
            - pdf_url     (str)  : URL tải PDF — f"https://arxiv.org/pdf/{id}"
            - categories  (list) : danh sách category arXiv

    Raises:
        ValueError: nếu query rỗng, max_results <= 0, hoặc max_results > 2000
    """
    # --- Input validation ---
    if not query or not query.strip():
        raise ValueError("query không được rỗng")

    if max_results <= 0:
        raise ValueError(f"max_results phải > 0, nhận được: {max_results}")

    if max_results > ARXIV_MAX_RESULTS:
        raise ValueError(
            f"max_results không được vượt quá {ARXIV_MAX_RESULTS} (giới hạn arXiv), "
            f"nhận được: {max_results}"
        )

    # Áp dụng category filter vào query nếu có
    search_query = query.strip()
    if category_filter:
        search_query = f"{search_query} AND cat:{category_filter}"

    logger.info(
        f"Đang tìm kiếm arXiv: query='{search_query}', max_results={max_results}"
    )

    # Dùng arxiv.Client() theo spec
    client = arxiv.Client(
        page_size=min(max_results, 100),  # API giới hạn 100/page
        delay_seconds=SLEEP_BETWEEN_CALLS,
        num_retries=MAX_RETRIES,
    )

    search = arxiv.Search(
        query=search_query,
        max_results=max_results,
        sort_by=sort_by,
    )

    results = []
    skipped = 0

    # Retry với exponential backoff khi network timeout
    for attempt in range(MAX_RETRIES):
        try:
            for paper in client.results(search):
                abstract_text = paper.summary.strip()

                # Lọc bỏ paper rác: abstract rỗng hoặc đã bị rút lại
                if not abstract_text or "[WITHDRAWN]" in abstract_text.upper():
                    logger.warning(
                        f"  Bỏ qua paper withdrawn/rỗng abstract: {paper.get_short_id()}"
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
                        f"  Đã lấy {count} paper (bỏ qua {skipped} withdrawn), tiếp tục..."
                    )

                time.sleep(SLEEP_BETWEEN_CALLS)

                # Dừng sớm khi đủ max_results paper hợp lệ
                if count >= max_results:
                    break

            # Thoát khỏi retry loop nếu thành công
            break

        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                wait_time = 2**attempt
                logger.warning(
                    f"  Lỗi kết nối (attempt {attempt + 1}/{MAX_RETRIES}): {e}. "
                    f"Retry sau {wait_time}s..."
                )
                time.sleep(wait_time)
                # Reset results để retry từ đầu
                results = []
                skipped = 0
            else:
                logger.error(f"  Thất bại sau {MAX_RETRIES} lần retry: {e}")
                raise

    if skipped:
        logger.info(f"  Tổng bỏ qua: {skipped} paper withdrawn/không có abstract")
    logger.info(f"Tìm thấy {len(results)} paper cho query: '{query}'")
    print(
        f"  Tìm thấy {len(results)} paper cho query: '{query}' (bỏ qua {skipped} withdrawn)"
    )
    return results


def _extract_metadata(paper: arxiv.Result) -> dict:
    """
    Trích xuất đúng 7 keys bắt buộc từ một arxiv.Result.

    Args:
        paper: Kết quả từ arxiv API

    Returns:
        dict với đúng 7 keys theo spec
    """
    # get_short_id() trả về ID chuẩn nhất (ví dụ "2010.11929v2")
    arxiv_id = paper.get_short_id()

    # Construct pdf_url từ ID thay vì paper.pdf_url — theo spec
    # vì paper.pdf_url đôi khi trỏ về URL cũ hoặc version không mong muốn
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

    # Validation: đảm bảo đủ 7 keys
    assert set(metadata.keys()) == set(REQUIRED_KEYS), (
        f"Metadata thiếu key! Có: {set(metadata.keys())}, cần: {set(REQUIRED_KEYS)}"
    )

    return metadata


def validate_metadata_list(results: list[dict]) -> tuple[bool, list[str]]:
    """
    Kiểm tra danh sách metadata có đủ 7 keys bắt buộc không.
    Dùng trong unit test và integration test.

    Returns:
        (is_valid, errors): tuple bool và list lỗi (rỗng nếu hợp lệ)
    """
    errors = []
    for i, item in enumerate(results):
        missing = set(REQUIRED_KEYS) - set(item.keys())
        if missing:
            errors.append(f"Paper[{i}] thiếu keys: {missing}")
        # Kiểm tra không có giá trị None ở các field quan trọng
        for key in ["id", "title", "abstract", "pdf_url"]:
            if item.get(key) is None:
                errors.append(f"Paper[{i}].{key} là None")

    return len(errors) == 0, errors


# ──────────────────────────────────────────────────────────────
# CLI interface (dùng để test nhanh từ terminal)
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
    parser.add_argument(
        "--query",
        "-q",
        required=True,
        help='Từ khóa tìm kiếm, ví dụ: "vision transformer"',
    )
    parser.add_argument(
        "--n", type=int, default=5, help="Số paper cần lấy (default: 5)"
    )
    parser.add_argument(
        "--category", "-c", default=None, help='Lọc category, ví dụ: "cs.AI"'
    )
    parser.add_argument(
        "--output", "-o", default=None, help="Lưu JSON ra file (optional)"
    )
    args = parser.parse_args()

    print(f"\n🔍 Tìm kiếm: '{args.query}' (n={args.n})")
    print("─" * 50)

    papers = search_papers(
        query=args.query, max_results=args.n, category_filter=args.category
    )

    # Validate
    is_valid, errors = validate_metadata_list(papers)
    if not is_valid:
        print("❌ Validation thất bại:\n" + "\n".join(errors))
    else:
        print(f"✅ Validation passed — {len(papers)} papers, đủ 7 keys")

    # In kết quả
    for i, p in enumerate(papers, 1):
        print(f"\n[{i}] {p['id']} ({p['year']})")
        print(f"    Title   : {p['title'][:80]}{'...' if len(p['title']) > 80 else ''}")
        print(
            f"    Authors : {', '.join(p['authors'][:3])}{'...' if len(p['authors']) > 3 else ''}"
        )
        print(f"    Category: {', '.join(p['categories'][:3])}")
        print(f"    PDF URL : {p['pdf_url']}")
        print(f"    Abstract: {p['abstract'][:100]}...")

    # Lưu file nếu có --output
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(papers, f, ensure_ascii=False, indent=2)
        print(f"\n💾 Đã lưu {len(papers)} papers → {args.output}")
