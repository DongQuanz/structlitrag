import argparse
import json
from pathlib import Path

from src.indexing.chunker import chunk_text
from src.ingestion.arxiv_search import search_papers
from src.ingestion.pdf_downloader import download_pdfs
from src.ingestion.pdf_parser import parse_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="StructLitRAG Ingest pipeline")
    parser.add_argument("--query", required=True, help="Research topic keyword")
    parser.add_argument("--n", type=int, default=20, help="Number of papers to fetch")
    parser.add_argument(
        "--output",
        default="data/chunks",
        help="Output directory for generated chunks",
    )

    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Searching arXiv: '{args.query}' (n={args.n})")
    papers = search_papers(query=args.query, max_results=args.n)
    print(f"Found {len(papers)} papers")

    print("[2/4] Downloading PDFs...")
    papers = download_pdfs(papers)
    downloaded = sum(1 for paper in papers if paper.get("local_pdf_path"))
    print(f"Downloaded {downloaded}/{len(papers)} PDFs")

    print("[3/4] Parsing & chunking...")
    all_chunks = []
    skipped_scanned = 0

    for paper in papers:
        local_pdf_path = paper.get("local_pdf_path")
        if not local_pdf_path:
            continue

        parsed = parse_pdf(local_pdf_path)
        if parsed is None:
            continue

        if parsed.get("is_scanned"):
            skipped_scanned += 1
            continue

        chunks = chunk_text(parsed, paper)
        all_chunks.extend(chunks)

    print(f"Generated {len(all_chunks)} chunks ({skipped_scanned} scanned PDFs skipped)")

    output_path = output_dir / "chunks.json"
    print(f"[4/4] Saving chunks to {output_path}...")
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(all_chunks, file, ensure_ascii=False, indent=2)

    print(f"Saved {output_path}")
    print("\nSprint 1 pipeline complete. Ready for Sprint 2 indexing.")


if __name__ == "__main__":
    main()
