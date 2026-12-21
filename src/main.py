from src.fetchers.arxiv_fetcher import fetch_arxiv_papers
from src.fetchers.hf_fetcher import fetch_hf_papers
from src.ranker import rank_papers
from src.storage import get_seen_ids, init_db, mark_as_seen


def main() -> None:
    init_db()
    all_papers = fetch_hf_papers(limit=15) + fetch_arxiv_papers(limit=15)
    print(f"Fetched {len(all_papers)} papers.")

    seen_ids = get_seen_ids()
    new_papers = [
        paper for paper in all_papers if paper.item_id not in seen_ids
    ]
    print(f"Found {len(new_papers)} new papers.")

    if not new_papers:
        print("No new papers found today.")
        return

    ranked_papers = rank_papers(new_papers, top_k=4, min_score=2.0)
    if not ranked_papers:
        print("No papers met the minimum score.")
        return

    for idx, paper in enumerate(ranked_papers, start=1):
        print(
            f"{idx}. [{paper.score}] {paper.title} "
            f"({paper.source}) - {paper.published_at} - {paper.url}"
        )

    mark_as_seen(ranked_papers)


if __name__ == "__main__":
    main()