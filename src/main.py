from src.fetchers.hf_fetcher import fetch_hf_papers
from src.fetchers.arxiv_fetcher import fetch_arxiv_papers
def main()-> None:
    all_papers = fetch_hf_papers(limit=5) + fetch_arxiv_papers(limit=5)
    print(f"Fetched {len(all_papers)} papers:")
    for idx, paper in enumerate(all_papers, start=1):
        print(f"{idx}. {paper.title} ({paper.source}) - {paper.published_at} - ({paper.url}) ")
if __name__ == "__main__":
    main()