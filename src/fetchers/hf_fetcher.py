import requests
from src.models import ResearchItem
HF_API_URL = "https://huggingface.co/api/daily_papers"

def fetch_hf_papers(limit: int = 5) -> list[ResearchItem]:
    try:    
        response = requests.get(HF_API_URL, timeout=15)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as e:
        print(f"Error fetching Hugging Face papers: {e}")
        return []
    items: list[ResearchItem] = []
    for item in data[:limit]:
        paper = item.get("paper", {})
        paper_id = paper.get("id", "")
        if not paper_id:
            continue
        item_id = f"hf:{paper_id}"
        title = paper.get("title", "").strip()
        source = "huggingface"
        abstract= paper.get("summary", "").strip()
        url=f"https://huggingface.co/papers/{paper_id}"
        published_at=paper.get("publishedAt", "")[:10]
        items.append(ResearchItem(item_id=item_id,title=title,source=source,abstract=abstract,url=url,published_at=published_at))
    return items
