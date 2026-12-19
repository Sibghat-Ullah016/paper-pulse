import xml.etree.ElementTree as ET
import requests
from src.models import ResearchItem

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


def fetch_arxiv_papers(limit: int = 5) -> list[ResearchItem]:
    params = {
        "search_query": "cat:cs.AI OR cat:cs.LG OR cat:cs.CL",
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "max_results": limit,
    }
    try:
        response = requests.get(ARXIV_API_URL, params=params, timeout=15)
        response.raise_for_status()
        root = ET.fromstring(response.content)
    except (requests.RequestException, ET.ParseError) as e:
        print(f"Error fetching arxiv papers: {e}")
        return []

    items: list[ResearchItem] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = entry.findtext("atom:id", default="", namespaces=ATOM_NS)
        if not raw_id:
            continue

        raw_title = entry.findtext("atom:title", default="", namespaces=ATOM_NS)
        raw_summary = entry.findtext("atom:summary", default="", namespaces=ATOM_NS)
        raw_published = entry.findtext("atom:published", default="", namespaces=ATOM_NS)

        url = raw_id.strip()
        paper_id = url.rsplit("/", 1)[-1].split("v")[0]
        item_id = f"arxiv:{paper_id}"
        title = " ".join(raw_title.split())
        abstract = " ".join(raw_summary.split())
        published_at = raw_published[:10]

        items.append(
            ResearchItem(
                item_id=item_id,
                source="arxiv",
                title=title,
                abstract=abstract,
                url=url,
                published_at=published_at,
            )
        )

    return items