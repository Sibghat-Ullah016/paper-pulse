from collections.abc import Callable
import logging
import re
import time
import xml.etree.ElementTree as ET
import requests

from src.fetchers import USER_AGENT, FetchError
from src.models import ResearchItem, canonical_paper_id
from src.retry import retry_call

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
DEFAULT_ARXIV_CATEGORIES: tuple[str, ...] = ("cs.AI", "cs.LG", "cs.CL")
logger = logging.getLogger(__name__)


def fetch_arxiv_papers(
    limit: int = 5,
    categories: tuple[str, ...] | list[str] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[ResearchItem]:
    cats = tuple(categories) if categories else DEFAULT_ARXIV_CATEGORIES
    cleaned_cats = [cat.strip() for cat in cats if cat.strip()]
    if not cleaned_cats:
        cleaned_cats = list(DEFAULT_ARXIV_CATEGORIES)
    search_query = " OR ".join(f"cat:{cat}" for cat in cleaned_cats)

    params = {
        "search_query": search_query,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "max_results": limit,
    }

    def _request_feed() -> bytes:
        response = requests.get(
            ARXIV_API_URL,
            params=params,
            headers={"User-Agent": USER_AGENT},
            timeout=15,
        )
        response.raise_for_status()
        return response.content

    try:
        content = retry_call(_request_feed, sleep_fn=sleep_fn)
        root = ET.fromstring(content)
    except (requests.RequestException, ET.ParseError) as e:
        logger.error("Error fetching arXiv papers: %s", e)
        raise FetchError(f"Error fetching arXiv papers: {e}") from e

    items: list[ResearchItem] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = entry.findtext("atom:id", default="", namespaces=ATOM_NS).strip()
        if not raw_id or "/api/errors" in raw_id:
            continue

        raw_title = entry.findtext("atom:title", default="", namespaces=ATOM_NS)
        raw_summary = entry.findtext("atom:summary", default="", namespaces=ATOM_NS)
        raw_published = entry.findtext("atom:published", default="", namespaces=ATOM_NS)

        base_id = re.sub(r"v\d+$", "", raw_id.rstrip("/").rsplit("/", 1)[-1])
        if not base_id:
            continue

        item_id = canonical_paper_id(base_id, source="arxiv")
        url = raw_id.replace("http://arxiv.org/", "https://arxiv.org/", 1)
        title = " ".join(raw_title.split())
        abstract = " ".join(raw_summary.split())
        published_at = raw_published.strip()[:10]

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
