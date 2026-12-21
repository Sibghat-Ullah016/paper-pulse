from collections.abc import Callable
import logging
import time
import requests

from src.fetchers import USER_AGENT, FetchError
from src.models import ResearchItem, canonical_paper_id
from src.retry import retry_call

HF_API_URL = "https://huggingface.co/api/daily_papers"
logger = logging.getLogger(__name__)


def fetch_hf_papers(
    limit: int = 5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[ResearchItem]:
    def _request_json():
        response = requests.get(
            HF_API_URL,
            headers={"User-Agent": USER_AGENT},
            timeout=15,
        )
        response.raise_for_status()
        return response.json()

    try:
        data = retry_call(_request_json, sleep_fn=sleep_fn)
    except (requests.RequestException, ValueError) as e:
        logger.error("Error fetching Hugging Face papers: %s", e)
        raise FetchError(f"Error fetching Hugging Face papers: {e}") from e

    if not isinstance(data, list):
        logger.error(
            "Unexpected Hugging Face response type: %s", type(data).__name__
        )
        raise FetchError("Unexpected Hugging Face response format: expected a list")

    items: list[ResearchItem] = []
    for item in data[:limit]:
        paper = (item.get("paper") if isinstance(item, dict) else None) or {}
        if not isinstance(paper, dict):
            continue

        paper_id = str(paper.get("id") or "").strip()
        if not paper_id:
            continue

        item_id = canonical_paper_id(paper_id, source="huggingface")
        title = " ".join((paper.get("title") or "").split())
        abstract = " ".join((paper.get("summary") or "").split())
        url = f"https://huggingface.co/papers/{paper_id}"
        published_at = (paper.get("publishedAt") or "").strip()[:10]

        items.append(
            ResearchItem(
                item_id=item_id,
                source="huggingface",
                title=title,
                abstract=abstract,
                url=url,
                published_at=published_at,
            )
        )

    return items
