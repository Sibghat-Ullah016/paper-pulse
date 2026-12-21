import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
import io
from dotenv import load_dotenv

from src.fetchers import FetchError
from src.fetchers.arxiv_fetcher import fetch_arxiv_papers
from src.fetchers.hf_fetcher import fetch_hf_papers
from src.models import ResearchItem, canonical_paper_id
from src.notifier import send_telegram_message
from src.ranker import rank_papers
from src.storage import get_seen_ids, init_db, mark_as_seen
from src.summarizer import summarize_papers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = PROJECT_ROOT / "logs" / "paper_pulse.log"
logger = logging.getLogger(__name__)


def configure_logging(log_path: Path = LOG_PATH) -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except OSError:
            pass

    log_path.parent.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )

    has_file_handler = any(
        isinstance(handler, RotatingFileHandler) for handler in root_logger.handlers
    )
    if not has_file_handler:
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    has_stream_handler = any(
        type(handler) is logging.StreamHandler for handler in root_logger.handlers
    )
    if not has_stream_handler:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)


def _deduplicate_papers(papers: list[ResearchItem]) -> list[ResearchItem]:
    unique: list[ResearchItem] = []
    seen_canonical: set[str] = set()
    for paper in papers:
        canon_id = canonical_paper_id(paper.item_id, source=paper.source)
        if canon_id in seen_canonical:
            continue
        seen_canonical.add(canon_id)
        unique.append(paper)
    return unique


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    configure_logging()
    init_db()

    all_papers: list[ResearchItem] = []
    sources_failed = 0

    for source_name, fetcher in (
        ("Hugging Face", fetch_hf_papers),
        ("arXiv", fetch_arxiv_papers),
    ):
        try:
            all_papers.extend(fetcher(limit=15))
        except FetchError as e:
            sources_failed += 1
            logger.error("%s fetch failed: %s", source_name, e)

    if sources_failed == 2:
        logger.error("All paper sources failed to fetch.")
        return 1

    unique_papers = _deduplicate_papers(all_papers)
    logger.info(
        "Fetched %d papers (%d unique).", len(all_papers), len(unique_papers)
    )

    seen_ids = get_seen_ids()
    new_papers = [
        paper
        for paper in unique_papers
        if paper.item_id not in seen_ids
        and canonical_paper_id(paper.item_id, source=paper.source) not in seen_ids
    ]
    logger.info("Found %d new papers.", len(new_papers))

    if not new_papers:
        logger.info("No new papers found today.")
        return 0

    ranked_papers = rank_papers(new_papers, top_k=4, min_score=2.0)
    if not ranked_papers:
        logger.info("No papers met the minimum score.")
        return 0

    digest = summarize_papers(ranked_papers)
    delivered = send_telegram_message(digest)

    if delivered:
        mark_as_seen(ranked_papers)
        logger.info("Delivered %d papers to Telegram.", len(ranked_papers))
        return 0

    logger.error("Delivery failed. Papers were not marked as seen.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
