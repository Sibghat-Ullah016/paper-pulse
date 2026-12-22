import argparse
import io
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
from dotenv import load_dotenv

from src.fetchers import FetchError
from src.fetchers.arxiv_fetcher import fetch_arxiv_papers
from src.fetchers.hf_fetcher import fetch_hf_papers
from src.models import ResearchItem, canonical_paper_id
from src.notifier import send_telegram_message
from src.ranker import rank_papers
from src.storage import (
    get_seen_ids,
    get_seen_ids_json,
    init_db,
    mark_as_seen,
    mark_as_seen_json,
)
from src.summarizer import summarize_papers
from src.topics import TOPIC_PRESETS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = PROJECT_ROOT / "logs" / "paper_pulse.log"
logger = logging.getLogger(__name__)


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {value!r}") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def _non_negative_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="paper-pulse",
        description="Fetch, rank, summarize, and deliver a daily AI research digest.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run pipeline and print digest without sending to Telegram or updating state.",
    )
    parser.add_argument(
        "--topic",
        choices=sorted(TOPIC_PRESETS.keys()),
        default="all",
        help="Topic preset controlling arXiv categories and ranking concepts (default: all).",
    )
    parser.add_argument(
        "--top-k",
        type=_positive_int,
        default=4,
        help="Maximum number of papers to include in the digest (default: 4).",
    )
    parser.add_argument(
        "--min-score",
        type=_non_negative_float,
        default=2.0,
        help="Minimum relevance score required to qualify (default: 2.0).",
    )
    parser.add_argument(
        "--max-age-days",
        type=_positive_int,
        default=30,
        help="Maximum paper age in days (default: 30).",
    )
    parser.add_argument(
        "--state-file",
        default=None,
        help="Optional JSON state file path (uses JSON store instead of local SQLite).",
    )
    return parser.parse_args(argv)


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


def main(argv: list[str] | None = None) -> int:
    args = parse_args([] if argv is None else argv)
    load_dotenv(PROJECT_ROOT / ".env")
    configure_logging()

    state_file = (
        args.state_file or os.getenv("PAPER_PULSE_STATE_FILE") or ""
    ).strip() or None
    if state_file is None:
        init_db()

    preset = TOPIC_PRESETS[args.topic]

    all_papers: list[ResearchItem] = []
    sources_failed = 0

    try:
        all_papers.extend(fetch_hf_papers(limit=15))
    except FetchError as e:
        sources_failed += 1
        logger.error("Hugging Face fetch failed: %s", e)

    try:
        if args.topic == "all":
            all_papers.extend(fetch_arxiv_papers(limit=15))
        else:
            all_papers.extend(
                fetch_arxiv_papers(limit=15, categories=preset.arxiv_categories)
            )
    except FetchError as e:
        sources_failed += 1
        logger.error("arXiv fetch failed: %s", e)

    if sources_failed == 2:
        logger.error("All paper sources failed to fetch.")
        return 1

    unique_papers = _deduplicate_papers(all_papers)
    logger.info(
        "Fetched %d papers (%d unique).", len(all_papers), len(unique_papers)
    )

    try:
        seen_ids = (
            get_seen_ids_json(state_file) if state_file is not None else get_seen_ids()
        )
    except ValueError as e:
        logger.error("Failed to read state file: %s", e)
        return 1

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

    ranked_papers = rank_papers(
        new_papers,
        concepts=preset.concepts,
        top_k=args.top_k,
        min_score=args.min_score,
        max_age_days=args.max_age_days,
    )
    if not ranked_papers:
        logger.info("No papers met the minimum score.")
        return 0

    digest = summarize_papers(ranked_papers)

    if args.dry_run:
        logger.info("Dry run enabled. Skipping Telegram delivery and state update.")
        print(digest)
        return 0

    delivered = send_telegram_message(digest)

    if delivered:
        if state_file is not None:
            mark_as_seen_json(ranked_papers, state_file)
        else:
            mark_as_seen(ranked_papers)
        logger.info("Delivered %d papers to Telegram.", len(ranked_papers))
        return 0

    logger.error("Delivery failed. Papers were not marked as seen.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
