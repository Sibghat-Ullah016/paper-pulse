from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from src.models import ResearchItem, canonical_paper_id

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "pulse.db"


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS seen_items (
                    item_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    sent_at TEXT NOT NULL
                )
                """
            )


def get_seen_ids(db_path: str | Path = DEFAULT_DB_PATH) -> set[str]:
    with closing(sqlite3.connect(db_path, timeout=10)) as conn:
        with conn:
            rows = conn.execute("SELECT item_id FROM seen_items").fetchall()
    seen: set[str] = set()
    for (raw_id,) in rows:
        seen.add(raw_id)
        seen.add(canonical_paper_id(raw_id))
    return seen


def mark_as_seen(
    items: list[ResearchItem],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with closing(sqlite3.connect(db_path, timeout=10)) as conn:
        with conn:
            for item in items:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO seen_items (item_id, title, source, sent_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (item.item_id, item.title, item.source, now),
                )
