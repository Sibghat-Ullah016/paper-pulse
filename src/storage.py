import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from src.models import ResearchItem

DEFAULT_DB_PATH = "data/pulse.db"
def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS seen_items (
                item_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                source TEXT NOT NULL,
                sent_at TEXT NOT NULL
            )
        ''')

def get_seen_ids(db_path: str = DEFAULT_DB_PATH) -> set[str]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute('SELECT item_id FROM seen_items')
        return {row[0] for row in rows.fetchall()}

def mark_as_seen(items: list[ResearchItem], db_path: str = DEFAULT_DB_PATH) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        for item in items:
            conn.execute('''
                INSERT OR IGNORE INTO seen_items (item_id, title, source, sent_at)
                VALUES (?, ?, ?, ?)
                ''', (item.item_id, item.title, item.source, now),
            )
            