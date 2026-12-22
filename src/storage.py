from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import tempfile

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


def _read_json_raw_ids(path: Path) -> list[str]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt JSON state file {path}: {exc}") from exc

    if not isinstance(payload, dict) or not isinstance(payload.get("seen_ids"), list):
        raise ValueError(
            f"Invalid JSON state schema in {path}: expected object with 'seen_ids' list"
        )

    raw_ids = payload["seen_ids"]
    if not all(isinstance(entry, str) for entry in raw_ids):
        raise ValueError(
            f"Invalid JSON state schema in {path}: all 'seen_ids' entries must be strings"
        )
    return raw_ids


def get_seen_ids_json(state_path: str | Path) -> set[str]:
    raw_ids = _read_json_raw_ids(Path(state_path))
    seen: set[str] = set()
    for raw_id in raw_ids:
        seen.add(raw_id)
        seen.add(canonical_paper_id(raw_id))
    return seen


def mark_as_seen_json(
    items: list[ResearchItem],
    state_path: str | Path,
) -> None:
    path = Path(state_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    existing_raw_ids = _read_json_raw_ids(path)
    merged: set[str] = {canonical_paper_id(raw_id) for raw_id in existing_raw_ids}
    for item in items:
        merged.add(canonical_paper_id(item.item_id, source=item.source))

    serialized = json.dumps({"seen_ids": sorted(merged)}, indent=2, ensure_ascii=False) + "\n"

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(serialized)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
