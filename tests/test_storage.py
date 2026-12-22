import json
import sqlite3
from pathlib import Path
import pytest

from src.models import ResearchItem, canonical_paper_id
from src.storage import (
    DEFAULT_DB_PATH,
    get_seen_ids,
    get_seen_ids_json,
    init_db,
    mark_as_seen,
    mark_as_seen_json,
)


def test_default_db_path_is_anchored_to_repo_root() -> None:
    db_path = Path(DEFAULT_DB_PATH)
    assert db_path.is_absolute()
    assert db_path.name == "pulse.db"
    assert db_path.parent.name == "data"


def test_storage_creates_nested_dirs_and_deduplicates(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "sub" / "test.db"
    init_db(db_file)
    assert db_file.exists()

    item = ResearchItem(
        item_id="hf:101",
        title="Paper 1",
        abstract="Abstract 1",
        score=0.0,
        published_at="2026-12-10",
        source="huggingface",
        url="https://huggingface.co/papers/101",
    )
    mark_as_seen([item], db_file)
    mark_as_seen([item], db_file)

    seen = get_seen_ids(db_file)
    assert seen == {"hf:101"}


def test_storage_closes_connections_explicitly(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "close_check.db"
    closed_count = 0
    real_connect = sqlite3.connect

    class TrackingConnection:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, exc_type, exc, tb):
            return self._inner.__exit__(exc_type, exc, tb)

        def execute(self, *args, **kwargs):
            return self._inner.execute(*args, **kwargs)

        def close(self) -> None:
            nonlocal closed_count
            closed_count += 1
            self._inner.close()

    def tracked_connect(*args, **kwargs):
        return TrackingConnection(real_connect(*args, **kwargs))

    monkeypatch.setattr("src.storage.sqlite3.connect", tracked_connect)

    init_db(db_file)
    item = ResearchItem(
        item_id="arxiv:2612.12345",
        title="Paper",
        abstract="Abs",
        published_at="2026-12-10",
        source="arxiv",
        url="https://arxiv.org/abs/2612.12345",
    )
    mark_as_seen([item], db_file)
    _ = get_seen_ids(db_file)

    assert closed_count == 3


def test_storage_legacy_hf_and_versioned_ids_match_canonical(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy.db"
    init_db(db_file)

    legacy_items = [
        ResearchItem(
            item_id="hf:2612.31152",
            title="Legacy HF Paper",
            abstract="Abstract",
            published_at="2026-12-10",
            source="huggingface",
            url="https://huggingface.co/papers/2612.31152",
        ),
        ResearchItem(
            item_id="arxiv:2612.40001v2",
            title="Legacy Versioned arXiv Paper",
            abstract="Abstract",
            published_at="2026-12-10",
            source="arxiv",
            url="https://arxiv.org/abs/2612.40001v2",
        ),
    ]
    mark_as_seen(legacy_items, db_file)

    seen = get_seen_ids(db_file)
    assert "arxiv:2612.31152" in seen
    assert "hf:2612.31152" in seen
    assert "arxiv:2612.40001" in seen
    assert canonical_paper_id("2612.31152v1", source="arxiv") in seen
    assert canonical_paper_id("non-arxiv-slug", source="huggingface") == "hf:non-arxiv-slug"


def test_json_state_missing_file_returns_empty_set(tmp_path: Path) -> None:
    state_file = tmp_path / "does_not_exist" / "seen_ids.json"
    assert get_seen_ids_json(state_file) == set()


def test_json_state_creates_dirs_sorts_deterministically_and_merges_idempotently(
    tmp_path: Path,
) -> None:
    state_file = tmp_path / "nested" / "state" / "seen_ids.json"
    items_batch_1 = [
        ResearchItem(
            item_id="arxiv:2612.90002",
            title="Paper B",
            abstract="Abs",
            published_at="2026-12-20",
            source="arxiv",
            url="https://arxiv.org/abs/2612.90002",
        ),
        ResearchItem(
            item_id="arxiv:2612.10001v2",
            title="Paper A",
            abstract="Abs",
            published_at="2026-12-20",
            source="arxiv",
            url="https://arxiv.org/abs/2612.10001v2",
        ),
    ]
    mark_as_seen_json(items_batch_1, state_file)
    assert state_file.exists()

    raw_text = state_file.read_text(encoding="utf-8")
    assert raw_text.endswith("\n")
    data = json.loads(raw_text)
    assert data == {"seen_ids": ["arxiv:2612.10001", "arxiv:2612.90002"]}

    # Merge duplicate + new item idempotently
    items_batch_2 = [
        items_batch_1[0],
        ResearchItem(
            item_id="hf:custom-slug",
            title="Custom",
            abstract="Abs",
            published_at="2026-12-20",
            source="huggingface",
            url="https://huggingface.co/papers/custom-slug",
        ),
    ]
    mark_as_seen_json(items_batch_2, state_file)
    data2 = json.loads(state_file.read_text(encoding="utf-8"))
    assert data2 == {
        "seen_ids": ["arxiv:2612.10001", "arxiv:2612.90002", "hf:custom-slug"]
    }


def test_json_state_normalizes_legacy_hf_and_versioned_ids(tmp_path: Path) -> None:
    state_file = tmp_path / "seen_ids.json"
    state_file.write_text(
        json.dumps({"seen_ids": ["hf:2612.31152", "arxiv:2612.40001v3"]}),
        encoding="utf-8",
    )

    seen = get_seen_ids_json(state_file)
    assert "arxiv:2612.31152" in seen
    assert "hf:2612.31152" in seen
    assert "arxiv:2612.40001" in seen


def test_json_state_corrupt_file_raises_without_wiping(tmp_path: Path) -> None:
    state_file = tmp_path / "corrupt.json"
    corrupt_content = "{not valid json"
    state_file.write_text(corrupt_content, encoding="utf-8")

    with pytest.raises(ValueError):
        get_seen_ids_json(state_file)

    item = ResearchItem(
        item_id="arxiv:2612.12345",
        title="Paper",
        abstract="Abs",
        published_at="2026-12-20",
        source="arxiv",
        url="https://arxiv.org/abs/2612.12345",
    )
    with pytest.raises(ValueError):
        mark_as_seen_json([item], state_file)

    # Original file content remains untouched
    assert state_file.read_text(encoding="utf-8") == corrupt_content
