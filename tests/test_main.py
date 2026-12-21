from datetime import datetime, timezone
from pathlib import Path

from src import main as main_module
from src.fetchers import FetchError
from src.models import ResearchItem


def _paper(item_id: str, source: str, title: str = "LLM Agent Reasoning") -> ResearchItem:
    return ResearchItem(
        item_id=item_id,
        source=source,
        title=title,
        abstract="LLM reasoning and agent systems.",
        url=f"https://example.org/{item_id}",
        published_at=datetime.now(timezone.utc).date().isoformat(),
    )


def _setup_isolated_main(monkeypatch, tmp_path: Path) -> Path:
    db_path = tmp_path / "test.db"
    monkeypatch.setattr(main_module, "load_dotenv", lambda *a, **kw: None)
    monkeypatch.setattr(main_module, "configure_logging", lambda *a, **kw: None)
    monkeypatch.setattr("src.storage.DEFAULT_DB_PATH", db_path)
    monkeypatch.setattr(main_module, "init_db", lambda: main_module.storage_init(db_path) if hasattr(main_module, "storage_init") else __import__("src.storage", fromlist=["init_db"]).init_db(db_path))
    monkeypatch.setattr(main_module, "get_seen_ids", lambda: __import__("src.storage", fromlist=["get_seen_ids"]).get_seen_ids(db_path))
    monkeypatch.setattr(main_module, "mark_as_seen", lambda items: __import__("src.storage", fromlist=["mark_as_seen"]).mark_as_seen(items, db_path))
    return db_path


def test_main_happy_path_marks_only_delivered_papers_seen_and_returns_zero(
    monkeypatch, tmp_path: Path
) -> None:
    db_path = _setup_isolated_main(monkeypatch, tmp_path)
    hf_papers = [_paper(f"arxiv:2612.0000{i}", "huggingface") for i in range(1, 6)]
    monkeypatch.setattr(main_module, "fetch_hf_papers", lambda limit=15: hf_papers)
    monkeypatch.setattr(main_module, "fetch_arxiv_papers", lambda limit=15: [])
    monkeypatch.setattr(main_module, "summarize_papers", lambda papers: "Daily Digest")
    monkeypatch.setattr(main_module, "send_telegram_message", lambda digest: True)

    exit_code = main_module.main()
    assert exit_code == 0

    from src.storage import get_seen_ids

    seen = get_seen_ids(db_path)
    assert len(seen) == 4  # top_k=4 delivered, 5th paper NOT marked seen


def test_main_failed_delivery_does_not_mark_seen_and_returns_one(
    monkeypatch, tmp_path: Path
) -> None:
    db_path = _setup_isolated_main(monkeypatch, tmp_path)
    monkeypatch.setattr(
        main_module, "fetch_hf_papers", lambda limit=15: [_paper("arxiv:2612.11111", "huggingface")]
    )
    monkeypatch.setattr(main_module, "fetch_arxiv_papers", lambda limit=15: [])
    monkeypatch.setattr(main_module, "summarize_papers", lambda papers: "Daily Digest")
    monkeypatch.setattr(main_module, "send_telegram_message", lambda digest: False)

    exit_code = main_module.main()
    assert exit_code == 1

    from src.storage import get_seen_ids

    assert get_seen_ids(db_path) == set()


def test_main_total_fetch_failure_returns_one(monkeypatch, tmp_path: Path) -> None:
    _setup_isolated_main(monkeypatch, tmp_path)

    def fail_fetch(limit=15):
        raise FetchError("API outage")

    monkeypatch.setattr(main_module, "fetch_hf_papers", fail_fetch)
    monkeypatch.setattr(main_module, "fetch_arxiv_papers", fail_fetch)

    assert main_module.main() == 1


def test_main_partial_fetch_failure_still_delivers_and_returns_zero(
    monkeypatch, tmp_path: Path
) -> None:
    db_path = _setup_isolated_main(monkeypatch, tmp_path)

    def fail_hf(limit=15):
        raise FetchError("HF down")

    monkeypatch.setattr(main_module, "fetch_hf_papers", fail_hf)
    monkeypatch.setattr(
        main_module,
        "fetch_arxiv_papers",
        lambda limit=15: [_paper("arxiv:2612.22222", "arxiv")],
    )
    monkeypatch.setattr(main_module, "summarize_papers", lambda papers: "Digest")
    monkeypatch.setattr(main_module, "send_telegram_message", lambda digest: True)

    assert main_module.main() == 0

    from src.storage import get_seen_ids

    assert "arxiv:2612.22222" in get_seen_ids(db_path)


def test_main_deduplicates_cross_source_papers_within_batch(
    monkeypatch, tmp_path: Path
) -> None:
    _setup_isolated_main(monkeypatch, tmp_path)
    hf_item = _paper("hf:2612.12345", "huggingface", title="LLM Agent Paper (HF)")
    arxiv_item = _paper("arxiv:2612.12345", "arxiv", title="LLM Agent Paper (arXiv)")

    monkeypatch.setattr(main_module, "fetch_hf_papers", lambda limit=15: [hf_item])
    monkeypatch.setattr(main_module, "fetch_arxiv_papers", lambda limit=15: [arxiv_item])

    summarized_papers: list[ResearchItem] = []

    def fake_summarize(papers):
        summarized_papers.extend(papers)
        return "Digest"

    monkeypatch.setattr(main_module, "summarize_papers", fake_summarize)
    monkeypatch.setattr(main_module, "send_telegram_message", lambda digest: True)

    assert main_module.main() == 0
    assert len(summarized_papers) == 1
    assert summarized_papers[0].source == "huggingface"
