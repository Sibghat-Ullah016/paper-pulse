from datetime import datetime, timezone
import json
from pathlib import Path
import pytest

from src import main as main_module
from src.fetchers import FetchError
from src.models import ResearchItem
from src.topics import TOPIC_PRESETS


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
    monkeypatch.delenv("PAPER_PULSE_STATE_FILE", raising=False)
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


def test_parse_args_defaults_and_custom_flags() -> None:
    defaults = main_module.parse_args([])
    assert defaults.dry_run is False
    assert defaults.topic == "all"
    assert defaults.top_k == 4
    assert defaults.min_score == 2.0
    assert defaults.max_age_days == 30
    assert defaults.state_file is None

    custom = main_module.parse_args(
        [
            "--dry-run",
            "--topic",
            "multimodal",
            "--top-k",
            "2",
            "--min-score",
            "1.5",
            "--max-age-days",
            "14",
            "--state-file",
            ".state/seen_ids.json",
        ]
    )
    assert custom.dry_run is True
    assert custom.topic == "multimodal"
    assert custom.top_k == 2
    assert custom.min_score == 1.5
    assert custom.max_age_days == 14
    assert custom.state_file == ".state/seen_ids.json"


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["--topic", "nonexistent"],
        ["--top-k", "0"],
        ["--top-k", "-1"],
        ["--min-score", "-0.5"],
        ["--max-age-days", "0"],
    ],
)
def test_parse_args_rejects_invalid_values(bad_argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main_module.parse_args(bad_argv)
    assert exc_info.value.code != 0


def test_main_dry_run_skips_telegram_and_state_updates(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    db_path = _setup_isolated_main(monkeypatch, tmp_path)
    monkeypatch.setattr(
        main_module,
        "fetch_hf_papers",
        lambda limit=15: [_paper("arxiv:2612.88888", "huggingface")],
    )
    monkeypatch.setattr(main_module, "fetch_arxiv_papers", lambda limit=15: [])
    monkeypatch.setattr(main_module, "summarize_papers", lambda papers: "Dry Run Digest Output")

    telegram_called = False

    def fail_if_called(digest: str) -> bool:
        nonlocal telegram_called
        telegram_called = True
        return True

    monkeypatch.setattr(main_module, "send_telegram_message", fail_if_called)

    exit_code = main_module.main(["--dry-run"])
    assert exit_code == 0
    assert telegram_called is False
    assert "Dry Run Digest Output" in capsys.readouterr().out

    from src.storage import get_seen_ids

    assert get_seen_ids(db_path) == set()


def test_main_state_file_uses_json_store_instead_of_sqlite(
    monkeypatch, tmp_path: Path
) -> None:
    state_file = tmp_path / "cloud_state" / "seen_ids.json"
    monkeypatch.setattr(main_module, "load_dotenv", lambda *a, **kw: None)
    monkeypatch.setattr(main_module, "configure_logging", lambda *a, **kw: None)

    def fail_sqlite(*args, **kwargs):
        raise AssertionError("SQLite should not be called when --state-file is set")

    monkeypatch.setattr(main_module, "init_db", fail_sqlite)
    monkeypatch.setattr(main_module, "get_seen_ids", fail_sqlite)
    monkeypatch.setattr(main_module, "mark_as_seen", fail_sqlite)

    monkeypatch.setattr(
        main_module,
        "fetch_hf_papers",
        lambda limit=15: [_paper("arxiv:2612.77701", "huggingface")],
    )
    monkeypatch.setattr(main_module, "fetch_arxiv_papers", lambda limit=15: [])
    monkeypatch.setattr(main_module, "summarize_papers", lambda papers: "Cloud Digest")
    monkeypatch.setattr(main_module, "send_telegram_message", lambda digest: True)

    exit_code = main_module.main(["--state-file", str(state_file)])
    assert exit_code == 0
    assert state_file.exists()
    assert json.loads(state_file.read_text(encoding="utf-8")) == {
        "seen_ids": ["arxiv:2612.77701"]
    }


def test_main_topic_preset_forwards_categories_and_concepts(
    monkeypatch, tmp_path: Path
) -> None:
    _setup_isolated_main(monkeypatch, tmp_path)
    captured: dict = {}

    monkeypatch.setattr(main_module, "fetch_hf_papers", lambda limit=15: [])

    def fake_arxiv(limit=15, categories=None):
        captured["categories"] = categories
        return [
            ResearchItem(
                item_id="arxiv:2612.66601",
                source="arxiv",
                title="Vision-Language Multimodal Model",
                abstract="Multimodal VLM benchmark.",
                url="https://arxiv.org/abs/2612.66601",
                published_at=datetime.now(timezone.utc).date().isoformat(),
            )
        ]

    real_rank = main_module.rank_papers

    def spy_rank(items, **kwargs):
        captured["rank_kwargs"] = kwargs
        return real_rank(items, **kwargs)

    monkeypatch.setattr(main_module, "fetch_arxiv_papers", fake_arxiv)
    monkeypatch.setattr(main_module, "rank_papers", spy_rank)
    monkeypatch.setattr(main_module, "summarize_papers", lambda papers: "VLM Digest")
    monkeypatch.setattr(main_module, "send_telegram_message", lambda digest: True)

    exit_code = main_module.main(["--topic", "multimodal", "--top-k", "2", "--min-score", "2.0"])
    assert exit_code == 0
    assert captured["categories"] == TOPIC_PRESETS["multimodal"].arxiv_categories
    assert "cs.CV" in captured["categories"]
    assert captured["rank_kwargs"]["concepts"] == TOPIC_PRESETS["multimodal"].concepts
    assert captured["rank_kwargs"]["top_k"] == 2
