import pytest
import requests

from src.fetchers import USER_AGENT, FetchError
from src.fetchers.arxiv_fetcher import fetch_arxiv_papers
from src.fetchers.hf_fetcher import fetch_hf_papers


def test_hf_fetcher_valid_whitespace_and_canonical_id(monkeypatch) -> None:
    captured: dict = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return [
                {
                    "paper": {
                        "id": "2612.12345v1",
                        "title": "  Multi-Line\n   Title  ",
                        "summary": "Line one\n\tline two  ",
                        "publishedAt": "2026-12-20T12:00:00Z",
                    }
                },
                {
                    "paper": {
                        "id": "custom-blog-id",
                        "title": "Non arXiv Paper",
                        "summary": "Summary text",
                        "publishedAt": "2026-12-19T00:00:00Z",
                    }
                },
            ]

    def fake_get(url, headers=None, timeout=None):
        captured["headers"] = headers
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("src.fetchers.hf_fetcher.requests.get", fake_get)

    items = fetch_hf_papers(limit=5)
    assert len(items) == 2
    assert captured["headers"]["User-Agent"] == USER_AGENT
    assert items[0].item_id == "arxiv:2612.12345"
    assert items[0].title == "Multi-Line Title"
    assert items[0].abstract == "Line one line two"
    assert items[0].published_at == "2026-12-20"
    assert items[1].item_id == "hf:custom-blog-id"


def test_hf_fetcher_skips_null_paper_and_missing_id(monkeypatch) -> None:
    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return [
                {"paper": None},
                "not-a-dict",
                {"paper": {"title": "Missing ID"}},
                {
                    "paper": {
                        "id": "2612.55555",
                        "title": "Valid Paper",
                        "summary": "Valid summary",
                        "publishedAt": "2026-12-20T01:02:03Z",
                    }
                },
            ]

    monkeypatch.setattr("src.fetchers.hf_fetcher.requests.get", lambda *a, **kw: FakeResponse())

    items = fetch_hf_papers(limit=10)
    assert len(items) == 1
    assert items[0].item_id == "arxiv:2612.55555"


def test_hf_fetcher_non_list_json_raises_fetch_error(monkeypatch) -> None:
    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return {"error": "rate limited"}

    monkeypatch.setattr("src.fetchers.hf_fetcher.requests.get", lambda *a, **kw: FakeResponse())

    with pytest.raises(FetchError):
        fetch_hf_papers(limit=5)


def test_hf_fetcher_request_error_raises_fetch_error(monkeypatch) -> None:
    def broken_get(*args, **kwargs):
        raise requests.RequestException("network down")

    monkeypatch.setattr("src.fetchers.hf_fetcher.requests.get", broken_get)

    with pytest.raises(FetchError):
        fetch_hf_papers(limit=5)


ARXIV_SAMPLE_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format</id>
    <title>Error</title>
    <summary>Invalid query</summary>
    <published>2026-12-20T00:00:00Z</published>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2612.31152v2</id>
    <title>  Scaling\n  Agents </title>
    <summary>  First sentence.\n  Second sentence.  </summary>
    <published>  2026-12-20T18:30:00Z </published>
  </entry>
</feed>
"""


def test_arxiv_fetcher_parses_atom_strips_version_skips_errors_and_normalizes_https(
    monkeypatch,
) -> None:
    captured: dict = {}

    class FakeResponse:
        content = ARXIV_SAMPLE_XML

        def raise_for_status(self) -> None:
            return None

    def fake_get(url, params=None, headers=None, timeout=None):
        captured["headers"] = headers
        captured["params"] = params
        return FakeResponse()

    monkeypatch.setattr("src.fetchers.arxiv_fetcher.requests.get", fake_get)

    items = fetch_arxiv_papers(limit=5)
    assert len(items) == 1
    assert captured["headers"]["User-Agent"] == USER_AGENT
    assert items[0].item_id == "arxiv:2612.31152"
    assert items[0].url == "https://arxiv.org/abs/2612.31152v2"
    assert items[0].title == "Scaling Agents"
    assert items[0].abstract == "First sentence. Second sentence."
    assert items[0].published_at == "2026-12-20"


def test_arxiv_fetcher_malformed_xml_raises_fetch_error(monkeypatch) -> None:
    class FakeResponse:
        content = b"<feed><broken>"

        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr("src.fetchers.arxiv_fetcher.requests.get", lambda *a, **kw: FakeResponse())

    with pytest.raises(FetchError):
        fetch_arxiv_papers(limit=5)


def test_arxiv_fetcher_custom_categories_builds_query(monkeypatch) -> None:
    captured: dict = {}

    class FakeResponse:
        content = ARXIV_SAMPLE_XML

        def raise_for_status(self) -> None:
            return None

    def fake_get(url, params=None, headers=None, timeout=None):
        captured["params"] = params
        return FakeResponse()

    monkeypatch.setattr("src.fetchers.arxiv_fetcher.requests.get", fake_get)

    items = fetch_arxiv_papers(limit=5, categories=["cs.CV"])
    assert len(items) == 1
    assert captured["params"]["search_query"] == "cat:cs.CV"

    fetch_arxiv_papers(limit=5, categories=("cs.CV", "cs.CL"))
    assert captured["params"]["search_query"] == "cat:cs.CV OR cat:cs.CL"
