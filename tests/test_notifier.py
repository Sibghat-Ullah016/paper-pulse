import requests
from src import notifier


def test_split_message_short_text() -> None:
    chunks = notifier._split_message("Short digest", max_len=50)
    assert chunks == ["Short digest"]


def test_split_message_long_paragraphs() -> None:
    text = "Para one\n\nPara two\n\nPara three"
    chunks = notifier._split_message(text, max_len=18)
    assert chunks == ["Para one\n\nPara two", "Para three"]


def test_send_empty_message_returns_false(monkeypatch) -> None:
    called = False

    def fake_post(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(notifier.requests, "post", fake_post)
    assert notifier.send_telegram_message("   ") is False
    assert called is False


def test_send_missing_credentials_returns_false(monkeypatch) -> None:
    monkeypatch.setattr(notifier, "load_dotenv", lambda: None)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)

    assert notifier.send_telegram_message("Hello") is False


def test_send_success_with_relay_headers(monkeypatch) -> None:
    monkeypatch.setattr(notifier, "load_dotenv", lambda: None)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")
    monkeypatch.setenv("TELEGRAM_API_BASE", "https://relay.example.dev/")
    monkeypatch.setenv("TELEGRAM_RELAY_SECRET", "top-secret")

    captured: dict = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"ok": True}

    def fake_post(url, json, headers, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(notifier.requests, "post", fake_post)

    assert notifier.send_telegram_message("Digest text") is True
    assert captured["url"] == "https://relay.example.dev/botfake-token/sendMessage"
    assert captured["headers"] == {"X-Relay-Secret": "top-secret"}
    assert captured["json"]["chat_id"] == "12345"
    assert captured["json"]["disable_web_page_preview"] is True


def test_send_network_error_returns_false(monkeypatch) -> None:
    monkeypatch.setattr(notifier, "load_dotenv", lambda: None)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")

    def broken_post(*args, **kwargs):
        raise requests.RequestException("Connection failed")

    monkeypatch.setattr(notifier.requests, "post", broken_post)
    assert notifier.send_telegram_message("Digest text") is False