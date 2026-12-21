import logging
import pytest
import requests

from src import notifier


def test_split_message_short_text() -> None:
    chunks = notifier._split_message("Short digest", max_len=50)
    assert chunks == ["Short digest"]


def test_split_message_long_paragraphs() -> None:
    text = "Para one\n\nPara two\n\nPara three"
    chunks = notifier._split_message(text, max_len=18)
    assert chunks == ["Para one\n\nPara two", "Para three"]


def test_split_message_invalid_max_len_raises() -> None:
    with pytest.raises(ValueError):
        notifier._split_message("Hello", max_len=0)
    with pytest.raises(ValueError):
        notifier._split_message("Hello", max_len=-5)


def test_split_message_single_newline_smart_chunking() -> None:
    text = "Line one\nLine two\nLine three"
    chunks = notifier._split_message(text, max_len=18)
    assert chunks == ["Line one\nLine two", "Line three"]


def test_split_message_word_boundary_fallback_and_hard_slice() -> None:
    text = "alpha beta gamma delta"
    chunks = notifier._split_message(text, max_len=11)
    assert chunks == ["alpha beta", "gamma delta"]

    unbroken = "a" * 25
    hard_chunks = notifier._split_message(unbroken, max_len=10)
    assert hard_chunks == ["a" * 10, "a" * 10, "a" * 5]


def test_send_empty_message_returns_false(monkeypatch) -> None:
    called = False

    def fake_post(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(notifier.requests, "post", fake_post)
    assert notifier.send_telegram_message("   ") is False
    assert called is False


def test_send_missing_credentials_returns_false(monkeypatch) -> None:
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)

    assert notifier.send_telegram_message("Hello") is False


def test_send_rejects_non_https_api_base(monkeypatch, caplog) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")
    monkeypatch.setenv("TELEGRAM_API_BASE", "http://insecure.example.dev")
    monkeypatch.delenv("TELEGRAM_RELAY_SECRET", raising=False)

    called = False

    def fake_post(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(notifier.requests, "post", fake_post)

    with caplog.at_level(logging.ERROR):
        assert notifier.send_telegram_message("Digest text", sleep_fn=lambda _: None) is False
    assert called is False


def test_send_success_with_relay_headers_and_link_preview_options(monkeypatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")
    monkeypatch.setenv("TELEGRAM_API_BASE", "  https://relay.example.dev/  ")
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
    assert captured["json"]["link_preview_options"] == {"is_disabled": True}
    assert "disable_web_page_preview" not in captured["json"]


def test_send_does_not_send_relay_secret_to_default_telegram_api(monkeypatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")
    monkeypatch.delenv("TELEGRAM_API_BASE", raising=False)
    monkeypatch.setenv("TELEGRAM_RELAY_SECRET", "top-secret")

    captured: dict = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"ok": True}

    def fake_post(url, json, headers, timeout):
        captured["url"] = url
        captured["headers"] = headers
        return FakeResponse()

    monkeypatch.setattr(notifier.requests, "post", fake_post)

    assert notifier.send_telegram_message("Digest text") is True
    assert captured["url"] == "https://api.telegram.org/botfake-token/sendMessage"
    assert "X-Relay-Secret" not in captured["headers"]


def test_send_redacts_token_on_http_error(monkeypatch, caplog) -> None:
    secret_token = "999888:SUPER_SECRET_TOKEN_XYZ"
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", secret_token)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")
    monkeypatch.delenv("TELEGRAM_API_BASE", raising=False)
    monkeypatch.delenv("TELEGRAM_RELAY_SECRET", raising=False)

    class FakeResponse:
        status_code = 403

        def raise_for_status(self) -> None:
            raise requests.HTTPError(
                f"403 Client Error: Forbidden for url: https://api.telegram.org/bot{secret_token}/sendMessage",
                response=self,
            )

    monkeypatch.setattr(notifier.requests, "post", lambda *a, **kw: FakeResponse())

    with caplog.at_level(logging.ERROR):
        assert notifier.send_telegram_message("Digest text", sleep_fn=lambda _: None) is False

    assert secret_token not in caplog.text
    assert "403" in caplog.text


def test_send_redacts_token_on_request_exception(monkeypatch, caplog) -> None:
    secret_token = "111222:ANOTHER_SECRET_TOKEN"
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", secret_token)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")
    monkeypatch.delenv("TELEGRAM_API_BASE", raising=False)
    monkeypatch.delenv("TELEGRAM_RELAY_SECRET", raising=False)

    def broken_post(*args, **kwargs):
        raise requests.ConnectionError(
            f"Max retries exceeded for https://api.telegram.org/bot{secret_token}/sendMessage"
        )

    monkeypatch.setattr(notifier.requests, "post", broken_post)

    with caplog.at_level(logging.ERROR):
        assert notifier.send_telegram_message("Digest text", sleep_fn=lambda _: None) is False

    assert secret_token not in caplog.text


def test_send_handles_telegram_ok_false(monkeypatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")
    monkeypatch.delenv("TELEGRAM_API_BASE", raising=False)

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"ok": False, "description": "Bad Request"}

    monkeypatch.setattr(notifier.requests, "post", lambda *a, **kw: FakeResponse())
    assert notifier.send_telegram_message("Digest text") is False


def test_send_handles_non_dict_json_response(monkeypatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")
    monkeypatch.delenv("TELEGRAM_API_BASE", raising=False)

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return ["unexpected", "list"]

    monkeypatch.setattr(notifier.requests, "post", lambda *a, **kw: FakeResponse())
    assert notifier.send_telegram_message("Digest text") is False
