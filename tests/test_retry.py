import logging
import pytest
import requests

from src import notifier
from src.fetchers import FetchError
from src.fetchers.arxiv_fetcher import fetch_arxiv_papers
from src.fetchers.hf_fetcher import fetch_hf_papers
from src.retry import is_transient_requests_error, retry_call


def _http_error(status_code: int, json_body=None, url: str = "https://example.org/api") -> requests.HTTPError:
    class FakeResponse:
        def __init__(self) -> None:
            self.status_code = status_code

        def json(self):
            if json_body is None:
                raise ValueError("No JSON")
            return json_body

    return requests.HTTPError(
        f"{status_code} Error for url: {url}",
        response=FakeResponse(),
    )


def test_retry_call_succeeds_after_transient_failure() -> None:
    attempts = 0
    sleeps: list[float] = []

    def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise requests.Timeout("timed out")
        return "ok"

    result = retry_call(flaky, max_attempts=3, base_delay=0.5, sleep_fn=sleeps.append)
    assert result == "ok"
    assert attempts == 2
    assert sleeps == [0.5]


def test_retry_call_exhausts_attempts_and_raises() -> None:
    attempts = 0
    sleeps: list[float] = []

    def always_503() -> str:
        nonlocal attempts
        attempts += 1
        raise _http_error(503)

    with pytest.raises(requests.HTTPError):
        retry_call(always_503, max_attempts=3, base_delay=1.0, sleep_fn=sleeps.append)

    assert attempts == 3
    assert sleeps == [1.0, 2.0]


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_retry_call_does_not_retry_non_transient_4xx(status_code: int) -> None:
    attempts = 0
    sleeps: list[float] = []

    def fail_4xx() -> str:
        nonlocal attempts
        attempts += 1
        raise _http_error(status_code)

    assert is_transient_requests_error(_http_error(status_code)) is False

    with pytest.raises(requests.HTTPError):
        retry_call(fail_4xx, max_attempts=3, base_delay=1.0, sleep_fn=sleeps.append)

    assert attempts == 1
    assert sleeps == []


def test_hf_fetcher_retries_transient_503_and_succeeds(monkeypatch) -> None:
    calls = 0
    sleeps: list[float] = []

    class SuccessResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return [
                {
                    "paper": {
                        "id": "2612.77777",
                        "title": "Recovered Paper",
                        "summary": "Summary",
                        "publishedAt": "2026-12-20T00:00:00Z",
                    }
                }
            ]

    def fake_get(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _http_error(503)
        return SuccessResponse()

    monkeypatch.setattr("src.fetchers.hf_fetcher.requests.get", fake_get)

    items = fetch_hf_papers(limit=5, sleep_fn=sleeps.append)
    assert calls == 2
    assert sleeps == [1.0]
    assert len(items) == 1
    assert items[0].item_id == "arxiv:2612.77777"


def test_arxiv_fetcher_does_not_retry_400_raises_fetch_error(monkeypatch) -> None:
    calls = 0
    sleeps: list[float] = []

    def fake_get(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise _http_error(400)

    monkeypatch.setattr("src.fetchers.arxiv_fetcher.requests.get", fake_get)

    with pytest.raises(FetchError):
        fetch_arxiv_papers(limit=5, sleep_fn=sleeps.append)

    assert calls == 1
    assert sleeps == []


def test_notifier_429_honors_retry_after_capped_and_redacts_token(
    monkeypatch, caplog
) -> None:
    secret_token = "555666:VERY_SECRET_BOT_TOKEN"
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", secret_token)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")
    monkeypatch.delenv("TELEGRAM_API_BASE", raising=False)
    monkeypatch.delenv("TELEGRAM_RELAY_SECRET", raising=False)

    calls = 0
    sleeps: list[float] = []

    class RateLimitedResponse:
        status_code = 429

        def json(self):
            return {"ok": False, "parameters": {"retry_after": 45}}

        def raise_for_status(self) -> None:
            raise requests.HTTPError(
                f"429 Too Many Requests for url: https://api.telegram.org/bot{secret_token}/sendMessage",
                response=self,
            )

    class OkResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self):
            return {"ok": True}

    def fake_post(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return RateLimitedResponse()
        return OkResponse()

    monkeypatch.setattr(notifier.requests, "post", fake_post)

    with caplog.at_level(logging.WARNING):
        delivered = notifier.send_telegram_message("Hello digest", sleep_fn=sleeps.append)

    assert delivered is True
    assert calls == 2
    assert sleeps == [30.0]  # 45s capped at 30s
    assert secret_token not in caplog.text


def test_notifier_does_not_retry_403_and_redacts_token(monkeypatch, caplog) -> None:
    secret_token = "777888:DO_NOT_LEAK_TOKEN"
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", secret_token)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")
    monkeypatch.delenv("TELEGRAM_API_BASE", raising=False)

    calls = 0
    sleeps: list[float] = []

    class ForbiddenResponse:
        status_code = 403

        def raise_for_status(self) -> None:
            raise requests.HTTPError(
                f"403 Forbidden for url: https://api.telegram.org/bot{secret_token}/sendMessage",
                response=self,
            )

    def fake_post(*args, **kwargs):
        nonlocal calls
        calls += 1
        return ForbiddenResponse()

    monkeypatch.setattr(notifier.requests, "post", fake_post)

    with caplog.at_level(logging.WARNING):
        delivered = notifier.send_telegram_message("Hello digest", sleep_fn=sleeps.append)

    assert delivered is False
    assert calls == 1
    assert sleeps == []
    assert secret_token not in caplog.text
