from collections.abc import Callable
import logging
import time
from typing import TypeVar

import requests

T = TypeVar("T")
logger = logging.getLogger(__name__)


def is_transient_requests_error(exc: BaseException) -> bool:
    """Return True for network/timeout errors or HTTP 429/5xx responses."""
    if isinstance(exc, requests.HTTPError):
        status = exc.response.status_code if exc.response is not None else None
        return status == 429 or (status is not None and 500 <= status < 600)
    return isinstance(exc, (requests.Timeout, requests.ConnectionError))


def retry_call(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    is_transient: Callable[[BaseException], bool] = is_transient_requests_error,
    get_delay: Callable[[BaseException, int, float], float] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_retry: Callable[[BaseException, int, float], None] | None = None,
) -> T:
    """Execute fn() with exponential backoff on transient failures."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_attempts or not is_transient(exc):
                raise
            delay = (
                get_delay(exc, attempt, base_delay)
                if get_delay is not None
                else base_delay * (2 ** (attempt - 1))
            )
            if on_retry is not None:
                on_retry(exc, attempt, delay)
            else:
                logger.warning(
                    "Transient error on attempt %d/%d (%s); retrying in %.2fs",
                    attempt,
                    max_attempts,
                    type(exc).__name__,
                    delay,
                )
            sleep_fn(delay)

    raise RuntimeError("Unreachable retry loop exit")  # pragma: no cover
