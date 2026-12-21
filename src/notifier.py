from collections.abc import Callable
import logging
import os
import time
import requests

from src.retry import retry_call

DEFAULT_TELEGRAM_API_BASE = "https://api.telegram.org"
MAX_MESSAGE_LENGTH = 4000
MAX_RETRY_AFTER_SECONDS = 30.0
logger = logging.getLogger(__name__)


def _redact_secret(text: str, secret: str) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def _telegram_retry_delay(
    exc: BaseException,
    attempt: int,
    base_delay: float,
) -> float:
    default_delay = base_delay * (2 ** (attempt - 1))
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        if exc.response.status_code == 429:
            try:
                body = exc.response.json()
            except ValueError:
                body = None
            if isinstance(body, dict):
                params = body.get("parameters")
                if isinstance(params, dict):
                    retry_after = params.get("retry_after")
                    if isinstance(retry_after, (int, float)) and retry_after >= 0:
                        return min(float(retry_after), MAX_RETRY_AFTER_SECONDS)
    return default_delay


def _split_long_segment(segment: str, max_len: int) -> list[str]:
    """Split a segment > max_len preferring newlines, then whitespace, then hard slices."""
    chunks: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current:
            chunks.append(current)
            current = ""

    for line in segment.split("\n"):
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) <= max_len:
            current = candidate
            continue

        flush()
        if len(line) <= max_len:
            current = line
            continue

        # Fall back to whitespace splitting for an oversized line.
        for word in line.split():
            word_candidate = f"{current} {word}" if current else word
            if len(word_candidate) <= max_len:
                current = word_candidate
                continue

            flush()
            while len(word) > max_len:
                chunks.append(word[:max_len])
                word = word[max_len:]
            current = word

    flush()
    return chunks


def _split_message(
    text: str,
    max_len: int = MAX_MESSAGE_LENGTH,
) -> list[str]:
    if max_len <= 0:
        raise ValueError("max_len must be greater than 0")

    if len(text) <= max_len:
        return [text]

    chunks: list[str] = []
    current = ""

    for paragraph in text.split("\n\n"):
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= max_len:
            current = candidate
            continue

        if current:
            chunks.append(current)
            current = ""

        if len(paragraph) <= max_len:
            current = paragraph
        else:
            chunks.extend(_split_long_segment(paragraph, max_len))

    if current:
        chunks.append(current)

    return chunks


def send_telegram_message(
    text: str,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    if not text or not text.strip():
        logger.warning("Empty message, skipping Telegram delivery.")
        return False

    token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    api_base = (
        os.getenv("TELEGRAM_API_BASE") or DEFAULT_TELEGRAM_API_BASE
    ).strip().rstrip("/")
    relay_secret = (os.getenv("TELEGRAM_RELAY_SECRET") or "").strip()

    if not token or not chat_id:
        logger.error("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing.")
        return False

    if not api_base.startswith("https://"):
        logger.error("Invalid TELEGRAM_API_BASE: must start with https://")
        return False

    url = f"{api_base}/bot{token}/sendMessage"
    headers: dict[str, str] = {}
    if relay_secret and api_base != DEFAULT_TELEGRAM_API_BASE:
        headers["X-Relay-Secret"] = relay_secret

    chunks = _split_message(text.strip())
    for idx, chunk in enumerate(chunks, start=1):
        payload = {
            "chat_id": chat_id,
            "text": chunk,
            "link_preview_options": {"is_disabled": True},
        }

        def _post_chunk():
            response = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=15,
            )
            response.raise_for_status()
            return response.json()

        def _log_retry(exc: BaseException, attempt: int, delay: float) -> None:
            logger.warning(
                "Transient Telegram error on chunk %d (attempt %d, %s): %s; retrying in %.2fs",
                idx,
                attempt,
                type(exc).__name__,
                _redact_secret(str(exc), token),
                delay,
            )

        try:
            data = retry_call(
                _post_chunk,
                get_delay=_telegram_retry_delay,
                sleep_fn=sleep_fn,
                on_retry=_log_retry,
            )
            if not isinstance(data, dict) or not data.get("ok"):
                logger.error(
                    "Telegram API rejected chunk %d: %s",
                    idx,
                    _redact_secret(str(data), token),
                )
                return False
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else "unknown"
            logger.error(
                "Telegram HTTP error on chunk %d (status=%s): %s",
                idx,
                status,
                _redact_secret(str(e), token),
            )
            return False
        except (requests.RequestException, ValueError) as e:
            logger.error(
                "Error sending Telegram message (chunk %d, %s): %s",
                idx,
                type(e).__name__,
                _redact_secret(str(e), token),
            )
            return False

    return True
