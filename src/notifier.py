import os
import requests
from dotenv import load_dotenv

DEFAULT_TELEGRAM_API_BASE = "https://api.telegram.org"
MAX_MESSAGE_LENGTH = 4000


def _split_message(
    text: str,
    max_len: int = MAX_MESSAGE_LENGTH,
) -> list[str]:
    if len(text) <= max_len:
        return [text]

    chunks: list[str] = []
    current = ""

    for paragraph in text.split("\n\n"):
        candidate = (
            f"{current}\n\n{paragraph}" if current else paragraph
        )
        if len(candidate) <= max_len:
            current = candidate
            continue

        if current:
            chunks.append(current)
            current = ""

        while len(paragraph) > max_len:
            chunks.append(paragraph[:max_len])
            paragraph = paragraph[max_len:]

        current = paragraph

    if current:
        chunks.append(current)

    return chunks


def send_telegram_message(text: str) -> bool:
    if not text or not text.strip():
        print("Warning: Empty message, skipping Telegram delivery.")
        return False

    load_dotenv()
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    api_base = (
        os.getenv("TELEGRAM_API_BASE") or DEFAULT_TELEGRAM_API_BASE
    ).rstrip("/")
    relay_secret = os.getenv("TELEGRAM_RELAY_SECRET")

    if not token or not chat_id:
        print("Error: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing.")
        return False

    url = f"{api_base}/bot{token}/sendMessage"
    headers: dict[str, str] = {}
    if relay_secret:
        headers["X-Relay-Secret"] = relay_secret

    chunks = _split_message(text.strip())
    for idx, chunk in enumerate(chunks, start=1):
        payload = {
            "chat_id": chat_id,
            "text": chunk,
            "disable_web_page_preview": True,
        }
        try:
            response = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=15,
            )
            response.raise_for_status()
            data = response.json()
            if not data.get("ok"):
                print(f"Telegram API rejected chunk {idx}: {data}")
                return False
        except (requests.RequestException, ValueError) as e:
            print(f"Error sending Telegram message (chunk {idx}): {e}")
            return False

    return True