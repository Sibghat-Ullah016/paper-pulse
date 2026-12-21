import re
from dataclasses import dataclass

ARXIV_ID_RE = re.compile(r"^(\d{4}\.\d{4,5})(?:v\d+)?$", re.IGNORECASE)
VERSION_SUFFIX_RE = re.compile(r"v\d+$", re.IGNORECASE)


def canonical_paper_id(raw_id: str, source: str = "arxiv") -> str:
    """Normalize paper IDs so HF and arXiv share canonical arxiv:<base_id> keys."""
    cleaned = raw_id.strip()
    if cleaned.startswith("arxiv:"):
        source = "arxiv"
        cleaned = cleaned[len("arxiv:") :].strip()
    elif cleaned.startswith("hf:"):
        source = "huggingface"
        cleaned = cleaned[len("hf:") :].strip()

    if source == "arxiv":
        base_id = VERSION_SUFFIX_RE.sub("", cleaned.rstrip("/").rsplit("/", 1)[-1])
        return f"arxiv:{base_id}"

    match = ARXIV_ID_RE.match(cleaned)
    if match:
        return f"arxiv:{match.group(1)}"

    prefix = "hf" if source in ("hf", "huggingface") else source
    return f"{prefix}:{cleaned}"


@dataclass
class ResearchItem:
    item_id: str
    source: str
    title: str
    abstract: str
    url: str
    published_at: str
    score: float = 0.0
