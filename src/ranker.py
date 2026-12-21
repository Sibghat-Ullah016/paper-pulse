from collections.abc import Sequence
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
import re

from src.models import ResearchItem

DEFAULT_CONCEPTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "llm",
        re.compile(
            r"\b(?:llms?|large language models?|language models?|foundation models?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "agents",
        re.compile(
            r"\b(?:agents?|agentic|multi[\s-]?agents?|tool[\s-]?use|function[\s-]?calling)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "rag",
        re.compile(
            r"\b(?:rag|retrieval[\s-]?augmented|dense retrieval|vector search|embeddings?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "post_training",
        re.compile(
            r"\b(?:fine[\s-]?tun(?:e|ed|ing)|post[\s-]?training|rlhf|dpo|grpo|instruction[\s-]?tuning|preference[\s-]?optimization)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reasoning",
        re.compile(
            r"\b(?:reasoning|chain[\s-]?of[\s-]?thought|cot|test[\s-]?time[\s-]?compute|self[\s-]?reflection|verifiers?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "efficiency",
        re.compile(
            r"\b(?:quantization|pruning|distillation|kv[\s-]?cache|speculative decoding|flash[\s-]?attention|inference efficiency|vllm)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "evaluation",
        re.compile(
            r"\b(?:benchmarks?|evaluations?|evals?|llm[\s-]?as[\s-]?a[\s-]?judge|red[\s-]?teaming)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "multimodal",
        re.compile(
            r"\b(?:multimodal|vlms?|vision[\s-]?language|audio[\s-]?language)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "architecture",
        re.compile(
            r"\b(?:transformers?|self[\s-]?attention|state[\s-]?space|mamba|mixture[\s-]?of[\s-]?experts|moe|diffusion)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "interpretability",
        re.compile(
            r"\b(?:mechanistic interpretability|interpretability|sparse autoencoders?|circuit analysis)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "safety_alignment",
        re.compile(
            r"\b(?:alignment|ai safety|guardrails?|jailbreaks?|prompt injection|hallucinations?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "nlp",
        re.compile(
            r"\b(?:nlp|natural language processing)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reinforcement_learning",
        re.compile(
            r"\b(?:reinforcement learning)\b",
            re.IGNORECASE,
        ),
    ),
)


def _parse_published_date(published_at: str) -> date | None:
    raw = (published_at or "").strip()[:10]
    if not raw:
        return None
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return None


def rank_papers(
    items: Sequence[ResearchItem],
    concepts: Sequence[tuple[str, re.Pattern[str]]] = DEFAULT_CONCEPTS,
    top_k: int = 4,
    min_score: float = 2.0,
    max_age_days: int | None = 30,
    reference_date: date | None = None,
) -> list[ResearchItem]:
    """Score and rank papers by unique AI Engineering concepts and recency.

    Each concept awards at most +2.0 (title match) or +1.0 (abstract match).
    Input ResearchItem instances are not mutated. Papers with empty or
    unparseable published_at values are kept safely without crashing.
    """
    ref_date = reference_date or datetime.now(timezone.utc).date()
    cutoff_date = (
        ref_date - timedelta(days=max_age_days)
        if max_age_days is not None
        else None
    )

    qualified: list[ResearchItem] = []

    for item in items:
        if cutoff_date is not None:
            pub_date = _parse_published_date(item.published_at)
            if pub_date is not None and pub_date < cutoff_date:
                continue

        score = 0.0
        for _, pattern in concepts:
            if pattern.search(item.title):
                score += 2.0
            elif pattern.search(item.abstract):
                score += 1.0

        if score >= min_score:
            qualified.append(replace(item, score=score))

    ranked_items = sorted(
        qualified,
        key=lambda item: (item.score, item.published_at),
        reverse=True,
    )
    return ranked_items[:top_k]
