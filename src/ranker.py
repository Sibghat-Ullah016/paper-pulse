from src.models import ResearchItem

DEFAULT_KEYWORDS = [
    "llm",
    "language model",
    "agent",
    "reasoning",
    "transformer",
    "retrieval-augmented",
    "embedding",
    "alignment",
    "multimodal",
    "fine-tuning",
    "post-training",
    "quantization",
    "reinforcement learning",
    "machine learning",
    "deep learning",
    "neural network",
    "natural language processing",
    "nlp",
]


def rank_papers(
    items: list[ResearchItem],
    keywords: list[str] = DEFAULT_KEYWORDS,
    top_k: int = 4,
    min_score: float = 2.0,
) -> list[ResearchItem]:
    qualified: list[ResearchItem] = []

    for item in items:
        score = 0.0
        title_lower = item.title.lower()
        abstract_lower = item.abstract.lower()

        for kw in keywords:
            kw_lower = kw.lower()
            if kw_lower in title_lower:
                score += 2.0
            elif kw_lower in abstract_lower:
                score += 1.0

        item.score = score
        if item.score >= min_score:
            qualified.append(item)

    ranked_items = sorted(
        qualified,
        key=lambda item: (item.score, item.published_at),
        reverse=True,
    )
    return ranked_items[:top_k]