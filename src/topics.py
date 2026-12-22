from dataclasses import dataclass
import re
from types import MappingProxyType

from src.fetchers.arxiv_fetcher import DEFAULT_ARXIV_CATEGORIES
from src.ranker import DEFAULT_CONCEPTS

_CONCEPT_BY_NAME: dict[str, tuple[str, re.Pattern[str]]] = {
    name: (name, pattern) for name, pattern in DEFAULT_CONCEPTS
}


def _select_concepts(*names: str) -> tuple[tuple[str, re.Pattern[str]], ...]:
    return tuple(_CONCEPT_BY_NAME[name] for name in names)


@dataclass(frozen=True)
class TopicPreset:
    name: str
    arxiv_categories: tuple[str, ...]
    concepts: tuple[tuple[str, re.Pattern[str]], ...]


TOPIC_PRESETS: MappingProxyType[str, TopicPreset] = MappingProxyType(
    {
        "all": TopicPreset(
            name="all",
            arxiv_categories=DEFAULT_ARXIV_CATEGORIES,
            concepts=DEFAULT_CONCEPTS,
        ),
        "agents": TopicPreset(
            name="agents",
            arxiv_categories=("cs.AI", "cs.CL", "cs.MA"),
            concepts=_select_concepts(
                "agents", "llm", "reasoning", "evaluation", "safety_alignment"
            ),
        ),
        "rag": TopicPreset(
            name="rag",
            arxiv_categories=("cs.CL", "cs.IR", "cs.AI"),
            concepts=_select_concepts("rag", "llm", "evaluation", "nlp"),
        ),
        "inference": TopicPreset(
            name="inference",
            arxiv_categories=("cs.LG", "cs.CL", "cs.DC"),
            concepts=_select_concepts(
                "efficiency", "architecture", "llm", "post_training"
            ),
        ),
        "reasoning": TopicPreset(
            name="reasoning",
            arxiv_categories=("cs.AI", "cs.LG", "cs.CL"),
            concepts=_select_concepts(
                "reasoning", "llm", "post_training", "reinforcement_learning"
            ),
        ),
        "multimodal": TopicPreset(
            name="multimodal",
            arxiv_categories=("cs.CV", "cs.CL", "cs.AI"),
            concepts=_select_concepts(
                "multimodal", "architecture", "llm", "evaluation"
            ),
        ),
    }
)
