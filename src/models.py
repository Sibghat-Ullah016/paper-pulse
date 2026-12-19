from dataclasses import dataclass
@dataclass
class ResearchItem:
    item_id: str
    source: str
    title: str
    abstract: str
    url: str
    published_at: str
    score: float = 0.0
