from datetime import date

from src.models import ResearchItem
from src.ranker import DEFAULT_CONCEPTS, rank_papers


def _item(
    item_id: str,
    title: str,
    abstract: str = "",
    published_at: str = "2026-12-18",
    source: str = "arxiv",
) -> ResearchItem:
    return ResearchItem(
        item_id=item_id,
        title=title,
        abstract=abstract,
        published_at=published_at,
        source=source,
        url=f"https://arxiv.org/abs/{item_id}",
    )


def test_default_concepts_is_immutable_tuple() -> None:
    assert isinstance(DEFAULT_CONCEPTS, tuple)
    assert len(DEFAULT_CONCEPTS) >= 8


def test_rank_papers_scoring_tiebreaker_and_non_mutation() -> None:
    items = [
        _item("p1", "LLM Reasoning", "This paper discusses LLMs.", "2026-12-10"),
        _item("p2", "Agent Systems", "Exploring agent systems.", "2026-12-11", source="huggingface"),
        _item("p3", "Agent Tools", "A study on tools.", "2026-12-18"),
    ]

    top = rank_papers(items, top_k=2, reference_date=date(2026, 12, 21))
    assert len(top) == 2
    assert top[0].item_id == "p1"
    assert top[0].score == 4.0
    assert top[1].item_id == "p3"
    assert top[1].score == 2.0

    # Input ResearchItem objects must not be mutated in place
    assert all(orig.score == 0.0 for orig in items)


def test_rank_papers_prevents_substring_false_positives() -> None:
    items = [
        _item(
            "bellman",
            "Bellman Equations in Control Theory",
            "Analyzing Bellman backups with reagent and magenta dye dynamics.",
        ),
        _item(
            "reagent",
            "Magenta Reagent Kinetics",
            "Chemical reagent spectroscopy without AI terms.",
        ),
    ]

    ranked = rank_papers(items, min_score=1.0, reference_date=date(2026, 12, 21))
    assert ranked == []


def test_rank_papers_prevents_same_concept_double_counting() -> None:
    # "LLM" + "Large Language Model" belong to the same concept -> max +2.0 total
    # "NLP" + "Natural Language Processing" belong to the same concept -> max +1.0 in abstract
    item = _item(
        "dedup_score",
        "LLM and Large Language Model Survey",
        "Natural language processing (NLP) for foundation models.",
    )

    ranked = rank_papers([item], min_score=1.0, reference_date=date(2026, 12, 21))
    assert len(ranked) == 1
    assert ranked[0].score == 3.0  # +2.0 (llm in title) + 1.0 (nlp in abstract)


def test_rank_papers_matches_hyphenation_and_spacing_variants() -> None:
    items = [
        _item("v1", "Fine Tuning Models", "Using RAG pipelines."),
        _item("v2", "Fine-Tuning Models", "Using retrieval augmented generation."),
        _item("v3", "Finetuning Models", "Using post training and CoT."),
    ]

    ranked = rank_papers(items, top_k=5, min_score=3.0, reference_date=date(2026, 12, 21))
    assert [p.item_id for p in ranked] == ["v1", "v2", "v3"]
    assert all(p.score >= 3.0 for p in ranked)


def test_rank_papers_min_score_cutoff() -> None:
    items = [
        _item("low", "General Survey", "Mentions quantization once."),  # score 1.0
        _item("high", "Quantization Methods", "Details here."),  # score 2.0
    ]

    ranked = rank_papers(items, min_score=2.0, reference_date=date(2026, 12, 21))
    assert [p.item_id for p in ranked] == ["high"]


def test_rank_papers_recency_filter_and_defensive_dates() -> None:
    ref = date(2026, 12, 21)
    items = [
        _item("old", "LLM Agent Reasoning", "Old classic paper.", published_at="2026-10-01"),
        _item("fresh", "LLM Agents", "Recent paper.", published_at="2026-12-15"),
        _item("empty_date", "LLM Quantization", "Undated paper.", published_at=""),
        _item("bad_date", "LLM Alignment", "Malformed date.", published_at="not-a-date"),
    ]

    ranked = rank_papers(items, top_k=10, min_score=2.0, max_age_days=30, reference_date=ref)
    ids = [p.item_id for p in ranked]
    assert "old" not in ids
    assert "fresh" in ids
    # Empty/malformed dates are kept safely without crashing
    assert "empty_date" in ids
    assert "bad_date" in ids

    # max_age_days=None disables recency cutoff
    all_ranked = rank_papers(items, top_k=10, min_score=2.0, max_age_days=None, reference_date=ref)
    assert "old" in [p.item_id for p in all_ranked]
