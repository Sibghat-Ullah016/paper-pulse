from src.models import ResearchItem
from src.storage import get_seen_ids, mark_as_seen, init_db
from src.ranker import rank_papers

def test_rank_papers_scoring_and_tiebreaker():
    items = [
        ResearchItem(item_id="p1", title="LLM Reasoning", abstract="This paper discusses LLMs.", published_at="2026-12-10", source="arxiv", url="https://arxiv.org/abs/1234.5678"),
        ResearchItem(item_id="p2", title="Agent Systems", abstract="Exploring agent systems.", published_at="2026-12-11", source="hf", url="https://huggingface.co/papers/5678.1234"),                    
        ResearchItem(item_id="p3", title="Agent Tools", abstract="A study on tools.", published_at="2026-12-18", source="arxiv", url="https://arxiv.org/abs/1234.5678"),
    ]

    top = rank_papers(items, top_k=2)
    assert len(top) == 2, f"Expected 2 papers, got {len(top)}"
    assert top[0].item_id == "p1", f"Expected paper 'p1', got '{top[0].item_id}'"
    assert top[1].item_id == "p3", f"Expected paper 'p3', got '{top[1].item_id}'"   

def test_storage_deduplication(tmp_path):
    db_file = str(tmp_path / "test.db")
    init_db(db_file)
    items = [
        ResearchItem(item_id= "hf:101", title="Paper 1", abstract="Abstract 1", score=0.0, published_at="2026-12-10", source="hf", url="https://huggingface.co/papers/5678.1234")
    ]
    mark_as_seen([items[0]], db_file)
    mark_as_seen([items[0]], db_file)
    seen = get_seen_ids(db_file)
    assert seen == {"hf:101"}, "Duplicate entries should not be added to the database"
