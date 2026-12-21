from src import summarizer
from src.models import ResearchItem


def _sample_paper() -> ResearchItem:
    return ResearchItem(
        item_id="hf:2612.99999",
        source="huggingface",
        title="Agentic Memory Scaling",
        abstract="A study on scaling agent memory.",
        url="https://huggingface.co/papers/2612.99999",
        published_at="2026-12-20",
    )


def test_summarize_empty_list() -> None:
    result = summarizer.summarize_papers([])
    assert result == "No new papers to summarize today."


def test_summarize_missing_api_key_falls_back(monkeypatch) -> None:
    monkeypatch.setattr(summarizer, "load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    result = summarizer.summarize_papers([_sample_paper()])
    assert "Fallback Mode" in result
    assert "Agentic Memory Scaling" in result


def test_summarize_api_error_falls_back(monkeypatch) -> None:
    monkeypatch.setattr(summarizer, "load_dotenv", lambda: None)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    class BrokenClient:
        def __init__(self, api_key: str) -> None:
            pass

        def __enter__(self):
            raise RuntimeError("Simulated API outage")

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

    monkeypatch.setattr(summarizer.genai, "Client", BrokenClient)

    result = summarizer.summarize_papers([_sample_paper()])
    assert "Fallback Mode" in result
    assert "https://huggingface.co/papers/2612.99999" in result


def test_summarize_success_with_mock_client(monkeypatch) -> None:
    monkeypatch.setattr(summarizer, "load_dotenv", lambda: None)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    class FakeResponse:
        text = "1. Agentic Memory Scaling\n- Core Idea: Clean mock summary."

    class FakeModels:
        def generate_content(self, model, contents, config):
            return FakeResponse()

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.models = FakeModels()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

    monkeypatch.setattr(summarizer.genai, "Client", FakeClient)

    result = summarizer.summarize_papers([_sample_paper()])
    assert "Clean mock summary." in result
    assert "Fallback Mode" not in result