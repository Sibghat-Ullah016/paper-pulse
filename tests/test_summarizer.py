from src import summarizer
from src.models import ResearchItem


def _sample_paper(abstract: str = "A study on scaling agent memory.") -> ResearchItem:
    return ResearchItem(
        item_id="arxiv:2612.99999",
        source="huggingface",
        title="Agentic Memory Scaling",
        abstract=abstract,
        url="https://huggingface.co/papers/2612.99999",
        published_at="2026-12-20",
    )


def test_summarize_empty_list() -> None:
    result = summarizer.summarize_papers([])
    assert result == "No new papers to summarize today."


def test_summarize_missing_api_key_falls_back(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    result = summarizer.summarize_papers([_sample_paper()])
    assert "Fallback Mode" in result
    assert "Agentic Memory Scaling" in result


def test_summarize_api_error_falls_back(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    class BrokenClient:
        def __init__(self, api_key: str, http_options=None) -> None:
            pass

        def __enter__(self):
            raise RuntimeError("Simulated API outage")

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

    monkeypatch.setattr(summarizer.genai, "Client", BrokenClient)

    result = summarizer.summarize_papers([_sample_paper()])
    assert "Fallback Mode" in result
    assert "https://huggingface.co/papers/2612.99999" in result


def test_summarize_empty_env_model_falls_back_to_default_and_passes_hardened_config(
    monkeypatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("GEMINI_MODEL", "")

    captured: dict = {}

    class FakeResponse:
        text = "1. Agentic Memory Scaling\n- Core Idea: Clean mock summary."

    class FakeModels:
        def generate_content(self, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return FakeResponse()

    class FakeClient:
        def __init__(self, api_key: str, http_options=None) -> None:
            captured["http_options"] = http_options
            self.models = FakeModels()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

    monkeypatch.setattr(summarizer.genai, "Client", FakeClient)

    result = summarizer.summarize_papers([_sample_paper()])
    assert "Clean mock summary." in result
    assert "Fallback Mode" not in result
    assert captured["model"] == summarizer.DEFAULT_MODEL
    assert captured["http_options"].timeout == 60_000
    assert '<paper index="1">' in captured["contents"]
    assert "</paper>" in captured["contents"]
    assert captured["config"].system_instruction is not None
    assert "untrusted data" in captured["config"].system_instruction.lower()
    assert "- Key Term:" in captured["config"].system_instruction


def test_summarize_primary_recovers_after_transient_error(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("GEMINI_MODEL", "primary-model")
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)

    attempts: list[str] = []
    sleeps: list[float] = []

    class FakeResponse:
        text = "Recovered summary"

    class FakeModels:
        def generate_content(self, model, contents, config):
            attempts.append(model)
            if len(attempts) == 1:
                raise TimeoutError("503 UNAVAILABLE")
            return FakeResponse()

    class FakeClient:
        def __init__(self, api_key: str, http_options=None) -> None:
            self.models = FakeModels()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

    monkeypatch.setattr(summarizer.genai, "Client", FakeClient)

    result = summarizer.summarize_papers([_sample_paper()], sleep_fn=sleeps.append)
    assert result == "Recovered summary"
    assert attempts == ["primary-model", "primary-model"]
    assert sleeps == [1.0]


def test_summarize_falls_over_to_fallback_model_after_primary_exhausted(
    monkeypatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("GEMINI_MODEL", "primary-model")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "secondary-model")

    attempts: list[str] = []
    sleeps: list[float] = []

    class FakeResponse:
        text = "Secondary model summary"

    class FakeModels:
        def generate_content(self, model, contents, config):
            attempts.append(model)
            if model == "primary-model":
                raise RuntimeError("503 UNAVAILABLE")
            return FakeResponse()

    class FakeClient:
        def __init__(self, api_key: str, http_options=None) -> None:
            self.models = FakeModels()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

    monkeypatch.setattr(summarizer.genai, "Client", FakeClient)

    result = summarizer.summarize_papers([_sample_paper()], sleep_fn=sleeps.append)
    assert result == "Secondary model summary"
    assert attempts == [
        "primary-model",
        "primary-model",
        "primary-model",
        "secondary-model",
    ]
    assert sleeps == [1.0, 2.0]


def test_summarize_both_primary_and_fallback_fail_returns_fallback_digest(
    monkeypatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("GEMINI_MODEL", "primary-model")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "secondary-model")

    attempts: list[str] = []
    sleeps: list[float] = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            attempts.append(model)
            raise RuntimeError("503 UNAVAILABLE")

    class FakeClient:
        def __init__(self, api_key: str, http_options=None) -> None:
            self.models = FakeModels()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

    monkeypatch.setattr(summarizer.genai, "Client", FakeClient)

    result = summarizer.summarize_papers([_sample_paper()], sleep_fn=sleeps.append)
    assert "Fallback Mode" in result
    assert attempts == [
        "primary-model",
        "primary-model",
        "primary-model",
        "secondary-model",
        "secondary-model",
        "secondary-model",
    ]


def test_summarize_blank_fallback_model_skips_secondary_call(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("GEMINI_MODEL", "primary-model")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "   ")

    attempts: list[str] = []
    sleeps: list[float] = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            attempts.append(model)
            raise RuntimeError("400 Bad Request")

    class FakeClient:
        def __init__(self, api_key: str, http_options=None) -> None:
            self.models = FakeModels()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

    monkeypatch.setattr(summarizer.genai, "Client", FakeClient)

    result = summarizer.summarize_papers([_sample_paper()], sleep_fn=sleeps.append)
    assert "Fallback Mode" in result
    assert attempts == ["primary-model"]
    assert sleeps == []


def test_summarize_explicit_model_overrides_env(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("GEMINI_MODEL", "env-model")

    captured: dict = {}

    class FakeResponse:
        text = "Summary output"

    class FakeModels:
        def generate_content(self, model, contents, config):
            captured["model"] = model
            return FakeResponse()

    class FakeClient:
        def __init__(self, api_key: str, http_options=None) -> None:
            self.models = FakeModels()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

    monkeypatch.setattr(summarizer.genai, "Client", FakeClient)

    result = summarizer.summarize_papers([_sample_paper()], model="explicit-model")
    assert result == "Summary output"
    assert captured["model"] == "explicit-model"


def test_summarize_blank_response_text_falls_back(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    class FakeResponse:
        text = "   \n  "

    class FakeModels:
        def generate_content(self, model, contents, config):
            return FakeResponse()

    class FakeClient:
        def __init__(self, api_key: str, http_options=None) -> None:
            self.models = FakeModels()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

    monkeypatch.setattr(summarizer.genai, "Client", FakeClient)

    result = summarizer.summarize_papers([_sample_paper()])
    assert "Fallback Mode" in result


def test_build_prompt_truncates_abstract_on_word_boundary() -> None:
    long_abstract = " ".join(["tokenword"] * 300)  # 2999 chars
    prompt = summarizer._build_prompt([_sample_paper(abstract=long_abstract)])
    # Extract Abstract line
    abstract_line = [
        line for line in prompt.splitlines() if line.startswith("Abstract: ")
    ][0]
    snippet = abstract_line[len("Abstract: "):]
    assert len(snippet) <= 2203  # 2200 + "..."
    assert snippet.endswith("tokenword...")
