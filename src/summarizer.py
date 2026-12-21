import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from src.models import ResearchItem

DEFAULT_MODEL = "gemini-helium"


def _build_fallback_digest(items: list[ResearchItem]) -> str:
    lines = ["Paper Pulse Daily Digest (Fallback Mode)", ""]
    for idx, item in enumerate(items, start=1):
        lines.append(
            f"{idx}. {item.title}\n"
            f"   Source: {item.source} | Date: {item.published_at}\n"
            f"   Link: {item.url}"
        )
    return "\n".join(lines)


def _build_prompt(items: list[ResearchItem]) -> str:
    paper_blocks: list[str] = []
    for idx, item in enumerate(items, start=1):
        snippet = item.abstract[:1500]
        paper_blocks.append(
            f"Paper {idx}:\n"
            f"Title: {item.title}\n"
            f"Source: {item.source}\n"
            f"Date: {item.published_at}\n"
            f"URL: {item.url}\n"
            f"Abstract: {snippet}"
        )

    joined_papers = "\n\n".join(paper_blocks)
    return (
        "You are an AI Engineering research assistant. "
        "Write a crisp daily digest for mobile reading in plain text "
        "(no Markdown tables).\n\n"
        "For each paper below, output exactly:\n"
        "1. Numbered Title (Source, Date)\n"
        "- Core Idea: 1-2 short sentences in simple English.\n"
        "- Why It Matters: 1 practical sentence for an AI Engineer.\n"
        "- Link: exact URL\n\n"
        f"{joined_papers}"
    )


def summarize_papers(
    items: list[ResearchItem],
    model: str | None = None,
) -> str:
    if not items:
        return "No new papers to summarize today."

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Warning: GEMINI_API_KEY missing. Using fallback digest.")
        return _build_fallback_digest(items)

    selected_model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    prompt = _build_prompt(items)

    try:
        with genai.Client(api_key=api_key) as client:
            response = client.models.generate_content(
                model=selected_model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.3),
            )
        if response.text and response.text.strip():
            return response.text.strip()
        print("Warning: Empty Gemini response. Using fallback digest.")
        return _build_fallback_digest(items)
    except Exception as e:
        print(f"Error summarizing with Gemini ({selected_model}): {e}")
        return _build_fallback_digest(items)