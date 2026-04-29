"""Writer worker — drafts, summarizes, and inspects text."""

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from src.agents.llm import make_llm


@tool
def word_count(text: str) -> int:
    """Count whitespace-separated words in a string."""
    return len(text.split())


@tool
def char_count(text: str) -> int:
    """Count characters in a string (including whitespace)."""
    return len(text)


writer_agent = create_react_agent(
    make_llm(temperature=0.3),
    tools=[word_count, char_count],
    prompt=(
        "You are the writer worker. Draft, rewrite, or summarize text. "
        "Use the counting tools when length matters. Keep prose clean and direct."
    ),
    name="writer",
)
