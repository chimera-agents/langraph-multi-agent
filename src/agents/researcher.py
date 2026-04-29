"""Research worker — looks things up and returns factual snippets."""

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from src.agents.llm import make_llm

# Stand-in "knowledge base". Swap for a real retriever, web search, or RAG call.
_FACTS = {
    "lyzr": "Lyzr is an enterprise agent platform for building and deploying AI agents.",
    "langgraph": "LangGraph is a library for building stateful, multi-actor applications with LLMs.",
    "supervisor": "A supervisor agent routes work to specialized worker agents and aggregates results.",
}


@tool
def lookup_fact(topic: str) -> str:
    """Look up a short factual blurb about a topic from the internal knowledge base."""
    key = topic.strip().lower()
    for k, v in _FACTS.items():
        if k in key:
            return v
    return f"No entry found for '{topic}'."


@tool
def list_topics() -> list[str]:
    """List all topics available in the internal knowledge base."""
    return sorted(_FACTS.keys())


researcher_agent = create_react_agent(
    make_llm(),
    tools=[lookup_fact, list_topics],
    prompt=(
        "You are the research worker. Answer factual questions using the lookup tools. "
        "Be concise. If the knowledge base has no entry, say so plainly — do not invent facts."
    ),
    name="researcher",
)
