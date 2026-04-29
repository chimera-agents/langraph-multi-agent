"""Entry point — exposes the supervisor multi-agent graph as `run` / `stream`.

The supervisor (src/agents/supervisor.py) routes between three workers:
researcher, coder, and writer. Each worker lives in its own file under
src/agents/.
"""

from langchain_core.messages import HumanMessage

from src.agents.supervisor import build_supervisor

_graph = build_supervisor()


def _config(session_id: str | None):
    return {"configurable": {"thread_id": session_id}} if session_id else {}


def run(prompt: str, session_id: str | None = None) -> str:
    """Handle one invocation. Return the supervisor's final reply as a string."""
    result = _graph.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config=_config(session_id),
    )
    return result["messages"][-1].content


async def stream(prompt: str, session_id: str | None = None):
    """Yield token deltas from whichever agent is currently speaking."""
    async for event in _graph.astream_events(
        {"messages": [HumanMessage(content=prompt)]},
        config=_config(session_id),
        version="v2",
    ):
        if event["event"] == "on_chat_model_stream":
            chunk = event["data"]["chunk"].content
            if chunk:
                yield chunk
