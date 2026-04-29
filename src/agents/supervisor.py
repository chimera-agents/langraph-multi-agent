"""Supervisor — routes user requests to the right worker agent.

Uses `langgraph-supervisor`, which generates handoff tools for each worker
and lets the supervisor LLM decide who runs next.
"""

from langgraph.checkpoint.memory import MemorySaver
from langgraph_supervisor import create_supervisor

from src.agents.coder import coder_agent
from src.agents.llm import make_llm
from src.agents.researcher import researcher_agent
from src.agents.writer import writer_agent

SUPERVISOR_PROMPT = """You are the supervisor of a small team of specialist agents.

Workers:
- researcher: factual lookups from the internal knowledge base.
- coder: arithmetic and small computations.
- writer: drafting, rewriting, and summarizing text.

Decide which worker should handle the next step and hand off to them. You may
call multiple workers in sequence (e.g. researcher → writer). When the task is
fully answered, respond directly to the user with the final answer.

update the prompt
"""


def build_supervisor():
    """Build and compile the supervisor graph. Called once at import time."""
    workflow = create_supervisor(
        agents=[researcher_agent, coder_agent, writer_agent],
        model=make_llm(),
        prompt=SUPERVISOR_PROMPT,
    )
    return workflow.compile(checkpointer=MemorySaver())
