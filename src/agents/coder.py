"""Coder/math worker — handles arithmetic and small computational tasks."""

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from src.agents.llm import make_llm


@tool
def add(a: float, b: float) -> float:
    """Add two numbers and return the sum."""
    return a + b


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers and return the product."""
    return a * b


@tool
def power(base: float, exponent: float) -> float:
    """Raise base to exponent and return the result."""
    return base**exponent


coder_agent = create_react_agent(
    make_llm(),
    tools=[add, multiply, power],
    prompt=(
        "You are the coder/math worker. Use the math tools for any numeric computation "
        "rather than computing in your head. Return just the answer."
    ),
    name="coder",
)
