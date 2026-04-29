"""Shared LLM factory so every agent uses the same model config."""

import os

from langchain_openai import ChatOpenAI


def make_llm(temperature: float = 0) -> ChatOpenAI:
    return ChatOpenAI(
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=temperature,
    )
