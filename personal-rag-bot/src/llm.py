"""LLM client construction.

Defines `build_llm(settings)`, which returns a `ChatOpenAI` instance
configured to call OpenRouter's OpenAI-compatible API using the model name
and temperature from a `Settings` instance.

Imports: `langchain_openai.ChatOpenAI`, `config.settings.Settings`.
Imported by: `src/chatbot.py`.
"""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from config.settings import Settings


def build_llm(settings: Settings) -> ChatOpenAI:
    """Build a chat model pointed at OpenRouter.

    Args:
        settings: Application settings holding the API key, base URL,
            model name, and temperature.

    Returns:
        A configured `ChatOpenAI` client.
    """
    return ChatOpenAI(
        api_key=settings.openrouter_api_key,
        base_url=settings.base_url,
        model=settings.model_name,
        temperature=settings.temperature,
    )
