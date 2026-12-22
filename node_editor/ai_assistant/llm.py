"""The LLM factory: the one place that creates chat models.

    from node_editor.ai_assistant.llm import get_llm
    llm = get_llm("chat")
"""
from typing import Literal, get_args

from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from .config import get_settings

Role = Literal["chat", "fast"]


class LLMNotConfiguredError(Exception):
    """The provider's API key is missing."""


def get_llm(role: Role = "chat") -> BaseChatModel:
    """Return a configured model: ``chat`` for replies, ``fast`` for small, cheap tasks."""
    settings = get_settings()
    models = {"chat": settings.gemini_model, "fast": settings.gemini_fast_model}
    if role not in models:
        raise ValueError(f"Unknown LLM role {role!r}. Use one of: {', '.join(get_args(Role))}.")
    if not settings.gemini_api_key:
        raise LLMNotConfiguredError("GEMINI_API_KEY is not configured on the server.")

    return ChatGoogleGenerativeAI(
        model=models[role],
        api_key=settings.gemini_api_key,
        temperature=settings.ai_temperature,
        timeout=settings.ai_timeout,
        max_retries=settings.ai_max_retries,
    )
