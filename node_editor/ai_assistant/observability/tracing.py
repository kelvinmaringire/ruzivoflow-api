"""LangSmith tracing: one trace per assistant request.

    with trace_request("chat", user=user, inputs={"message": message}) as run:
        reply = get_llm("chat").invoke(messages, config=run_config("chat_reply"))
        run.end(outputs={"answer": reply.text})

Every LangChain / LangGraph call made inside the block (retrievers, chains,
chat models, tools) nests under the root run through context variables, so
callers only name their steps with ``run_config``.

Settings come from ``config.Settings`` (``LANGSMITH_*`` in ``.env``). With
tracing off, the block still runs and yields a run tree that is never sent.
"""
from __future__ import annotations

import logging
import os
import uuid
from contextlib import contextmanager
from functools import lru_cache

import langsmith as ls
from langsmith import Client

from ..config import get_settings

logger = logging.getLogger(__name__)

ROOT_TAG = "ai_assistant"


def tracing_enabled() -> bool:
    settings = get_settings()
    return bool(settings.langsmith_tracing and settings.langsmith_api_key)


@lru_cache
def get_client() -> Client:
    """The LangSmith client for this process, built from Settings (not os.environ)."""
    settings = get_settings()
    return Client(
        api_url=settings.langsmith_endpoint,
        api_key=settings.langsmith_api_key.get_secret_value() if settings.langsmith_api_key else None,
        workspace_id=settings.langsmith_workspace_id,
        tracing_error_callback=_log_tracing_error,
    )


def _log_tracing_error(exc: Exception) -> None:
    # Called from the background sender: a LangSmith outage must not break requests.
    logger.warning("LangSmith could not record a trace: %s", exc)


def run_config(run_name: str, *, tags=(), metadata=None) -> dict:
    """A RunnableConfig that names one step of the trace, e.g. ``route`` or ``build``."""
    config = {"run_name": run_name, "tags": list(tags)}
    if metadata:
        config["metadata"] = dict(metadata)
    return config


@contextmanager
def trace_request(kind: str, *, user=None, inputs: dict, run_id=None, metadata=None, tags=()):
    """Open the root run ``ai_assistant.<kind>`` and yield its ``RunTree``.

    ``run_id`` (generated when omitted) becomes the trace id; pass the same id
    to the local ``AssistantRun`` row so both can be joined. Only the user's
    numeric id is sent, never their name or email.
    """
    settings = get_settings()
    enabled = tracing_enabled()
    run_id = run_id or uuid.uuid4()
    meta = {
        "user_id": getattr(user, "pk", None),
        "environment": os.getenv("DJANGO_ENV", "development"),
        **(metadata or {}),
    }
    all_tags = [ROOT_TAG, kind, *tags]
    client = get_client() if enabled else None

    with ls.tracing_context(enabled=enabled, project_name=settings.langsmith_project, client=client):
        with ls.trace(
            f"{ROOT_TAG}.{kind}", "chain",
            inputs=inputs, tags=all_tags, metadata=meta, run_id=run_id,
            project_name=settings.langsmith_project, client=client,
        ) as run:
            yield run
