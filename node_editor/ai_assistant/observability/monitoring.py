"""Per-request monitoring: a row, a log line, per-user totals and a health check.

``observe_request`` wraps one assistant request: it opens the LangSmith trace,
counts tokens, times it, and on the way out records an ``AssistantRun`` row and
one structured log line, whether the request succeeded or raised.

    with observe_request("chat", user=user, inputs={"message": message}) as obs:
        ...
        obs.finish(outputs={"answer": answer})
    obs.run_id   # for the API response and feedback

Nothing here may break a request: recording failures are logged and dropped.
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import contextmanager
from datetime import datetime

from django.db.models import Count, Sum

from ..config import get_settings
from .cost import Usage, track_usage
from .models import AssistantRun
from .tracing import get_client, trace_request, tracing_enabled

logger = logging.getLogger("node_editor.ai_assistant.monitoring")


class Observation:
    def __init__(self, run_id, run_tree):
        self.run_id = run_id
        self.run_tree = run_tree
        self.outputs = None

    def finish(self, outputs: dict) -> None:
        """The request's result, shown as the root run's output in LangSmith."""
        self.outputs = outputs


@contextmanager
def observe_request(kind: str, *, user=None, inputs: dict, metadata=None, status_for=None):
    """``status_for(exc)`` maps an exception to an ``AssistantRun.Status`` value."""
    run_id = uuid.uuid4()
    started = time.perf_counter()
    status, error_type = AssistantRun.Status.OK, ""
    with track_usage() as tracker:
        try:
            with trace_request(kind, user=user, inputs=inputs, run_id=run_id, metadata=metadata) as run_tree:
                obs = Observation(run_id, run_tree)
                yield obs
                usage = tracker.result()
                run_tree.end(outputs=obs.outputs or {}, metadata=_usage_metadata(usage))
        except BaseException as exc:
            status = status_for(exc) if status_for else AssistantRun.Status.ERROR
            error_type = type(exc).__name__
            raise
        finally:
            latency_ms = int((time.perf_counter() - started) * 1000)
            _record(run_id, user, kind, status, error_type, latency_ms, tracker.result())


def _usage_metadata(usage: Usage) -> dict:
    return {"ai_input_tokens": usage.input_tokens, "ai_output_tokens": usage.output_tokens,
            "ai_cost_usd": float(usage.cost_usd) if usage.cost_usd is not None else None}


def _record(run_id, user, kind, status, error_type, latency_ms, usage: Usage) -> None:
    logger.info(
        "ai_assistant.run id=%s kind=%s status=%s error=%s user=%s latency_ms=%d "
        "input_tokens=%d output_tokens=%d cost_usd=%s",
        run_id, kind, status, error_type or "-", getattr(user, "pk", None), latency_ms,
        usage.input_tokens, usage.output_tokens, usage.cost_usd,
    )
    try:
        AssistantRun.objects.create(
            id=run_id, user=user if getattr(user, "pk", None) else None, kind=kind, status=status,
            error_type=error_type, latency_ms=latency_ms,
            input_tokens=usage.input_tokens, output_tokens=usage.output_tokens, cost_usd=usage.cost_usd,
            models_used={
                model: {**m, "cost_usd": str(m["cost_usd"]) if m["cost_usd"] is not None else None}
                for model, m in usage.by_model.items()
            },
        )
    except Exception:
        logger.exception("Could not record AssistantRun %s", run_id)


def usage_summary(user, since: datetime | None = None) -> dict:
    """Requests, tokens and cost for one user, optionally since a date."""
    runs = AssistantRun.objects.filter(user=user)
    if since is not None:
        runs = runs.filter(created_at__gte=since)
    totals = runs.aggregate(
        requests=Count("id"), input_tokens=Sum("input_tokens"),
        output_tokens=Sum("output_tokens"), cost_usd=Sum("cost_usd"),
    )
    return {
        "requests": totals["requests"],
        "input_tokens": totals["input_tokens"] or 0,
        "output_tokens": totals["output_tokens"] or 0,
        "cost_usd": totals["cost_usd"],
        "errors": runs.exclude(status=AssistantRun.Status.OK).count(),
    }


def check_connection() -> dict:
    """Can this server reach LangSmith with its key? For ``manage.py check_langsmith``."""
    settings = get_settings()
    report = {
        "tracing_enabled": tracing_enabled(),
        "endpoint": settings.langsmith_endpoint,
        "workspace_id": settings.langsmith_workspace_id,
        "project": settings.langsmith_project,
        "api_key_set": settings.langsmith_api_key is not None,
        "ok": False,
        "error": None,
    }
    if not report["api_key_set"]:
        report["error"] = "LANGSMITH_API_KEY is not set."
        return report
    try:
        client = get_client()
        report["project_exists"] = client.has_project(settings.langsmith_project)
        report["ok"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report
