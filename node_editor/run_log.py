"""Structured execution log for the node editor: workflow runs, node
executions, and the workflow edits users make between runs.

Two loggers, same JSON shape, both carrying an `event` field:

    node_editor.runs      what the executor did - runs and node executions.
                          Written from the Celery worker (ruzivoflow_celery_worker).
    node_editor.activity  what users did to a workflow - created, edited,
                          deleted, schedule changed. Written from the web
                          container (ruzivoflow_web).

The JSON formatter in ruzivoflow/log_formatters.py promotes anything passed
through `extra=` to a top-level key, so in production these leave the container
as one object per line:

    {"ts": "...", "level": "ERROR", "logger": "node_editor.runs",
     "event": "node_failed", "run_id": 812, "workflow_id": 44,
     "workflow_name": "Customer Import", "node_item_id": 1902,
     "html_id": "train_1", "node_type": "train", "node_name": "Train Model",
     "status": "failed", "duration_ms": 1604, "error_type": "MEMORY_ERROR",
     "detail": "Unable to allocate 4.21 GiB for an array", "exc": "Traceback..."}

which is what makes them queryable from Grafana as
`{container="ruzivoflow_celery_worker"} |= "node_editor.runs" | json |
logger="node_editor.runs"` (see the "Node Editor / Workflow Runs" dashboard in
the ruzivoflow-monitoring repo).

Every line carries the hierarchy - workflow_id -> run_id -> node_item_id ->
error_type - so one failure can be traced back up to the workflow that owns it.

Event catalogue - keep these names stable, the dashboard matches on them
literally:

    run_started       executor picked the run up and began walking the graph
    run_completed     run finished; `status` is "success" or "partial"
    run_failed        run finished with status "failed", or the task itself blew up
    run_paused        pause request took effect between two nodes
    node_started      a node's handler is about to be invoked
    node_completed    handler returned a usable result
    node_failed       handler raised, or returned an error result
    node_skipped      node not executed: inactive branch, no handler, config-only

    workflow_created / workflow_updated / workflow_deleted
    workflow_schedule_changed

`node_started` is emitted immediately before the handler runs, so it pairs 1:1
with exactly one of node_completed / node_failed. A node that is skipped never
gets a start - which makes "started but never finished" a usable query for
"which node was the worker stuck on when it died". Note this is deliberately
narrower than the WS_NODE_STARTED WebSocket event, which fires for skipped
nodes too because the canvas wants to light them up.

Levels: INFO for normal progress, WARNING for a partial run, ERROR for
run_failed and node_failed. So `| json | level="ERROR"` is a usable "what is
broken right now" query on its own.

What is deliberately never written here: node form data. That is where API
keys, database passwords, SMTP credentials, recipient addresses and SQL live,
and the whole of it is one `logger.info(extra=...)` away from Loki. Node
input/output is described only by shape - `rows` and `columns` counts a handler
already reported - never by content. Error messages *are* logged verbatim,
including the exception text and traceback for a failed node; a handler that
interpolates a secret into its own exception message would leak it here, which
is a bug in that handler.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, Optional

logger = logging.getLogger("node_editor.runs")
activity_logger = logging.getLogger("node_editor.activity")

# Longest error/status text kept on a line. Long enough for a real pandas or
# psycopg message, short enough that a handler echoing a rejected payload back
# in its exception can't bloat a Loki chunk. Tracebacks are exempt - they go
# through the formatter's exc_info path, and a truncated traceback is useless.
_DETAIL_MAX_CHARS = 500

# Attributes logging.LogRecord already owns. Passing one of these through
# `extra=` makes logging raise KeyError mid-run, so they get prefixed instead
# of taking down the workflow they were supposed to be reporting on.
_RESERVED_RECORD_KEYS = frozenset(
    logging.LogRecord("", 0, "", 0, "", None, None).__dict__
) | {"message", "asctime", "taskName"}

# Exception class name -> error taxonomy. Matched against the whole MRO, so a
# subclass lands on its nearest mapped ancestor (requests' ConnectionError hits
# NETWORK_ERROR before its IOError base reaches FILE_ERROR). Names rather than
# imported classes on purpose: this module must not drag pandas, requests and
# psycopg into every process that logs.
_ERROR_TYPE_BY_EXCEPTION = {
    # Validation / bad input
    "ValidationError": "VALIDATION_ERROR",
    "DjangoValidationError": "VALIDATION_ERROR",
    "ValueError": "INPUT_ERROR",
    "TypeError": "INPUT_ERROR",
    "KeyError": "INPUT_ERROR",
    "IndexError": "INPUT_ERROR",
    "AttributeError": "INPUT_ERROR",
    # Files and parsing (parquet artifacts, uploaded CSV/Excel)
    "EmptyDataError": "FILE_ERROR",
    "ParserError": "FILE_ERROR",
    "UnicodeDecodeError": "FILE_ERROR",
    "FileNotFoundError": "FILE_ERROR",
    "IsADirectoryError": "FILE_ERROR",
    "OSError": "FILE_ERROR",
    # Database (Read SQL / Write SQL nodes, and the app's own ORM)
    "IntegrityError": "DATABASE_ERROR",
    "OperationalError": "DATABASE_ERROR",
    "ProgrammingError": "DATABASE_ERROR",
    "DataError": "DATABASE_ERROR",
    "DatabaseError": "DATABASE_ERROR",
    "SQLAlchemyError": "DATABASE_ERROR",
    # External services (Get/REST API, Send Mail, Webhook)
    "HTTPError": "API_ERROR",
    "SMTPException": "API_ERROR",
    "ConnectionError": "NETWORK_ERROR",
    "URLError": "NETWORK_ERROR",
    "SSLError": "NETWORK_ERROR",
    "Timeout": "TIMEOUT_ERROR",
    "ConnectTimeout": "TIMEOUT_ERROR",
    "ReadTimeout": "TIMEOUT_ERROR",
    "TimeoutError": "TIMEOUT_ERROR",
    "SoftTimeLimitExceeded": "TIMEOUT_ERROR",
    # Auth / entitlements
    "AuthenticationFailed": "AUTHENTICATION_ERROR",
    "NotAuthenticated": "AUTHENTICATION_ERROR",
    "PermissionDenied": "PERMISSION_ERROR",
    "PermissionError": "PERMISSION_ERROR",
    # Resources
    "MemoryError": "MEMORY_ERROR",
}

# entry["status"] as written into WorkflowRun.node_logs -> event name.
_NODE_EVENT_BY_STATUS = {
    "success": "node_completed",
    "failed": "node_failed",
    "skipped": "node_skipped",
}


def classify_error(exc: Optional[BaseException] = None, *, fallback: str = "EXECUTION_ERROR") -> str:
    """Map an exception onto the error taxonomy the dashboard groups by."""
    if exc is None:
        return fallback
    for klass in type(exc).__mro__:
        mapped = _ERROR_TYPE_BY_EXCEPTION.get(klass.__name__)
        if mapped is not None:
            return mapped
    return fallback


def _truncate(value: Any) -> str:
    if value in (None, ""):
        return ""
    text = str(value)
    if len(text) <= _DETAIL_MAX_CHARS:
        return text
    return text[:_DETAIL_MAX_CHARS] + "…"


def _safe_extra(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        (f"log_{key}" if key in _RESERVED_RECORD_KEYS else key): value
        for key, value in payload.items()
    }


def data_shape(result: Any) -> Dict[str, int]:
    """Row/column counts a handler reported, if it reported any.

    Most data nodes return `{"stats": {"rows": n, "columns": n, ...}}`; a few
    put the counts at the top level. Anything non-integer is ignored - several
    handlers use "columns" for the column *names*, and a list of every column
    in a wide frame is not something to put on a log line.
    """
    if not isinstance(result, dict):
        return {}
    stats = result.get("stats")
    source = stats if isinstance(stats, dict) else result
    shape = {}
    for key in ("rows", "columns"):
        value = source.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            shape[key] = value
    return shape


def summarize_node_logs(logs: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    """Per-run node tallies, from the same list persisted to node_logs."""
    counts = {"nodes_executed": 0, "nodes_succeeded": 0, "nodes_failed": 0, "nodes_skipped": 0}
    for entry in logs or []:
        status = (entry or {}).get("status")
        counts["nodes_executed"] += 1
        if status == "success":
            counts["nodes_succeeded"] += 1
        elif status == "failed":
            counts["nodes_failed"] += 1
        elif status == "skipped":
            counts["nodes_skipped"] += 1
    return counts


def _run_payload(workflow_run: Any, workflow: Any = None) -> Dict[str, Any]:
    if workflow is None:
        # Lazy FK: this both queries and can raise (deleted workflow). A log
        # line must never be the reason a run's failure handler blows up.
        try:
            workflow = workflow_run.workflow
        except Exception:
            workflow = None

    username = None
    user_id = getattr(workflow, "user_id", None)
    if workflow is not None:
        try:
            username = workflow.user.get_username()
        except Exception:  # user row deleted, or no DB in this context
            username = None

    payload: Dict[str, Any] = {
        "run_id": getattr(workflow_run, "id", None),
        "workflow_id": getattr(workflow_run, "workflow_id", None),
        "workflow_name": getattr(workflow, "name", None),
        "user_id": user_id,
        "username": username,
        "triggered_by": getattr(workflow_run, "triggered_by", None),
        "status": getattr(workflow_run, "status", None),
    }

    started_at = getattr(workflow_run, "started_at", None)
    finished_at = getattr(workflow_run, "finished_at", None)
    if started_at is not None:
        payload["started_at"] = started_at.isoformat()
    if finished_at is not None:
        payload["finished_at"] = finished_at.isoformat()
    if started_at is not None and finished_at is not None:
        payload["duration_ms"] = int((finished_at - started_at).total_seconds() * 1000)

    return payload


def log_run_event(
    event: str,
    workflow_run: Any,
    *,
    workflow: Any = None,
    level: Optional[int] = None,
    exc_info: Any = None,
    **extra: Any,
) -> None:
    """Write one run-level line (run_started / run_completed / run_failed / run_paused)."""
    payload = _run_payload(workflow_run, workflow)
    payload["event"] = event
    payload.update(extra)

    if level is None:
        level = logging.ERROR if event == "run_failed" else logging.INFO

    logger.log(
        level,
        "%s run=%s workflow=%s status=%s",
        event,
        payload.get("run_id"),
        payload.get("workflow_id"),
        payload.get("status"),
        extra=_safe_extra(payload),
        exc_info=exc_info,
    )


def log_node_started(workflow_run: Any, node_item: Any, *, workflow: Any = None) -> None:
    payload = _run_payload(workflow_run, workflow)
    # A run-level duration is meaningless on a node line still in flight.
    payload.pop("duration_ms", None)
    payload.pop("finished_at", None)
    payload.update(
        {
            "event": "node_started",
            "node_item_id": getattr(node_item, "id", None),
            "html_id": getattr(node_item, "html_id", None),
            "node_type": getattr(node_item, "original_id", None),
            "node_name": getattr(node_item, "name", None),
            "status": "running",
        }
    )
    logger.info(
        "node_started run=%s node=%s type=%s",
        payload.get("run_id"),
        payload.get("html_id"),
        payload.get("node_type"),
        extra=_safe_extra(payload),
    )


def log_node_finished(
    workflow_run: Any,
    entry: Dict[str, Any],
    *,
    node_item: Any = None,
    workflow: Any = None,
    result: Any = None,
    exc: Optional[BaseException] = None,
) -> None:
    """Write one node-level line from the entry already persisted to node_logs.

    `entry` carries node_item_id / html_id / original_id / status / message /
    elapsed_ms; `node_item` adds the human-readable node name, `result` the
    row/column shape, and `exc` the traceback for a node that raised.
    """
    status = entry.get("status")
    event = _NODE_EVENT_BY_STATUS.get(status)
    if event is None:
        return

    payload = _run_payload(workflow_run, workflow)
    # The run is still in flight; only the node's own duration is known.
    payload.pop("duration_ms", None)
    payload.pop("finished_at", None)
    payload.update(
        {
            "event": event,
            "node_item_id": entry.get("node_item_id"),
            "html_id": entry.get("html_id"),
            "node_type": entry.get("original_id"),
            "node_name": getattr(node_item, "name", None),
            "status": status,
            "duration_ms": entry.get("elapsed_ms"),
            "detail": _truncate(entry.get("message")),
        }
    )
    payload.update(data_shape(result))

    if status == "failed":
        payload["error_type"] = entry.get("error_type") or classify_error(exc)
        level = logging.ERROR
    else:
        level = logging.INFO

    logger.log(
        level,
        "%s run=%s node=%s type=%s in %sms%s",
        event,
        payload.get("run_id"),
        payload.get("html_id"),
        payload.get("node_type"),
        payload.get("duration_ms"),
        f" error={payload.get('error_type')}" if status == "failed" else "",
        extra=_safe_extra(payload),
        exc_info=exc,
    )


def log_workflow_activity(
    event: str,
    *,
    workflow: Any = None,
    workflow_id: Any = None,
    workflow_name: Any = None,
    request: Any = None,
    user: Any = None,
    **extra: Any,
) -> None:
    """Write one workflow audit line - what a user did to a workflow.

    `workflow` may already be gone (a delete logs after the row is removed),
    which is why workflow_id/workflow_name can be passed directly instead.
    """
    # Reuses the accounts audit trail's proxy-aware client IP rather than
    # re-deriving X-Forwarded-For handling that already exists and is already
    # documented as spoofable.
    from accounts.auth_log import client_ip

    if user is None and request is not None:
        user = getattr(request, "user", None)

    username = None
    user_id = None
    if user is not None and getattr(user, "is_authenticated", False):
        user_id = user.pk
        username = user.get_username()

    payload: Dict[str, Any] = {
        "event": event,
        "workflow_id": workflow_id if workflow_id is not None else getattr(workflow, "id", None),
        "workflow_name": workflow_name if workflow_name is not None else getattr(workflow, "name", None),
        "user_id": user_id,
        "username": username,
        "ip": client_ip(request),
        "path": getattr(request, "path", None),
    }
    payload.update(extra)

    activity_logger.info(
        "%s workflow=%s user=%s",
        event,
        payload.get("workflow_id"),
        username or "-",
        extra=_safe_extra(payload),
    )
