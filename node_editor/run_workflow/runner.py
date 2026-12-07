"""
Execute a workflow graph by calling node dispatcher handlers in topological order.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional

from django.utils import timezone

from node_editor.dispatcher import get_reader_function
from node_editor.models import NodeItem, Workflow, WorkflowRun
from node_editor.run_workflow.constants import CONDITION_ROUTER_IDS, SKIP_EXECUTION_IDS
from node_editor.run_workflow.events import (
    WS_NODE_DONE,
    WS_NODE_FAILED,
    WS_NODE_SKIPPED,
    WS_NODE_STARTED,
    WS_RUN_COMPLETED,
    WS_RUN_PAUSED,
    WS_RUN_STARTED,
)
from node_editor.run_workflow.graph import (
    build_graph_payload,
    descendants_from,
    execution_order,
    persist_workflow_graph_document,
)
from node_editor.run_log import (
    classify_error,
    log_node_finished,
    log_node_started,
    log_run_event,
    summarize_node_logs,
)

logger = logging.getLogger(__name__)

NodeEventCallback = Callable[[str, Dict[str, Any]], None]


def inactive_branch_skip_ids(graph: Dict[str, Any], result: dict) -> set:
    """
    Collect nodes that should be skipped after a condition router.

    Skips inactive branch roots and their descendants, but keeps nodes that are
    also reachable from the active branch (e.g. a merge after IF/ELSE).
    """
    inactive_roots = result.get("inactive_branch_html_ids") or []
    active_roots = result.get("active_branch_html_ids") or []
    if not isinstance(inactive_roots, (list, tuple, set)):
        return set()

    inactive_reach: set = set()
    for root in inactive_roots:
        if root:
            inactive_reach.update(descendants_from(graph, str(root)))

    if not inactive_reach:
        return set()

    active_reach: set = set()
    if isinstance(active_roots, (list, tuple, set)):
        for root in active_roots:
            if root:
                active_reach.update(descendants_from(graph, str(root)))

    return inactive_reach - active_reach


def _is_node_failure(result: dict) -> bool:
    if not isinstance(result, dict):
        return False
    if result.get("pipeline_status") == "error":
        return True
    if result.get("status") in ("error", "failed"):
        return True
    if result.get("error"):
        return True
    return False


def _incoming_parent_html_id(graph: Dict[str, Any], html_id: str) -> Optional[str]:
    for edge in graph.get("edges", []):
        if edge.get("target") == html_id:
            return edge.get("source")
    return None


def _prepare_form_data(node_item: NodeItem, graph: Dict[str, Any], node_map: Dict[str, NodeItem]) -> dict:
    form_data = dict(node_item.formData or {})
    form_data["node_item_id"] = node_item.id

    parent_html_id = _incoming_parent_html_id(graph, node_item.html_id)
    parent = node_map.get(parent_html_id) if parent_html_id else node_item.parent
    if parent and parent.response_data:
        parquet_id = parent.response_data.get("parquet_file_id")
        if parquet_id is not None:
            input_data = dict(form_data.get("input_data") or {})
            input_data["parquet_file_id"] = parquet_id
            form_data["input_data"] = input_data

    # Source HTTP nodes: re-fetch live data instead of replaying the last browser snapshot.
    if node_item.original_id in ("rest_api", "REST_API", "get_api", "api") and form_data.get(
        "url"
    ):
        form_data["execute_request"] = True

    # Write SQL only touches the database when asked to (see write_sql.py) —
    # every panel save runs the handler too, and an append that fired on those
    # would duplicate rows. A workflow run IS the ask, so set the flag here.
    if node_item.original_id == "write_sql" and form_data.get("table"):
        form_data["execute_write"] = True

    # Report is opt-in for the same reason (a panel save must not re-render the
    # document, or re-bill its Gemini call) — and a run is the ask.
    if node_item.original_id == "report":
        form_data["execute_report"] = True

    # Text Embedding is opt-in for the report's reason with the cost in server
    # time rather than money: embedding loads a spaCy pipeline and walks every
    # row, so doing it on each keystroke-driven panel save would spend minutes
    # per edit. A run is the ask.
    if node_item.original_id in ("text_embedding", "textEmbedding", "embed_text"):
        form_data["execute_embedding"] = True

    # Send Mail is opt-in for the strongest version of the same reason: a panel
    # save that mailed the report to a client is not something an undo can take
    # back. A run is the ask — but only for a node that actually has somewhere
    # to send to, so an unconfigured Send Mail sitting on the canvas stays inert
    # instead of failing the run.
    if node_item.original_id in ("send_mail", "SendMail") and form_data.get("to"):
        form_data["execute_send"] = True

    return form_data


def _emit(on_node_event: Optional[NodeEventCallback], event: str, payload: Dict[str, Any]) -> None:
    if on_node_event is not None:
        on_node_event(event, payload)


def _append_log(
    workflow_run: WorkflowRun,
    logs: List[Dict[str, Any]],
    entry: dict,
    *,
    node_item: Optional[NodeItem] = None,
    workflow: Optional[Workflow] = None,
    result: Any = None,
    exc: Optional[BaseException] = None,
) -> None:
    """Persist one node outcome to node_logs, and mirror it to node_editor.runs.

    Every terminal node outcome already funnels through here, so this is the
    one place the structured log has to be wired up to stay complete.
    """
    logs.append(entry)
    workflow_run.node_logs = logs
    workflow_run.save(update_fields=["node_logs"])
    log_node_finished(
        workflow_run,
        entry,
        node_item=node_item,
        workflow=workflow,
        result=result,
        exc=exc,
    )


def _check_pause(
    workflow_run: WorkflowRun,
    on_node_event: Optional[NodeEventCallback],
    workflow: Optional[Workflow] = None,
) -> bool:
    """Return True if run should stop (paused)."""
    workflow_run.refresh_from_db(fields=["pause_requested", "status", "current_node_html_id"])
    if not workflow_run.pause_requested:
        return False
    workflow_run.status = "paused"
    workflow_run.pause_requested = False
    workflow_run.save(update_fields=["status", "pause_requested"])
    _emit(on_node_event, WS_RUN_PAUSED, {
        "html_id": workflow_run.current_node_html_id,
        "status": "paused",
    })
    log_run_event(
        "run_paused",
        workflow_run,
        workflow=workflow,
        paused_before_node=workflow_run.current_node_html_id,
    )
    return True


def _persist_graph_after_run(workflow: Workflow, graph: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Save one `{workflow_name}_graph.json` document. Never raises into the run outcome."""
    try:
        doc = persist_workflow_graph_document(workflow, graph)
        if doc is None:
            return None
        return {
            "document_id": doc.id,
            "title": doc.title,
            "url": getattr(getattr(doc, "file", None), "url", None),
        }
    except Exception:
        logger.exception(
            "Failed to persist workflow graph document workflow_id=%s",
            getattr(workflow, "id", None),
        )
        return None


def run_workflow(
    workflow_id: int,
    *,
    triggered_by: str = "manual",
    workflow_run: Optional[WorkflowRun] = None,
    start_node_html_id: Optional[str] = None,
    on_failure: str = "stop",
    skip_ids: Optional[frozenset] = None,
    on_node_event: Optional[NodeEventCallback] = None,
) -> WorkflowRun:
    workflow = Workflow.objects.get(id=workflow_id)
    skip = skip_ids if skip_ids is not None else SKIP_EXECUTION_IDS

    if workflow_run is None:
        workflow_run = WorkflowRun.objects.create(
            workflow=workflow,
            triggered_by=triggered_by,
            status="running",
            started_at=timezone.now(),
            node_logs=[],
        )
    else:
        workflow_run.status = "running"
        if workflow_run.started_at is None:
            workflow_run.started_at = timezone.now()
        workflow_run.save(update_fields=["status", "started_at"])

    graph = build_graph_payload(workflow)
    order = execution_order(graph, start_html_id=start_node_html_id)
    node_map = {
        n.html_id: n
        for n in NodeItem.objects.filter(workflow=workflow).select_related("parent")
    }

    logs: List[Dict[str, Any]] = list(workflow_run.node_logs or [])
    had_failure = False
    branch_skip: set = set()

    _emit(on_node_event, WS_RUN_STARTED, {
        "workflow_id": workflow_id,
        "run_id": workflow_run.id,
        "node_count": len(order),
        "start_node_html_id": start_node_html_id,
    })
    log_run_event(
        "run_started",
        workflow_run,
        workflow=workflow,
        node_count=len(order),
        start_node_html_id=start_node_html_id,
        on_failure=on_failure,
    )

    for html_id in order:
        if _check_pause(workflow_run, on_node_event, workflow):
            workflow_run.finished_at = None
            workflow_run.save(update_fields=["finished_at"])
            return workflow_run

        node_item = node_map.get(html_id)
        if node_item is None:
            continue

        workflow_run.current_node_html_id = html_id
        workflow_run.save(update_fields=["current_node_html_id"])

        base_payload = {
            "node_item_id": node_item.id,
            "html_id": html_id,
            "original_id": node_item.original_id,
        }
        _emit(on_node_event, WS_NODE_STARTED, base_payload)

        if html_id in branch_skip:
            entry = {
                **base_payload,
                "status": "skipped",
                "message": "Skipped: inactive condition-router branch.",
                "elapsed_ms": 0,
            }
            _append_log(workflow_run, logs, entry, node_item=node_item, workflow=workflow)
            _emit(on_node_event, WS_NODE_SKIPPED, entry)
            continue

        if node_item.original_id in skip:
            entry = {
                **base_payload,
                "status": "skipped",
                "message": "Node type excluded from automated execution.",
                "elapsed_ms": 0,
            }
            _append_log(workflow_run, logs, entry, node_item=node_item, workflow=workflow)
            _emit(on_node_event, WS_NODE_SKIPPED, entry)
            continue

        from pricing.entitlements import node_disabled_for_user

        if node_disabled_for_user(workflow.user, node_item.original_id):
            had_failure = True
            entry = {
                **base_payload,
                "status": "failed",
                "message": (
                    f"The '{node_item.original_id}' node is not available on your plan. "
                    "Upgrade to Pro to unlock it."
                ),
                "elapsed_ms": 0,
                "error_type": "PERMISSION_ERROR",
            }
            _append_log(workflow_run, logs, entry, node_item=node_item, workflow=workflow)
            _emit(on_node_event, WS_NODE_FAILED, entry)
            if on_failure == "stop":
                break
            continue

        reader = get_reader_function(node_item.original_id)
        if reader is None:
            entry = {
                **base_payload,
                "status": "skipped",
                "message": "No handler registered for node type.",
                "elapsed_ms": 0,
            }
            _append_log(workflow_run, logs, entry, node_item=node_item, workflow=workflow)
            _emit(on_node_event, WS_NODE_SKIPPED, entry)
            continue

        form_data = _prepare_form_data(node_item, graph, node_map)
        log_node_started(workflow_run, node_item, workflow=workflow)
        t0 = time.perf_counter()
        try:
            result = reader(form_data) or {}
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            if result:
                node_item.response_data = result
                node_item.save(update_fields=["response_data"])

            if _is_node_failure(result):
                had_failure = True
                entry = {
                    **base_payload,
                    "status": "failed",
                    "message": result.get("error") or result.get("message") or "Node returned error status.",
                    "elapsed_ms": elapsed_ms,
                    # A handler that classified its own failure keeps that
                    # label; anything else is the handler declining to run,
                    # not the runtime blowing up.
                    "error_type": result.get("error_type") or "EXECUTION_ERROR",
                }
                _append_log(
                    workflow_run, logs, entry,
                    node_item=node_item, workflow=workflow, result=result,
                )
                _emit(on_node_event, WS_NODE_FAILED, entry)
                if on_failure == "stop":
                    break
            elif not result:
                entry = {
                    **base_payload,
                    "status": "skipped",
                    "message": "Node returned empty response (config-only).",
                    "elapsed_ms": elapsed_ms,
                }
                _append_log(workflow_run, logs, entry, node_item=node_item, workflow=workflow)
                _emit(on_node_event, WS_NODE_SKIPPED, entry)
            else:
                if node_item.original_id in CONDITION_ROUTER_IDS:
                    branch_skip.update(inactive_branch_skip_ids(graph, result))
                entry = {
                    **base_payload,
                    "status": "success",
                    "message": result.get("status") or result.get("route") or "complete",
                    "elapsed_ms": elapsed_ms,
                }
                _append_log(
                    workflow_run, logs, entry,
                    node_item=node_item, workflow=workflow, result=result,
                )
                _emit(on_node_event, WS_NODE_DONE, entry)
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            had_failure = True
            entry = {
                **base_payload,
                "status": "failed",
                "message": str(exc),
                "elapsed_ms": elapsed_ms,
                "error_type": classify_error(exc),
            }
            _append_log(
                workflow_run, logs, entry,
                node_item=node_item, workflow=workflow, exc=exc,
            )
            _emit(on_node_event, WS_NODE_FAILED, entry)
            if on_failure == "stop":
                break

    workflow_run.node_logs = logs
    workflow_run.finished_at = timezone.now()
    workflow_run.current_node_html_id = ""
    failed = None
    if had_failure:
        failed = next((l for l in logs if l.get("status") == "failed"), None)
        workflow_run.error_message = (failed or {}).get("message", "")
        workflow_run.status = "failed" if on_failure == "stop" else "partial"
    else:
        workflow_run.status = "success"
        workflow_run.error_message = ""
    workflow_run.save()

    # One summary line per run: the counts and duration a dashboard needs
    # without having to stitch the individual node events back together.
    log_run_event(
        "run_failed" if workflow_run.status == "failed" else "run_completed",
        workflow_run,
        workflow=workflow,
        level=logging.WARNING if workflow_run.status == "partial" else None,
        node_count=len(order),
        error_summary=workflow_run.error_message[:500],
        error_type=(failed or {}).get("error_type"),
        failed_node_html_id=(failed or {}).get("html_id"),
        failed_node_type=(failed or {}).get("original_id"),
        **summarize_node_logs(logs),
    )

    graph_document = None
    if workflow_run.status in ("success", "partial"):
        graph_document = _persist_graph_after_run(workflow, graph)

    completion_payload: Dict[str, Any] = {
        "run_id": workflow_run.id,
        "workflow_id": workflow_id,
        "status": workflow_run.status,
        "error_message": workflow_run.error_message,
        "node_count": len(logs),
        "triggered_by": workflow_run.triggered_by,
    }
    if graph_document is not None:
        completion_payload["graph_document"] = graph_document

    _emit(on_node_event, WS_RUN_COMPLETED, completion_payload)
    return workflow_run
