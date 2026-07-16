"""WebSocket event helpers for workflow runs (Channels group_send)."""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

# Outbound WebSocket message types (frontend contract)
WS_RUN_STARTED = "run_started"
WS_RUN_COMPLETED = "run_completed"
WS_RUN_PAUSED = "run_paused"
WS_NODE_STARTED = "node_started"
WS_NODE_DONE = "node_done"
WS_NODE_FAILED = "node_failed"
WS_NODE_SKIPPED = "node_skipped"
WS_ERROR = "error"
WS_READY = "ready"


def workflow_run_group_name(run_id: int) -> str:
    return f"workflow_run_{run_id}"


def workflow_live_group_name(workflow_id: int) -> str:
    """All runs for a workflow (manual + schedule) so the open editor can refresh."""
    return f"workflow_live_{workflow_id}"


def publish_workflow_run_event(
    run_id: int,
    event: str,
    *,
    workflow_id: Optional[int] = None,
    payload: Optional[Dict[str, Any]] = None,
) -> None:
    """Publish an event to the run group and, when known, the workflow live group."""
    try:
        from asgiref.sync import async_to_sync
        from channels.layers import get_channel_layer

        channel_layer = get_channel_layer()
        if channel_layer is None:
            return

        message = {
            "type": "run.event",
            "event": event,
            "run_id": run_id,
            "workflow_id": workflow_id,
            "payload": payload or {},
        }
        async_to_sync(channel_layer.group_send)(
            workflow_run_group_name(run_id),
            message,
        )
        if workflow_id is not None:
            async_to_sync(channel_layer.group_send)(
                workflow_live_group_name(workflow_id),
                message,
            )
    except Exception:
        logger.exception("Failed to publish workflow run event run_id=%s event=%s", run_id, event)


def make_run_event_callback(
    run_id: int,
    workflow_id: int,
) -> Callable[[str, Dict[str, Any]], None]:
    """Build on_node_event callback for run_workflow."""

    def _callback(event: str, payload: Dict[str, Any]) -> None:
        publish_workflow_run_event(
            run_id,
            event,
            workflow_id=workflow_id,
            payload=payload,
        )

    return _callback
