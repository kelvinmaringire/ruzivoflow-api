"""Celery tasks for workflow execution."""
from __future__ import annotations

import logging

from celery import shared_task
from django.utils import timezone

from node_editor.models import WorkflowRun
from node_editor.run_workflow import make_run_event_callback, run_workflow

logger = logging.getLogger(__name__)


@shared_task(name="node_editor.tasks.run_workflow_task")
def run_workflow_task(
    workflow_id: int,
    triggered_by: str = "manual",
    workflow_run_id: int | None = None,
    start_node_html_id: str | None = None,
    on_failure: str | None = None,
) -> int:
    start_html_id = start_node_html_id
    failure_mode = on_failure or "stop"

    if workflow_run_id is not None:
        workflow_run = WorkflowRun.objects.select_related("workflow").get(id=workflow_run_id)
        if start_html_id is None and workflow_run.current_node_html_id:
            start_html_id = workflow_run.current_node_html_id
    else:
        workflow_run = WorkflowRun.objects.create(
            workflow_id=workflow_id,
            triggered_by=triggered_by,
            status="pending",
        )

    event_cb = make_run_event_callback(workflow_run.id, workflow_id)

    try:
        workflow_run = run_workflow(
            workflow_id,
            triggered_by=triggered_by,
            workflow_run=workflow_run,
            start_node_html_id=start_html_id,
            on_failure=failure_mode,
            on_node_event=event_cb,
        )
    except Exception as exc:
        logger.exception("Workflow run failed workflow_id=%s run_id=%s", workflow_id, workflow_run.id)
        workflow_run.status = "failed"
        workflow_run.error_message = str(exc)
        workflow_run.finished_at = timezone.now()
        workflow_run.save(update_fields=["status", "error_message", "finished_at"])
        from node_editor.run_workflow import WS_RUN_COMPLETED, publish_workflow_run_event

        publish_workflow_run_event(
            workflow_run.id,
            WS_RUN_COMPLETED,
            workflow_id=workflow_id,
            payload={
                "run_id": workflow_run.id,
                "workflow_id": workflow_id,
                "status": "failed",
                "error_message": str(exc),
            },
        )

    return workflow_run.id
