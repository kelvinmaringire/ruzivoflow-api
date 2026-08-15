"""Celery tasks for workflow execution."""
from __future__ import annotations

import logging

from celery import shared_task
from django.utils import timezone

from node_editor.models import WorkflowRun
from node_editor.run_log import classify_error, log_run_event
from node_editor.run_workflow import make_run_event_callback, run_workflow

# Register nested scheduler beat task with the worker/beat process.
from node_editor.scheduler.tasks import dispatch_due_schedules  # noqa: F401

logger = logging.getLogger(__name__)


def _record_schedule_outcome(workflow_run: WorkflowRun) -> None:
    if workflow_run.triggered_by != "schedule":
        return
    try:
        from node_editor.scheduler.service import record_scheduled_run_outcome

        record_scheduled_run_outcome(workflow_run)
    except Exception:
        logger.exception(
            "Failed to record schedule outcome run_id=%s workflow_id=%s",
            workflow_run.id,
            workflow_run.workflow_id,
        )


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

        # The runner logs its own run_failed for a run that fails *inside* the
        # graph walk. This path is the other kind: the executor itself broke
        # (graph build, DB, worker), so nothing downstream would report it.
        log_run_event(
            "run_failed",
            workflow_run,
            error_summary=str(exc)[:500],
            error_type=classify_error(exc),
            failed_in="executor",
            exc_info=exc,
        )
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
                "triggered_by": workflow_run.triggered_by,
            },
        )

    workflow_run.refresh_from_db()
    _record_schedule_outcome(workflow_run)
    return workflow_run.id
