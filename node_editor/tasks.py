"""Celery tasks for scheduled and manual workflow execution."""
from __future__ import annotations

import logging

from celery import shared_task
from django.utils import timezone

from node_editor.models import WorkflowRun, WorkflowSchedule
from node_editor.workflow_events import make_run_event_callback
from node_editor.workflow_runner import run_workflow

logger = logging.getLogger(__name__)


@shared_task(name="node_editor.tasks.run_workflow_task")
def run_workflow_task(
    workflow_id: int,
    schedule_id: int | None = None,
    triggered_by: str = "schedule",
    workflow_run_id: int | None = None,
    start_node_html_id: str | None = None,
    on_failure: str | None = None,
) -> int:
    schedule = None
    start_html_id = start_node_html_id
    failure_mode = on_failure or "stop"

    if schedule_id is not None:
        schedule = WorkflowSchedule.objects.select_related("node_item", "workflow").get(id=schedule_id)
        failure_mode = on_failure or schedule.on_failure
        if start_html_id is None and schedule.run_mode == "from_scheduler":
            start_html_id = schedule.node_item.html_id

    if workflow_run_id is not None:
        workflow_run = WorkflowRun.objects.select_related("workflow").get(id=workflow_run_id)
        if start_html_id is None and workflow_run.current_node_html_id:
            start_html_id = workflow_run.current_node_html_id
    else:
        workflow_run = WorkflowRun.objects.create(
            workflow_id=workflow_id,
            schedule=schedule,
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
        from node_editor.workflow_events import publish_workflow_run_event, WS_RUN_COMPLETED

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

    if schedule is not None:
        from node_editor.utils.miscellaneous.scheduler import refresh_schedule_after_run

        refresh_schedule_after_run(schedule, workflow_run)

    return workflow_run.id


@shared_task(name="node_editor.tasks.check_due_workflow_schedules")
def check_due_workflow_schedules() -> int:
    """Poll DB schedules every minute (Celery Beat) and enqueue due workflow runs."""
    from node_editor.utils.miscellaneous.scheduler import compute_next_run_at

    now = timezone.now()
    due = WorkflowSchedule.objects.filter(enabled=True, next_run_at__lte=now).select_related("workflow")
    count = 0
    for schedule in due:
        schedule.next_run_at = compute_next_run_at(schedule, base=now)
        schedule.save(update_fields=["next_run_at"])
        run_workflow_task.delay(schedule.workflow_id, schedule.id, "schedule")
        count += 1
    return count
