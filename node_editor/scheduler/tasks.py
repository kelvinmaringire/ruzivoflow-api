"""Celery tasks for dispatching due workflow schedules."""
from __future__ import annotations

import logging

from celery import shared_task
from django.utils import timezone

from node_editor.models import NodeItem, WorkflowRun
from node_editor.scheduler.node_item import SCHEDULER_ORIGINAL_IDS
from node_editor.scheduler.schedule_utils import (
    compute_next_run_at,
    isoformat_utc,
    parse_iso_datetime,
    truthy,
)

logger = logging.getLogger(__name__)

ACTIVE_RUN_STATUSES = ("pending", "running", "paused")


def _has_active_run(workflow_id: int) -> bool:
    return WorkflowRun.objects.filter(
        workflow_id=workflow_id,
        status__in=ACTIVE_RUN_STATUSES,
    ).exists()


def _iter_due_scheduler_nodes(now):
    qs = (
        NodeItem.objects.filter(original_id__in=SCHEDULER_ORIGINAL_IDS)
        .select_related("workflow")
        .order_by("id")
    )
    for node_item in qs.iterator(chunk_size=100):
        form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
        if not truthy(form_data.get("enabled")):
            continue

        response = node_item.response_data if isinstance(node_item.response_data, dict) else {}
        next_run_at = parse_iso_datetime(response.get("next_run_at"))
        if next_run_at is None:
            try:
                next_run_at = compute_next_run_at(form_data, from_dt=now)
            except ValueError:
                logger.warning(
                    "Invalid schedule on node_item=%s workflow=%s",
                    node_item.id,
                    node_item.workflow_id,
                )
                continue
            if next_run_at is None:
                continue
            # Persist computed next so subsequent ticks can compare
            response = dict(response)
            response["next_run_at"] = isoformat_utc(next_run_at)
            response["status"] = "scheduled"
            response["node_item_id"] = node_item.id
            node_item.response_data = response
            node_item.save(update_fields=["response_data", "updated"])
            if next_run_at > now:
                continue

        if next_run_at > now:
            continue

        yield node_item, form_data, response, next_run_at


def _bump_next_run(node_item, form_data: dict, response: dict, from_dt) -> None:
    """Advance next_run_at only (used when an active run already blocks dispatch)."""
    try:
        next_run_at = compute_next_run_at(form_data, from_dt=from_dt)
    except ValueError:
        next_run_at = None

    updated = dict(response or {})
    updated["next_run_at"] = isoformat_utc(next_run_at)
    updated["status"] = "scheduled" if next_run_at and truthy(form_data.get("enabled")) else "disabled"
    updated["node_item_id"] = node_item.id
    node_item.response_data = updated
    node_item.save(update_fields=["response_data", "updated"])


def _advance_schedule(
    node_item,
    form_data: dict,
    response: dict,
    fired_at,
    *,
    last_run_status: str = "pending",
    last_run_id=None,
) -> None:
    try:
        next_run_at = compute_next_run_at(form_data, from_dt=fired_at)
    except ValueError:
        next_run_at = None

    updated = dict(response or {})
    updated["last_run_at"] = isoformat_utc(fired_at)
    updated["last_run_status"] = last_run_status
    if last_run_id is not None:
        updated["last_run_id"] = last_run_id
    updated["last_error_message"] = updated.get("last_error_message") or ""
    updated["next_run_at"] = isoformat_utc(next_run_at)
    updated["status"] = "scheduled" if next_run_at and truthy(form_data.get("enabled")) else "disabled"
    updated["node_item_id"] = node_item.id
    updated["enabled"] = bool(form_data.get("enabled"))
    updated["schedule_type"] = form_data.get("schedule_type") or "interval"
    updated["interval_seconds"] = form_data.get("interval_seconds")
    updated["cron"] = form_data.get("cron") or ""
    updated["timezone_name"] = form_data.get("timezone_name") or "UTC"
    node_item.response_data = updated
    node_item.save(update_fields=["response_data", "updated"])


@shared_task(name="node_editor.scheduler.tasks.dispatch_due_schedules")
def dispatch_due_schedules() -> dict:
    """
    Beat tick: for each due schedule, create a WorkflowRun(triggered_by=schedule)
    and enqueue the same run_workflow_task used by the transport Play button.

    Schedule does not invent a separate executor — it reuses node_editor.run_workflow.
    """
    from node_editor.tasks import run_workflow_task

    now = timezone.now()
    enqueued = 0
    skipped_active = 0
    errors = 0

    for node_item, form_data, response, _due_at in _iter_due_scheduler_nodes(now):
        workflow_id = node_item.workflow_id
        try:
            if _has_active_run(workflow_id):
                skipped_active += 1
                # Push next_run forward so we do not busy-loop; leave last_run_* alone.
                _bump_next_run(node_item, form_data, response, now)
                continue

            # Same run row + runner path as POST /node_editor/<id>/run/
            workflow_run = WorkflowRun.objects.create(
                workflow_id=workflow_id,
                triggered_by="schedule",
                status="pending",
            )
            run_workflow_task.delay(
                workflow_id,
                "schedule",
                workflow_run_id=workflow_run.id,
            )

            _advance_schedule(
                node_item,
                form_data,
                response,
                now,
                last_run_status="pending",
                last_run_id=workflow_run.id,
            )
            enqueued += 1
        except Exception:
            errors += 1
            logger.exception(
                "Failed to dispatch schedule node_item=%s workflow=%s",
                node_item.id,
                workflow_id,
            )

    return {
        "enqueued": enqueued,
        "skipped_active": skipped_active,
        "errors": errors,
        "checked_at": isoformat_utc(now),
    }
