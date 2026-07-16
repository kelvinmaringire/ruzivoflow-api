"""
Workflow scheduler service — GET / POST / DELETE payload helpers.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from django.utils import timezone

from node_editor.scheduler.schedule_utils import (
    compute_next_run_at,
    isoformat_utc,
    normalize_schedule_form,
    parse_iso_datetime,
)

TERMINAL_RUN_STATUSES = frozenset({"success", "failed", "partial"})
ACTIVE_RUN_STATUSES = frozenset({"pending", "running", "paused"})


def _empty_payload(*, node_item_id: Optional[int] = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"status": "empty"}
    if node_item_id is not None:
        payload["node_item_id"] = node_item_id
    return payload


def _build_response_data(
    *,
    form_data: dict,
    next_run_at,
    last_run_at=None,
    last_run_status: str = "",
    last_run_id: Optional[int] = None,
    last_error_message: str = "",
    node_item_id: Optional[int] = None,
    message: Optional[str] = None,
) -> Dict[str, Any]:
    enabled = bool(form_data.get("enabled"))
    if enabled and next_run_at:
        status = "scheduled"
    elif form_data:
        status = "disabled"
    else:
        status = "empty"

    payload: Dict[str, Any] = {
        "status": status,
        "enabled": enabled,
        "schedule_type": form_data.get("schedule_type") or "interval",
        "interval_seconds": form_data.get("interval_seconds"),
        "cron": form_data.get("cron") or "",
        "timezone_name": form_data.get("timezone_name") or "UTC",
        "next_run_at": isoformat_utc(next_run_at),
        "last_run_at": isoformat_utc(last_run_at) if last_run_at else None,
        "last_run_status": (last_run_status or "").lower(),
        "last_run_id": last_run_id,
        "last_error_message": last_error_message or "",
    }
    if message:
        payload["message"] = message
    if node_item_id is not None:
        payload["node_item_id"] = node_item_id
    return payload


def _serialize_run_summary(run) -> Dict[str, Any]:
    return {
        "id": run.id,
        "status": run.status,
        "triggered_by": run.triggered_by,
        "started_at": isoformat_utc(run.started_at) if run.started_at else None,
        "finished_at": isoformat_utc(run.finished_at) if run.finished_at else None,
        "error_message": run.error_message or "",
    }


def _recent_scheduled_runs(workflow, *, limit: int = 5) -> List[Dict[str, Any]]:
    from node_editor.models import WorkflowRun

    runs = (
        WorkflowRun.objects.filter(workflow=workflow, triggered_by="schedule")
        .order_by("-created")[:limit]
    )
    return [_serialize_run_summary(r) for r in runs]


def _reconcile_last_run_from_db(workflow, stored: Dict[str, Any]) -> Dict[str, Any]:
    """
    If response_data still says pending/running but the WorkflowRun finished,
    sync last_run_* from the run row (covers workers that finished before outcome hook).
    """
    from node_editor.models import WorkflowRun

    out = dict(stored)
    run_id = out.get("last_run_id")
    status = str(out.get("last_run_status") or "").lower()

    run = None
    if run_id:
        run = WorkflowRun.objects.filter(id=run_id, workflow=workflow).first()
    if run is None:
        run = (
            WorkflowRun.objects.filter(workflow=workflow, triggered_by="schedule")
            .order_by("-created")
            .first()
        )
    if run is None:
        return out

    out["last_run_id"] = run.id
    if run.status in TERMINAL_RUN_STATUSES or status in ACTIVE_RUN_STATUSES:
        out["last_run_status"] = run.status
        stamp = run.finished_at or run.started_at or run.created
        if stamp is not None:
            out["last_run_at"] = isoformat_utc(stamp)
        out["last_error_message"] = run.error_message or ""

        if (
            str(stored.get("last_run_status") or "").lower() != run.status
            or stored.get("last_run_id") != run.id
            or (run.error_message or "") != (stored.get("last_error_message") or "")
        ):
            from node_editor.scheduler.node_item import find_workflow_scheduler_node

            node_item = find_workflow_scheduler_node(workflow)
            if node_item is not None:
                merged = dict(node_item.response_data or {})
                merged.update(
                    {
                        "last_run_id": run.id,
                        "last_run_status": run.status,
                        "last_run_at": out.get("last_run_at"),
                        "last_error_message": out["last_error_message"],
                    }
                )
                node_item.response_data = merged
                node_item.save(update_fields=["response_data", "updated"])

    return out


def record_scheduled_run_outcome(workflow_run) -> None:
    """
    Persist last_run_* on the hidden scheduler NodeItem after a schedule-triggered run.
    """
    if getattr(workflow_run, "triggered_by", None) != "schedule":
        return

    from node_editor.scheduler.node_item import find_workflow_scheduler_node

    workflow = workflow_run.workflow
    node_item = find_workflow_scheduler_node(workflow)
    if node_item is None:
        return

    stored = dict(node_item.response_data or {})
    recorded_id = stored.get("last_run_id")
    if recorded_id is not None and int(recorded_id) != int(workflow_run.id):
        from node_editor.models import WorkflowRun

        newer = WorkflowRun.objects.filter(id=recorded_id).first()
        if newer is not None and newer.status in ACTIVE_RUN_STATUSES:
            return
        if newer is not None and newer.id > workflow_run.id:
            return

    stamp = workflow_run.finished_at or workflow_run.started_at or timezone.now()
    stored["last_run_id"] = workflow_run.id
    stored["last_run_status"] = workflow_run.status
    stored["last_run_at"] = isoformat_utc(stamp)
    stored["last_error_message"] = workflow_run.error_message or ""
    node_item.response_data = stored
    node_item.save(update_fields=["response_data", "updated"])


def get_workflow_scheduler_state(workflow) -> Dict[str, Any]:
    """GET payload: stored schedule, or empty."""
    from node_editor.scheduler.node_item import find_workflow_scheduler_node

    node_item = find_workflow_scheduler_node(workflow)
    if node_item is None:
        return _empty_payload()

    form_data: Dict[str, Any] = {}
    if isinstance(node_item.formData, dict) and node_item.formData:
        form_data = {
            k: v
            for k, v in dict(node_item.formData).items()
            if k != "node_item_id"
        }

    if not form_data:
        return _empty_payload(node_item_id=node_item.id)

    stored: Dict[str, Any] = {}
    if isinstance(node_item.response_data, dict) and node_item.response_data:
        stored = _reconcile_last_run_from_db(workflow, dict(node_item.response_data))

    next_run_at = None
    if form_data.get("enabled"):
        stored_next = parse_iso_datetime(stored.get("next_run_at"))
        if stored_next is not None and stored_next > timezone.now():
            next_run_at = stored_next
        else:
            next_run_at = compute_next_run_at(form_data)

    payload = _build_response_data(
        form_data=form_data,
        next_run_at=next_run_at,
        last_run_at=parse_iso_datetime(stored.get("last_run_at")),
        last_run_status=str(stored.get("last_run_status") or ""),
        last_run_id=stored.get("last_run_id"),
        last_error_message=str(stored.get("last_error_message") or ""),
        node_item_id=node_item.id,
    )
    payload["form_data"] = {
        **form_data,
        "node_item_id": node_item.id,
    }
    payload["recent_runs"] = _recent_scheduled_runs(workflow)
    return payload


def upsert_workflow_schedule(workflow, data) -> Dict[str, Any]:
    """POST: create hidden node if needed and persist schedule config."""
    from node_editor.scheduler.node_item import (
        get_or_create_workflow_scheduler_node,
        persist_scheduler_node_state,
    )

    form_data = normalize_schedule_form(data if isinstance(data, dict) else {})
    node_item = get_or_create_workflow_scheduler_node(workflow)

    prev_last_run_at = None
    prev_last_run_status = ""
    prev_last_run_id = None
    prev_last_error = ""
    if isinstance(node_item.response_data, dict):
        prev_last_run_at = parse_iso_datetime(node_item.response_data.get("last_run_at"))
        prev_last_run_status = str(node_item.response_data.get("last_run_status") or "")
        prev_last_run_id = node_item.response_data.get("last_run_id")
        prev_last_error = str(node_item.response_data.get("last_error_message") or "")

    next_run_at = compute_next_run_at(form_data) if form_data.get("enabled") else None
    response_data = _build_response_data(
        form_data=form_data,
        next_run_at=next_run_at,
        last_run_at=prev_last_run_at,
        last_run_status=prev_last_run_status,
        last_run_id=prev_last_run_id,
        last_error_message=prev_last_error,
        node_item_id=node_item.id,
        message=(
            "Schedule saved and enabled."
            if form_data.get("enabled")
            else "Schedule saved (disabled)."
        ),
    )

    persist_scheduler_node_state(
        node_item,
        form_data=form_data,
        response_data=response_data,
    )

    response_data["form_data"] = {
        **form_data,
        "node_item_id": node_item.id,
    }
    response_data["recent_runs"] = _recent_scheduled_runs(workflow)
    return response_data


def clear_workflow_schedule(workflow) -> Dict[str, Any]:
    """DELETE: clear schedule config (keep NodeItem row)."""
    from node_editor.scheduler.node_item import (
        clear_scheduler_node_state,
        find_workflow_scheduler_node,
    )

    node_item = find_workflow_scheduler_node(workflow)
    if node_item is not None:
        clear_scheduler_node_state(node_item)
        return _empty_payload(node_item_id=node_item.id)
    return _empty_payload()


def scheduler_noop(form_data: dict) -> Dict[str, Any]:
    """Dispatcher entry — scheduler nodes are not executed in graph runs."""
    return {
        "status": "skipped",
        "message": "Scheduler nodes are managed from the transport bar.",
        "form_data": form_data or {},
    }
