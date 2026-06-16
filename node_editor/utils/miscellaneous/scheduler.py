"""
Schedule Pipeline node (sourceAnchor) — register cron/interval/once runs for a workflow.

formData (snake_case; camelCase aliases accepted):
  - node_item_id, enabled, schedule_type (cron|interval|once)
  - cron, interval_seconds, interval_minutes, interval_hours
  - run_at, timezone / timezone_name
  - run_mode (full_workflow|from_scheduler), on_failure (stop|continue)
  - max_retries, run_now (trigger immediate background run)

response_data:
  - status, schedule_config / scheduleConfig
  - next_run_at, last_run_at, last_run_status, last_run_id
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from django.utils import timezone

from node_editor.models import NodeItem, WorkflowRun, WorkflowSchedule

try:
    from croniter import croniter
except ImportError:  # pragma: no cover
    croniter = None  # type: ignore

SCHEDULE_TYPES = frozenset({"cron", "interval", "once"})
RUN_MODES = frozenset({"full_workflow", "from_scheduler"})
ON_FAILURE = frozenset({"stop", "continue"})
SCHEDULER_ORIGINAL_IDS = frozenset({"schedule_pipeline", "scheduler", "schedulePipeline"})


def _pick(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _truthy(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if value is True:
        return True
    if value is False:
        return False
    if isinstance(value, (int, float)):
        return value == 1
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _normalize_schedule_type(raw) -> str:
    value = str(raw or "cron").strip().lower()
    return value if value in SCHEDULE_TYPES else "cron"


def _normalize_run_mode(raw) -> str:
    value = str(raw or "from_scheduler").strip().lower()
    return value if value in RUN_MODES else "from_scheduler"


def _normalize_on_failure(raw) -> str:
    value = str(raw or "stop").strip().lower()
    return value if value in ON_FAILURE else "stop"


def _resolve_timezone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name or "UTC")
    except ZoneInfoNotFoundError:
        return ZoneInfo("UTC")


def _parse_run_at(raw) -> Optional[datetime]:
    if raw is None or str(raw).strip() == "":
        return None
    if isinstance(raw, datetime):
        dt = raw
    else:
        text = str(raw).strip().replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError("run_at must be an ISO-8601 datetime.") from exc
    if timezone.is_naive(dt):
        return timezone.make_aware(dt, timezone.utc)
    return dt


def _interval_seconds(form_data: dict) -> Optional[int]:
    explicit = _pick(form_data, "interval_seconds", "intervalSeconds")
    if explicit is not None:
        seconds = int(explicit)
        if seconds < 60:
            raise ValueError("interval_seconds must be at least 60.")
        return seconds
    minutes = _pick(form_data, "interval_minutes", "intervalMinutes")
    hours = _pick(form_data, "interval_hours", "intervalHours")
    if minutes is not None:
        return int(minutes) * 60
    if hours is not None:
        return int(hours) * 3600
    return None


def _validate_cron(expr: str) -> str:
    expr = (expr or "").strip()
    if not expr:
        raise ValueError("cron expression is required for schedule_type=cron.")
    if croniter is None:
        raise RuntimeError("croniter is required for cron schedules. Install croniter package.")
    if not croniter.is_valid(expr):
        raise ValueError(f"Invalid cron expression: {expr}")
    return expr


def compute_next_run_at(schedule: WorkflowSchedule, *, base: Optional[datetime] = None) -> Optional[datetime]:
    if not schedule.enabled:
        return None

    now = base or timezone.now()
    tz = _resolve_timezone(schedule.timezone_name)

    if schedule.schedule_type == "once":
        if schedule.run_at is None:
            return None
        run_at = schedule.run_at
        if timezone.is_naive(run_at):
            run_at = timezone.make_aware(run_at, timezone.utc)
        return run_at if run_at > now else None

    if schedule.schedule_type == "interval":
        seconds = schedule.interval_seconds or 3600
        return now + timedelta(seconds=seconds)

    if schedule.schedule_type == "cron":
        if croniter is None or not schedule.cron:
            return None
        local_now = now.astimezone(tz)
        itr = croniter(schedule.cron, local_now)
        nxt = itr.get_next(datetime)
        if timezone.is_naive(nxt):
            nxt = nxt.replace(tzinfo=tz)
        return nxt.astimezone(timezone.utc)

    return None


def upsert_workflow_schedule(node_item: NodeItem, form_data: dict) -> WorkflowSchedule:
    schedule_type = _normalize_schedule_type(_pick(form_data, "schedule_type", "scheduleType"))
    enabled = _truthy(_pick(form_data, "enabled"), default=True)
    timezone_name = str(_pick(form_data, "timezone", "timezone_name", "timezoneName", default="UTC"))

    cron = ""
    interval_seconds = None
    run_at = None

    if schedule_type == "cron":
        cron = _validate_cron(_pick(form_data, "cron", default="0 6 * * *"))
    elif schedule_type == "interval":
        interval_seconds = _interval_seconds(form_data) or 3600
    elif schedule_type == "once":
        run_at = _parse_run_at(_pick(form_data, "run_at", "runAt"))
        if run_at is None:
            raise ValueError("run_at is required for schedule_type=once.")

    schedule, _created = WorkflowSchedule.objects.update_or_create(
        node_item=node_item,
        defaults={
            "workflow": node_item.workflow,
            "enabled": enabled,
            "schedule_type": schedule_type,
            "cron": cron,
            "interval_seconds": interval_seconds,
            "run_at": run_at,
            "timezone_name": timezone_name,
            "run_mode": _normalize_run_mode(_pick(form_data, "run_mode", "runMode")),
            "on_failure": _normalize_on_failure(_pick(form_data, "on_failure", "onFailure")),
            "max_retries": int(_pick(form_data, "max_retries", "maxRetries", default=0) or 0),
        },
    )
    schedule.next_run_at = compute_next_run_at(schedule)
    schedule.save(update_fields=["next_run_at"])
    return schedule


def refresh_schedule_after_run(schedule: WorkflowSchedule, workflow_run: WorkflowRun) -> None:
    schedule.last_run_at = workflow_run.finished_at or timezone.now()
    schedule.last_run_status = workflow_run.status
    schedule.last_run = workflow_run

    if schedule.schedule_type == "once":
        schedule.enabled = False
        schedule.next_run_at = None
    else:
        schedule.next_run_at = compute_next_run_at(schedule)

    schedule.save(
        update_fields=["last_run_at", "last_run_status", "last_run", "enabled", "next_run_at"]
    )


def _schedule_config_dict(schedule: WorkflowSchedule) -> Dict[str, Any]:
    return {
        "enabled": schedule.enabled,
        "schedule_type": schedule.schedule_type,
        "cron": schedule.cron,
        "interval_seconds": schedule.interval_seconds,
        "run_at": schedule.run_at.isoformat() if schedule.run_at else None,
        "timezone": schedule.timezone_name,
        "run_mode": schedule.run_mode,
        "on_failure": schedule.on_failure,
        "max_retries": schedule.max_retries,
    }


def _build_response_data(
    schedule: WorkflowSchedule,
    *,
    status: str = "scheduled",
    message: Optional[str] = None,
) -> Dict[str, Any]:
    config = _schedule_config_dict(schedule)
    result: Dict[str, Any] = {
        "status": status,
        "schedule_config": _json_safe(config),
        "scheduleConfig": _json_safe(config),
        "next_run_at": schedule.next_run_at.isoformat() if schedule.next_run_at else None,
        "last_run_at": schedule.last_run_at.isoformat() if schedule.last_run_at else None,
        "last_run_status": schedule.last_run_status or None,
        "last_run_id": schedule.last_run_id,
        "workflow_id": schedule.workflow_id,
        "schedule_id": schedule.id,
    }
    if message:
        result["message"] = message
    return result


def init_schedule_pipeline(node_item: NodeItem) -> Dict[str, Any]:
    existing = WorkflowSchedule.objects.filter(node_item=node_item).first()
    if existing:
        return _build_response_data(
            existing,
            status="scheduled" if existing.enabled else "paused",
            message="Schedule configured. Save form to update or run_now to execute immediately.",
        )
    return {
        "status": "not_configured",
        "message": "Configure schedule settings and save to register automated runs.",
        "schedule_config": {
            "enabled": True,
            "schedule_type": "cron",
            "cron": "0 6 * * *",
            "timezone": "UTC",
            "run_mode": "from_scheduler",
            "on_failure": "stop",
            "max_retries": 0,
        },
    }


def run_schedule_pipeline(form_data: dict) -> Dict[str, Any]:
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")

    node_item = NodeItem.objects.select_related("workflow").get(id=node_item_id)
    if node_item.original_id not in SCHEDULER_ORIGINAL_IDS:
        raise ValueError("Node is not a schedule_pipeline node.")

    schedule = upsert_workflow_schedule(node_item, form_data)
    response = _build_response_data(schedule, status="scheduled" if schedule.enabled else "paused")

    if _truthy(_pick(form_data, "run_now", "runNow", "execute_now")):
        from node_editor.tasks import run_workflow_task

        async_result = run_workflow_task.delay(
            schedule.workflow_id,
            schedule.id,
            "manual",
        )
        response["status"] = "queued"
        response["message"] = "Workflow run queued for immediate background execution."
        response["queued_task_id"] = async_result.id

    return response


def schedule_pipeline(form_data: dict) -> Dict[str, Any]:
    """Dispatcher entry (original_id: schedule_pipeline | scheduler)."""
    try:
        return run_schedule_pipeline(form_data)
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f"An error occurred: {exc}") from exc


scheduler = schedule_pipeline
