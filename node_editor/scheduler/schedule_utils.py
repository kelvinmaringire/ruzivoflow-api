"""
Parse / validate schedule form fields and compute next run times.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone as dt_timezone
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from croniter import croniter
from django.utils import timezone

SCHEDULE_TYPES = frozenset({"interval", "cron"})
MIN_INTERVAL_SECONDS = 60
DEFAULT_TIMEZONE = "UTC"


def pick(data: dict, *keys, default=None):
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return default


def truthy(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def resolve_tz(timezone_name: Optional[str]) -> ZoneInfo:
    name = (timezone_name or DEFAULT_TIMEZONE).strip() or DEFAULT_TIMEZONE
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown timezone '{name}'.") from exc


def parse_interval_seconds(raw) -> int:
    try:
        seconds = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("interval_seconds must be a positive integer.") from exc
    if seconds < MIN_INTERVAL_SECONDS:
        raise ValueError(
            f"interval_seconds must be at least {MIN_INTERVAL_SECONDS} (1 minute)."
        )
    return seconds


def validate_cron(expression: str, tz: ZoneInfo) -> str:
    expr = (expression or "").strip()
    if not expr:
        raise ValueError("cron expression is required for cron schedules.")
    base = datetime.now(tz)
    try:
        croniter(expr, base)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Invalid cron expression: {expr}") from exc
    return expr


def normalize_schedule_form(data: Optional[dict]) -> Dict[str, Any]:
    """Validate request body into a stored formData dict."""
    raw = data if isinstance(data, dict) else {}
    enabled = truthy(pick(raw, "enabled", default=False))
    schedule_type = str(pick(raw, "schedule_type", "scheduleType", default="interval") or "interval").strip().lower()
    if schedule_type not in SCHEDULE_TYPES:
        raise ValueError("schedule_type must be 'interval' or 'cron'.")

    timezone_name = str(
        pick(raw, "timezone_name", "timezone", "timezoneName", default=DEFAULT_TIMEZONE)
        or DEFAULT_TIMEZONE
    ).strip() or DEFAULT_TIMEZONE
    tz = resolve_tz(timezone_name)

    cron = ""
    interval_seconds: Optional[int] = None

    if schedule_type == "interval":
        interval_seconds = parse_interval_seconds(
            pick(raw, "interval_seconds", "intervalSeconds", default=MIN_INTERVAL_SECONDS)
        )
    else:
        cron = validate_cron(str(pick(raw, "cron", default="") or ""), tz)

    return {
        "enabled": enabled,
        "schedule_type": schedule_type,
        "interval_seconds": interval_seconds,
        "cron": cron,
        "timezone_name": timezone_name,
    }


def compute_next_run_at(
    form_data: dict,
    *,
    from_dt: Optional[datetime] = None,
) -> Optional[datetime]:
    """
    Next fire time in UTC. Returns None when the schedule is disabled
    or incomplete.
    """
    if not isinstance(form_data, dict) or not truthy(form_data.get("enabled")):
        return None

    schedule_type = str(form_data.get("schedule_type") or "").strip().lower()
    tz = resolve_tz(str(form_data.get("timezone_name") or DEFAULT_TIMEZONE))
    base = from_dt or timezone.now()
    if timezone.is_naive(base):
        base = timezone.make_aware(base, dt_timezone.utc)
    local_base = base.astimezone(tz)

    if schedule_type == "interval":
        seconds = parse_interval_seconds(form_data.get("interval_seconds") or MIN_INTERVAL_SECONDS)
        return (base + timedelta(seconds=seconds)).astimezone(dt_timezone.utc)

    if schedule_type == "cron":
        expr = validate_cron(str(form_data.get("cron") or ""), tz)
        itr = croniter(expr, local_base)
        nxt = itr.get_next(datetime)
        if nxt.tzinfo is None:
            nxt = nxt.replace(tzinfo=tz)
        return nxt.astimezone(dt_timezone.utc)

    return None


def isoformat_utc(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    if timezone.is_naive(dt):
        dt = timezone.make_aware(dt, dt_timezone.utc)
    return dt.astimezone(dt_timezone.utc).isoformat().replace("+00:00", "Z")


def parse_iso_datetime(raw) -> Optional[datetime]:
    if not raw:
        return None
    if isinstance(raw, datetime):
        dt = raw
    else:
        text = str(raw).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    if timezone.is_naive(dt):
        dt = timezone.make_aware(dt, dt_timezone.utc)
    return dt.astimezone(dt_timezone.utc)
