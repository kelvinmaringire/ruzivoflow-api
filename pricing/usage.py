"""Aggregation helpers for GET /api/pricing/usage/ (the dashboard Usage page)."""
from __future__ import annotations

from datetime import timedelta

from django.db.models import Sum
from django.db.models.functions import TruncDate
from django.utils import timezone

from .models import UsageRecord


def _usage_period_start(user):
    subscription = getattr(user, "subscription", None)
    if subscription is not None and subscription.current_period_start:
        return subscription.current_period_start
    return timezone.now() - timedelta(days=30)


def usage_summary_payload(user) -> dict:
    # Lazy import: node_editor already imports from pricing (entitlements.py),
    # so importing it back at module load time here would create a cycle.
    from node_editor.models import Workflow, WorkflowRun

    period_start = _usage_period_start(user)
    period_qs = UsageRecord.objects.filter(user=user, created_at__gte=period_start)

    totals = period_qs.aggregate(
        prompt_tokens=Sum("prompt_tokens"),
        completion_tokens=Sum("completion_tokens"),
        total_tokens=Sum("total_tokens"),
    )
    daily = list(
        period_qs.annotate(date=TruncDate("created_at"))
        .values("date")
        .annotate(total_tokens=Sum("total_tokens"))
        .order_by("date")
    )

    return {
        "period_start": period_start,
        "tokens": {
            "prompt": totals["prompt_tokens"] or 0,
            "completion": totals["completion_tokens"] or 0,
            "total": totals["total_tokens"] or 0,
        },
        "daily": [
            {"date": row["date"], "total_tokens": row["total_tokens"] or 0}
            for row in daily
        ],
        "workflows_count": Workflow.objects.filter(user=user).count(),
        "workflow_runs_count": WorkflowRun.objects.filter(workflow__user=user).count(),
    }
