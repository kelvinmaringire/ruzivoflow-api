"""Plan entitlement helpers for feature gating."""
from __future__ import annotations

from typing import Optional

from django.contrib.auth.models import AbstractBaseUser
from rest_framework.exceptions import PermissionDenied

from .models import Plan, STARTER_DISABLED_NODE_HTML_IDS

# Aliases that may appear as NodeItem.original_id
_HTML_ID_ALIASES = {
    "saveCode": "save_code",
    "REST_API": "rest_api",
    "Scheduler": "scheduler",
    "SendMail": "send_mail",
}


def normalize_node_html_id(html_id: Optional[str]) -> str:
    raw = (html_id or "").strip()
    return _HTML_ID_ALIASES.get(raw, raw)


def get_default_plan() -> Optional[Plan]:
    plan = Plan.objects.filter(is_default=True).first()
    if plan is not None:
        return plan
    return Plan.objects.filter(slug="starter").first()


def get_user_plan(user) -> Optional[Plan]:
    if user is None or not getattr(user, "is_authenticated", False):
        return get_default_plan()
    profile = getattr(user, "profile", None)
    if profile is not None and profile.plan_id:
        return profile.plan
    return get_default_plan()


def plan_disabled_html_ids(plan: Optional[Plan]) -> list:
    if plan is None:
        return list(STARTER_DISABLED_NODE_HTML_IDS)
    ids = plan.disabled_node_html_ids or []
    if not isinstance(ids, list):
        return list(STARTER_DISABLED_NODE_HTML_IDS)
    return [normalize_node_html_id(x) for x in ids if x]


def node_disabled_for_user(user, html_id: Optional[str]) -> bool:
    normalized = normalize_node_html_id(html_id)
    if not normalized:
        return False
    plan = get_user_plan(user)
    return normalized in plan_disabled_html_ids(plan)


def ai_assistant_disabled_for_user(user) -> bool:
    plan = get_user_plan(user)
    if plan is None:
        return True
    return not bool(plan.ai_assistant_enabled)


def can_create_workflow(user) -> bool:
    plan = get_user_plan(user)
    if plan is None or plan.max_workflows is None:
        return True
    if user is None or not getattr(user, "is_authenticated", False):
        return False
    from node_editor.models import Workflow

    count = Workflow.objects.filter(user=user).count()
    return count < plan.max_workflows


def assert_can_create_workflow(user) -> None:
    if can_create_workflow(user):
        return
    plan = get_user_plan(user)
    limit = plan.max_workflows if plan else None
    raise PermissionDenied(
        f"Your plan allows up to {limit} workflows. Upgrade to Pro for unlimited workflows."
    )


def assert_node_allowed(user, html_id: Optional[str]) -> None:
    if not node_disabled_for_user(user, html_id):
        return
    raise PermissionDenied(
        f"The '{normalize_node_html_id(html_id)}' node is not available on your plan. "
        "Upgrade to Pro to unlock it."
    )


def assert_ai_assistant_allowed(user) -> None:
    if not ai_assistant_disabled_for_user(user):
        return
    raise PermissionDenied(
        "The AI assistant is not available on your plan. Upgrade to Pro to unlock it."
    )


def me_payload(user: AbstractBaseUser) -> dict:
    plan = get_user_plan(user)
    disabled_ids = plan_disabled_html_ids(plan)
    return {
        "plan": {
            "slug": plan.slug if plan else "starter",
            "name": plan.name if plan else "Starter",
            "max_workflows": plan.max_workflows if plan else 5,
            "ai_assistant_enabled": bool(plan.ai_assistant_enabled) if plan else False,
            "disabled_node_html_ids": disabled_ids,
        },
        "workflowAiPrompt": {
            "disabled": ai_assistant_disabled_for_user(user),
        },
        "workflowSaveCode": {
            "disabled": node_disabled_for_user(user, "save_code"),
        },
        "workflowScheduler": {
            "disabled": node_disabled_for_user(user, "scheduler"),
        },
        "max_workflows": plan.max_workflows if plan else 5,
        "disabled_node_html_ids": disabled_ids,
    }
