"""
Hidden per-workflow scheduler NodeItem (toolbar schedule persistence).
"""
from __future__ import annotations

from typing import Optional

SCHEDULER_ORIGINAL_IDS = ("scheduler", "Scheduler")


def find_workflow_scheduler_node(workflow) -> Optional["NodeItem"]:
    from node_editor.models import NodeItem

    return (
        NodeItem.objects.filter(
            workflow=workflow,
            original_id__in=SCHEDULER_ORIGINAL_IDS,
        )
        .order_by("id")
        .first()
    )


def get_or_create_workflow_scheduler_node(workflow):
    """
    Return the single hidden scheduler NodeItem for this workflow.
    Creates one if missing (off-canvas; excluded from runs).
    """
    from node_editor.models import NodeItem
    from node_editor.utils.node_templates import resolve_node_template

    existing = find_workflow_scheduler_node(workflow)
    if existing is not None:
        return existing

    template = resolve_node_template("scheduler")
    if template is None:
        raise ValueError(
            "Scheduler node template is missing. "
            "Create a Wagtail Node with html_id='scheduler'."
        )

    html_id = f"sch_wf_{workflow.id}"
    if NodeItem.objects.filter(html_id=html_id).exists():
        html_id = f"sch_wf_{workflow.id}_{NodeItem.objects.count()}"
        html_id = html_id[:30]

    return NodeItem.objects.create(
        workflow=workflow,
        node=template,
        original_name=(template.name or "Scheduler")[:20],
        original_id=(template.html_id or "scheduler")[:20],
        name="Scheduler"[:20],
        html_id=html_id,
        icon=template.icon,
        type=template.type or "miscellaneous",
        style_object={"left": "-9999px", "top": "0px"},
        formData={},
        response_data=None,
    )


def persist_scheduler_node_state(node_item, *, form_data: dict, response_data: dict) -> None:
    """Write schedule prefs + status onto the hidden scheduler NodeItem."""
    stored_form = dict(form_data or {})
    stored_form["node_item_id"] = node_item.id
    node_item.formData = stored_form
    node_item.response_data = response_data
    node_item.save(update_fields=["formData", "response_data", "updated"])


def clear_scheduler_node_state(node_item) -> None:
    """Clear schedule config and status; keep the NodeItem row for reuse."""
    node_item.formData = {}
    node_item.response_data = None
    node_item.save(update_fields=["formData", "response_data", "updated"])
