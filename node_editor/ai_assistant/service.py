"""
Workflow AI assistant persistence — GET / POST / DELETE payload helpers.

Wraps the Gemini-powered assistant (node_editor.utils.miscellaneous.ai_assistant)
with a hidden per-workflow NodeItem, the same way Save Code and Scheduler persist
their state, so the last prompt/attached file/result survives a page refresh.
"""
from __future__ import annotations

from typing import Any, Dict, Optional


def _empty_payload(*, node_item_id: Optional[int] = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"status": "empty", "prompt": "", "file_id": None}
    if node_item_id is not None:
        payload["node_item_id"] = node_item_id
    return payload


def get_workflow_ai_assistant_state(workflow) -> Dict[str, Any]:
    """GET payload: last saved prompt/file_id + last result, or empty."""
    from node_editor.ai_assistant.node_item import find_workflow_ai_assistant_node

    node_item = find_workflow_ai_assistant_node(workflow)
    if node_item is None:
        return _empty_payload()

    form_data: Dict[str, Any] = {}
    if isinstance(node_item.formData, dict) and node_item.formData:
        form_data = {
            k: v for k, v in dict(node_item.formData).items() if k != "node_item_id"
        }

    if not form_data.get("prompt"):
        return _empty_payload(node_item_id=node_item.id)

    last_result = (
        dict(node_item.response_data) if isinstance(node_item.response_data, dict) else None
    )

    return {
        "status": "saved",
        "prompt": form_data.get("prompt") or "",
        "file_id": form_data.get("file_id"),
        "node_item_id": node_item.id,
        "last_result": last_result,
    }


def persist_ai_assistant_run(
    workflow,
    *,
    prompt: str,
    file_id: Optional[int],
    result: Dict[str, Any],
) -> int:
    """
    POST: create the hidden node if needed and persist the prompt + primary
    attached file_id + a summary of the last result. Returns the node_item_id.
    """
    from node_editor.ai_assistant.node_item import (
        get_or_create_workflow_ai_assistant_node,
        persist_ai_assistant_node_state,
    )

    prompt = (prompt or "").strip()
    if not prompt:
        raise ValueError("prompt is required.")

    node_item = get_or_create_workflow_ai_assistant_node(workflow)

    form_data = {"prompt": prompt, "file_id": file_id}
    response_data = {
        "message": result.get("message") or "",
        "summary": result.get("summary") or "",
        "document_ids": (result.get("request") or {}).get("document_ids") or [],
        "gemini": result.get("gemini") or {},
    }

    persist_ai_assistant_node_state(
        node_item,
        form_data=form_data,
        response_data=response_data,
    )
    return node_item.id


def clear_workflow_ai_assistant(workflow) -> Dict[str, Any]:
    """DELETE: clear stored prompt/file_id/result (keep the NodeItem row)."""
    from node_editor.ai_assistant.node_item import (
        clear_ai_assistant_node_state,
        find_workflow_ai_assistant_node,
    )

    node_item = find_workflow_ai_assistant_node(workflow)
    if node_item is not None:
        clear_ai_assistant_node_state(node_item)
        return _empty_payload(node_item_id=node_item.id)
    return _empty_payload()


def ai_assistant_noop(form_data: dict) -> Dict[str, Any]:
    """Dispatcher entry — ai_assistant nodes are not executed in graph runs."""
    return {
        "status": "skipped",
        "message": "AI Assistant is managed from the node library prompt, not run in the graph.",
        "form_data": form_data or {},
    }
