"""
AI workflow assistant.

Two things live together in this package because they're two halves of the
same feature: the hidden per-workflow NodeItem that persists the last
prompt/result across page refreshes (node_item.py, service.py — cheap to
import, so loaded eagerly below), and the Gemini-powered graph-generation
engine (assistant.py, connection_rules.py, node_field_schema.py — pulls in
pandas/wagtail/Django models, so its exports are loaded lazily via
__getattr__ below, only when actually used).
"""
from node_editor.ai_assistant.service import (
    ai_assistant_noop,
    clear_workflow_ai_assistant,
    get_workflow_ai_assistant_state,
    persist_ai_assistant_run,
)

__all__ = [
    "ai_assistant_noop",
    "clear_workflow_ai_assistant",
    "get_workflow_ai_assistant_state",
    "persist_ai_assistant_run",
    "AssistantGeminiError",
    "AssistantValidationError",
    "CANVAS_HEIGHT",
    "CANVAS_PADDING",
    "CANVAS_WIDTH",
    "NODE_ESTIMATE_HEIGHT",
    "NODE_ESTIMATE_WIDTH",
    "run_assistant",
]

_LAZY_ASSISTANT_EXPORTS = {
    "AssistantGeminiError",
    "AssistantValidationError",
    "CANVAS_HEIGHT",
    "CANVAS_PADDING",
    "CANVAS_WIDTH",
    "NODE_ESTIMATE_HEIGHT",
    "NODE_ESTIMATE_WIDTH",
    "_fit_positions_to_canvas",
    "_parse_position_pixels",
    "_position_style",
    "run_assistant",
}


def __getattr__(name: str):
    if name in _LAZY_ASSISTANT_EXPORTS:
        from node_editor.ai_assistant import assistant

        return getattr(assistant, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
