"""
AI workflow assistant — Gemini-powered graph generation and help.

Imports are lazy so submodules can be loaded without pulling Django until needed.
"""

__all__ = [
    'AssistantGeminiError',
    'AssistantValidationError',
    'CANVAS_HEIGHT',
    'CANVAS_PADDING',
    'CANVAS_WIDTH',
    'NODE_ESTIMATE_HEIGHT',
    'NODE_ESTIMATE_WIDTH',
    '_fit_positions_to_canvas',
    '_parse_position_pixels',
    '_position_style',
    'run_assistant',
]

_EXPORTS = {
    'AssistantGeminiError',
    'AssistantValidationError',
    'CANVAS_HEIGHT',
    'CANVAS_PADDING',
    'CANVAS_WIDTH',
    'NODE_ESTIMATE_HEIGHT',
    'NODE_ESTIMATE_WIDTH',
    '_fit_positions_to_canvas',
    '_parse_position_pixels',
    '_position_style',
    'run_assistant',
}


def __getattr__(name: str):
    if name in _EXPORTS:
        import node_editor.utils.miscellaneous.ai_assistant.assistant as assistant

        return getattr(assistant, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
