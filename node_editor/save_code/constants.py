"""
Save Code package constants.
"""
from __future__ import annotations

CODE_PY_SUFFIX = "_code_py"
CODE_NB_SUFFIX = "_code_notebook"
CODE_REQ_SUFFIX = "_code_requirements"

SKIP_TYPES = frozenset({
    "save_code", "saveCode", "scheduler", "Scheduler",
    # Hidden system NodeItem for the chat AI Assistant feature (see
    # views.py's workflow ai_assistant endpoints) — every workflow has one
    # regardless of what the user actually placed on the canvas, so it must
    # never count toward the graph's Nodes/Execution steps or appear in
    # generated code; it isn't a data node at all.
    "ai_assistant", "aiAssistant",
})

TYPE_ALIASES = {
    "api": "get_api",
    "join": "merge",
    "join_merge": "merge",
    "REST_API": "rest_api",
    "saveCode": "save_code",
    "conditional": "condition_router",
    "if_else": "condition_router",
    "branch": "condition_router",
    "feature_selection": "feature_select",
    "Preprocess": "preprocess",
    "preprocessing": "preprocess",
    "evaluate": "evaluation",
    "feature_importance": "feature_rank",
    "cluster": "clustering",
}

SECRET_KEYS = frozenset({
    "token", "password", "secret", "api_key", "apiKey", "authorization",
    "access_token", "accessToken", "client_secret", "clientSecret",
})


def normalize_type(raw: str) -> str:
    raw = str(raw or "")
    return TYPE_ALIASES.get(raw, raw)
