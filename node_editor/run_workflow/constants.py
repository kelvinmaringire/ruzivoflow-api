"""
Constants for automated workflow execution.
"""
from __future__ import annotations

# Meta / analysis nodes skipped during automated graph runs.
SKIP_EXECUTION_IDS = frozenset({
    "save_code", "saveCode",
    "scheduler", "Scheduler",
    "feature_rank", "feature_importance",
    "cross_validation", "cross_validate",
})

CONDITION_ROUTER_IDS = frozenset({
    "condition_router", "conditional", "if_else", "branch",
})
