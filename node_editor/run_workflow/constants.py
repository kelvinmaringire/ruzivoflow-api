"""
Constants for automated workflow execution.
"""
from __future__ import annotations

# Meta / toolbar nodes skipped during automated graph runs — not data-pipeline
# steps at all (save_code/scheduler are workflow-level actions), unlike
# feature_rank which is a normal ML pipeline step (Evaluation -> Feature Rank)
# and must run like any other node.
SKIP_EXECUTION_IDS = frozenset({
    "save_code", "saveCode",
    "scheduler", "Scheduler",
    "cross_validation", "cross_validate",
})

CONDITION_ROUTER_IDS = frozenset({
    "condition_router", "conditional", "if_else", "branch",
})

# Nodes deferred to the end of the execution order (see graph._defer_trailing_nodes).
# Report reads every other node's finished response_data — including chart
# figures, and charts are leaves that a topological sort places alongside it,
# not before it. Safe to defer because these are graph sinks: nothing consumes
# their output, so no other node's ordering depends on them.
RUN_LAST_IDS = frozenset({"report"})
