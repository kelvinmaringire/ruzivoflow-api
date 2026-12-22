"""Observability for the AI assistant: LangSmith tracing, cost, feedback, monitoring.

See PLAN.md in this folder. Callers use:

* ``observe_request`` (monitoring.py): wrap one request: trace + tokens + row + log.
* ``run_config`` (tracing.py): name a step inside the trace.
* ``record_feedback`` (feedback.py): thumbs up / down on a run.
* ``usage_summary`` / ``check_connection`` (monitoring.py).

Submodules are imported lazily by callers, because ``models.py`` needs Django.
"""
