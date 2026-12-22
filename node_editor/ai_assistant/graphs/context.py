"""Data for one request, passed with ``graph.invoke(..., context=...)``.

LangGraph never saves the runtime context in a checkpoint, so file samples and
the canvas stay out of the database.
"""
from dataclasses import dataclass, field
from typing import Literal

from ..schemas import WorkflowSnapshot

Mode = Literal["chat", "build"]


@dataclass(frozen=True)
class AssistantContext:
    message: str
    """The user's message."""

    mode: Mode = "chat"
    """``build`` when there are files (attached or read on the canvas), else ``chat``."""

    files: list[dict] = field(default_factory=list)
    """From ``describe_file``; used by the build node."""

    workflow: WorkflowSnapshot = field(default_factory=WorkflowSnapshot)
    """The canvas the build node edits."""
