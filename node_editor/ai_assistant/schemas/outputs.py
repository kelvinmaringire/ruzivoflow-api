"""Structured outputs requested from the model with ``with_structured_output``.

``reason`` comes first so the model explains itself before it decides.
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RouteDecision(BaseModel):
    """Decide how to handle the user's message."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(description="One short sentence explaining the choice.")
    route: Literal["workflow", "clarify", "unsupported"] = Field(
        description=(
            "workflow: build or change nodes. clarify: ask the user one question first. "
            "unsupported: no node can do it."
        )
    )
    node_types: list[str] = Field(
        default_factory=list, description="workflow only: ids of the node types needed, in order of use."
    )
    reply: str | None = Field(
        default=None, description="clarify: the question. unsupported: one sentence on what cannot be done."
    )


class GradeResult(BaseModel):
    """Judge whether a result does what the user asked, using only what was provided."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(description="One short sentence; when it fails, name the problem to fix.")
    passed: bool = Field(description="True when the result is correct and complete.")
