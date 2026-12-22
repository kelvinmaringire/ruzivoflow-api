"""What the assistant graph keeps between steps, and between turns of a thread.

With a checkpointer, every field here is saved per thread (one thread per
workflow), so keep it small: the conversation and the last reply. Data used
for one request only (files, the canvas) goes in ``AssistantContext`` instead.
"""
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AssistantState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    """The conversation so far. Nodes append the user's message and the reply together."""

    answer: str
    """The reply to the latest message (Markdown)."""

    result: dict[str, Any] | None
    """A ``BuildResult`` as a dict when the latest message built nodes, otherwise None."""
