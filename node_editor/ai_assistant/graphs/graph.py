"""The assistant as a LangGraph state machine.

    START -> route -> chat_node  -> END
                   -> build_node -> END

Compiled with a checkpointer (a workflow's thread, see checkpointer.py) the
conversation carries across requests; without one each request stands alone.
"""
from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from .context import AssistantContext
from .nodes import build_node, chat_node, route
from .state import AssistantState


@lru_cache
def _builder() -> StateGraph:
    builder = StateGraph(AssistantState, context_schema=AssistantContext)
    builder.add_node("chat", chat_node)
    builder.add_node("build", build_node)
    builder.add_conditional_edges(START, route, {"chat": "chat", "build": "build"})
    builder.add_edge("chat", END)
    builder.add_edge("build", END)
    return builder


def build_graph(checkpointer=None):
    """The compiled graph; pass a checkpointer for memory, or None for a stateless run."""
    return _builder().compile(checkpointer=checkpointer, name="ai_assistant")
