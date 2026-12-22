"""The graph's steps. Each wraps logic that already existed before LangGraph.

* ``route``       chat or build, as ``service.py`` decided (no model call)
* ``chat_node``   one chat model call, with the recent conversation
* ``build_node``  the build chains (chains/build_workflow.py), unchanged

A node appends the user's message and the reply together, and only once the
reply exists, so a failed model call leaves no unanswered message in memory.
"""
import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, trim_messages
from langgraph.runtime import Runtime

from ..chains.build_workflow import build_workflow
from ..llm import get_llm
from ..observability.tracing import run_config
from .context import AssistantContext, Mode
from .history import answer_metadata, question_metadata
from .state import AssistantState

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are the Ruzivoflow assistant. Ruzivoflow is a visual editor where users build "
    "data workflows by connecting nodes. Answer clearly and concisely in Markdown. "
    "If you are not sure how a Ruzivoflow feature works, say so instead of guessing."
)

# Earlier messages sent to the chat model. All of them stay in memory; only the
# prompt is trimmed, so a long thread cannot overflow the context window.
MAX_HISTORY_MESSAGES = 20


class EmptyReplyError(Exception):
    """The model returned no text."""


def route(state: AssistantState, runtime: Runtime[AssistantContext]) -> Mode:
    return runtime.context.mode


def recent_history(messages) -> list:
    """The last ``MAX_HISTORY_MESSAGES`` messages, starting on a user message."""
    if not messages:
        return []
    return trim_messages(
        messages, max_tokens=MAX_HISTORY_MESSAGES, token_counter=len, strategy="last", start_on="human",
    )


def chat_node(state: AssistantState, runtime: Runtime[AssistantContext]) -> dict:
    # response_metadata is ours (history.py); chat models do not send it to the provider.
    question = HumanMessage(runtime.context.message, response_metadata=question_metadata())
    prompt = [SystemMessage(SYSTEM_PROMPT), *recent_history(state.get("messages")), question]
    reply = get_llm("chat").invoke(prompt, config=run_config("chat_reply"))
    answer = reply.text.strip()
    if not answer:
        logger.error("AI assistant model returned no text: %s", reply.response_metadata)
        raise EmptyReplyError("The model returned no text.")
    return {
        "messages": [question, AIMessage(answer, response_metadata=answer_metadata("chat"))],
        "answer": answer,
        "result": None,
    }


def build_node(state: AssistantState, runtime: Runtime[AssistantContext]) -> dict:
    context = runtime.context
    result = build_workflow(context.message, context.files, context.workflow)
    return {
        "messages": [
            HumanMessage(context.message, response_metadata=question_metadata(context.files)),
            AIMessage(result.message, response_metadata=answer_metadata("build", result, context.workflow)),
        ],
        "answer": result.message,
        "result": result.model_dump(mode="json"),
    }
