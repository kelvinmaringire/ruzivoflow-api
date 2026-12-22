"""Public entry point of the AI assistant.

The rest of the backend calls ``run_assistant`` and nothing else in this
package, so RAG, tools and LangGraph can be added behind it without changing
the callers.

* A message with files goes to the build chains (chains/build_workflow.py) and
  comes back with nodes for the canvas. The files are the attached ones plus
  the ones the workflow's read nodes already load, so a canvas with data needs
  no attachment.
* A message without any file gets a plain chat reply.

Both run as one LangGraph graph (graphs/). With a workflow the graph keeps
the conversation in that workflow's memory thread, so the chat model sees the
earlier turns; deleting the workflow deletes the thread.
"""
import logging

from google.genai.errors import APIError
from langchain_core.exceptions import ModelRateLimitError
from wagtail.documents.models import Document

from node_editor.models import Workflow
from node_editor.run_workflow.graph import build_graph_payload
from node_editor.save_code.constants import SKIP_TYPES

from .chains.file_context import READERS, describe_file
from .graphs import AssistantContext, build_graph, open_checkpointer, thread_id_for
from .llm import LLMNotConfiguredError
from .observability.monitoring import observe_request
from .observability.models import AssistantRun
from .observability.tracing import run_config
from .schemas import WorkflowSnapshot

logger = logging.getLogger(__name__)

# Source nodes that read a document; their formData holds its file_id.
FILE_SOURCE_TYPES = {node_type for node_type, _ in READERS.values()}
# Attached and canvas files together, so a big canvas cannot blow up the prompt.
MAX_FILES = 5


class AssistantError(Exception):
    """The assistant could not produce an answer."""


class AssistantUnavailableError(AssistantError):
    """The assistant is not configured, or the provider is busy."""


class AssistantInputError(AssistantError):
    """The request names a file or workflow the user cannot use."""


def run_assistant(message: str, *, user=None, file_ids=(), workflow_id=None) -> dict:
    """Answer one user message. Raises ``AssistantError`` on any failure.

    Returns ``{"answer": str, "run_id": str}``, plus ``"result"`` (a
    ``BuildResult`` as a dict) when there are files: the ``file_ids`` given, or
    those the workflow's read nodes load. ``run_id`` is the LangSmith trace id
    and the key for feedback.

    With a ``workflow_id`` the user owns, the conversation is remembered in
    that workflow's thread; otherwise the message stands alone.
    """
    workflow, workflow_error = None, None
    if workflow_id is not None:
        try:
            workflow = _load_workflow(workflow_id, user)
        except AssistantInputError as exc:
            workflow_error = exc  # raised below, so the run records it; chat does not need the workflow
    canvas_ids = _canvas_file_ids(workflow)
    kind = "build" if file_ids or canvas_ids else "chat"
    inputs = {
        "message": message, "file_ids": list(file_ids), "canvas_file_ids": canvas_ids, "workflow_id": workflow_id,
    }
    metadata = {"workflow_id": workflow_id, "file_count": len(file_ids), "canvas_file_count": len(canvas_ids)}
    with observe_request(kind, user=user, inputs=inputs, metadata=metadata, status_for=_status_for) as obs:
        if workflow_error and file_ids:
            raise workflow_error
        reply = _answer(message, user, file_ids, canvas_ids, workflow, workflow_id)
        obs.finish(outputs=reply)
    return {**reply, "run_id": str(obs.run_id)}


def _answer(message, user, file_ids, canvas_ids, workflow, workflow_id) -> dict:
    """Load the inputs (errors here are the user's), then run the graph."""
    snapshot = workflow or WorkflowSnapshot()
    files = []
    mode = "build" if file_ids or canvas_ids else "chat"
    if mode == "build":
        files = _load_files(file_ids, user, snapshot)
        files += _load_canvas_files(canvas_ids, user, snapshot, skip=file_ids, room=MAX_FILES - len(files))
    context = AssistantContext(message=message, mode=mode, files=files, workflow=snapshot)
    # Memory only for a workflow the user owns: _load_workflow checked that.
    thread_id = thread_id_for(workflow_id) if workflow is not None else None
    state = _call_model(lambda: _run_graph(context, thread_id))
    reply = {"answer": state["answer"]}
    if state.get("result") is not None:
        reply["result"] = state["result"]
    return reply


def _run_graph(context: AssistantContext, thread_id: str | None) -> dict:
    """One turn of the graph; with ``thread_id`` it reads and extends that thread's memory."""
    config = run_config("assistant_graph")
    update = {"messages": []}  # the nodes add this turn's messages once the reply exists
    if thread_id is None:
        return build_graph().invoke(update, config=config, context=context)
    with open_checkpointer() as checkpointer:
        config["configurable"] = {"thread_id": thread_id}
        return build_graph(checkpointer).invoke(update, config=config, context=context)


def _status_for(exc) -> str:
    if isinstance(exc, AssistantInputError):
        return AssistantRun.Status.INPUT_ERROR
    if isinstance(exc, AssistantUnavailableError):
        return AssistantRun.Status.UNAVAILABLE
    return AssistantRun.Status.ERROR


def _call_model(call):
    """Run ``call`` and turn any failure into an ``AssistantError``."""
    try:
        return call()
    except LLMNotConfiguredError as exc:
        logger.error("AI assistant is not configured: %s", exc)
        raise AssistantUnavailableError("The AI assistant is not configured.") from exc
    except Exception as exc:
        logger.exception("AI assistant model call failed")
        overloaded = isinstance(exc, APIError) and exc.code in (429, 503)
        if overloaded or isinstance(exc, ModelRateLimitError):
            raise AssistantUnavailableError("The AI assistant is busy. Try again in a minute.") from exc
        raise AssistantError("The AI assistant could not answer.") from exc


def _load_workflow(workflow_id, user) -> WorkflowSnapshot:
    """The user's workflow as the model sees it."""
    workflow = Workflow.objects.filter(pk=workflow_id, user=user).first()
    if workflow is None:
        raise AssistantInputError("Workflow not found.")
    graph = build_graph_payload(workflow)
    hidden = {node["id"] for node in graph["nodes"] if node["type"] in SKIP_TYPES}
    return WorkflowSnapshot.model_validate({
        "nodes": [node for node in graph["nodes"] if node["id"] not in hidden],
        "edges": [
            edge for edge in graph["edges"]
            if edge["source"] not in hidden and edge["target"] not in hidden
        ],
    })


def _load_files(file_ids, user, workflow: WorkflowSnapshot) -> list[dict]:
    """Each file's columns, and the node that already reads it, if any."""
    files = []
    for file_id in file_ids:
        try:
            file = describe_file(file_id, user)
        except Document.DoesNotExist as exc:
            raise AssistantInputError(f"File {file_id} not found.") from exc
        except ValueError as exc:
            raise AssistantInputError(str(exc)) from exc
        file["node_id"] = next(
            # formData may hold the id as a string
            (node.id for node in workflow.nodes if str(node.settings.get("file_id")) == str(file_id)), None
        )
        files.append(file)
    return files


def _canvas_file_ids(workflow: WorkflowSnapshot | None) -> list[int]:
    """Ids of the files the workflow's read nodes load, in canvas order, without repeats."""
    ids = []
    for node in workflow.nodes if workflow else ():
        if node.type not in FILE_SOURCE_TYPES:
            continue
        try:
            file_id = int(node.settings.get("file_id"))  # formData may hold it as a string
        except (TypeError, ValueError):
            continue  # a read node with no file picked yet
        if file_id not in ids:
            ids.append(file_id)
    return ids


def _load_canvas_files(canvas_ids, user, workflow: WorkflowSnapshot, *, skip, room) -> list[dict]:
    """Like ``_load_files`` for the canvas's files, minus attached ones (``skip``), at most ``room``.

    The user did not pick these in the prompt, so a file that was deleted or
    can no longer be read is left out instead of failing the request.
    """
    skip = {int(file_id) for file_id in skip}
    files = []
    for file_id in canvas_ids:
        if len(files) >= room:
            break
        if file_id in skip:
            continue
        try:
            files += _load_files([file_id], user, workflow)
        except AssistantInputError as exc:
            logger.info("Skipping canvas file %s for the AI assistant: %s", file_id, exc)
    return files
