"""A workflow's conversation as the history panel shows it.

When a turn is saved, ``question_metadata`` and ``answer_metadata`` stamp its
two messages (``response_metadata``, which is never sent to the model) with
the time, the files used and what the reply did. ``read_history`` turns a
thread's messages back into one entry per turn. Turns saved before these
details existed still show, just without them.
"""
from datetime import datetime, timezone

from ..schemas import BuildResult, WorkflowSnapshot
from .checkpointer import open_checkpointer, thread_id_for

META_KEY = "ruzivoflow"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def question_metadata(files=()) -> dict:
    return {META_KEY: {"at": _now(), "files": _file_titles(files)}}


def _file_titles(files) -> list[str]:
    """The names users see in Documents (``describe_file`` gives the stored file name)."""
    if not files:
        return []
    from wagtail.documents.models import Document

    # A table a node loaded (read_sql, get_api) has no file_id: its title is the node's name.
    ids = [f["file_id"] for f in files if "file_id" in f]
    titles = dict(Document.objects.filter(pk__in=ids).values_list("pk", "title"))
    return [titles.get(f.get("file_id")) or f.get("title") or "A file" for f in files]


def answer_metadata(kind: str, result: BuildResult | None = None, workflow: WorkflowSnapshot | None = None) -> dict:
    meta = {"at": _now(), "kind": kind}
    if result is not None:
        meta.update(status=result.status, warning=result.warning, edits=summarize_edits(result, workflow))
    return {META_KEY: meta}


def summarize_edits(result: BuildResult, workflow: WorkflowSnapshot | None) -> list[dict]:
    """The edits in plain terms: node types and names, never ids or settings."""
    if result.change is None:
        return []
    nodes = {}
    for snapshot in (workflow, result.graph):
        for node in snapshot.nodes if snapshot else ():
            nodes[node.id] = {"type": node.type, "name": node.name}

    def describe(node_id, node_type=None):
        return nodes.get(node_id) or {"type": node_type or "", "name": node_type or ""}

    summary = []
    for edit in result.change.edits:
        if edit.action == "create_node":
            summary.append({"action": edit.action, "node": describe(edit.ref, edit.node_type)})
        elif edit.action in ("update_node", "delete_node"):
            summary.append({"action": edit.action, "node": describe(edit.node_id)})
        else:  # connect_nodes / disconnect_nodes
            summary.append({"action": edit.action, "source": describe(edit.source), "target": describe(edit.target)})
    return summary


def turns_from_messages(messages) -> list[dict]:
    """Pair each user message with the reply after it, oldest first."""
    turns, question = [], None
    for message in messages:
        meta = (message.response_metadata or {}).get(META_KEY, {})
        if message.type == "human":
            question = {"question": message.text, "asked_at": meta.get("at"), "files": meta.get("files", [])}
        elif message.type == "ai" and question is not None:
            turns.append({
                **question,
                "answer": message.text,
                "answered_at": meta.get("at"),
                "kind": meta.get("kind"),
                "status": meta.get("status"),
                "warning": meta.get("warning"),
                "edits": meta.get("edits", []),
            })
            question = None
    return turns


def read_history(workflow_id) -> list[dict]:
    """Every turn of a workflow's conversation, oldest first; [] when there is none."""
    with open_checkpointer() as checkpointer:
        checkpoint = checkpointer.get_tuple({"configurable": {"thread_id": thread_id_for(workflow_id)}})
    if checkpoint is None:
        return []
    return turns_from_messages(checkpoint.checkpoint["channel_values"].get("messages", []))
