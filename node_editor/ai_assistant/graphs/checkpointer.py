"""Short-term memory: LangGraph's PostgresSaver, one thread per workflow.

The checkpoints live in the Django database (tables created by migration
``node_editor.0016_langgraph_checkpoints``), on a psycopg 3 connection of its
own. Each request opens one connection and closes it afterwards: a model call
takes seconds, so the connection costs nothing noticeable, and there is no pool
to leak across worker processes or to keep a test database open.

    with open_checkpointer() as checkpointer:
        graph = build_graph(checkpointer)
        graph.invoke(..., config={"configurable": {"thread_id": thread_id_for(workflow_id)}})

Deleting a workflow deletes its thread (``delete_workflow_memory``, called
from a ``post_delete`` receiver in ``node_editor/models.py``).
"""
import logging
from contextlib import contextmanager

from django.db import connections
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.conninfo import make_conninfo

logger = logging.getLogger(__name__)


def thread_id_for(workflow_id) -> str:
    """The memory thread of one workflow."""
    return f"workflow:{workflow_id}"


def conninfo(settings_dict=None) -> str:
    """A libpq connection string for a Django database (``default`` unless given)."""
    db = settings_dict or connections["default"].settings_dict
    params = {
        "dbname": db.get("NAME"),
        "user": db.get("USER"),
        "password": db.get("PASSWORD"),
        "host": db.get("HOST"),
        "port": db.get("PORT"),
    }
    return make_conninfo(**{key: str(value) for key, value in params.items() if value not in (None, "")})


@contextmanager
def open_checkpointer(settings_dict=None):
    """Yield a ``PostgresSaver`` on its own connection, closed on exit."""
    with PostgresSaver.from_conn_string(conninfo(settings_dict)) as checkpointer:
        yield checkpointer


def setup_checkpointer(settings_dict=None) -> None:
    """Create or migrate the checkpoint tables. Safe to run again."""
    with open_checkpointer(settings_dict) as checkpointer:
        checkpointer.setup()


def delete_workflow_memory(workflow_id) -> None:
    """Forget the conversation of a workflow. Never raises: the workflow is already gone."""
    try:
        with open_checkpointer() as checkpointer:
            checkpointer.delete_thread(thread_id_for(workflow_id))
    except Exception:
        logger.exception("Could not delete the AI assistant memory of workflow %s", workflow_id)
