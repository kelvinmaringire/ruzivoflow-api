"""Arguments and results of every assistant tool.

Each action is its own flat model on purpose: the Gemini tool converter turns a
list of mixed edit types into a list of strings. The docstrings and field
descriptions are sent to the model, so write them for it.

These models check shape only. Whether a node type exists, its settings are
valid, or the user owns a file is checked by the tools themselves.
"""
import re
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

# Replaces credentials in anything shown to the model (see mask_secrets).
HIDDEN = "[hidden]"

_SECRET_KEYS = {"password", "bearertoken", "oauthtoken", "refreshtoken", "clientsecret"}
_KEY_VALUE_FIELDS = {"apikey", "headers", "queryparams"}  # secret is under "value"
_URL_CREDENTIALS = re.compile(r"(?<=://)[^/\s@]+@")


def mask_secrets(value: Any, *, _key_value: bool = False) -> Any:
    """Copy node settings with credentials replaced by ``HIDDEN``. Empty values stay empty."""
    if isinstance(value, dict):
        masked = {}
        for key, item in value.items():
            name = str(key).lower()
            if item and (
                name in _SECRET_KEYS
                or (_key_value and name == "value")
                or (name == "apikey" and not isinstance(item, dict))
            ):
                masked[key] = HIDDEN
            else:
                masked[key] = mask_secrets(item, _key_value=name in _KEY_VALUE_FIELDS)
        return masked
    if isinstance(value, list):
        return [mask_secrets(item, _key_value=_key_value) for item in value]
    if isinstance(value, str):
        return _URL_CREDENTIALS.sub(f"{HIDDEN}@", value)
    return value


def _contains_hidden(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_contains_hidden(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_hidden(item) for item in value)
    return isinstance(value, str) and HIDDEN in value


def _reject_hidden(settings: dict[str, Any]) -> dict[str, Any]:
    if _contains_hidden(settings):
        raise ValueError(f"Leave out settings whose value is {HIDDEN}; they keep their current value.")
    return settings


class Contract(BaseModel):
    """Base of the assistant's models: unknown fields are an error."""

    # Inputs can hold credentials, so keep them out of error messages and logs.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


DatabaseId = Annotated[int, Field(strict=True, gt=0)]
NodeId = Annotated[str, Field(min_length=1, max_length=64)]  # NodeItem.html_id
NodeSettings = Annotated[dict[str, Any], AfterValidator(_reject_hidden)]


# --- Arguments ---------------------------------------------------------------


class SearchDocsArgs(Contract):
    """Search the Ruzivoflow documentation."""

    query: str = Field(min_length=1, max_length=500, description="What to look up, in plain words.")
    k: int = Field(default=5, ge=1, le=20, description="How many sections to return.")


class GetNodeSchemaArgs(Contract):
    """Get a node type's inputs, outputs and settings. Call it before creating or updating a node."""

    node_type: str = Field(min_length=1, description="Node type id, e.g. read_csv.")


class GetWorkflowArgs(Contract):
    """Get the nodes and connections of the workflow that is open."""


class InspectFileArgs(Contract):
    """Get the column names and types of one of the user's files."""

    file_id: DatabaseId = Field(description="Document ID of the file.")


class CreateNodeArgs(Contract):
    """Propose adding a node to the workflow."""

    ref: str = Field(
        pattern=r"^new_\d+$",
        description="Temporary id for this node: new_1, new_2 and so on. Use it to connect the node.",
    )
    node_type: str = Field(min_length=1, description="Node type id, e.g. read_csv.")
    name: str | None = Field(
        default=None, min_length=1, max_length=20, description="Label on the canvas; omit for the default."
    )
    settings: NodeSettings = Field(
        default_factory=dict, description="Settings by name, as listed by the node type's schema."
    )


class UpdateNodeArgs(Contract):
    """Propose changing settings of a node."""

    node_id: NodeId = Field(description="Id of the node, or the ref of a node you are creating.")
    settings: NodeSettings = Field(min_length=1, description="Only the settings to change; the rest are kept.")


class DeleteNodeArgs(Contract):
    """Propose removing a node and its connections."""

    node_id: NodeId = Field(description="Id of the node to remove.")


class _ConnectionArgs(Contract):
    source: NodeId = Field(description="Id or ref of the node the data comes from.")
    target: NodeId = Field(description="Id or ref of the node the data goes to.")

    @model_validator(mode="after")
    def _different_nodes(self):
        if self.source == self.target:
            raise ValueError("A node cannot connect to itself.")
        return self


class ConnectNodesArgs(_ConnectionArgs):
    """Propose connecting one node's output to another node's input."""


class DisconnectNodesArgs(_ConnectionArgs):
    """Propose removing the connection between two nodes."""


# --- Results -----------------------------------------------------------------
# get_workflow returns a WorkflowSnapshot (workflow.py).


class ToolResult(Contract):
    ok: Literal[True] = True


class ToolError(Contract):
    """Returned by any tool that fails, worded so the model can correct itself."""

    ok: Literal[False] = False
    error: str


class DocsSection(Contract):
    title: str
    heading: str
    content: str
    url: str


class SearchDocsResult(ToolResult):
    found: bool  # False when no section is similar enough to be an answer
    sections: list[DocsSection] = Field(default_factory=list)


class GetNodeSchemaResult(ToolResult):
    """One NODE_SCHEMAS entry. ``arguments`` is the JSON Schema of the settings."""

    node_type: str
    name: str
    inputs: list[str | dict[str, Any]]  # a plain data type, or a named port
    outputs: list[str | dict[str, Any]]
    arguments: dict[str, Any]


class FileColumn(Contract):
    name: str
    dtype: str


class InspectFileResult(ToolResult):
    file_id: DatabaseId
    title: str
    columns: list[FileColumn]


class EditResult(ToolResult):
    """Result of the five edit tools: the edit was added to the proposal, not saved."""

    summary: str
