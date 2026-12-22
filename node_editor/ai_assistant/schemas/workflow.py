"""The workflow as the model sees it, and the changes it proposes to it."""
import json
import re
from typing import Annotated, Any, Literal, Union

from pydantic import AfterValidator, AliasChoices, BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from node_editor.utils.node_schemas import NODE_SCHEMAS

from .tools import (
    ConnectNodesArgs,
    Contract,
    CreateNodeArgs,
    DeleteNodeArgs,
    DisconnectNodesArgs,
    NodeId,
    UpdateNodeArgs,
    mask_secrets,
)


_DEFAULT_NAMES = {node["id"]: node["name"] for node in NODE_SCHEMAS}


class Position(Contract):
    """Where a node sits on the canvas, in pixels from the top left (style_object left / top)."""

    x: float
    y: float


class NodeSnapshot(BaseModel):
    model_config = ConfigDict(extra="ignore", hide_input_in_errors=True)

    id: NodeId
    type: str
    name: str
    # Masked on validation, so a snapshot never carries credentials to the model.
    settings: Annotated[dict[str, Any], AfterValidator(mask_secrets)] = Field(
        default_factory=dict, validation_alias=AliasChoices("settings", "formData")
    )
    # For the canvas only: model_dump_for_model() leaves it out.
    position: Position | None = None


class EdgeSnapshot(BaseModel):
    source: NodeId
    target: NodeId


class WorkflowSnapshot(BaseModel):
    """Build with ``WorkflowSnapshot.model_validate(build_graph_payload(workflow))``."""

    nodes: list[NodeSnapshot] = Field(default_factory=list)
    edges: list[EdgeSnapshot] = Field(default_factory=list)

    def model_dump_for_model(self) -> str:
        """The snapshot as JSON for a prompt, without canvas positions."""
        return self.model_dump_json(exclude={"nodes": {"__all__": {"position"}}})

    def apply(self, change: "ProposedChange") -> "WorkflowSnapshot":
        """The workflow as it looks with ``change`` applied. Nothing is saved."""
        nodes = {node.id: node for node in self.nodes}
        edges = [(edge.source, edge.target) for edge in self.edges]
        for edit in change.edits:
            if edit.action == "create_node":
                nodes[edit.ref] = NodeSnapshot(
                    id=edit.ref, type=edit.node_type, name=edit.name or _DEFAULT_NAMES.get(edit.node_type, edit.node_type),
                    settings=edit.settings, position=edit.position,
                )
            elif edit.action == "update_node":
                node = nodes[edit.node_id]
                nodes[edit.node_id] = NodeSnapshot(
                    id=node.id, type=node.type, name=node.name, settings={**node.settings, **edit.settings},
                    position=node.position,
                )
            elif edit.action == "delete_node":
                del nodes[edit.node_id]
                edges = [edge for edge in edges if edit.node_id not in edge]
            elif edit.action == "connect_nodes":
                edges.append((edit.source, edit.target))
            else:
                edges.remove((edit.source, edit.target))
        return WorkflowSnapshot(
            nodes=list(nodes.values()), edges=[EdgeSnapshot(source=s, target=t) for s, t in edges]
        )


class CreateNodeEdit(CreateNodeArgs):
    action: Literal["create_node"] = "create_node"
    # Filled in by chains/layout.py, never by the model.
    position: Position | None = None


class UpdateNodeEdit(UpdateNodeArgs):
    action: Literal["update_node"] = "update_node"


class DeleteNodeEdit(DeleteNodeArgs):
    action: Literal["delete_node"] = "delete_node"


class ConnectNodesEdit(ConnectNodesArgs):
    action: Literal["connect_nodes"] = "connect_nodes"


class DisconnectNodesEdit(DisconnectNodesArgs):
    action: Literal["disconnect_nodes"] = "disconnect_nodes"


NodeEdit = Annotated[
    Union[CreateNodeEdit, UpdateNodeEdit, DeleteNodeEdit, ConnectNodesEdit, DisconnectNodesEdit],
    Field(discriminator="action"),
]

_REF = re.compile(r"new_\d+")


class ProposedChange(Contract):
    """Edits to apply in order. Assembled from tool calls; nothing is saved until it is approved."""

    explanation: str = Field(min_length=1)
    edits: list[NodeEdit] = Field(min_length=1)

    @model_validator(mode="after")
    def _refs_are_created_first(self):
        created = set()
        for edit in self.edits:
            if isinstance(edit, CreateNodeEdit):
                if edit.ref in created:
                    raise ValueError(f"{edit.ref} is created twice.")
                created.add(edit.ref)
                continue
            for field in ("node_id", "source", "target"):
                node_id = getattr(edit, field, None)
                if node_id and _REF.fullmatch(node_id) and node_id not in created:
                    raise ValueError(f"{node_id} is used before it is created.")
        return self


def _json_object(text: str) -> str:
    if not isinstance(json.loads(text), dict):
        raise ValueError("Settings must be a JSON object.")
    return text


# Settings as JSON text: Gemini's structured output flattens nested objects such as a
# cleaning step's config, but writes them correctly inside a string.
SettingsJson = Annotated[str, AfterValidator(_json_object)]


class PlannedNode(CreateNodeArgs):
    """A node to add."""

    # Gemini does not enforce the length, and a long label should not fail the plan.
    name: Annotated[str | None, BeforeValidator(lambda v: v[:20].strip() or None if isinstance(v, str) else v)] = Field(
        default=None, description="Label on the canvas, at most 20 characters; omit for the default."
    )
    settings: SettingsJson = Field(
        default="{}", description='Settings as a JSON object, e.g. {"x_column": "name", "y_column": "score"}.'
    )
    # Its own field, because code escaped inside the settings JSON often comes back broken.
    code: str | None = Field(default=None, description="python_code only: the code. Leave it out of settings.")


class PlannedUpdate(UpdateNodeArgs):
    """Settings to change on an existing node."""

    settings: SettingsJson = Field(description="Only the settings to change, as a JSON object.")


# What the model fills in: one list per kind of edit, because Gemini mishandles a list
# of mixed edits and stops early when each edit is its own tool call. Request it with
# with_structured_output(WorkflowPlan, method="json_schema"): the function calling
# method loses the node settings.
class WorkflowPlan(Contract):
    """The edits that fulfil the request."""

    # Gemini tends to skip optional lists, and a node without its connection is useless.
    model_config = ConfigDict(json_schema_extra={"required": ["explanation", "create_nodes", "connect"]})

    explanation: str = Field(
        min_length=1, description="One or two sentences: what the nodes will do and any assumption made."
    )
    create_nodes: list[PlannedNode] = Field(default_factory=list, description="Nodes to add.")
    update_nodes: list[PlannedUpdate] = Field(default_factory=list, description="Settings to change.")
    connect: list[ConnectNodesArgs] = Field(default_factory=list, description="Connections to add.")
    disconnect: list[DisconnectNodesArgs] = Field(default_factory=list, description="Connections to remove.")
    delete_nodes: list[DeleteNodeArgs] = Field(default_factory=list, description="Nodes to remove.")

    def to_change(self) -> ProposedChange:
        """The edits in the order they can be applied. Raises ``ValidationError`` when invalid."""
        groups = {
            "create_node": self.create_nodes, "update_node": self.update_nodes,
            "disconnect_nodes": self.disconnect, "connect_nodes": self.connect,
            "delete_node": self.delete_nodes,
        }
        edits = [{"action": action, **edit.model_dump()} for action, group in groups.items() for edit in group]
        for edit in edits:
            if "settings" in edit:
                edit["settings"] = json.loads(edit["settings"])
            code = edit.pop("code", None)
            if code and edit["node_type"] == "python_code":
                edit["settings"]["code"] = code
        return ProposedChange(explanation=self.explanation, edits=edits)


class BuildResult(Contract):
    """What an action turned into: a workflow graph, or a short message when there is none."""

    status: Literal["workflow", "clarify", "unsupported"]
    message: str  # what the nodes do, the question, or what cannot be done
    warning: str | None = None  # a doubt about the plan, to show next to it
    graph: WorkflowSnapshot | None = None  # the whole workflow with the change applied
    change: ProposedChange | None = None  # the edits to save once approved
