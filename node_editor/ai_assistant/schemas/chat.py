"""Messages between the frontend and the assistant."""
from typing import Annotated, Literal, Union

from pydantic import Field, StringConstraints

from .tools import Contract, DatabaseId, NodeId
from .workflow import ProposedChange

# Same limits as WorkflowAiPrompt.vue.
MAX_MESSAGE_LENGTH = 2000
MAX_SOURCES = 3


class Source(Contract):
    """A file the message is about, and the node that reads it when there is one."""

    file_id: DatabaseId
    node_id: NodeId | None = None


class ChatRequest(Contract):
    message: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_MESSAGE_LENGTH)
    ]
    workflow_id: DatabaseId | None = None
    sources: list[Source] = Field(default_factory=list, max_length=MAX_SOURCES)


class Citation(Contract):
    """A documentation section the answer relies on."""

    title: str
    heading: str
    url: str


class ChatResponse(Contract):
    answer: str  # Markdown
    citations: list[Citation] = Field(default_factory=list)
    proposed_change: ProposedChange | None = None


# --- Streaming: one model per event ------------------------------------------


class TokenChunk(Contract):
    event: Literal["token"] = "token"
    text: str


class ToolStartChunk(Contract):
    event: Literal["tool_start"] = "tool_start"
    tool: str


class ToolEndChunk(Contract):
    event: Literal["tool_end"] = "tool_end"
    tool: str
    ok: bool


class CitationChunk(Contract):
    event: Literal["citation"] = "citation"
    citation: Citation


class ProposedChangeChunk(Contract):
    event: Literal["proposed_change"] = "proposed_change"
    proposed_change: ProposedChange


class ErrorChunk(Contract):
    event: Literal["error"] = "error"
    detail: str  # shown to the user, so no internal details


class DoneChunk(Contract):
    """Last event of a successful stream, with the complete reply."""

    event: Literal["done"] = "done"
    response: ChatResponse


# A union, not a class: create the specific chunk, parse with TypeAdapter(ChatChunk).
ChatChunk = Annotated[
    Union[
        TokenChunk, ToolStartChunk, ToolEndChunk, CitationChunk, ProposedChangeChunk, ErrorChunk, DoneChunk
    ],
    Field(discriminator="event"),
]
