"""Turn a request into connected nodes, with two chains.

    message + files + workflow
      -> likely_nodes   RAG: node types whose docs match the message
      -> router chain   which node types are needed?          (RouteDecision)
      -> build chain    their settings and connections        (WorkflowPlan)
      -> layout         a canvas position for each new node   (no AI)
      -> BuildResult    the edits, and the workflow with them applied

    build_workflow("Keep only adults", [describe_file(12, user)], WorkflowSnapshot())
"""
import json

from node_editor.utils.node_schemas import get_schema

from ..llm import get_llm
from ..observability.tracing import run_config
from ..prompts.generate import BUILD_PROMPT, extra_rules_for
from ..prompts.router import ROUTER_PROMPT
from ..RAG.retrieve import DocsRetriever
from ..schemas import BuildResult, RouteDecision, WorkflowPlan, WorkflowSnapshot
from .layout import place_new_nodes


def ask(prompt, schema, inputs, role="chat", name=None):
    """The chain: prompt -> model -> Pydantic object. ``name`` labels its span in LangSmith."""
    chain = prompt | get_llm(role).with_structured_output(schema, method="json_schema")
    return chain.invoke(inputs, config=run_config(name or schema.__name__))


def likely_nodes(message):
    """RAG: node types whose documentation page matches the message, best first."""
    docs = DocsRetriever(k=5, retries=1).invoke(message, config=run_config("likely_nodes"))
    # "node-reference/read-csv.md" -> "read_csv"
    names = [doc.metadata["source_path"].split("/")[-1][:-3].replace("-", "_") for doc in docs]
    return [name for name in dict.fromkeys(names) if get_schema(name)]


def build_workflow(message, files, workflow=None):
    """``files`` from ``describe_file``; ``workflow`` is the canvas as a ``WorkflowSnapshot``."""
    workflow = workflow or WorkflowSnapshot()
    shared = {
        "message": message,
        "files": json.dumps(files),
        "workflow": workflow.model_dump_for_model(),
    }

    # Chain 1: what is needed?
    route = ask(
        ROUTER_PROMPT, RouteDecision,
        {**shared, "likely_nodes": ", ".join(likely_nodes(message))},
        role="fast", name="route",
    )
    if route.route != "workflow":
        return BuildResult(status=route.route, message=route.reply or route.reason)

    # Chain 2: build it, given only the settings of the nodes the router picked.
    schemas = [schema for schema in map(get_schema, route.node_types) if schema]
    plan = ask(BUILD_PROMPT, WorkflowPlan, {
        **shared,
        "node_schemas": json.dumps(schemas),
        "extra_rules": extra_rules_for(route.node_types),
    }, name="build")

    change = place_new_nodes(workflow, plan.to_change())
    return BuildResult(
        status="workflow", message=change.explanation, change=change, graph=workflow.apply(change)
    )
