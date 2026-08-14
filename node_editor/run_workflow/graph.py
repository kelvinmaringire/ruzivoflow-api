"""Shared workflow graph helpers (topological order, subgraph from anchor)."""
from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from node_editor.models import Connection, NodeItem, Workflow
from node_editor.run_workflow.constants import SKIP_EXECUTION_IDS

GRAPH_DOCUMENT_SUFFIX = "_graph.json"


def workflow_graph_document_title(workflow: Workflow) -> str:
    """Wagtail Document title: `{workflow_name}_graph.json` (spaces → `_`, lowercased)."""
    raw = str(getattr(workflow, "name", None) or "").strip().lower()
    raw = re.sub(r"\s+", "_", raw)
    stem = re.sub(r"[^\w.-]+", "_", raw).strip("._") or "workflow"
    return f"{stem}{GRAPH_DOCUMENT_SUFFIX}"


def parse_coordinate(value: Any, *, default: float = 0.0) -> float:
    """Parse node position from number or CSS string (e.g. '320px')."""
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return default
    lower = text.lower()
    for suffix in ("px", "pt", "rem", "em", "%"):
        if lower.endswith(suffix):
            text = text[: -len(suffix)].strip()
            break
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


def build_graph_payload(workflow: Workflow) -> Dict[str, Any]:
    nodes = list(NodeItem.objects.filter(workflow=workflow).select_related("node"))
    edges = list(Connection.objects.filter(workflow=workflow))

    graph_nodes: List[Dict[str, Any]] = []
    for n in nodes:
        style = n.style_object if isinstance(n.style_object, dict) else {}
        x = parse_coordinate(style.get("x") if style.get("x") is not None else style.get("left"))
        y = parse_coordinate(style.get("y") if style.get("y") is not None else style.get("top"))
        form_data = n.formData if isinstance(n.formData, dict) else {}
        graph_nodes.append({
            "id": n.html_id,
            "type": n.original_id,
            "name": n.name,
            "position": {"x": x, "y": y},
            "node_id": n.id,
            "node_type": n.type,
            "formData": form_data,
        })

    graph_edges = [{"source": e.sourceId, "target": e.targetId} for e in edges]
    return {"nodes": graph_nodes, "edges": graph_edges}


def graph_for_document(graph: Dict[str, Any]) -> Dict[str, Any]:
    """Drop meta nodes (e.g. save_code) from a snapshot destined for Documents."""
    skip_ids = {
        n["id"]
        for n in graph.get("nodes", [])
        if n.get("type") in SKIP_EXECUTION_IDS
    }
    if not skip_ids:
        return graph
    return {
        "nodes": [n for n in graph.get("nodes", []) if n["id"] not in skip_ids],
        "edges": [
            e for e in graph.get("edges", [])
            if e.get("source") not in skip_ids and e.get("target") not in skip_ids
        ],
    }


def _delete_graph_documents_for_workflow(
    workflow: Workflow,
    *,
    keep_title: Optional[str] = None,
) -> int:
    """
    Remove graph snapshots owned by this workflow.

    Deletes the current name title, legacy `wf_{id}_graph.json`, and any renamed
    `*_graph.json` whose payload still references this workflow_id.
    When ``keep_title`` is set (re-persist), that title is left alone.
    """
    from wagtail.documents.models import Document

    titles = {
        workflow_graph_document_title(workflow),
        f"wf_{workflow.id}_graph.json",
    }
    if keep_title:
        titles.discard(keep_title)

    deleted = 0
    if titles:
        count, _ = Document.objects.filter(title__in=titles).delete()
        deleted += count

    qs = Document.objects.filter(title__endswith=GRAPH_DOCUMENT_SUFFIX)
    if keep_title:
        qs = qs.exclude(title=keep_title)

    for doc in qs:
        try:
            with doc.file.open("rb") as handle:
                data = json.loads(handle.read())
        except Exception:
            continue
        if isinstance(data, dict) and data.get("workflow_id") == workflow.id:
            doc.delete()
            deleted += 1
    return deleted


def delete_workflow_graph_documents(workflow: Workflow) -> int:
    """Remove every graph snapshot owned by this workflow."""
    return _delete_graph_documents_for_workflow(workflow)


def persist_workflow_graph_document(
    workflow: Workflow,
    graph: Optional[Dict[str, Any]] = None,
) -> Optional[Any]:
    """
    Upsert a single JSON document capturing the workflow graph after a run.

    Title: `{workflow_name}_graph.json` (spaces → underscores, lowercased).
    """
    from node_editor.save_code.persist import persist_document_by_title

    raw = graph if graph is not None else build_graph_payload(workflow)
    snapshot = graph_for_document(raw)
    title = workflow_graph_document_title(workflow)
    _delete_graph_documents_for_workflow(workflow, keep_title=title)
    payload = {
        "workflow_id": workflow.id,
        "workflow_name": workflow.name,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "execution_order": execution_order(snapshot),
        "graph": snapshot,
    }
    content = json.dumps(payload, indent=2, ensure_ascii=True).encode("utf-8")
    return persist_document_by_title(title=title, content=content, filename=title)


def topological_order(graph: Dict[str, Any]) -> List[str]:
    node_ids = [n["id"] for n in graph.get("nodes", [])]
    indegree: Dict[str, int] = {nid: 0 for nid in node_ids}
    outgoing: Dict[str, List[str]] = defaultdict(list)

    for edge in graph.get("edges", []):
        source = edge.get("source")
        target = edge.get("target")
        if source not in indegree or target not in indegree:
            continue
        outgoing[source].append(target)
        indegree[target] += 1

    queue = deque([nid for nid, d in indegree.items() if d == 0])
    ordered: List[str] = []
    while queue:
        current = queue.popleft()
        ordered.append(current)
        for nxt in outgoing.get(current, []):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    return ordered if len(ordered) == len(node_ids) else node_ids


def descendants_from(graph: Dict[str, Any], start_html_id: str) -> Set[str]:
    """All nodes reachable from start_html_id (inclusive)."""
    outgoing: Dict[str, List[str]] = defaultdict(list)
    for edge in graph.get("edges", []):
        source = edge.get("source")
        target = edge.get("target")
        if source and target:
            outgoing[source].append(target)

    seen: Set[str] = set()
    queue = deque([start_html_id])
    while queue:
        current = queue.popleft()
        if current in seen:
            continue
        seen.add(current)
        queue.extend(outgoing.get(current, []))
    return seen


def ancestors_of(graph: Dict[str, Any], start_html_id: str) -> Set[str]:
    """All nodes that feed start_html_id, directly or transitively (inclusive)."""
    incoming: Dict[str, List[str]] = defaultdict(list)
    for edge in graph.get("edges", []):
        source = edge.get("source")
        target = edge.get("target")
        if source and target:
            incoming[target].append(source)

    seen: Set[str] = set()
    queue = deque([start_html_id])
    while queue:
        current = queue.popleft()
        if current in seen:
            continue
        seen.add(current)
        queue.extend(incoming.get(current, []))
    return seen


def execution_order(
    graph: Dict[str, Any],
    *,
    start_html_id: Optional[str] = None,
) -> List[str]:
    order = topological_order(graph)
    order = _defer_trailing_nodes(graph, order)
    if not start_html_id:
        return order
    allowed = descendants_from(graph, start_html_id)
    return [nid for nid in order if nid in allowed]


def _defer_trailing_nodes(graph: Dict[str, Any], order: List[str]) -> List[str]:
    """
    Move RUN_LAST_IDS nodes — and everything downstream of them — to the end,
    keeping the topological order within the moved block.

    A Report summarizes the whole run, so it has to observe every other node's
    final response_data. A topological sort alone doesn't give that: charts
    declare no outputs, so a Report and a chart hanging off the same table are
    siblings that nothing orders against each other, and Kahn's algorithm
    falls back to the order the edges happened to be created in. Wire the
    report up first and it runs before the chart, embedding the chart's
    PREVIOUS figure.

    Descendants move with it because a Report is no longer a leaf: it emits
    the generated document to a delivery node (Send Mail), which must still
    run after the report that produces its attachment. Deferring the report
    alone would leave that node stranded ahead of it.
    """
    from node_editor.run_workflow.constants import RUN_LAST_IDS

    node_types = {n["id"]: n.get("type") for n in graph.get("nodes", [])}
    roots = [nid for nid in order if node_types.get(nid) in RUN_LAST_IDS]
    if not roots:
        return order

    deferred: Set[str] = set()
    for root in roots:
        deferred.update(descendants_from(graph, root))

    kept = [nid for nid in order if nid not in deferred]
    moved = [nid for nid in order if nid in deferred]
    return kept + moved
