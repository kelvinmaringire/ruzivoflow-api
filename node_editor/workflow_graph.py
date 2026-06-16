"""Shared workflow graph helpers (topological order, subgraph from anchor)."""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Set

from node_editor.models import Connection, NodeItem, Workflow


def _parse_coordinate(value: Any, *, default: float = 0.0) -> float:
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
        x = _parse_coordinate(style.get("x") if style.get("x") is not None else style.get("left"))
        y = _parse_coordinate(style.get("y") if style.get("y") is not None else style.get("top"))
        graph_nodes.append({
            "id": n.html_id,
            "type": n.original_id,
            "name": n.name,
            "position": {"x": x, "y": y},
            "node_id": n.id,
            "node_type": n.type,
        })

    graph_edges = [{"source": e.sourceId, "target": e.targetId} for e in edges]
    return {"nodes": graph_nodes, "edges": graph_edges}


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


def _outgoing_map(graph: Dict[str, Any]) -> Dict[str, List[str]]:
    outgoing: Dict[str, List[str]] = defaultdict(list)
    for edge in graph.get("edges", []):
        source = edge.get("source")
        target = edge.get("target")
        if source and target:
            outgoing[source].append(target)
    return outgoing


def descendants_from(graph: Dict[str, Any], start_html_id: str) -> Set[str]:
    """All nodes reachable from start_html_id (inclusive)."""
    outgoing = _outgoing_map(graph)
    seen: Set[str] = set()
    queue = deque([start_html_id])
    while queue:
        current = queue.popleft()
        if current in seen:
            continue
        seen.add(current)
        queue.extend(outgoing.get(current, []))
    return seen


def execution_order(
    graph: Dict[str, Any],
    *,
    start_html_id: Optional[str] = None,
) -> List[str]:
    order = topological_order(graph)
    if not start_html_id:
        return order
    allowed = descendants_from(graph, start_html_id)
    return [nid for nid in order if nid in allowed]
