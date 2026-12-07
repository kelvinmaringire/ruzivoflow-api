"""
Backend port of ruzivoflow-web/src/utils/nodeConnectionRules.json +
ruzivoflow-web/src/composables/.../nodeConnectionEngine.js's evaluateConnection().

The frontend only enforces these rules when interactively drawing a wire on the
canvas (drag-connect, or painting a freshly-applied AI Assistant response). It
does NOT re-check them on page load, and the backend never checked them at all —
so an AI-proposed edge that violated a rule was still persisted as a Connection
row and would silently reappear on reload. materialize_graph() in assistant.py
calls evaluate_connection() below before creating each Connection so invalid
edges are rejected server-side, independent of what the frontend does.

Keep node_connection_rules.json in sync with the frontend copy by hand when
node input/output ports change — there is no shared build step between the two
apps, so this is a deliberate duplication rather than an import.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

_RULES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "node_connection_rules.json")

with open(_RULES_FILE, encoding="utf-8") as _f:
    _RULES: Dict[str, Any] = json.load(_f)

# html_id/original_id/type variants -> node_connection_rules.json node key.
# Mirrors NODE_NAME_ALIASES in nodeConnectionEngine.js.
NODE_NAME_ALIASES: Dict[str, str] = {
    "read_csv": "Read CSV",
    "read_excel": "Read Excel",
    "read_json": "Read JSON",
    "get_api": "Get API",
    "API": "Get API",
    "api": "Get API",
    "read_sql": "Read SQL",
    "inspect": "Inspect",
    "data_profile": "Inspect",
    "flatten": "Flatten",
    "flatten_records": "Flatten",
    "merge": "Merge",
    "join": "Merge",
    "cleaning": "Cleaning",
    "schema_editor": "Schema Editor",
    "filter": "Filter",
    "aggregation": "Aggregation",
    "save_file": "Save File",
    "bar_chart": "Bar Chart",
    "BarChart": "Bar Chart",
    "line_chart": "Line Chart",
    "LineChart": "Line Chart",
    "pie_chart": "Pie Chart",
    "PieChart": "Pie Chart",
    "scatter_plot": "Scatter Plot",
    "ScatterPlot": "Scatter Plot",
    "heatmap": "Heatmap",
    "Heatmap": "Heatmap",
    "time_series": "Time Series",
    "TimeSeries": "Time Series",
    "box_plot": "Box Plot",
    "BoxPlot": "Box Plot",
    "treemap": "Treemap",
    "Treemap": "Treemap",
    "split_data": "Split Data",
    "SplitData": "Split Data",
    "feature_select": "Feature Select",
    "FeatureSelect": "Feature Select",
    "preprocess": "Preprocess",
    "Preprocess": "Preprocess",
    "train": "Train",
    "Train": "Train",
    "evaluation": "Evaluation",
    "Evaluation": "Evaluation",
    "predict": "Predict",
    "Predict": "Predict",
    "clustering": "Clustering",
    "Clustering": "Clustering",
    "feature_rank": "Feature Rank",
    "FeatureRank": "Feature Rank",
    "python_code": "Python Code",
    "rest_api": "Rest API",
    "REST_API": "Rest API",
    "write_sql": "Write SQL",
    "WriteSQL": "Write SQL",
    "report": "Report",
    "Report": "Report",
    "send_mail": "Send Mail",
    "SendMail": "Send Mail",
    "condition_router": "Condition Router",
    "ConditionRouter": "Condition Router",
    "fuzzy_join": "Fuzzy Join",
    "FuzzyJoin": "Fuzzy Join",
    "text_loader": "Text Loader",
    "textLoader": "Text Loader",
    "load_text": "Text Loader",
    "text_cleaner": "Text Cleaner",
    "textCleaner": "Text Cleaner",
    "clean_text": "Text Cleaner",
    "tokenizer": "Tokenizer",
    "tokenize": "Tokenizer",
    "text_embedding": "Text Embedding",
    "textEmbedding": "Text Embedding",
    "embed_text": "Text Embedding",
    "text_classification": "Text Classification",
    "textClassification": "Text Classification",
    "classify_text": "Text Classification",
    "sentiment_analysis": "Sentiment Analysis",
    "sentimentAnalysis": "Sentiment Analysis",
    "sentiment": "Sentiment Analysis",
    "similarity_search": "Similarity Search",
    "similaritySearch": "Similarity Search",
    "search_similar": "Similarity Search",
    "ner": "Entity Recognition",
    "NER": "Entity Recognition",
    "named_entity_recognition": "Entity Recognition",
    "Named Entity Recognition": "Entity Recognition",
    "extract_entities": "Entity Recognition",
    "save_document": "Save Document",
    "saveDocument": "Save Document",
    "write_document": "Save Document",
}


def _rule_for(node_type: Optional[str]) -> Optional[Dict[str, Any]]:
    if not node_type:
        return None
    name = NODE_NAME_ALIASES.get(node_type, node_type if node_type in _RULES["nodes"] else None)
    return _RULES["nodes"].get(name) if name else None


def _port_type(port: Any) -> Optional[str]:
    if isinstance(port, str):
        return port
    return port.get("accepts") or port.get("produces")


def _output_types(rule: Dict[str, Any]) -> List[str]:
    return [_port_type(p) for p in rule.get("outputs", [])]


def _input_port_types(rule: Dict[str, Any]) -> List[str]:
    return [_port_type(p) for p in rule.get("inputs", [])]


def _expand_compatible_types(data_type: str) -> List[str]:
    extra = _RULES.get("dataTypes", {}).get(data_type, {}).get("canConnectTo", [])
    return [data_type, *extra]


def _is_denied(output_type: str, target_category: Optional[str]) -> bool:
    return any(
        deny_type == output_type and deny_category == target_category
        for deny_type, deny_category in _RULES.get("rules", {}).get("deny", [])
    )


def input_port_count(node_type: Optional[str]) -> int:
    """How many incoming wires this node type accepts in total (0 for sources).

    Exposed so the Planner can be told, per existing node, whether there is room
    for another wire or whether feeding it something new means REPLACING what is
    already there. Without that it proposes an extra input into a full
    single-input node, the edge is rejected, and the run is wasted on a
    correction round-trip.
    """
    rule = _rule_for(node_type)
    return len(_input_port_types(rule)) if rule else 0


def free_input_slots(
    node_type: Optional[str],
    existing_source_types: Iterable[Optional[str]] = (),
) -> int:
    """Remaining incoming wires this node can accept, given what already feeds it.

    Slot consumption mirrors evaluate_connection()'s widening exactly, so the
    two never disagree about whether a node is full.
    """
    rule = _rule_for(node_type)
    if not rule:
        return 0
    remaining = list(_input_port_types(rule))
    for existing_type in existing_source_types:
        existing_rule = _rule_for(existing_type)
        if not existing_rule:
            continue
        existing_outputs = _output_types(existing_rule)
        for idx, slot in enumerate(remaining):
            if any(slot in _expand_compatible_types(t) for t in existing_outputs):
                del remaining[idx]
                break
    return len(remaining)


def evaluate_connection(
    source_type: Optional[str],
    target_type: Optional[str],
    existing_source_types: Iterable[Optional[str]] = (),
) -> Tuple[bool, Optional[str]]:
    """Mirror of evaluateConnection() in nodeConnectionEngine.js.

    source_type/target_type/existing_source_types are node html_id/original_id/type
    values (whatever resolve_node_template() would recognize), not display names.
    Returns (allowed, reason). reason is None when allowed.
    """
    if source_type is not None and source_type == target_type:
        return False, "A node cannot connect to itself."

    source_rule = _rule_for(source_type)
    target_rule = _rule_for(target_type)
    if not source_rule or not target_rule:
        return False, "This node type is not connectable."

    source_outputs = _output_types(source_rule)
    if not source_outputs:
        return False, "Source node has no output — it cannot connect to anything."

    target_ports = _input_port_types(target_rule)
    if not target_ports:
        return False, "Target node does not accept incoming connections."

    # The slot match widens types exactly as the acceptance check below does —
    # an already-connected source has to consume the same slot it was allowed
    # through. Comparing raw output types here instead let a second source into
    # Send Mail, whose one port is typed "attachment" while its sources output
    # "table"/"document": nothing was seen as occupying the slot, so the port
    # never filled up. Mirrors the same fix in nodeConnectionEngine.js.
    remaining = list(target_ports)
    for existing_type in existing_source_types:
        existing_rule = _rule_for(existing_type)
        if not existing_rule:
            continue
        existing_outputs = _output_types(existing_rule)
        for idx, slot in enumerate(remaining):
            if any(slot in _expand_compatible_types(t) for t in existing_outputs):
                del remaining[idx]
                break

    if not remaining:
        reason = (
            f"Target already has all {len(target_ports)} of its incoming connections filled."
            if len(target_ports) > 1
            else "Target accepts only one incoming connection."
        )
        return False, reason

    matched_type = next(
        (t for t in source_outputs if any(slot in _expand_compatible_types(t) for slot in remaining)),
        None,
    )
    if matched_type is None:
        return False, f'Output type(s) "{"/".join(source_outputs)}" incompatible with accepted type(s) "{"/".join(remaining)}".'

    if _is_denied(matched_type, target_rule.get("category")):
        return False, f'A "{matched_type}" output cannot connect directly into a "{target_rule.get("category")}" node.'

    return True, None
