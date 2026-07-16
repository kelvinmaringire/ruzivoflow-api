"""
Lightweight required-form_data-field registry per node type, keyed by the
canonical Node.html_id (the same identifiers listed in the AI catalog and
dispatcher.READER_FUNCTIONS).

This is a quality gate, not a re-implementation of each handler's full validation:
- "required": keys that must be present and truthy, full stop.
- "required_one_of": groups of alternative keys (legacy vs. new field names, or
  mutually exclusive modes like aggregation's pivot vs. groupby); at least one
  key in each group must be present and truthy.

Deliberately NOT modeled here: conditional sub-requirements (aggregation's
groupby mode also wants group_by), and anything that resolves from upstream
graph connections rather than form_data (merge's two input sources, predict's
model/data sources, train/preprocess inheriting target_column from an ancestor
Feature Select). Those nodes are intentionally left out of NODE_FIELD_SCHEMA
below rather than guessed at — a false "incomplete" flag on a node that
actually works is worse than an occasional miss.

NODE_CUSTOM_VALIDATORS covers the one class of gap that *did* need modeling:
a "required" or "required_one_of" key can be a non-empty list/dict at the top
level while every entry inside it is still garbage (e.g. `aggregation_rules:
[{}]`, or `join_keys: {"left": [], "right": []}`) — truthy, so the shallow
check waves it through, but the real handler finds nothing usable and raises
at run time. Nodes with this shape (aggregation, filter, merge, fuzzy_join)
get a validator here instead; it takes precedence over their NODE_FIELD_SCHEMA
entry, which is kept only so build_node_catalog can still show Gemini the hint.

Source: manual audit of each handler in node_editor/utils/**/*.py (see PR/commit
that introduced this file for the field-by-field citations).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List

NODE_FIELD_SCHEMA: Dict[str, Dict[str, List]] = {
    "read_csv": {"required": ["file_id"]},
    "read_excel": {"required": ["file_id"]},
    "read_json": {"required": ["file_id"]},
    "get_api": {"required": ["url"]},

    "flatten": {"required": ["nested_columns"]},
    "filter": {"required_one_of": [["filter_pipeline", "filter_column"]]},
    "aggregation": {"required_one_of": [["aggregation_rules", "pivot_rows"]]},

    "merge": {"required_one_of": [["join_keys", "key_mappings", "left_on"]]},
    "fuzzy_join": {"required_one_of": [["match_keys", "match_columns_left"]]},

    "save_file": {"required": ["format"]},

    "bar_chart": {"required": ["x_column", "y_column"]},
    "line_chart": {"required": ["x_column", "y_column"]},
    "scatter_plot": {"required": ["x_column", "y_column"]},
    "pie_chart": {"required": ["labels_column", "values_column"]},
    "heatmap": {
        "required": ["x_column", "y_column"],
        "required_one_of": [["z_column", "values_column", "value_column"]],
    },
    "time_series": {
        "required": ["date_column"],
        "required_one_of": [["y_columns", "y_column"]],
    },
    "box_plot": {"required_one_of": [["y_columns", "y_column", "values_column", "values_columns"]]},
    "treemap": {"required": ["labels_column", "parents_column"]},

    "feature_select": {"required": ["target_column"]},
    "train": {"required": ["target_column", "task_type"]},

    "python_code": {"required": ["code"]},
    "rest_api": {"required": ["url"]},
    "condition_router": {
        "required": ["column"],
        "required_one_of": [["threshold", "value"]],
    },
}


def _has_rule_with_column(rules: Any) -> bool:
    return isinstance(rules, list) and any(
        isinstance(r, dict) and r.get("column") for r in rules
    )


def _aggregation_missing(form_data: Dict[str, Any]) -> List[str]:
    if form_data.get("pivot_rows"):
        return []
    if _has_rule_with_column(form_data.get("aggregation_rules")):
        return []
    return ["aggregation_rules or pivot_rows (need at least one real rule: column + operation)"]


def _filter_missing(form_data: Dict[str, Any]) -> List[str]:
    if form_data.get("filter_column"):
        return []
    pipeline = form_data.get("filter_pipeline")
    if isinstance(pipeline, list) and any(
        isinstance(c, dict) and c.get("column") and c.get("operator") for c in pipeline
    ):
        return []
    return ["filter_pipeline or filter_column (need at least one real condition: column + operator)"]


def _join_keys_missing(form_data: Dict[str, Any], keys_field: str, legacy_left_field: str) -> List[str]:
    join_keys = form_data.get(keys_field)
    if isinstance(join_keys, dict) and join_keys.get("left") and join_keys.get("right"):
        return []
    if form_data.get("key_mappings"):
        return []
    if form_data.get(legacy_left_field):
        return []
    return [f"{keys_field} (need non-empty left and right key lists)"]


def _merge_missing(form_data: Dict[str, Any]) -> List[str]:
    return _join_keys_missing(form_data, "join_keys", "left_on")


def _fuzzy_join_missing(form_data: Dict[str, Any]) -> List[str]:
    return _join_keys_missing(form_data, "match_keys", "match_columns_left")


NODE_CUSTOM_VALIDATORS: Dict[str, Callable[[Dict[str, Any]], List[str]]] = {
    "aggregation": _aggregation_missing,
    "filter": _filter_missing,
    "merge": _merge_missing,
    "fuzzy_join": _fuzzy_join_missing,
}


def missing_required_fields(node_html_id: str, form_data: Dict[str, Any]) -> List[str]:
    """Return a list of human-readable missing-field descriptions, empty if OK."""
    validator = NODE_CUSTOM_VALIDATORS.get(node_html_id)
    if validator:
        return validator(form_data)

    schema = NODE_FIELD_SCHEMA.get(node_html_id)
    if not schema:
        return []

    missing: List[str] = []
    for key in schema.get("required", []):
        if not form_data.get(key):
            missing.append(key)
    for group in schema.get("required_one_of", []):
        if not any(form_data.get(key) for key in group):
            missing.append(" or ".join(group))
    return missing
