"""
Lightweight required-form_data-field registry per node type, keyed by the
canonical Node.html_id (the same identifiers listed in the AI catalog and
dispatcher.READER_FUNCTIONS).

This is a quality gate, not a re-implementation of each handler's full validation:
- "required": keys that must be present and truthy, full stop.
- "required_one_of": groups of alternative keys (legacy vs. new field names, or
  mutually exclusive modes like aggregation's pivot vs. groupby); at least one
  key in each group must be present and truthy.

Deliberately NOT modeled here: nested-field validation (e.g. merge's
join_keys.left must be non-empty, not just join_keys truthy), conditional
sub-requirements (aggregation's groupby mode also wants group_by), and anything
that resolves from upstream graph connections rather than form_data (merge's
two input sources, predict's model/data sources, train/preprocess inheriting
target_column from an ancestor Feature Select). Those nodes are intentionally
left out of NODE_FIELD_SCHEMA below rather than guessed at — a false "incomplete"
flag on a node that actually works is worse than an occasional miss.

Source: manual audit of each handler in node_editor/utils/**/*.py (see PR/commit
that introduced this file for the field-by-field citations).
"""
from __future__ import annotations

from typing import Any, Dict, List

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


def missing_required_fields(node_html_id: str, form_data: Dict[str, Any]) -> List[str]:
    """Return a list of human-readable missing-field descriptions, empty if OK."""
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
