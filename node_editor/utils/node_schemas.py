"""
Single source of truth for node argument (formData) contracts is
ruzivoflow-web/src/components/Editor/formData.js (NODE_SCHEMAS) — this module
just loads the generated JSON copy of it (node_schemas.generated.json,
produced by `npm run sync:schemas` in ruzivoflow-web) so the backend can read
the same contract without hand-copying a second JS file.

Do not edit node_schemas.generated.json by hand — edit formData.js and
regenerate.
"""
from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict, List

_SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "node_schemas.generated.json")

_MISSING = object()


def _load() -> List[Dict[str, Any]]:
    with open(_SCHEMA_PATH, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload["node_schemas"]


NODE_SCHEMAS: List[Dict[str, Any]] = _load()
NODE_SCHEMAS_BY_ID: Dict[str, Dict[str, Any]] = {node["id"]: node for node in NODE_SCHEMAS}


def get_schema(html_id: str) -> Dict[str, Any]:
    return NODE_SCHEMAS_BY_ID.get(html_id)


def field_schema(html_id: str, field: str) -> Dict[str, Any]:
    """
    A single argument's own JSON-schema property (type/items/enum/default/
    stepOptions/description) — the shape hint the AI assistant's Planner
    needs for a required field it must actually fill in (e.g. what an
    aggregation_rules entry looks like, or cleaning_pipeline's per-step
    config), without exposing every other, already-defaulted field on the
    node.
    """
    schema = NODE_SCHEMAS_BY_ID.get(html_id)
    if not schema:
        return None
    properties = (schema.get("arguments") or {}).get("properties") or {}
    return properties.get(field)


def default_form_data(html_id: str) -> Dict[str, Any]:
    """
    Build the formData dict a node starts with: one key per argument that has
    an explicit "default" in its schema (a null default still counts — it is
    included so the stored formData mirrors what the field sends when left
    alone). Fields with no "default" (usually required ones, e.g. file_id,
    x_column, code) are deliberately left out — there is no safe value to
    invent for them, and leaving them out keeps them visible to
    missing_required_fields() and to the node panel's own "not yet set" UI.
    """
    schema = NODE_SCHEMAS_BY_ID.get(html_id)
    if not schema:
        return {}

    properties = (schema.get("arguments") or {}).get("properties") or {}
    result: Dict[str, Any] = {}
    for field, prop_schema in properties.items():
        default = prop_schema.get("default", _MISSING)
        if default is not _MISSING:
            result[field] = copy.deepcopy(default)
    return result
