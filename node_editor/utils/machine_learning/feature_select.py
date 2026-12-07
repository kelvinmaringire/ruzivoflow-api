"""
Feature Selection node — modeling schema / configuration only (no data transformation).

Defines target, task type, feature columns, passthrough ID columns, and ignored columns.
Does not run sklearn selectors, subset parquet, or change cell values.

Downstream Preprocess reads ml_config.selected_features (raw column names), encodes
categoricals, and optionally runs univariate statistical selection.

Pipeline: Split Data → Feature Selection (schema) → Preprocess (transform + optional select) → Train

formData (snake_case; camelCase aliases accepted via _pick):
  - node_item_id, target_column, task_type (auto|classification|regression)
  - feature_columns — explicit feature list (numeric and string columns allowed)
  - id_column — passthrough ID column
  - exclude_columns / ignored_columns — never used as features

response_data (snake_case only):
  - parquet_file_id — same as parent (unchanged data)
  - stats, plotly_figure, preview_max_rows
  - ml_config: target_column, task_type, selected_features, passthrough_columns,
    ignored_columns, candidate_features, n_selected, n_candidates, status
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)

_TASK_TYPES = frozenset({"auto", "classification", "regression"})


def _pick(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _normalize_task_type(raw, *, default: str = "auto") -> str:
    task_type = str(raw or default).strip().lower()
    return task_type if task_type in _TASK_TYPES else default


def _parse_column_list(raw) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [c.strip() for c in raw.split(",") if c.strip()]
    return [str(c).strip() for c in raw if str(c).strip()]


def _explicit_feature_columns(form_data: dict) -> Optional[List[str]]:
    """None means "not specified — auto-detect from the data". An empty list
    is treated the same way: the frontend only ever sends feature_columns
    when the user picked specific columns (never an empty override), so a
    stray `[]` (e.g. a schema-driven default filled in for an AI-created
    node) must not be read as "select zero features"."""
    explicit = _pick(form_data, "feature_columns", "featureColumns")
    if not isinstance(explicit, list) or not explicit:
        return None
    return explicit


def _id_column(form_data: dict) -> Optional[str]:
    raw = _pick(form_data, "id_column", "idColumn")
    if raw and str(raw).strip():
        return str(raw).strip()
    return None


def _ignored_columns(form_data: dict) -> List[str]:
    id_col = _id_column(form_data)
    raw = _pick(
        form_data,
        "exclude_columns",
        "excludeColumns",
        "ignored_columns",
        "ignoredColumns",
    )
    return [c for c in _parse_column_list(raw) if c != id_col]


def _passthrough_columns(form_data: dict) -> List[str]:
    id_col = _id_column(form_data)
    return [id_col] if id_col else []


def _find_upstream_ml_config(node_item: NodeItem) -> Dict[str, Any]:
    node = node_item.parent
    while node:
        response = node.response_data or {}
        ml_config = response.get("ml_config")
        if isinstance(ml_config, dict) and ml_config.get("target_column"):
            return ml_config
        node = node.parent
    return {}


def _resolve_target_column(form_data: dict, node_item: NodeItem) -> str:
    target = _pick(form_data, "target_column", "targetColumn")
    if target and str(target).strip():
        return str(target).strip()
    target = _find_upstream_ml_config(node_item).get("target_column")
    if target:
        return str(target)
    raise ValueError("target_column is required.")


def _schema_feature_columns(
    df: pd.DataFrame,
    target: str,
    passthrough: Sequence[str],
    ignored: Sequence[str],
    explicit: Optional[Sequence[str]],
) -> List[str]:
    if explicit is not None:
        return [
            str(c) for c in explicit
            if str(c) in df.columns and str(c) != target
        ]

    skip = {target, *passthrough, *ignored}
    return [str(c) for c in df.columns if str(c) not in skip]


def _detect_task_type(y: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(y):
        non_null = y.dropna()
        if non_null.empty:
            return "regression"
        if non_null.nunique() <= 20 and (non_null % 1 == 0).all():
            return "classification"
        return "regression"
    return "classification"


def _normalize_target_series(y: pd.Series) -> pd.Series:
    if pd.api.types.is_string_dtype(y) or y.dtype == object:
        out = y.astype("string")
        return out.mask(out.str.strip() == "", pd.NA)
    return y


def _resolve_task_type_for_schema(
    form_data: dict,
    node_item: NodeItem,
    y: pd.Series,
) -> str:
    upstream = _find_upstream_ml_config(node_item)
    task_raw = _pick(form_data, "task_type", "taskType") or upstream.get("task_type") or "auto"
    if _normalize_task_type(task_raw) == "auto":
        return _detect_task_type(y)
    return _normalize_task_type(task_raw, default="classification")


def _validate_schema_columns(
    df: pd.DataFrame,
    *,
    target: str,
    passthrough: Sequence[str],
    ignored: Sequence[str],
    feature_cols: Sequence[str],
) -> None:
    if target not in df.columns:
        raise ValueError(f'target_column not found: "{target}"')

    for col in passthrough:
        if col not in df.columns:
            raise ValueError(f'passthrough column not found: "{col}"')

    for col in ignored:
        if col not in df.columns:
            raise ValueError(f'ignored column not found: "{col}"')

    unknown = [c for c in feature_cols if c not in df.columns]
    if unknown:
        raise ValueError(f'feature column not found: "{unknown[0]}"')


def _ml_config_from_form(
    df: pd.DataFrame,
    form_data: dict,
    node_item: Optional[NodeItem] = None,
    *,
    status: str = "pending",
) -> Dict[str, Any]:
    target = _pick(form_data, "target_column", "targetColumn")
    target = str(target).strip() if target else None
    upstream: Dict[str, Any] = {}
    if not target and node_item is not None:
        upstream = _find_upstream_ml_config(node_item)
        target = upstream.get("target_column")

    passthrough = _passthrough_columns(form_data)
    ignored = _ignored_columns(form_data)
    explicit = _explicit_feature_columns(form_data)

    resolved_target = (target or "").strip()
    # Candidates ignore the explicit list — they are every column the schema
    # could use, which is what the panel counts against ("n_selected of
    # n_candidates"). Narrowing them by the user's own pick would report
    # "1 / 1" for a saved schema that selected one of four columns. Matches
    # execute_feature_schema, which recomputes candidates the same way.
    target_in_df = bool(resolved_target and resolved_target in df.columns)
    candidates = (
        _schema_feature_columns(df, resolved_target, passthrough, ignored, None)
        if target_in_df
        else []
    )
    selected = (
        _schema_feature_columns(df, resolved_target, passthrough, ignored, explicit)
        if target_in_df
        else list(explicit) if explicit else []
    )

    return {
        "target_column": target,
        "task_type": _normalize_task_type(
            _pick(form_data, "task_type", "taskType") or upstream.get("task_type"),
        ),
        "id_column": _id_column(form_data),
        "passthrough_columns": passthrough,
        "ignored_columns": ignored,
        "exclude_columns": ignored,
        "feature_columns": list(explicit) if explicit else [],
        "candidate_features": candidates,
        "selected_features": selected,
        "n_candidates": len(candidates),
        "n_selected": len(selected),
        "status": status,
    }


def _empty_response(message: str, node_item: NodeItem) -> dict:
    return _build_response_data(
        pd.DataFrame(),
        node_item.formData if isinstance(node_item.formData, dict) else {},
        node_item,
        parquet_doc=None,
        message=message,
    )


def _build_response_data(
    df: pd.DataFrame,
    form_data: dict,
    node_item: NodeItem,
    parquet_doc: Optional[Document],
    *,
    schema_extra: Optional[Dict[str, Any]] = None,
    message: Optional[str] = None,
) -> dict:
    preview_max_rows = resolve_preview_max_rows(form_data)
    plotly_figure = dataframe_to_plotly_table(df, max_rows=preview_max_rows)

    ml_config = _ml_config_from_form(df, form_data, node_item)
    if message and not schema_extra:
        ml_config["status"] = "unavailable"
    if schema_extra:
        ml_config.update(schema_extra.get("ml_config") or {})
        ml_config["status"] = "complete"

    result: Dict[str, Any] = {
        "plotly_figure": plotly_figure,
        "preview_max_rows": preview_max_rows,
        "stats": {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
        },
        "ml_config": ml_config,
    }
    if parquet_doc is not None:
        result["parquet_file_id"] = parquet_doc.id
        result["parquet_file_url"] = parquet_doc.file.url
        result["parquet_file_title"] = parquet_doc.title
    if message:
        result["message"] = message
    return _json_safe(result)


def _resolve_parquet_file_id(node_item: NodeItem, form_data: Optional[dict] = None) -> int:
    if node_item.parent:
        parent_response = node_item.parent.response_data or {}
        parquet_file_id = parent_response.get("parquet_file_id")
        if parquet_file_id is not None:
            return int(parquet_file_id)

    if form_data:
        input_data = form_data.get("input_data")
        if isinstance(input_data, dict) and input_data.get("parquet_file_id") is not None:
            return int(input_data["parquet_file_id"])

    raise ValueError("No input data. Connect this node to a data source and run the parent first.")


def _load_dataframe(parquet_file_id: int) -> pd.DataFrame:
    doc = Document.objects.get(id=parquet_file_id)
    with doc.file.open(mode="rb") as f:
        return pd.read_parquet(f)


def execute_feature_schema(
    df: pd.DataFrame,
    form_data: dict,
    node_item: NodeItem,
) -> Dict[str, Any]:
    """Validate modeling schema and emit ml_config. Does not modify dataframe values."""
    target = _resolve_target_column(form_data, node_item)
    passthrough = _passthrough_columns(form_data)
    ignored = _ignored_columns(form_data)

    raw_explicit = _pick(form_data, "feature_columns", "featureColumns")
    if raw_explicit is not None and not isinstance(raw_explicit, list):
        raise ValueError("feature_columns must be a list of column names.")
    explicit = _explicit_feature_columns(form_data)

    feature_cols = _schema_feature_columns(df, target, passthrough, ignored, explicit)
    if not feature_cols:
        raise ValueError(
            "No feature columns in schema. Set feature_columns or ensure columns exist "
            "besides target, passthrough, and ignored."
        )

    _validate_schema_columns(
        df,
        target=target,
        passthrough=passthrough,
        ignored=ignored,
        feature_cols=feature_cols,
    )

    y = _normalize_target_series(df[target])
    task_type = _resolve_task_type_for_schema(form_data, node_item, y.dropna())

    ml_config = {
        "target_column": target,
        "task_type": task_type,
        "id_column": _id_column(form_data),
        "passthrough_columns": passthrough,
        "ignored_columns": ignored,
        "exclude_columns": ignored,
        "feature_columns": list(explicit) if explicit else feature_cols,
        "candidate_features": _schema_feature_columns(
            df, target, passthrough, ignored, None,
        ),
        "selected_features": feature_cols,
        "n_candidates": len(_schema_feature_columns(df, target, passthrough, ignored, None)),
        "n_selected": len(feature_cols),
        "status": "complete",
    }
    return {"ml_config": ml_config}


def init_feature_select_from_parent(node_item: NodeItem) -> dict:
    """On connection: reference parent parquet unchanged; schema not saved yet."""
    if not node_item.parent:
        return _empty_response("No parent connected.", node_item)

    parent_response = node_item.parent.response_data or {}
    if parent_response.get("parquet_file_id") is None:
        return _empty_response("Run the parent node first.", node_item)

    try:
        parquet_file_id = int(parent_response["parquet_file_id"])
        df = _load_dataframe(parquet_file_id)
        parquet_doc = Document.objects.get(id=parquet_file_id)
    except Document.DoesNotExist:
        return _empty_response("Parent parquet document not found.", node_item)

    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    return _build_response_data(
        df,
        form_data,
        node_item,
        parquet_doc,
        message="Run the node to validate and save the feature schema.",
    )


def feature_select(form_data: dict) -> dict:
    """Dispatcher entry (original_id: feature_select)."""
    try:
        node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
        if node_item_id is None:
            raise ValueError("node_item_id is required.")
        node_item = NodeItem.objects.get(id=node_item_id)

        parquet_file_id = _resolve_parquet_file_id(node_item, form_data)
        df = _load_dataframe(parquet_file_id)
        parquet_doc = Document.objects.get(id=parquet_file_id)

        schema_extra = execute_feature_schema(df, form_data, node_item)
        return _build_response_data(
            df,
            form_data,
            node_item,
            parquet_doc,
            schema_extra=schema_extra,
        )
    except Document.DoesNotExist:
        raise ValueError("Parquet document for input data does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"An error occurred: {e}") from e
