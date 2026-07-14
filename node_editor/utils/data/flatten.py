"""
Flatten nested list-of-objects columns into one row per element, merged with parent fields.

formData:
  nested_columns / nestedColumns — ordered columns to explode (each cell is a list of dicts).
  input_data — optional; parquet_file_id / html_table override (same snapshot as UI).
"""
import json
from typing import Any, Dict, List, Mapping, MutableMapping, Sequence

import pandas as pd

from node_editor.models import NodeItem
from node_editor.utils.data.get_api import persist_node_parquet
from node_editor.utils.miscellaneous.python_code import _load_input_dataframe
from node_editor.utils.plotly_table import table_preview_payload


def _pick_nested_columns(form_data: dict) -> List[str]:
    raw = form_data.get("nested_columns")
    if raw is None:
        raw = form_data.get("nestedColumns")
    if raw is None:
        return []
    if isinstance(raw, str):
        s = raw.strip()
        return [s] if s else []
    return [str(c) for c in raw]


def _cell_to_sequence(value: Any) -> Sequence[Any]:
    """Return a sequence of row objects from a cell (list, JSON string, ndarray, single dict)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Nested column cell must be a JSON array of objects; invalid JSON: {e}"
            ) from e
        return _parsed_sequence(parsed)
    if hasattr(value, "tolist"):
        try:
            parsed = value.tolist()
        except Exception:
            parsed = value
        return _parsed_sequence(parsed)
    return _parsed_sequence(value)


def _parsed_sequence(value: Any) -> Sequence[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        return [value]
    raise ValueError(
        f"Nested column cell must be a list or dict; got {type(value).__name__}"
    )


def _row_object_as_dict(obj: Any) -> MutableMapping[str, Any]:
    if isinstance(obj, Mapping):
        return dict(obj)
    raise ValueError(
        f"Each element in a nested list must be an object (dict); got {type(obj).__name__}"
    )


def flatten_dataframe(df: pd.DataFrame, nested_columns: Sequence[str]) -> pd.DataFrame:
    """
    For each column in ``nested_columns`` (in order), explode list-of-dicts cells into
    multiple rows; parent columns are repeated and dict keys become columns.
    """
    if not nested_columns:
        raise ValueError("nested_columns must name at least one column to flatten.")
    out = df.copy()
    for col in nested_columns:
        if col not in out.columns:
            raise ValueError(f'Column not found in data: "{col}"')
        other_cols = [c for c in out.columns if c != col]
        rows_out: List[MutableMapping[str, Any]] = []
        for _, row in out.iterrows():
            parent = {c: row[c] for c in other_cols}
            seq = _cell_to_sequence(row[col])
            if not seq:
                rows_out.append(dict(parent))
                continue
            for item in seq:
                merged: MutableMapping[str, Any] = dict(parent)
                merged.update(_row_object_as_dict(item))
                rows_out.append(merged)
        out = pd.DataFrame(rows_out)
    return out


def flatten(form_data: dict) -> Dict[str, Any]:
    """Load upstream DataFrame, flatten ``nested_columns``, write Parquet for this node."""
    node_item_id = form_data.get("node_item_id")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")

    nested_columns = _pick_nested_columns(form_data)
    if not nested_columns:
        raise ValueError(
            "nested_columns (or nestedColumns) is required: an ordered list of columns to explode."
        )

    try:
        node_item = NodeItem.objects.get(id=node_item_id)
    except NodeItem.DoesNotExist:
        raise ValueError(f"NodeItem with id {node_item_id} does not exist.") from None

    df, err = _load_input_dataframe(form_data)
    if err is not None:
        raise ValueError(err.get("error", "Failed to load input data."))
    if df is None:
        raise ValueError("Failed to load input data.")

    output_df = flatten_dataframe(df, nested_columns)
    parquet_doc = persist_node_parquet(node_item, output_df)

    return {
        **table_preview_payload(output_df, form_data),
        "stats": {
            "rows": len(output_df),
            "columns": len(output_df.columns),
            "column_names": list(output_df.columns),
        },
        "parquet_file_id": parquet_doc.id,
        "parquet_file_url": parquet_doc.file.url,
        "parquet_file_title": parquet_doc.title,
    }
