"""
Flatten nested list-of-objects columns into one row per element, merged with parent fields.

formData:
  nested_columns / nestedColumns — ordered columns to explode (each cell is a list of dicts).
  input_data — optional; parquet_file_id / html_table override (same snapshot as UI).
"""
import io
import json
from typing import Any, Dict, List, Mapping, MutableMapping, Sequence

import pandas as pd
from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.miscellaneous.python_code import _load_input_dataframe
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)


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
    if isinstance(obj, dict):
        return dict(obj)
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
            try:
                seq = _cell_to_sequence(row[col])
            except ValueError:
                raise
            except Exception as e:
                raise ValueError(f'Failed to read nested column "{col}": {e}') from e
            if not seq:
                rows_out.append(dict(parent))
                continue
            for item in seq:
                merged: MutableMapping[str, Any] = dict(parent)
                merged.update(_row_object_as_dict(item))
                rows_out.append(merged)
        out = pd.DataFrame(rows_out)
    return out


def _persist_parquet(node_item: NodeItem, output_df: pd.DataFrame) -> Document:
    parquet_buffer = io.BytesIO()
    output_df.to_parquet(parquet_buffer, index=False, engine="pyarrow")
    parquet_buffer.seek(0)

    collection, _ = Collection.objects.get_or_create(name="Parquet")
    parquet_filename = f"{node_item.html_id}.parquet"

    existing_doc = Document.objects.filter(
        title=node_item.html_id, collection=collection
    ).first()

    parquet_file = ContentFile(parquet_buffer.read(), name=parquet_filename)

    if existing_doc:
        existing_doc.file.save(parquet_filename, parquet_file, save=True)
        return existing_doc
    return Document.objects.create(
        title=node_item.html_id,
        file=parquet_file,
        collection=collection,
    )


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
    parquet_doc = _persist_parquet(node_item, output_df)

    preview_max_rows = resolve_preview_max_rows(form_data)
    plotly_figure = dataframe_to_plotly_table(output_df, max_rows=preview_max_rows)

    return {
        "plotly_figure": plotly_figure,
        "figure": plotly_figure,
        "preview_max_rows": preview_max_rows,
        "max_rows": preview_max_rows,
        "stats": {
            "rows": len(output_df),
            "columns": len(output_df.columns),
            "column_names": list(output_df.columns),
        },
        "parquet_file_id": parquet_doc.id,
        "parquet_file_url": parquet_doc.file.url,
        "parquet_file_title": parquet_doc.title,
    }
