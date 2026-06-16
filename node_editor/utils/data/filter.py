import io
import re

import numpy as np
import pandas as pd
from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)


def _operator_aliases():
    return {
        "eq": "equals",
        "==": "equals",
        "equal": "equals",
        "equals": "equals",
        "ne": "not_equals",
        "!=": "not_equals",
        "not_equal": "not_equals",
        "not_equals": "not_equals",
        "notequals": "not_equals",
        "gt": "greater_than",
        ">": "greater_than",
        "greater_than": "greater_than",
        "greaterthan": "greater_than",
        "lt": "less_than",
        "<": "less_than",
        "less_than": "less_than",
        "lessthan": "less_than",
        "contains": "contains",
        "contain": "contains",
        "contains_text": "contains",
        "startswith": "starts_with",
        "starts_with": "starts_with",
        "starts_with_text": "starts_with",
        "endswith": "ends_with",
        "ends_with": "ends_with",
        "ends_with_text": "ends_with",
    }


def normalize_filter_operator(raw):
    if raw is None:
        return None
    key = str(raw).strip().lower().replace(" ", "_").replace("-", "_")
    return _operator_aliases().get(key, key)


def _series_as_string(s):
    return s.astype("string").fillna("")


def _try_parse_number(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (int, np.integer, float, np.floating)) and not isinstance(val, bool):
        return float(val) if isinstance(val, float) or isinstance(val, np.floating) else int(val)
    s = str(val).strip()
    if s == "":
        return None
    try:
        n = pd.to_numeric(s, errors="coerce")
        if pd.isna(n):
            return None
        if float(n).is_integer():
            return int(n)
        return float(n)
    except (TypeError, ValueError):
        return None


def _try_parse_datetime(val):
    if val is None:
        return None
    s = str(val).strip()
    if s == "":
        return None
    try:
        return pd.Timestamp(s)
    except (ValueError, TypeError):
        return None


def _compare_values_for_equals(series, filter_value):
    """Compare filter_value (often a string from JSON) to series values using column dtype hints."""
    col = series
    fv = filter_value
    if fv is None:
        return col.isna()

    # Strict boolean dtype: allow common string forms from the frontend
    if pd.api.types.is_bool_dtype(col):
        lowered = str(fv).strip().lower()
        if lowered in ("true", "1", "yes"):
            return col == True
        if lowered in ("false", "0", "no"):
            return col == False

    # Numeric column (including nullable Int64, Float64, etc.)
    if pd.api.types.is_numeric_dtype(col):
        num = _try_parse_number(fv)
        if num is not None:
            s_num = pd.to_numeric(col, errors="coerce")
            if isinstance(num, (int, np.integer)) and not isinstance(num, (bool, np.bool_)):
                return s_num == num
            out = np.isclose(
                s_num.astype(float, copy=False), float(num), equal_nan=True
            )
            return pd.Series(out, index=col.index)

    # Datetime-like
    if pd.api.types.is_datetime64_any_dtype(col):
        ts = _try_parse_datetime(fv)
        if ts is not None:
            return col == ts

    # Object columns that are numeric strings: compare as numbers when possible
    if col.dtype == object or pd.api.types.is_string_dtype(col):
        num = _try_parse_number(fv)
        if num is not None:
            s_num = pd.to_numeric(col, errors="coerce")
            if s_num.notna().any():
                out = np.isclose(
                    s_num.astype(float, copy=False), float(num), equal_nan=True
                )
                return pd.Series(out, index=col.index)

    # Default: string equality (trim frontend string)
    left = _series_as_string(col)
    right = str(fv).strip()
    return left == right


def _mask_numeric_compare(series, filter_value, op):
    """Greater / less than using numeric coercion when possible."""
    num_val = _try_parse_number(filter_value)
    s = pd.to_numeric(series, errors="coerce")
    if num_val is not None and s.notna().any():
        v = float(num_val) if isinstance(num_val, float) else num_val
        if op == "greater_than":
            return s > v
        return s < v

    # Datetime
    if pd.api.types.is_datetime64_any_dtype(series):
        ts = _try_parse_datetime(filter_value)
        if ts is not None:
            if op == "greater_than":
                return series > ts
            return series < ts

    # Lexicographic on string form
    left = _series_as_string(series)
    right = str(filter_value).strip()
    if op == "greater_than":
        return left > right
    return left < right


def build_filter_mask(df, column, operator, filter_value):
    if column not in df.columns:
        raise ValueError(f'Column not found in data: "{column}"')

    op = normalize_filter_operator(operator)
    if op not in (
        "equals",
        "not_equals",
        "greater_than",
        "less_than",
        "contains",
        "starts_with",
        "ends_with",
    ):
        raise ValueError(f'Unsupported filter operator: "{operator}"')

    s = df[column]

    if op == "equals":
        return _compare_values_for_equals(s, filter_value)
    if op == "not_equals":
        return ~_compare_values_for_equals(s, filter_value)
    if op == "greater_than":
        return _mask_numeric_compare(s, filter_value, "greater_than")
    if op == "less_than":
        return _mask_numeric_compare(s, filter_value, "less_than")

    needle = "" if filter_value is None else str(filter_value)
    str_s = _series_as_string(s)

    if op == "contains":
        if needle == "":
            return pd.Series(True, index=df.index)
        escaped = re.escape(needle)
        return str_s.str.contains(escaped, case=False, na=False, regex=True)
    if op == "starts_with":
        if needle == "":
            return pd.Series(True, index=df.index)
        lo = str_s.str.lower()
        return lo.str.startswith(needle.lower(), na=False)
    if op == "ends_with":
        if needle == "":
            return pd.Series(True, index=df.index)
        lo = str_s.str.lower()
        return lo.str.endswith(needle.lower(), na=False)

    raise ValueError(f'Unsupported filter operator: "{operator}"')


def init_filter_from_parent(node_item):
    """On connection: copy parent's parquet to this node and set preview."""
    if not node_item.parent:
        return {
            "html_table": "",
            "stats": {"rows": 0, "columns": 0, "column_names": []},
            "message": "No parent connected.",
        }

    parent_response = node_item.parent.response_data or {}
    parquet_file_id = parent_response.get("parquet_file_id")

    if parquet_file_id is None:
        return {
            "html_table": "",
            "stats": {"rows": 0, "columns": 0, "column_names": []},
            "message": "Run the parent node first.",
        }

    try:
        parquet_doc = Document.objects.get(id=parquet_file_id)
    except Document.DoesNotExist:
        return {
            "html_table": "",
            "stats": {"rows": 0, "columns": 0, "column_names": []},
            "message": "Parent parquet document not found.",
        }

    with parquet_doc.file.open(mode="rb") as f:
        df = pd.read_parquet(f)

    parquet_buffer = io.BytesIO()
    df.to_parquet(parquet_buffer, index=False, engine="pyarrow")
    parquet_buffer.seek(0)

    collection, _ = Collection.objects.get_or_create(name="Parquet")
    parquet_filename = f"{node_item.html_id}.parquet"

    existing_doc = Document.objects.filter(
        title=node_item.html_id,
        collection=collection,
    ).first()

    parquet_file = ContentFile(parquet_buffer.read(), name=parquet_filename)

    if existing_doc:
        existing_doc.file.save(parquet_filename, parquet_file, save=True)
        parquet_doc = existing_doc
    else:
        parquet_doc = Document.objects.create(
            title=node_item.html_id,
            file=parquet_file,
            collection=collection,
        )

    preview_max_rows = resolve_preview_max_rows(node_item.formData)
    plotly_figure = dataframe_to_plotly_table(df, max_rows=preview_max_rows)

    return {
        "plotly_figure": plotly_figure,
        "figure": plotly_figure,
        "preview_max_rows": preview_max_rows,
        "max_rows": preview_max_rows,
        "stats": {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
        },
        "parquet_file_id": parquet_doc.id,
        "parquet_file_url": parquet_doc.file.url,
        "parquet_file_title": parquet_doc.title,
    }


def filter_dataframe(form_data):
    """
    Read parent's parquet, apply a single-column filter, write result to this node's parquet.
    form_data: filter_column, filter_operator, filter_value (often strings from the frontend).
    """
    try:
        node_item_id = form_data.get("node_item_id")
        node_item = NodeItem.objects.get(id=node_item_id)

        if not node_item.parent:
            raise ValueError(
                "No input data. Connect this node to a data source first."
            )
        parent_response = node_item.parent.response_data or {}
        parquet_file_id = parent_response.get("parquet_file_id")
        if parquet_file_id is None:
            raise ValueError("No input data. Run the parent node first.")

        column = form_data.get("filter_column")
        if not column:
            raise ValueError("No filter column selected.")

        operator = form_data.get("filter_operator")
        filter_value = form_data.get("filter_value")

        parquet_doc = Document.objects.get(id=parquet_file_id)
        with parquet_doc.file.open(mode="rb") as f:
            df = pd.read_parquet(f)

        mask = build_filter_mask(df, column, operator, filter_value)
        df_out = df.loc[mask].copy()

        parquet_buffer = io.BytesIO()
        df_out.to_parquet(parquet_buffer, index=False, engine="pyarrow")
        parquet_buffer.seek(0)

        collection, _ = Collection.objects.get_or_create(name="Parquet")
        parquet_filename = f"{node_item.html_id}.parquet"

        existing_doc = Document.objects.filter(
            title=node_item.html_id,
            collection=collection,
        ).first()

        parquet_file = ContentFile(parquet_buffer.read(), name=parquet_filename)

        if existing_doc:
            existing_doc.file.save(parquet_filename, parquet_file, save=True)
            out_doc = existing_doc
        else:
            out_doc = Document.objects.create(
                title=node_item.html_id,
                file=parquet_file,
                collection=collection,
            )

        preview_max_rows = resolve_preview_max_rows(form_data)
        plotly_figure = dataframe_to_plotly_table(df_out, max_rows=preview_max_rows)

        return {
            "plotly_figure": plotly_figure,
            "figure": plotly_figure,
            "preview_max_rows": preview_max_rows,
            "max_rows": preview_max_rows,
            "stats": {
                "rows": len(df_out),
                "columns": len(df_out.columns),
                "column_names": list(df_out.columns),
            },
            "parquet_file_id": out_doc.id,
            "parquet_file_url": out_doc.file.url,
            "parquet_file_title": out_doc.title,
        }

    except Document.DoesNotExist:
        raise ValueError(f"Parquet document with id {parquet_file_id} does not exist.")
    except NodeItem.DoesNotExist:
        raise ValueError(f"NodeItem with id {node_item_id} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}")
