import re

import numpy as np
import pandas as pd
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.data.get_api import persist_node_parquet
from node_editor.utils.plotly_table import table_preview_payload

_OPERATOR_ALIASES = {
    "eq": "equals",
    "==": "equals",
    "equal": "equals",
    "equals": "equals",
    "ne": "not_equals",
    "!=": "not_equals",
    "not_equal": "not_equals",
    "not_equals": "not_equals",
    "notequals": "not_equals",
    "gte": "greater_than_or_equal",
    "ge": "greater_than_or_equal",
    ">=": "greater_than_or_equal",
    "greater_than_or_equal": "greater_than_or_equal",
    "greaterthanorequal": "greater_than_or_equal",
    "gt": "greater_than_or_equal",
    ">": "greater_than_or_equal",
    "greater_than": "greater_than_or_equal",
    "greaterthan": "greater_than_or_equal",
    "lte": "less_than_or_equal",
    "le": "less_than_or_equal",
    "<=": "less_than_or_equal",
    "less_than_or_equal": "less_than_or_equal",
    "lessthanorequal": "less_than_or_equal",
    "lt": "less_than_or_equal",
    "<": "less_than_or_equal",
    "less_than": "less_than_or_equal",
    "lessthan": "less_than_or_equal",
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

_SUPPORTED_OPS = frozenset({
    "equals",
    "not_equals",
    "greater_than_or_equal",
    "less_than_or_equal",
    "contains",
    "starts_with",
    "ends_with",
})

_COMPARISON_OPS_REQUIRING_VALUE = frozenset({
    "greater_than_or_equal",
    "less_than_or_equal",
})


def normalize_filter_operator(raw):
    if raw is None:
        return None
    key = str(raw).strip().lower().replace(" ", "_").replace("-", "_")
    return _OPERATOR_ALIASES.get(key, key)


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


def _numeric_equals_mask(series, num):
    s_num = pd.to_numeric(series, errors="coerce")
    if isinstance(num, (int, np.integer)) and not isinstance(num, (bool, np.bool_)):
        return s_num == num
    out = np.isclose(
        s_num.astype(float, copy=False), float(num), equal_nan=True
    )
    return pd.Series(out, index=series.index)


def _compare_values_for_equals(series, filter_value):
    """Compare filter_value (often a string from JSON) to series values using column dtype hints."""
    if filter_value is None:
        return series.isna()

    if pd.api.types.is_bool_dtype(series):
        lowered = str(filter_value).strip().lower()
        if lowered in ("true", "1", "yes"):
            return series == True
        if lowered in ("false", "0", "no"):
            return series == False

    if pd.api.types.is_numeric_dtype(series):
        num = _try_parse_number(filter_value)
        if num is not None:
            return _numeric_equals_mask(series, num)

    if pd.api.types.is_datetime64_any_dtype(series):
        ts = _try_parse_datetime(filter_value)
        if ts is not None:
            return series == ts

    if series.dtype == object or pd.api.types.is_string_dtype(series):
        num = _try_parse_number(filter_value)
        if num is not None:
            s_num = pd.to_numeric(series, errors="coerce")
            if s_num.notna().any():
                return _numeric_equals_mask(series, num)

    left = _series_as_string(series)
    return left == str(filter_value).strip()


def _apply_ordered_compare(left, right, op):
    if op == "greater_than_or_equal":
        return left >= right
    return left <= right


def _mask_numeric_compare(series, filter_value, op):
    """Greater / less than or equal using numeric coercion when possible."""
    num_val = _try_parse_number(filter_value)
    s = pd.to_numeric(series, errors="coerce")
    if num_val is not None and s.notna().any():
        v = float(num_val) if isinstance(num_val, float) else num_val
        return _apply_ordered_compare(s, v, op)

    if pd.api.types.is_datetime64_any_dtype(series):
        ts = _try_parse_datetime(filter_value)
        if ts is not None:
            return _apply_ordered_compare(series, ts, op)

    left = _series_as_string(series)
    right = str(filter_value).strip()
    return _apply_ordered_compare(left, right, op)


def build_filter_mask(df, column, operator, filter_value):
    if column not in df.columns:
        raise ValueError(f'Column not found in data: "{column}"')

    op = normalize_filter_operator(operator)
    if op not in _SUPPORTED_OPS:
        raise ValueError(f'Unsupported filter operator: "{operator}"')

    if op in _COMPARISON_OPS_REQUIRING_VALUE and (
        filter_value is None or str(filter_value).strip() == ""
    ):
        raise ValueError(
            f'Filter operator "{operator}" requires a value for column "{column}".'
        )

    s = df[column]

    if op == "equals":
        return _compare_values_for_equals(s, filter_value)
    if op == "not_equals":
        return ~_compare_values_for_equals(s, filter_value)
    if op in _COMPARISON_OPS_REQUIRING_VALUE:
        return _mask_numeric_compare(s, filter_value, op)

    needle = "" if filter_value is None else str(filter_value)
    str_s = _series_as_string(s)

    if op == "contains":
        if needle == "":
            return pd.Series(True, index=df.index)
        return str_s.str.contains(re.escape(needle), case=False, na=False, regex=True)
    if op == "starts_with":
        if needle == "":
            return pd.Series(True, index=df.index)
        return str_s.str.lower().str.startswith(needle.lower(), na=False)
    if op == "ends_with":
        if needle == "":
            return pd.Series(True, index=df.index)
        return str_s.str.lower().str.endswith(needle.lower(), na=False)


def parse_filter_conditions(form_data):
    """Return ordered AND conditions from filter_pipeline or legacy single-field form data."""
    if not form_data or not isinstance(form_data, dict):
        return []

    pipeline = form_data.get("filter_pipeline")
    if pipeline is None:
        pipeline = form_data.get("filterPipeline")

    conditions = []
    if isinstance(pipeline, list):
        for item in pipeline:
            if not isinstance(item, dict):
                continue
            column = item.get("column") or item.get("filter_column")
            if not column:
                continue
            operator = item.get("operator") or item.get("filter_operator")
            value = item.get("value") if "value" in item else item.get("filter_value")
            conditions.append({
                "column": column,
                "operator": operator,
                "value": value,
            })

    if conditions:
        return conditions

    column = form_data.get("filter_column")
    if column:
        return [{
            "column": column,
            "operator": form_data.get("filter_operator"),
            "value": form_data.get("filter_value"),
        }]

    return []


def apply_filter_pipeline(df, conditions):
    if not conditions:
        raise ValueError("No filter conditions configured.")

    mask = pd.Series(True, index=df.index)
    for condition in conditions:
        mask &= build_filter_mask(
            df,
            condition["column"],
            condition["operator"],
            condition.get("value"),
        )
    return df.loc[mask].copy()


def _empty_init_response(message):
    return {
        "html_table": "",
        "stats": {"rows": 0, "columns": 0, "column_names": []},
        "message": message,
    }


def _node_parquet_response(df, form_data, parquet_doc):
    return {
        **table_preview_payload(df, form_data),
        "stats": {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
        },
        "parquet_file_id": parquet_doc.id,
        "parquet_file_url": parquet_doc.file.url,
        "parquet_file_title": parquet_doc.title,
    }


def init_filter_from_parent(node_item):
    """On connection: copy parent's parquet to this node and set preview."""
    if not node_item.parent:
        return _empty_init_response("No parent connected.")

    parent_response = node_item.parent.response_data or {}
    parquet_file_id = parent_response.get("parquet_file_id")

    if parquet_file_id is None:
        return _empty_init_response("Run the parent node first.")

    try:
        parquet_doc = Document.objects.get(id=parquet_file_id)
    except Document.DoesNotExist:
        return _empty_init_response("Parent parquet document not found.")

    with parquet_doc.file.open(mode="rb") as f:
        df = pd.read_parquet(f)

    out_doc = persist_node_parquet(node_item, df)
    return _node_parquet_response(df, node_item.formData, out_doc)


def filter_dataframe(form_data):
    """
    Read parent's parquet, apply chained AND filter conditions, write result parquet.
    form_data: filter_pipeline (preferred) or legacy filter_column / filter_operator / filter_value.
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

        conditions = parse_filter_conditions(form_data)
        if not conditions:
            raise ValueError("No filter conditions configured.")

        parquet_doc = Document.objects.get(id=parquet_file_id)
        with parquet_doc.file.open(mode="rb") as f:
            df = pd.read_parquet(f)

        df_out = apply_filter_pipeline(df, conditions)

        out_doc = persist_node_parquet(node_item, df_out)
        return _node_parquet_response(df_out, form_data, out_doc)

    except Document.DoesNotExist:
        raise ValueError(f"Parquet document with id {parquet_file_id} does not exist.")
    except NodeItem.DoesNotExist:
        raise ValueError(f"NodeItem with id {node_item_id} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
