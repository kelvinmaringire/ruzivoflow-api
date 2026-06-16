import io
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)

# Canonical aggregation node payload (AggregationNodePanel): snake_case keys
# pivot_mode, pivot_rows, pivot_columns, pivot_values, pivot_aggfunc,
# group_by, aggregation_rules, post_aggregation_filter, sort_column,
# sort_descending, limit_rows, custom_expressions, time_bucket_column,
# time_bucket, node_item_id. Optional: aggregation_mode / aggregationMode.

_TIME_FREQ = {
    "day": "D",
    "daily": "D",
    "d": "D",
    "week": "W",
    "weekly": "W",
    "w": "W",
    "month": "MS",
    "monthly": "MS",
    "m": "MS",
}

_OP_CANON = {
    "sum": "sum",
    "mean": "mean",
    "avg": "mean",
    "average": "mean",
    "median": "median",
    "min": "min",
    "max": "max",
    "count": "count",
    "nunique": "nunique",
    "distinct": "nunique",
    "std": "std",
    "stdev": "std",
    "var": "var",
    "variance": "var",
    "first": "first",
    "last": "last",
}


def _pick(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _truthy(v) -> bool:
    if v is True:
        return True
    if v is False or v is None:
        return False
    if isinstance(v, (int, float)) and v == 1:
        return True
    s = str(v).strip().lower()
    return s in ("1", "true", "yes", "on")


def _is_pivot_mode(form_data: dict) -> bool:
    """
    Frontend may send aggregation_mode: 'pivot'; legacy payloads use pivot_mode: true.
    When aggregation_mode is set to a known value, it wins over pivot_mode.
    """
    mode = _pick(form_data, "aggregation_mode", "aggregationMode")
    if mode is not None and str(mode).strip() != "":
        m = str(mode).strip().lower().replace("-", "_")
        if m == "pivot":
            return True
        if m in ("groupby", "group_by", "group"):
            return False
    return _truthy(_pick(form_data, "pivot_mode", "pivotMode", default=False))


def _normalize_op(raw: Any) -> str:
    if raw is None:
        raise ValueError("Aggregation operation is missing.")
    key = str(raw).strip().lower()
    op = _OP_CANON.get(key)
    if not op:
        raise ValueError(f'Unsupported aggregation operation: "{raw}"')
    return op


def _stats_dtypes(df: pd.DataFrame) -> Dict[str, str]:
    """Column name -> dtype string (for upstream stats; frontend time-bucket picker)."""
    return {str(c): str(df[c].dtype) for c in df.columns}


def _eval_custom_expression(df: pd.DataFrame, expression: str) -> Any:
    """
    Row-wise column expression for custom_expressions. Uses numexpr only so the
    string cannot run arbitrary Python (unlike engine='python').
    """
    try:
        return df.eval(expression, engine="numexpr")
    except ImportError as e:
        raise ValueError(
            "Custom expressions require the numexpr package (install numexpr)."
        ) from e


def _persist_parquet(node_item: NodeItem, df: pd.DataFrame) -> Document:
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
        return existing_doc

    return Document.objects.create(
        title=node_item.html_id,
        file=parquet_file,
        collection=collection,
    )


def init_aggregation_from_parent(node_item: NodeItem) -> dict:
    """On connection: copy parent's parquet to this node and set preview (same pattern as filter)."""
    if not node_item.parent:
        return {
            "html_table": "",
            "stats": {"rows": 0, "columns": 0, "column_names": [], "dtypes": {}},
            "message": "No parent connected.",
        }

    parent_response = node_item.parent.response_data or {}
    parquet_file_id = parent_response.get("parquet_file_id")

    if parquet_file_id is None:
        return {
            "html_table": "",
            "stats": {"rows": 0, "columns": 0, "column_names": [], "dtypes": {}},
            "message": "Run the parent node first.",
        }

    try:
        parquet_doc = Document.objects.get(id=parquet_file_id)
    except Document.DoesNotExist:
        return {
            "html_table": "",
            "stats": {"rows": 0, "columns": 0, "column_names": [], "dtypes": {}},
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
            "dtypes": _stats_dtypes(df),
        },
        "parquet_file_id": parquet_doc.id,
        "parquet_file_url": parquet_doc.file.url,
        "parquet_file_title": parquet_doc.title,
    }


def _apply_custom_expressions(df: pd.DataFrame, rows: Optional[List[dict]]) -> pd.DataFrame:
    if not rows:
        return df
    if not isinstance(rows, list):
        raise ValueError("custom_expressions must be a list.")
    out = df.copy()
    for row in rows:
        if not isinstance(row, dict):
            continue
        out_col = _pick(row, "output_column", "outputColumn")
        expression = (row.get("expression") or "").strip()
        if not out_col or not expression:
            continue
        try:
            out[str(out_col)] = _eval_custom_expression(out, expression)
        except Exception as e:
            raise ValueError(
                f'Custom expression failed for output column "{out_col}": {e}'
            ) from e
    return out


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.columns, pd.MultiIndex):
        return df
    flat = []
    for col in df.columns:
        if isinstance(col, tuple):
            parts = [str(p) for p in col if str(p) not in ("", "nan", "None")]
            flat.append("_".join(parts) if parts else "value")
        else:
            flat.append(str(col))
    out = df.copy()
    out.columns = flat
    # de-duplicate column names while keeping order
    seen = {}
    unique = []
    for c in flat:
        n = seen.get(c, 0)
        seen[c] = n + 1
        unique.append(c if n == 0 else f"{c}_{n}")
    out.columns = unique
    return out


def _run_pivot(
    df: pd.DataFrame, form_data: dict
) -> pd.DataFrame:
    # Frontend primary: pivot_rows / pivot_columns / pivot_values / pivot_aggfunc
    index = _pick(form_data, "pivot_rows", "pivotRows", "pivot_index", "pivotIndex")
    if index is None:
        index = []
    elif isinstance(index, str):
        index = [index] if index.strip() else []
    else:
        index = [x for x in list(index) if x is not None and str(x).strip()]
    if not index:
        raise ValueError("Pivot mode requires at least one row key (pivot_rows).")
    columns = _pick(form_data, "pivot_columns", "pivotColumns")
    if columns is None or columns == "":
        pivot_cols = None
    elif isinstance(columns, str):
        pivot_cols = [columns] if str(columns).strip() else None
    else:
        pivot_cols = [x for x in list(columns) if x is not None and str(x).strip()]
        if not pivot_cols:
            pivot_cols = None

    values = _pick(form_data, "pivot_values", "pivotValues")
    if values is None:
        raise ValueError("Pivot mode requires at least one value column (pivot_values).")
    if isinstance(values, str):
        vals = [values] if str(values).strip() else []
    else:
        vals = [x for x in list(values) if x is not None and str(x).strip()]
    if not vals:
        raise ValueError("Pivot mode requires at least one value column (pivot_values).")

    agg_raw = _pick(form_data, "pivot_aggfunc", "pivotAggfunc", default="sum")
    aggfunc = _normalize_op(agg_raw)

    for c in list(index) + (list(pivot_cols) if pivot_cols else []) + vals:
        if c not in df.columns:
            raise ValueError(f'Pivot: column not found in data: "{c}"')

    pt = pd.pivot_table(
        df,
        index=list(index) if index else None,
        columns=pivot_cols,
        values=vals,
        aggfunc=aggfunc,
        fill_value=None,
    )
    if index:
        pt = pt.reset_index()
    else:
        pt = pt.reset_index(drop=True)
    return _flatten_columns(pt)


def _build_named_aggs(
    rules: List[dict], df: pd.DataFrame
) -> Tuple[Dict[str, pd.NamedAgg], List[str]]:
    """Returns {output_name: NamedAgg(...)} and list of base columns used."""
    named: Dict[str, pd.NamedAgg] = {}
    base_cols = []

    for i, rule in enumerate(rules):
        if not isinstance(rule, dict):
            continue
        col = rule.get("column")
        if not col or col not in df.columns:
            raise ValueError(f'Aggregation rule #{i + 1}: column not found: "{col}"')
        op = _normalize_op(rule.get("operation"))
        out = _pick(rule, "output_column", "outputColumn")
        if out:
            name = str(out).strip()
        else:
            name = f"{col}_{op}"
        base = name
        suffix = 0
        while name in named:
            suffix += 1
            name = f"{base}_{suffix}"
        named[name] = pd.NamedAgg(column=col, aggfunc=op)
        base_cols.append(col)

    if not named:
        raise ValueError("Add at least one aggregation rule (column + operation).")
    return named, base_cols


def _run_groupby_agg(df: pd.DataFrame, form_data: dict) -> pd.DataFrame:
    rules = _pick(form_data, "aggregation_rules", "aggregationRules")
    if rules is None:
        rules = []
    if not isinstance(rules, list):
        raise ValueError("aggregation_rules must be a list.")

    group_by = _pick(form_data, "group_by", "groupBy")
    if group_by is None:
        group_by = []
    if isinstance(group_by, str):
        group_by = [group_by] if group_by.strip() else []
    else:
        group_by = list(group_by or [])

    time_col = _pick(form_data, "time_bucket_column", "timeBucketColumn")
    time_bucket = _pick(form_data, "time_bucket", "timeBucket")
    if time_bucket and not time_col:
        raise ValueError("time_bucket requires time_bucket_column.")
    if time_col and time_col not in df.columns:
        raise ValueError(f'time_bucket_column not found in data: "{time_col}"')

    named_aggs, _ = _build_named_aggs(rules, df)

    if time_col and time_bucket:
        freq = _TIME_FREQ.get(str(time_bucket).strip().lower())
        if not freq:
            raise ValueError(
                f'Unsupported time_bucket: "{time_bucket}". Use day, week, or month.'
            )
        work = df.copy()
        work[time_col] = pd.to_datetime(work[time_col], errors="coerce")
        gb_keys: List[Any] = []
        for c in group_by:
            if c == time_col:
                continue
            if c not in work.columns:
                raise ValueError(f'Group by column not found in data: "{c}"')
            gb_keys.append(c)
        gb_keys.append(pd.Grouper(key=time_col, freq=freq))
        gb = work.groupby(gb_keys, dropna=False)
    else:
        if not group_by:
            raise ValueError(
                "Provide at least one group_by column, or use pivot mode / time bucketing."
            )
        for c in group_by:
            if c not in df.columns:
                raise ValueError(f'Group by column not found in data: "{c}"')
        gb = df.groupby(group_by, dropna=False)

    out = gb.agg(**named_aggs).reset_index()
    return out


def _post_process(df: pd.DataFrame, form_data: dict) -> pd.DataFrame:
    out = df

    filt = _pick(form_data, "post_aggregation_filter", "postAggregationFilter")
    if filt and str(filt).strip():
        try:
            out = out.query(str(filt).strip(), engine="numexpr")
        except ImportError as e:
            raise ValueError(
                "post_aggregation_filter requires numexpr (install numexpr)."
            ) from e
        except Exception as e:
            raise ValueError(f"post_aggregation_filter is invalid: {e}") from e

    sort_col = _pick(form_data, "sort_column", "sortColumn")
    if sort_col and str(sort_col).strip():
        col = str(sort_col).strip()
        if col not in out.columns:
            raise ValueError(f'sort_column not found in aggregated data: "{col}"')
        ascending = not _truthy(_pick(form_data, "sort_descending", "sortDescending", default=False))
        out = out.sort_values(by=col, ascending=ascending)

    limit = _pick(form_data, "limit_rows", "limitRows")
    if limit is not None and str(limit).strip() != "":
        try:
            n = int(limit)
        except (TypeError, ValueError):
            raise ValueError("limit_rows must be an integer.")
        if n > 0:
            out = out.head(n)

    return out.reset_index(drop=True)


def aggregate_dataframe(form_data: dict) -> dict:
    """
    Read parent's parquet, aggregate (groupby / pivot / time bucket), write parquet for this node.

    Payload matches AggregationNodePanel: snake_case fields; camelCase aliases supported.
    Pivot: pivot_mode or aggregation_mode 'pivot'; layout from pivot_rows / pivot_columns /
    pivot_values / pivot_aggfunc.
    """
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    if not node_item.parent:
        raise ValueError("No input data. Connect this node to a data source first.")

    parent_response = node_item.parent.response_data or {}
    parquet_file_id = parent_response.get("parquet_file_id")
    if parquet_file_id is None:
        raise ValueError("No input data. Run the parent node first.")

    parquet_doc = Document.objects.get(id=parquet_file_id)
    with parquet_doc.file.open(mode="rb") as f:
        df = pd.read_parquet(f)

    custom_exprs = _pick(form_data, "custom_expressions", "customExpressions")
    if custom_exprs is None:
        custom_exprs = []
    elif not isinstance(custom_exprs, list):
        raise ValueError("custom_expressions must be a list.")
    df_work = _apply_custom_expressions(df, custom_exprs)

    pivot = _is_pivot_mode(form_data)
    if pivot:
        df_out = _run_pivot(df_work, form_data)
    else:
        df_out = _run_groupby_agg(df_work, form_data)

    df_out = _post_process(df_out, form_data)
    out_doc = _persist_parquet(node_item, df_out)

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
            "dtypes": _stats_dtypes(df_out),
        },
        "parquet_file_id": out_doc.id,
        "parquet_file_url": out_doc.file.url,
        "parquet_file_title": out_doc.title,
    }


def aggregation(form_data: dict) -> dict:
    """Dispatcher entry (original_id: aggregation)."""
    try:
        return aggregate_dataframe(form_data)
    except Document.DoesNotExist:
        raise ValueError("Parquet document for input data does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
