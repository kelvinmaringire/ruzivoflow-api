"""
Inspect (data profile) node — read-only profiling with pass-through parquet.

UI reads response_data.profile (fallback: data_profile).
"""
import io
import math
import re
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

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

_TOP_N = 10
_CARDINALITY_LOW = 10
_CARDINALITY_MEDIUM = 100
_SPARSE_NULL_PCT = 50.0
_NEAR_CONSTANT_PCT = 99.0
_Z_OUTLIER = 3.0
_HEATMAP_ROW_BINS = 20
_HEATMAP_MAX_COLS = 40
_MAX_OUTLIERS_PER_COL = 25


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    # np.bool_ before np.integer (numpy bool is a signed integer subclass).
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, (np.floating, float)):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, (np.ndarray,)):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, (pd.Series,)):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _is_null_cell(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    return False


def _value_key(value: Any) -> Any:
    """Hashable key for cells that may be lists, dicts, or ndarrays."""
    if _is_null_cell(value):
        return None
    if isinstance(value, np.ndarray):
        return ("__ndarray__", tuple(_value_key(v) for v in value.tolist()))
    if isinstance(value, (list, tuple)):
        return ("__seq__", tuple(_value_key(v) for v in value))
    if isinstance(value, dict):
        items = tuple(
            sorted((str(k), _value_key(v)) for k, v in value.items()),
        )
        return ("__dict__", items)
    if isinstance(value, pd.Series):
        return _value_key(value.tolist())
    try:
        hash(value)
        return value
    except TypeError:
        return ("__repr__", repr(value))


def _series_has_unhashable_values(series: pd.Series, sample: int = 200) -> bool:
    for value in series.dropna().head(sample):
        if isinstance(value, (np.ndarray, list, dict, pd.Series)):
            return True
        try:
            hash(value)
        except TypeError:
            return True
    return False


def _safe_nunique(series: pd.Series) -> int:
    if not _series_has_unhashable_values(series):
        try:
            return int(series.nunique(dropna=True))
        except TypeError:
            pass
    return len({_value_key(v) for v in series.dropna()})


def _safe_value_counts(
    series: pd.Series, top_n: Optional[int] = None
) -> List[Tuple[Any, int]]:
    if not _series_has_unhashable_values(series):
        try:
            counts = series.value_counts(dropna=True)
            if top_n is not None:
                counts = counts.head(top_n)
            return [(idx, int(cnt)) for idx, cnt in counts.items()]
        except TypeError:
            pass

    tallies: Counter = Counter()
    representatives: Dict[Any, Any] = {}
    for value in series.dropna():
        key = _value_key(value)
        tallies[key] += 1
        representatives.setdefault(key, value)

    ordered = tallies.most_common(top_n)
    return [(representatives[key], count) for key, count in ordered]


def _safe_duplicate_row_count(df: pd.DataFrame) -> int:
    try:
        return int(df.duplicated().sum())
    except TypeError:
        seen = set()
        duplicates = 0
        for row in df.itertuples(index=False, name=None):
            key = tuple(_value_key(v) for v in row)
            if key in seen:
                duplicates += 1
            else:
                seen.add(key)
        return duplicates


def _actual_type_label(dtype) -> str:
    return str(dtype)


def _normalize_category_key(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip().lower()
    return re.sub(r"[^a-z0-9]+", "", s)


def _infer_logical_type(series: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_float_dtype(series):
        non_null = series.dropna()
        if len(non_null) and np.all(np.equal(np.mod(non_null, 1), 0)):
            return "integer"
        return "float"
    if isinstance(series.dtype, pd.CategoricalDtype):
        return "categorical"
    if pd.api.types.is_numeric_dtype(series):
        return "float"

    non_null = series.dropna()
    if len(non_null) == 0:
        return "unknown"

    sample = non_null.head(200)
    if any(isinstance(v, (np.ndarray, list, dict)) for v in sample):
        return "nested"

    inferred = pd.api.types.infer_dtype(non_null, skipna=True)
    mapping = {
        "floating": "float",
        "integer": "integer",
        "boolean": "boolean",
        "datetime": "datetime",
        "datetime64": "datetime",
        "date": "datetime",
        "string": "string",
        "unicode": "string",
        "bytes": "string",
        "categorical": "categorical",
        "mixed": "mixed",
        "mixed-integer": "mixed",
        "mixed-integer-float": "mixed",
    }
    return mapping.get(inferred, "string")


def _logical_family(logical: str) -> str:
    if logical in ("integer", "float"):
        return "numeric"
    if logical == "datetime":
        return "datetime"
    if logical == "boolean":
        return "boolean"
    if logical == "categorical":
        return "categorical"
    if logical == "mixed":
        return "mixed"
    return "string"


def _stored_family(series: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if isinstance(series.dtype, pd.CategoricalDtype):
        return "categorical"
    return "string"


def _detect_mixed_types(series: pd.Series) -> bool:
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return False
    non_null = series.dropna().head(5000)
    if len(non_null) == 0:
        return False
    type_names = {type(v).__name__ for v in non_null}
    if len(type_names) > 1:
        return True
    numeric = pd.to_numeric(non_null.astype(str), errors="coerce")
    parsed = int(numeric.notna().sum())
    return 0 < parsed < len(non_null)


def _suggested_conversion(series: pd.Series, inferred: str) -> Optional[str]:
    stored = _stored_family(series)
    inf = _logical_family(inferred)
    if stored == inf:
        if inferred == "integer" and pd.api.types.is_float_dtype(series):
            return "integer"
        return None
    if stored == "string" and inf == "numeric":
        return "float"
    if stored == "string" and inf == "datetime":
        return "datetime"
    if stored == "string" and inf == "boolean":
        return "boolean"
    if stored == "numeric" and inf == "integer":
        return "integer"
    return None


def _cardinality_label(unique_count: int, row_count: int) -> str:
    if row_count <= 0:
        return "low"
    if unique_count <= _CARDINALITY_LOW:
        return "low"
    if unique_count <= _CARDINALITY_MEDIUM:
        return "medium"
    return "high"


def _format_span(delta: pd.Timedelta) -> str:
    days = int(delta.total_seconds() // 86400)
    if days >= 365:
        years = days // 365
        return f"{years} year{'s' if years != 1 else ''}"
    if days >= 30:
        months = days // 30
        return f"{months} month{'s' if months != 1 else ''}"
    if days >= 1:
        return f"{days} day{'s' if days != 1 else ''}"
    hours = int(delta.total_seconds() // 3600)
    if hours >= 1:
        return f"{hours} hour{'s' if hours != 1 else ''}"
    minutes = int(delta.total_seconds() // 60)
    return f"{minutes} minute{'s' if minutes != 1 else ''}"


def _find_near_duplicates(values: pd.Series, limit: int = 20) -> List[dict]:
    ranked = _safe_value_counts(values, top_n=500)
    keys = [val for val, _ in ranked]
    norm_map: Dict[str, List[Any]] = {}
    for v in keys:
        nk = _normalize_category_key(v)
        if not nk:
            continue
        norm_map.setdefault(nk, []).append(v)

    pairs: List[dict] = []
    for variants in norm_map.values():
        if len(variants) < 2:
            continue
        for i in range(len(variants)):
            for j in range(i + 1, len(variants)):
                a, b = variants[i], variants[j]
                if str(a) != str(b):
                    pairs.append({"a": _json_safe(a), "b": _json_safe(b)})
                    if len(pairs) >= limit:
                        return pairs
    return pairs


def _numeric_outliers(series: pd.Series) -> List[dict]:
    clean = series.dropna()
    if len(clean) < 4:
        return []
    std = clean.std()
    if std is None or pd.isna(std) or std == 0:
        return []
    z = (clean - clean.mean()) / std
    mask = z.abs() >= _Z_OUTLIER
    if not mask.any():
        q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0 or pd.isna(iqr):
            return []
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (clean < low) | (clean > high)
    outliers = []
    for idx in clean[mask].index[:_MAX_OUTLIERS_PER_COL]:
        val = clean.loc[idx]
        z_score = float((val - clean.mean()) / std) if std else 0.0
        outliers.append({"value": _json_safe(val), "z_score": round(z_score, 2)})
    return outliers


def _build_overview(df: pd.DataFrame) -> dict:
    row_count = len(df)
    col_count = len(df.columns)
    total_cells = row_count * col_count if row_count and col_count else 0
    missing_total = int(df.isna().sum().sum()) if total_cells else 0
    completeness = (
        round(100.0 * (1 - missing_total / total_cells), 1) if total_cells else 100.0
    )
    mem_bytes = int(df.memory_usage(deep=True).sum())
    return {
        "row_count": row_count,
        "column_count": col_count,
        "memory_mb": round(mem_bytes / (1024 * 1024), 2),
        "duplicate_rows": _safe_duplicate_row_count(df),
        "missing_values_total": missing_total,
        "completeness_pct": completeness,
    }


def _build_column_inventory(df: pd.DataFrame) -> Tuple[List[dict], List[dict]]:
    columns: List[dict] = []
    type_profiling: List[dict] = []
    row_count = len(df)

    for name in df.columns:
        series = df[name]
        null_count = int(series.isna().sum())
        null_pct = round(100.0 * null_count / row_count, 2) if row_count else 0.0
        inferred = _infer_logical_type(series)
        actual = _actual_type_label(series.dtype)
        mixed = _detect_mixed_types(series)
        mismatch = _logical_family(inferred) != _stored_family(series)
        suggested = _suggested_conversion(series, inferred)

        entry = {
            "name": str(name),
            "inferred_type": inferred,
            "actual_type": actual,
            "null_count": null_count,
            "null_pct": null_pct,
            "unique_count": _safe_nunique(series),
            "memory_bytes": int(series.memory_usage(deep=True)),
            "type_mismatch": mismatch,
            "mixed_types": mixed,
            "suggested_conversion": suggested,
        }
        columns.append(entry)

        if mismatch or mixed or suggested:
            type_profiling.append(
                {
                    "column": str(name),
                    "inferred_type": inferred,
                    "actual_type": actual,
                    "type_mismatch": mismatch,
                    "mixed_types": mixed,
                    "suggested_conversion": suggested,
                }
            )

    return columns, type_profiling


def _build_numeric_columns(df: pd.DataFrame) -> List[dict]:
    result = []
    for name in df.columns:
        series = df[name]
        if not pd.api.types.is_numeric_dtype(series):
            continue
        clean = series.dropna()
        if len(clean) == 0:
            continue
        pct = {
            "p5": _json_safe(clean.quantile(0.05)),
            "p25": _json_safe(clean.quantile(0.25)),
            "p50": _json_safe(clean.quantile(0.50)),
            "p75": _json_safe(clean.quantile(0.75)),
            "p95": _json_safe(clean.quantile(0.95)),
        }
        result.append(
            {
                "column": str(name),
                "mean": _json_safe(clean.mean()),
                "median": _json_safe(clean.median()),
                "std": _json_safe(clean.std()),
                "min": _json_safe(clean.min()),
                "max": _json_safe(clean.max()),
                "percentiles": pct,
                "outliers": _numeric_outliers(series),
            }
        )
    return result


def _build_categorical_columns(df: pd.DataFrame) -> List[dict]:
    result = []
    row_count = len(df)
    for name in df.columns:
        series = df[name]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(
            series
        ):
            continue
        if pd.api.types.is_bool_dtype(series):
            continue
        unique_count = _safe_nunique(series)
        if unique_count == 0 and series.isna().all():
            continue

        ranked = _safe_value_counts(series, top_n=_TOP_N)
        top_values = []
        for val, cnt in ranked:
            top_values.append(
                {
                    "value": _json_safe(val),
                    "count": int(cnt),
                    "pct": round(100.0 * cnt / row_count, 2) if row_count else 0.0,
                }
            )

        result.append(
            {
                "column": str(name),
                "unique_count": unique_count,
                "cardinality": _cardinality_label(unique_count, row_count),
                "top_values": top_values,
                "near_duplicates": _find_near_duplicates(series),
            }
        )
    return result


def _coerce_datetime_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, errors="coerce")


def _build_datetime_columns(df: pd.DataFrame) -> List[dict]:
    result = []
    for name in df.columns:
        series = df[name]
        inferred = _infer_logical_type(series)
        if not (
            pd.api.types.is_datetime64_any_dtype(series) or inferred == "datetime"
        ):
            continue

        parsed = _coerce_datetime_series(series)
        valid = parsed.dropna()
        if pd.api.types.is_datetime64_any_dtype(series):
            invalid_count = int(series.isna().sum())
        else:
            invalid_count = int((series.isna() | (series.notna() & parsed.isna())).sum())

        gap_detected = False
        if len(valid) >= 3:
            diffs = valid.sort_values().diff().dropna()
            if len(diffs):
                median_gap = diffs.median()
                if median_gap and not pd.isna(median_gap) and median_gap.total_seconds() > 0:
                    ratio = diffs / median_gap
                    gap_detected = bool((ratio > 3).any() or (ratio < 1 / 3).any())

        min_val = valid.min() if len(valid) else None
        max_val = valid.max() if len(valid) else None
        span = None
        if min_val is not None and max_val is not None:
            span = _format_span(max_val - min_val)

        result.append(
            {
                "column": str(name),
                "min": _json_safe(min_val),
                "max": _json_safe(max_val),
                "span": span,
                "missing_invalid_count": invalid_count,
                "gap_detected": gap_detected,
            }
        )
    return result


def _build_missing(df: pd.DataFrame) -> dict:
    row_count = len(df)
    by_column = []
    for name in df.columns:
        null_count = int(df[name].isna().sum())
        null_pct = round(100.0 * null_count / row_count, 2) if row_count else 0.0
        by_column.append(
            {"column": str(name), "null_count": null_count, "null_pct": null_pct}
        )

    ranked = sorted(by_column, key=lambda x: x["null_pct"], reverse=True)
    ranked_columns = [x["column"] for x in ranked if x["null_pct"] > 0]

    sparse_columns = [x["column"] for x in by_column if x["null_pct"] >= _SPARSE_NULL_PCT]
    empty_columns = [x["column"] for x in by_column if x["null_pct"] >= 100.0]

    imputation_hints = []
    for entry in by_column:
        col, pct = entry["column"], entry["null_pct"]
        if pct <= 0:
            continue
        if pct >= 100:
            imputation_hints.append(
                {
                    "column": col,
                    "strategy": "drop_column",
                    "reason": "structurally empty column",
                }
            )
        elif pct >= _SPARSE_NULL_PCT:
            imputation_hints.append(
                {
                    "column": col,
                    "strategy": "drop",
                    "reason": "mostly null",
                }
            )
        elif pct >= 20:
            imputation_hints.append(
                {
                    "column": col,
                    "strategy": "review",
                    "reason": "moderate missingness",
                }
            )
        else:
            imputation_hints.append(
                {
                    "column": col,
                    "strategy": "mean_or_mode",
                    "reason": "sparse missing values",
                }
            )

    heatmap_cols = list(df.columns[:_HEATMAP_MAX_COLS])
    heatmap_values: List[List[float]] = []
    if row_count and heatmap_cols:
        subset = df[heatmap_cols]
        n_bins = min(_HEATMAP_ROW_BINS, max(1, row_count))
        bin_idx = np.minimum((np.arange(row_count) * n_bins) // row_count, n_bins - 1)
        for b in range(n_bins):
            chunk = subset.iloc[bin_idx == b]
            if chunk.empty:
                continue
            row = []
            for col in heatmap_cols:
                null_pct = 100.0 * chunk[col].isna().mean()
                row.append(round(null_pct, 1))
            heatmap_values.append(row)

    return {
        "by_column": by_column,
        "ranked_columns": ranked_columns,
        "sparse_columns": sparse_columns,
        "empty_columns": empty_columns,
        "imputation_hints": imputation_hints,
        "heatmap": {"columns": [str(c) for c in heatmap_cols], "values": heatmap_values},
    }


def _build_warnings(
    df: pd.DataFrame,
    numeric_columns: List[dict],
    columns: List[dict],
) -> List[dict]:
    warnings: List[dict] = []
    row_count = len(df)

    for name in df.columns:
        series = df[name]
        non_null = series.dropna()
        nunique = _safe_nunique(series)
        if nunique <= 1 and len(non_null):
            warnings.append(
                {
                    "severity": "high",
                    "message": "Constant column",
                    "explanation": "All non-null values are identical",
                    "columns": [str(name)],
                }
            )
            continue
        if row_count and len(non_null):
            ranked = _safe_value_counts(non_null, top_n=1)
            top_count = ranked[0][1] if ranked else 0
            top_pct = 100.0 * top_count / row_count
            if top_pct >= _NEAR_CONSTANT_PCT:
                warnings.append(
                    {
                        "severity": "medium",
                        "message": "Near-constant column",
                        "explanation": f"Top value accounts for {top_pct:.1f}% of rows",
                        "columns": [str(name)],
                    }
                )

    if row_count:
        for col_info in columns:
            if col_info.get("mixed_types"):
                warnings.append(
                    {
                        "severity": "medium",
                        "message": "Mixed-type column",
                        "explanation": "Column contains multiple value types or partial numeric parsing",
                        "columns": [col_info["name"]],
                    }
                )
            if col_info.get("type_mismatch"):
                warnings.append(
                    {
                        "severity": "low",
                        "message": "Type mismatch",
                        "explanation": (
                            f"Inferred {col_info['inferred_type']} vs stored "
                            f"{col_info['actual_type']}"
                        ),
                        "columns": [col_info["name"]],
                    }
                )

    for name in df.columns:
        series = df[name]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        sample = series.dropna().astype(str).head(2000)
        if len(sample) == 0:
            continue
        numeric_attempt = pd.to_numeric(sample, errors="coerce")
        failed = numeric_attempt.isna() & sample.str.strip().ne("")
        if failed.any() and numeric_attempt.notna().any():
            warnings.append(
                {
                    "severity": "medium",
                    "message": "Invalid numeric parsing",
                    "explanation": "Some values cannot be parsed as numbers",
                    "columns": [str(name)],
                }
            )

    for num in numeric_columns:
        if num.get("outliers"):
            warnings.append(
                {
                    "severity": "low",
                    "message": "Suspicious outliers",
                    "explanation": "Statistical outliers detected (z-score or IQR)",
                    "columns": [num["column"]],
                }
            )

    dup_ratio = _safe_duplicate_row_count(df) / len(df) if len(df) else 0
    if dup_ratio > 0.1:
        warnings.append(
            {
                "severity": "medium",
                "message": "High row duplication",
                "explanation": f"{dup_ratio * 100:.1f}% of rows are exact duplicates",
                "columns": [],
            }
        )

    return warnings


def build_profile(df: pd.DataFrame) -> dict:
    """Build the full inspect profile payload from a DataFrame."""
    columns, type_profiling = _build_column_inventory(df)
    numeric_columns = _build_numeric_columns(df)
    categorical_columns = _build_categorical_columns(df)
    datetime_columns = _build_datetime_columns(df)
    missing = _build_missing(df)
    warnings = _build_warnings(df, numeric_columns, columns)

    return _json_safe(
        {
            "overview": _build_overview(df),
            "columns": columns,
            "type_profiling": type_profiling,
            "numeric_columns": numeric_columns,
            "categorical_columns": categorical_columns,
            "datetime_columns": datetime_columns,
            "missing": missing,
            "warnings": warnings,
        }
    )


def _copy_parent_parquet_response(node_item: NodeItem) -> dict:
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
        out_doc = existing_doc
    else:
        out_doc = Document.objects.create(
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
        "parquet_file_id": out_doc.id,
        "parquet_file_url": out_doc.file.url,
        "parquet_file_title": out_doc.title,
        "_df": df,
    }


def init_inspect_from_parent(node_item: NodeItem) -> dict:
    """On connection: copy parent's parquet to this node (pass-through preview)."""
    result = _copy_parent_parquet_response(node_item)
    result.pop("_df", None)
    return result


def inspect(form_data: dict) -> dict:
    """
    Read parent parquet, build data profile, pass data through unchanged.
    """
    try:
        node_item_id = form_data.get("node_item_id")
        node_item = NodeItem.objects.get(id=node_item_id)

        base = _copy_parent_parquet_response(node_item)
        if "message" in base and base.get("parquet_file_id") is None:
            return {k: v for k, v in base.items() if k != "_df"}

        df = base.pop("_df")
        profile = build_profile(df)

        base["profile"] = profile
        base["data_profile"] = profile
        return _json_safe(base)

    except NodeItem.DoesNotExist:
        raise ValueError(f"NodeItem with id {form_data.get('node_item_id')} does not exist.")
    except Document.DoesNotExist:
        raise ValueError("Parquet document for input data does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
