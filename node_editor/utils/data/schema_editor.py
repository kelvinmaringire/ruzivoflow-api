"""
Schema Editor node: structural column transforms via compiled execution DSL.

formData (Apply schema / run):
  - node_item_id, schema_version (1)
  - compiled[] (preferred) OR schema_pipeline[] (UI steps from SchemaEditorNodePanel)
  - metadata (optional)

At run time load upstream DataFrame from parent parquet (not input_data snapshot).
"""
from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.data.get_api import persist_node_parquet
from node_editor.utils.plotly_table import table_preview_payload

SCHEMA_VERSION = 1
EXECUTION_ORDER = (
    # First, so typed rows go through every later step like any other row.
    "add_rows",
    "rename",
    "drop",
    "duplicate",
    "cast",
    "reorder",
    "sort",
    "rank",
    "calculate",
)

UI_STEP_TO_OP = {"dtypes": "cast"}

UI_DTYPE_ALIASES = {
    "categorical": "category",
    "json": "object",
    "list": "object",
}


ADD_ROWS_LIMIT = 200


class UnsupportedSchemaVersion(ValueError):
    pass


class SchemaOpError(ValueError):
    pass


def _empty_init_response(message: str) -> dict:
    return {
        "html_table": "",
        "stats": {"rows": 0, "columns": 0, "column_names": [], "dtypes": {}},
        "message": message,
    }


def _stats_dtypes(df: pd.DataFrame) -> Dict[str, str]:
    """Column name -> pandas dtype string (for UI current-type display)."""
    return {str(c): str(df[c].dtype) for c in df.columns}


def _node_parquet_response(
    df: pd.DataFrame, form_data: dict, parquet_doc: Document, input_df: pd.DataFrame
) -> dict:
    return {
        **table_preview_payload(df, form_data),
        "stats": {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
            "dtypes": _stats_dtypes(df),
            # What the Add rows grid needs to offer the right field per column.
            "input_types": {str(c): _column_kind(input_df[c]) for c in input_df.columns},
        },
        "parquet_file_id": parquet_doc.id,
        "parquet_file_url": parquet_doc.file.url,
        "parquet_file_title": parquet_doc.title,
    }


def init_schema_editor_from_parent(node_item: NodeItem) -> dict:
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
    return _node_parquet_response(df, node_item.formData, out_doc, df)


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return value != 0
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("1", "true", "yes", "on"):
            return True
        if normalized in ("0", "false", "no", "off", ""):
            return False
        return default
    return bool(value)


def _step_is_enabled(step: dict) -> bool:
    return isinstance(step, dict) and _coerce_bool(step.get("enabled"), default=False)


def _map_ui_dtype(raw: Any) -> str:
    key = str(raw or "string").strip().lower()
    return UI_DTYPE_ALIASES.get(key, key)


def _strict(op: dict) -> bool:
    return _coerce_bool(op.get("strict"), default=False)


def _normalize_op(op: dict) -> dict:
    """Canonicalize compiled ops (including UI-shaped alias fields)."""
    normalized = dict(op)
    name = normalized.get("op")
    if not name:
        return normalized

    if name == "rename" and not normalized.get("mapping"):
        mapping: Dict[str, str] = {}
        for row in normalized.get("renames") or []:
            if not isinstance(row, dict):
                continue
            src = (row.get("from") or row.get("source") or "").strip()
            dst = (row.get("to") or row.get("target") or "").strip()
            if src and dst:
                mapping[src] = dst
        normalized["mapping"] = mapping

    elif name == "duplicate" and not normalized.get("copies"):
        copies: List[dict] = []
        for dup in normalized.get("duplicates") or []:
            if not isinstance(dup, dict):
                continue
            source = dup.get("column") or dup.get("source")
            target = dup.get("new_name") or dup.get("target")
            if source and target:
                copies.append({"source": source, "target": target})
        normalized["copies"] = copies

    elif name == "cast":
        specs: List[dict] = []
        for spec in normalized.get("dtypes") or normalized.get("overrides") or []:
            if not isinstance(spec, dict):
                continue
            col = spec.get("column")
            raw_dtype = spec.get("dtype") or spec.get("target_type") or spec.get("ui_type")
            if col and raw_dtype:
                specs.append({"column": col, "dtype": _map_ui_dtype(raw_dtype)})
        normalized["dtypes"] = specs

    elif name == "reorder":
        normalized["columns"] = normalized.get("columns") or normalized.get("column_order") or []

    elif name == "sort":
        by = list(normalized.get("by") or [])
        ascending = normalized.get("ascending")
        if not by:
            by = []
            ascending = []
            for sk in normalized.get("sort_keys") or []:
                if not isinstance(sk, dict):
                    continue
                col = sk.get("column")
                if not col:
                    continue
                by.append(col)
                ascending.append(_coerce_bool(sk.get("ascending"), default=True))
        elif ascending is None:
            ascending = [True] * len(by)
        normalized["by"] = by
        normalized["ascending"] = list(ascending)
        if normalized.get("limit") is None and normalized.get("limit_rows") is not None:
            normalized["limit"] = normalized.get("limit_rows")

    return normalized


def _compile_ui_step(step: dict) -> Optional[dict]:
    """Compile one SchemaEditorNodePanel step into a backend op dict."""
    if not _step_is_enabled(step):
        return None

    ui_step = step.get("step")
    if not ui_step:
        return None
    op_name = UI_STEP_TO_OP.get(ui_step, ui_step)

    cfg = dict(step.get("config") or {})
    strict = _strict(step)
    op: dict = {"op": op_name, "strict": strict}

    if op_name == "add_rows":
        rows = [
            row for row in cfg.get("rows") or []
            if isinstance(row, dict)
            and any(v is not None and str(v).strip() for v in row.values())
        ]
        if not rows:
            return None
        op["rows"] = rows
    elif op_name == "rename":
        mapping = {
            r["from"]: r["to"]
            for r in cfg.get("renames") or []
            if isinstance(r, dict) and r.get("from") and r.get("to")
        }
        if not mapping:
            return None
        op["mapping"] = mapping
    elif op_name == "drop":
        columns = list(cfg.get("columns") or [])
        if not columns:
            return None
        op["columns"] = columns
        if cfg.get("mode") == "keep":
            op["mode"] = "keep"
    elif op_name == "duplicate":
        copies = [
            {"source": d["column"], "target": d["new_name"]}
            for d in cfg.get("duplicates") or []
            if isinstance(d, dict) and d.get("column") and d.get("new_name")
        ]
        if not copies:
            return None
        op["copies"] = copies
    elif op_name == "cast":
        dtypes = [
            {"column": o["column"], "dtype": _map_ui_dtype(o.get("target_type"))}
            for o in cfg.get("overrides") or []
            if isinstance(o, dict) and o.get("column") and o.get("target_type")
        ]
        if not dtypes:
            return None
        op["dtypes"] = dtypes
        op["strict"] = False
        op["force_conversion"] = True
        op["invalid_conversion"] = "null"
    elif op_name == "reorder":
        column_order = list(cfg.get("column_order") or [])
        if not column_order:
            return None
        op["columns"] = column_order
    elif op_name == "sort":
        sort_keys = cfg.get("sort_keys") or []
        by = [sk["column"] for sk in sort_keys if isinstance(sk, dict) and sk.get("column")]
        if not by:
            return None
        op["by"] = by
        op["ascending"] = [
            _coerce_bool(sk.get("ascending"), default=True)
            for sk in sort_keys
            if isinstance(sk, dict) and sk.get("column")
        ]
        op["stable_sort"] = _coerce_bool(step.get("stable_sort"), default=True)
        limit = cfg.get("limit_rows")
        if limit is not None and str(limit).strip() != "":
            op["limit"] = limit
    elif op_name == "rank":
        ranks = [
            {
                "column": r.get("column"),
                "output_column": r.get("output_column"),
                "method": r.get("method", "dense"),
                "partition_by": list(r.get("partition_by") or []),
            }
            for r in cfg.get("ranks") or []
            if isinstance(r, dict) and r.get("column")
        ]
        if not ranks:
            return None
        op["ranks"] = ranks
        op["stable_sort"] = _coerce_bool(step.get("stable_sort"), default=True)
    elif op_name == "calculate":
        expressions = [
            {
                "output_column": str(e.get("output_column") or "").strip(),
                "expression": str(e.get("expression") or "").strip(),
            }
            for e in cfg.get("expressions") or []
            if isinstance(e, dict)
            and str(e.get("output_column") or "").strip()
            and str(e.get("expression") or "").strip()
        ]
        if not expressions:
            return None
        op["expressions"] = expressions
    else:
        return None

    return op


def compile_schema_pipeline(pipeline: Sequence[dict]) -> List[dict]:
    """Compile UI schema_pipeline steps to backend compiled ops."""
    if not isinstance(pipeline, list):
        raise SchemaOpError("schema_pipeline must be a list of step objects.")
    return [op for step in pipeline if (op := _compile_ui_step(step))]


def resolve_compiled_ops(form_data: dict) -> List[dict]:
    """Use pre-compiled ops when present; otherwise compile schema_pipeline."""
    compiled = form_data.get("compiled")
    if compiled is None:
        compiled = []
    if not isinstance(compiled, list):
        raise SchemaOpError("compiled must be a list of op objects.")
    if compiled:
        return [op for op in compiled if isinstance(op, dict)]

    pipeline = form_data.get("schema_pipeline") or form_data.get("schemaPipeline") or []
    return compile_schema_pipeline(pipeline)


def _require_columns(df: pd.DataFrame, columns: Sequence[str], strict: bool, ctx: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing and strict:
        raise SchemaOpError(f"{ctx}: column(s) not found: {missing}")


def _column_kind(s: pd.Series) -> str:
    """What a column holds, as far as typing a new value into it is concerned."""
    from datetime import date, datetime
    from decimal import Decimal

    types = pd.api.types
    if isinstance(s.dtype, pd.CategoricalDtype):
        return "category"
    if types.is_bool_dtype(s.dtype):
        return "bool"
    if types.is_integer_dtype(s.dtype):
        return "int"
    if types.is_float_dtype(s.dtype):
        return "float"
    if types.is_datetime64_any_dtype(s.dtype):
        return "datetime"
    if types.is_timedelta64_dtype(s.dtype):
        return "duration"
    if types.is_string_dtype(s.dtype) and s.dtype != object:
        return "text"
    if s.dtype != object:
        return "unsupported"

    # Object columns (from parquet: dates, decimals, nullable bools, lists).
    values = s.dropna()
    if values.empty:
        return "text"
    if all(isinstance(v, (bool, np.bool_)) for v in values):
        return "bool"
    if all(isinstance(v, datetime) for v in values):
        return "datetime"
    if all(isinstance(v, date) for v in values):
        return "date"
    if all(isinstance(v, Decimal) for v in values):
        return "decimal"
    if all(isinstance(v, str) for v in values):
        return "text"
    if all(isinstance(v, (int, float, np.number)) for v in values):
        return "float"
    return "unsupported"


def _typed_value(text: str, kind: str, s: pd.Series) -> Any:
    """Convert one typed cell to the column's type; ValueError says what it should be."""
    from datetime import date
    from decimal import Decimal, InvalidOperation
    from math import isfinite

    if kind == "text":
        return text
    value = text.strip()
    if kind == "bool":
        lowered = value.lower()
        if lowered in ("true", "1", "yes", "y", "t"):
            return True
        if lowered in ("false", "0", "no", "n", "f"):
            return False
        raise ValueError("true or false")
    if kind in ("int", "float", "decimal"):
        expected = "a whole number" if kind == "int" else "a number"
        try:
            number = Decimal(value)
        except InvalidOperation:
            raise ValueError(expected) from None
        if not number.is_finite():
            raise ValueError(expected)
        if kind == "decimal":
            return number
        if kind == "float":
            if not isfinite(float(number)):
                raise ValueError(expected)
            return float(number)
        if number != number.to_integral_value():
            raise ValueError(expected)
        limits = np.iinfo(str(s.dtype).lower())
        if not limits.min <= number <= limits.max:
            raise ValueError(f"between {limits.min} and {limits.max}")
        return int(number)
    if kind == "date":
        try:
            return date.fromisoformat(value)
        except ValueError:
            raise ValueError("a date (YYYY-MM-DD)") from None
    if kind == "datetime":
        expected = "a date and time (YYYY-MM-DD HH:MM)"
        # Timestamp() also accepts "now" and "today"; a typed row should not.
        if not value[:1].isdigit():
            raise ValueError(expected)
        try:
            stamp = pd.Timestamp(value)
        except ValueError:
            raise ValueError(expected) from None
        zone = getattr(s.dtype, "tz", None)
        if zone is not None:
            return stamp.tz_localize(zone) if stamp.tzinfo is None else stamp.tz_convert(zone)
        if stamp.tzinfo is not None and s.dtype != object:
            raise ValueError("a date and time without a time zone")
        return stamp
    if kind == "duration":
        try:
            return pd.Timedelta(value)
        except ValueError:
            raise ValueError("a duration such as 2 days or 01:30:00") from None
    raise ValueError("left blank, because this column's type can't be typed")


def _extend_column(s: pd.Series, cells: List[Any], name: str) -> pd.Series:
    """The column with one typed (or blank) value appended per new row."""
    kind = _column_kind(s)
    source = s
    if kind == "category":
        source = pd.Series(s.cat.categories)
        kind = _column_kind(source)

    values: List[Any] = []
    for number, cell in enumerate(cells, start=1):
        text = "" if cell is None else str(cell)
        if not text.strip():
            values.append(None)
            continue
        try:
            values.append(_typed_value(text, kind, source))
        except ValueError as e:
            raise SchemaOpError(
                f'add rows: row {number}, column "{name}": {text!r} must be {e}'
            ) from None

    blank = any(v is None for v in values)
    if isinstance(s.dtype, pd.CategoricalDtype):
        new = [v for v in dict.fromkeys(values) if v is not None and v not in s.cat.categories]
        s = s.cat.add_categories(new)
        dtype: Any = s.dtype
    elif s.dtype == object:
        dtype = object
    elif kind == "bool" and blank:
        dtype = "boolean"
    elif kind == "int" and blank:
        # int64 -> Int64, uint8 -> UInt8: blanks without turning into floats.
        dtype = str(s.dtype).replace("uint", "UInt").replace("int", "Int")
    else:
        dtype = s.dtype

    added = pd.Series(values, dtype=dtype)
    return pd.concat([s.astype(dtype), added], ignore_index=True)


def _apply_add_rows(df: pd.DataFrame, op: dict) -> pd.DataFrame:
    rows = [row for row in op.get("rows") or [] if isinstance(row, dict)]
    rows = [
        row for row in rows
        if any(v is not None and str(v).strip() for v in row.values())
    ]
    if not rows:
        return df
    if len(rows) > ADD_ROWS_LIMIT:
        raise SchemaOpError(f"add rows: at most {ADD_ROWS_LIMIT} rows can be typed in.")
    typed = list(dict.fromkeys(key for row in rows for key in row))
    _require_columns(df, typed, _strict(op), "add rows")
    if not len(df.columns):
        return df
    return pd.DataFrame(
        {c: _extend_column(df[c], [row.get(c) for row in rows], c) for c in df.columns}
    )


def _apply_rename(df: pd.DataFrame, op: dict) -> pd.DataFrame:
    mapping = op.get("mapping") or {}
    if not mapping:
        return df
    strict = _strict(op)
    _require_columns(df, mapping.keys(), strict, "rename")
    targets = list(mapping.values())
    if len(targets) != len(set(targets)):
        raise SchemaOpError("rename: duplicate target column names in mapping.")
    collisions = [t for t in targets if t in df.columns and t not in mapping]
    if collisions:
        raise SchemaOpError(f"rename: target name(s) already exist: {collisions}")
    return df.rename(columns=mapping)


def _apply_drop(df: pd.DataFrame, op: dict) -> pd.DataFrame:
    columns = op.get("columns") or []
    if not columns:
        return df
    strict = _strict(op)
    mode = op.get("mode") or "drop"
    if mode == "keep":
        # The listed columns survive, in the table's own order.
        _require_columns(df, columns, strict, "keep")
        kept = [c for c in df.columns if c in columns]
        if not kept:
            raise SchemaOpError(f"keep: none of the selected columns exist: {list(columns)}")
        return df[kept]
    if mode != "drop":
        raise SchemaOpError(f"drop: unsupported mode {mode!r}")
    errors = "raise" if strict else "ignore"
    return df.drop(columns=list(columns), errors=errors)


def _apply_duplicate(df: pd.DataFrame, op: dict) -> pd.DataFrame:
    copies = op.get("copies") or []
    if not copies:
        return df
    strict = _strict(op)
    out = df.copy()
    targets: List[str] = []
    for item in copies:
        source = item.get("source")
        target = item.get("target")
        if not source or not target:
            continue
        _require_columns(out, [source], strict, "duplicate")
        if target in targets:
            raise SchemaOpError(f'duplicate: duplicate target name "{target}"')
        if target in out.columns:
            raise SchemaOpError(f'duplicate: target "{target}" already exists')
        targets.append(target)
        out[target] = out[source]
    return out


def _parse_bool_series(s: pd.Series) -> Optional[pd.Series]:
    lowered = s.astype("string").str.strip().str.lower()
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
        "y": True,
        "n": False,
        "t": True,
        "f": False,
    }
    mapped = lowered.map(mapping)
    nn = lowered.notna() & (lowered != "")
    if not nn.any():
        return mapped
    if mapped.notna().sum() == nn.sum():
        return mapped
    return None


def _cast_series(
    s: pd.Series,
    dtype: str,
    *,
    force: bool,
    invalid: str,
    strict: bool,
) -> pd.Series:
    dtype = str(dtype).strip()
    invalid = str(invalid or "null").strip().lower()
    original = s.copy()

    def _coerce(converted: pd.Series) -> pd.Series:
        failed = converted.isna() & original.notna()
        if invalid == "keep":
            if failed.any():
                result = converted.astype(object)
                result[failed] = original[failed]
                return result
            return converted
        if invalid == "error_row" and failed.any():
            raise SchemaOpError("cast: conversion failed for one or more row values")
        return converted

    d = dtype.lower()
    if d in ("int64", "int"):
        converted = pd.to_numeric(s, errors="coerce")
        if force or d == "int64":
            converted = converted.astype("Int64")
        return _coerce(converted)
    if d in ("float64", "float"):
        converted = pd.to_numeric(s, errors="coerce").astype(float)
        return _coerce(converted)
    if d in ("boolean", "bool"):
        b = _parse_bool_series(s.astype("string"))
        if b is None:
            if strict and not force:
                raise SchemaOpError("cast: cannot convert column to boolean")
            converted = pd.Series(pd.NA, index=s.index, dtype="boolean")
        else:
            converted = b.astype("boolean")
        return _coerce(converted)
    if d == "date":
        converted = pd.to_datetime(s, errors="coerce", utc=False).dt.normalize()
        return _coerce(converted)
    if d.startswith("datetime"):
        converted = pd.to_datetime(s, errors="coerce", utc=False)
        return _coerce(converted)
    if d in ("category", "categorical"):
        return s.astype("category")
    if d in ("object", "json", "list"):
        return s.astype(object)
    if d == "string":
        return s.astype("string")

    try:
        converted = s.astype(dtype)
    except (TypeError, ValueError):
        if not force:
            if strict:
                raise SchemaOpError(f"cast: unsupported or invalid dtype {dtype!r}") from None
            return s
        converted = pd.to_numeric(s, errors="coerce") if "int" in d or "float" in d else s
    return _coerce(converted)


def _apply_cast(df: pd.DataFrame, op: dict) -> pd.DataFrame:
    specs = op.get("dtypes") or []
    if not specs:
        return df

    strict = _strict(op)
    force = _coerce_bool(op.get("force_conversion"), default=True)
    invalid = op.get("invalid_conversion", "null")
    out = df.copy()

    for spec in specs:
        col = spec.get("column")
        dtype = spec.get("dtype") or spec.get("target_type")
        if not col or not dtype:
            continue
        dtype = _map_ui_dtype(dtype)
        _require_columns(out, [col], strict, "cast")
        out[col] = _cast_series(
            out[col],
            str(dtype),
            force=force,
            invalid=invalid,
            strict=strict,
        )
    return out


def _apply_reorder(df: pd.DataFrame, op: dict) -> pd.DataFrame:
    columns = op.get("columns") or []
    if not columns:
        return df
    strict = _strict(op)
    _require_columns(df, columns, strict, "reorder")
    if strict:
        return df[list(columns)]
    existing = [c for c in columns if c in df.columns]
    remainder = [c for c in df.columns if c not in existing]
    return df[existing + remainder]


def _apply_sort(df: pd.DataFrame, op: dict) -> pd.DataFrame:
    by = op.get("by") or []
    if not by:
        return df
    strict = _strict(op)
    _require_columns(df, by, strict, "sort")
    ascending = op.get("ascending")
    if ascending is None:
        ascending = [True] * len(by)
    if len(ascending) != len(by):
        raise SchemaOpError("sort: by and ascending must have the same length")
    stable = _coerce_bool(op.get("stable_sort"), default=True)
    kind = "mergesort" if stable else "quicksort"
    out = df.sort_values(by=list(by), ascending=list(ascending), kind=kind)
    limit = op.get("limit")
    if limit is not None:
        try:
            n = int(limit)
        except (TypeError, ValueError) as e:
            raise SchemaOpError("sort: limit must be an integer") from e
        if n > 0:
            out = out.head(n)
    return out.reset_index(drop=True)


def _apply_rank(df: pd.DataFrame, op: dict) -> pd.DataFrame:
    ranks = op.get("ranks") or []
    if not ranks:
        return df
    strict = _strict(op)
    stable = _coerce_bool(op.get("stable_sort"), default=True)
    out = df.copy()

    for spec in ranks:
        if not isinstance(spec, dict):
            continue
        column = spec.get("column")
        if not column:
            continue
        _require_columns(out, [column], strict, "rank")
        output_column = (spec.get("output_column") or "").strip() or f"rank_{column}"
        method = str(spec.get("method") or "dense").strip().lower()
        if method not in ("dense", "min", "max", "average", "first"):
            raise SchemaOpError(f"rank: unsupported method {method!r}")

        partition_by = spec.get("partition_by")
        if partition_by:
            parts = list(partition_by)
            _require_columns(out, parts, strict, "rank partition_by")
            if stable:
                out = out.sort_values(by=parts + [column], kind="mergesort")
            out[output_column] = out.groupby(parts, sort=False)[column].rank(
                method=method,
                ascending=True,
            )
        else:
            if stable:
                out = out.sort_values(by=[column], kind="mergesort")
            out[output_column] = out[column].rank(method=method, ascending=True)

    return out


_UNSAFE_CALCULATE_EXPR = re.compile(
    r"[;]|__|\b(import|exec|eval|open|getattr|setattr|del|globals|locals)\b",
    re.IGNORECASE,
)

_ALLOWED_CALCULATE_BINOPS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
)
_ALLOWED_CALCULATE_UNARYOPS = (ast.UAdd, ast.USub)


def _validate_calculate_ast(node: ast.AST) -> None:
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (str, int, float)):
            raise SchemaOpError(
                "calculate: only string and numeric literals are allowed."
            )
        return
    if isinstance(node, ast.Name):
        if not node.id.isidentifier():
            raise SchemaOpError(f"calculate: invalid column name {node.id!r}")
        return
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _ALLOWED_CALCULATE_BINOPS:
            raise SchemaOpError("calculate: unsupported operator in expression.")
        _validate_calculate_ast(node.left)
        _validate_calculate_ast(node.right)
        return
    if isinstance(node, ast.UnaryOp):
        if type(node.op) not in _ALLOWED_CALCULATE_UNARYOPS:
            raise SchemaOpError("calculate: unsupported unary operator in expression.")
        _validate_calculate_ast(node.operand)
        return
    raise SchemaOpError("calculate: expression contains disallowed syntax.")


def _parse_calculate_expression(expression: str) -> ast.Expression:
    expr = str(expression or "").strip()
    if not expr:
        raise SchemaOpError("calculate: expression is empty.")
    if _UNSAFE_CALCULATE_EXPR.search(expr):
        raise SchemaOpError("calculate: expression contains disallowed syntax.")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise SchemaOpError(f"calculate: invalid expression ({e})") from e
    _validate_calculate_ast(tree.body)
    return tree


def _expression_has_string_literal(tree: ast.Expression) -> bool:
    return any(
        isinstance(node, ast.Constant) and isinstance(node.value, str)
        for node in ast.walk(tree)
    )


def _series_for_concat(val: Any, index: pd.Index) -> pd.Series:
    if isinstance(val, pd.Series):
        return val.astype("string").fillna("")
    return pd.Series("" if val is None else str(val), index=index, dtype="string")


def _numeric_operand(val: Any, index: pd.Index) -> Union[pd.Series, int, float]:
    if isinstance(val, pd.Series):
        return pd.to_numeric(val, errors="coerce")
    if isinstance(val, bool):
        raise SchemaOpError("calculate: boolean literals are not supported.")
    if isinstance(val, (int, float)):
        return val
    raise SchemaOpError("calculate: expected a numeric column or literal.")


def _apply_numeric_binop(
    op: ast.AST,
    left: Any,
    right: Any,
    index: pd.Index,
) -> Any:
    lnum = _numeric_operand(left, index)
    rnum = _numeric_operand(right, index)
    if isinstance(op, ast.Add):
        return lnum + rnum
    if isinstance(op, ast.Sub):
        return lnum - rnum
    if isinstance(op, ast.Mult):
        return lnum * rnum
    if isinstance(op, ast.Div):
        return lnum / rnum
    if isinstance(op, ast.FloorDiv):
        return lnum // rnum
    if isinstance(op, ast.Mod):
        return lnum % rnum
    if isinstance(op, ast.Pow):
        return lnum ** rnum
    raise SchemaOpError("calculate: unsupported operator in expression.")


def _eval_calculate_ast(
    df: pd.DataFrame, node: ast.AST, *, string_mode: bool
) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in df.columns:
            raise SchemaOpError(f'calculate: column "{node.id}" not found')
        return df[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_numeric_operand(
            _eval_calculate_ast(df, node.operand, string_mode=string_mode),
            df.index,
        )
    if isinstance(node, ast.BinOp):
        left = _eval_calculate_ast(df, node.left, string_mode=string_mode)
        right = _eval_calculate_ast(df, node.right, string_mode=string_mode)
        if isinstance(node.op, ast.Add) and string_mode:
            return _series_for_concat(left, df.index) + _series_for_concat(
                right, df.index
            )
        return _apply_numeric_binop(node.op, left, right, df.index)
    raise SchemaOpError("calculate: expression contains disallowed syntax.")


def _eval_calculate_expression(df: pd.DataFrame, expression: str) -> Any:
    """Row-wise formula: numexpr for numeric ops; AST eval for text combine."""
    tree = _parse_calculate_expression(expression)
    if _expression_has_string_literal(tree):
        return _eval_calculate_ast(df, tree.body, string_mode=True)
    try:
        return df.eval(str(expression).strip(), engine="numexpr")
    except ImportError as e:
        raise SchemaOpError(
            "calculate: formulas require the numexpr package (install numexpr)."
        ) from e
    except Exception:
        return _eval_calculate_ast(df, tree.body, string_mode=False)


def _apply_calculate(df: pd.DataFrame, op: dict) -> pd.DataFrame:
    expressions = op.get("expressions") or []
    if not expressions:
        return df
    out = df.copy()
    for spec in expressions:
        if not isinstance(spec, dict):
            continue
        output_column = str(spec.get("output_column") or "").strip()
        expression = str(spec.get("expression") or "").strip()
        if not output_column or not expression:
            continue
        if output_column in out.columns:
            raise SchemaOpError(f'calculate: column "{output_column}" already exists')
        try:
            out[output_column] = _eval_calculate_expression(out, expression)
        except SchemaOpError:
            raise
        except Exception as e:
            raise SchemaOpError(
                f'calculate: failed for "{output_column}": {e}'
            ) from e
    return out


_OP_HANDLERS = {
    "add_rows": _apply_add_rows,
    "rename": _apply_rename,
    "drop": _apply_drop,
    "duplicate": _apply_duplicate,
    "cast": _apply_cast,
    "reorder": _apply_reorder,
    "sort": _apply_sort,
    "rank": _apply_rank,
    "calculate": _apply_calculate,
}


def apply_schema_op(df: pd.DataFrame, op: dict) -> pd.DataFrame:
    if not isinstance(op, dict):
        raise SchemaOpError("Each compiled op must be an object.")
    normalized = _normalize_op(op)
    name = normalized.get("op")
    if not name:
        raise SchemaOpError("Compiled op missing 'op' field.")
    handler = _OP_HANDLERS.get(name)
    if handler is None:
        raise SchemaOpError(f"Unknown schema op: {name!r}")
    try:
        return handler(df, normalized)
    except Exception as e:
        if isinstance(e, SchemaOpError):
            raise
        raise SchemaOpError(f"{name}: {e}") from e


def _order_ops(ops: Sequence[dict]) -> List[dict]:
    order_index = {name: idx for idx, name in enumerate(EXECUTION_ORDER)}

    def sort_key(op: dict, pos: int) -> tuple:
        return (order_index.get(op.get("op"), len(EXECUTION_ORDER)), pos)

    indexed = list(enumerate(ops))
    indexed.sort(key=lambda pair: sort_key(pair[1], pair[0]))
    return [op for _, op in indexed]


def execute_schema_editor(df: pd.DataFrame, form_data: dict) -> pd.DataFrame:
    version = form_data.get("schema_version", SCHEMA_VERSION)
    if version != SCHEMA_VERSION:
        raise UnsupportedSchemaVersion(
            f"Unsupported schema_version {version!r} (expected {SCHEMA_VERSION})."
        )
    for op in _order_ops(resolve_compiled_ops(form_data)):
        df = apply_schema_op(df, op)
    return df


def _load_parent_dataframe(node_item: NodeItem) -> pd.DataFrame:
    if not node_item.parent:
        raise ValueError("No input data. Connect this node to a data source first.")
    parent_response = node_item.parent.response_data or {}
    parquet_file_id = parent_response.get("parquet_file_id")
    if parquet_file_id is None:
        raise ValueError("No input data. Run the parent node first.")
    parquet_doc = Document.objects.get(id=parquet_file_id)
    with parquet_doc.file.open(mode="rb") as f:
        return pd.read_parquet(f)


def run_schema_editor(form_data: dict) -> dict:
    """Load upstream parquet, apply formData.compiled ops, persist result."""
    node_item_id = form_data.get("node_item_id")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    df_in = _load_parent_dataframe(node_item)
    df_out = execute_schema_editor(df_in, form_data)
    out_doc = persist_node_parquet(node_item, df_out)
    return _node_parquet_response(df_out, form_data, out_doc, df_in)


def schema_editor(form_data: dict) -> dict:
    """Dispatcher entry (original_id: schema_editor)."""
    try:
        return run_schema_editor(form_data)
    except Document.DoesNotExist:
        raise ValueError("Parquet document for input data does not exist.")
    except NodeItem.DoesNotExist:
        raise ValueError(f"NodeItem with id {form_data.get('node_item_id')} does not exist.")
    except (SchemaOpError, UnsupportedSchemaVersion) as e:
        raise ValueError(str(e)) from e
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
