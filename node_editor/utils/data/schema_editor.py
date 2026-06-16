"""
Schema Editor node: structural column transforms via compiled execution DSL.

formData (Apply schema):
  - node_item_id, schema_version (1), compiled[], schema_pipeline (UI only), metadata

At run time load upstream DataFrame from parent parquet (not input_data snapshot).
"""
from __future__ import annotations

import ast
import io
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Union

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

SCHEMA_VERSION = 1
EXECUTION_ORDER = (
    "rename",
    "drop",
    "duplicate",
    "cast",
    "derive",
    "reorder",
    "sort",
    "rank",
)


class UnsupportedSchemaVersion(ValueError):
    pass


class SchemaOpError(ValueError):
    pass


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


def init_schema_editor_from_parent(node_item: NodeItem) -> dict:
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

    out_doc = _persist_parquet(node_item, df)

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
    }


def _strict(op: dict) -> bool:
    return bool(op.get("strict", True))


def _require_columns(df: pd.DataFrame, columns: Sequence[str], strict: bool, ctx: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing and strict:
        raise SchemaOpError(f"{ctx}: column(s) not found: {missing}")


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


def _string_like_columns(df: pd.DataFrame) -> List[str]:
    return [
        c
        for c in df.columns
        if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object
    ]


def _trim_and_case(df: pd.DataFrame, trim: bool, casing: str) -> pd.DataFrame:
    out = df.copy()
    casing = str(casing or "none").strip().lower()
    for col in _string_like_columns(out):
        s = out[col].astype("string")
        if trim:
            s = s.str.strip()
        if casing == "lower":
            s = s.str.lower()
        elif casing == "upper":
            s = s.str.upper()
        out[col] = s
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


def _auto_convert_column(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_bool_dtype(s):
        return s
    if pd.api.types.is_numeric_dtype(s):
        return s
    as_str = s.astype("string")
    nn = as_str.notna() & (as_str.str.strip() != "")
    if not nn.any():
        return s
    b = _parse_bool_series(s)
    if b is not None and b.notna().sum() == nn.sum():
        return b

    num = pd.to_numeric(as_str.str.strip(), errors="coerce")
    if num.notna().sum() / nn.sum() >= 0.8:
        if (num.dropna() == num.dropna().astype(np.int64)).all():
            return num.astype("Int64")
        return num.astype(float)

    if int(as_str[nn].astype("string").str.len().max()) < 8:
        return s.astype("string")

    dt = pd.to_datetime(as_str, errors="coerce", utc=False)
    if dt.notna().sum() / nn.sum() >= 0.8:
        return dt
    return s.astype("string")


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
    if d.startswith("datetime"):
        converted = pd.to_datetime(s, errors="coerce", utc=False)
        return _coerce(converted)
    if d == "category":
        return s.astype("category")
    if d == "object":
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
    strict = _strict(op)
    out = df.copy()
    trim = bool(op.get("trim_whitespace", False))
    casing = op.get("standardize_casing", "none")
    out = _trim_and_case(out, trim, casing)

    if bool(op.get("auto_detect", False)):
        for col in list(out.columns):
            out[col] = _auto_convert_column(out[col])

    force = bool(op.get("force_conversion", False))
    invalid = op.get("invalid_conversion", "null")
    specs = op.get("dtypes") or []
    for spec in specs:
        if not isinstance(spec, dict):
            continue
        col = spec.get("column")
        dtype = spec.get("dtype") or spec.get("ui_type")
        if not col or not dtype:
            continue
        _require_columns(out, [col], strict, "cast")
        out[col] = _cast_series(
            out[col],
            str(dtype),
            force=force,
            invalid=invalid,
            strict=strict,
        )
    return out


class _SafeExprValidator(ast.NodeVisitor):
    _ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow, ast.FloorDiv)
    _ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)

    def __init__(self, columns: Set[str]):
        self._columns = columns

    def generic_visit(self, node: ast.AST) -> None:
        raise SchemaOpError(f"derive: disallowed syntax ({type(node).__name__})")

    def visit_Expression(self, node: ast.Expression) -> None:
        self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, (int, float, str, bool)) or node.value is None:
            return
        raise SchemaOpError("derive: invalid literal type")

    def visit_Name(self, node: ast.Name) -> None:
        if node.id not in self._columns:
            raise SchemaOpError(f'derive: unknown column "{node.id}"')

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if not isinstance(node.op, self._ALLOWED_UNARYOPS):
            raise SchemaOpError("derive: disallowed unary operator")
        self.visit(node.operand)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if not isinstance(node.op, self._ALLOWED_BINOPS):
            raise SchemaOpError("derive: disallowed binary operator")
        self.visit(node.left)
        self.visit(node.right)


_DERIVE_FORBIDDEN = re.compile(
    r"(^|\W)(import|exec|eval|open|getattr|setattr|delattr|globals|locals|__)\b",
    re.IGNORECASE,
)


def _validate_derive_expression(expression: str, columns: Sequence[str]) -> None:
    expr = str(expression or "").strip()
    if not expr:
        raise SchemaOpError("derive: expression is required")
    if _DERIVE_FORBIDDEN.search(expr):
        raise SchemaOpError("derive: expression contains forbidden tokens")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise SchemaOpError(f"derive: invalid expression syntax: {e}") from e
    _SafeExprValidator(set(columns)).visit(tree)


def _evaluate_derived_expression(
    df: pd.DataFrame,
    expression: str,
    *,
    engine: str,
) -> Union[pd.Series, Any]:
    expr = str(expression).strip()
    columns = list(df.columns)
    _validate_derive_expression(expr, columns)

    engine = str(engine or "safe_eval").strip().lower()

    if engine == "pandas_eval":
        if _DERIVE_FORBIDDEN.search(expr):
            raise SchemaOpError("derive: expression contains forbidden tokens")
        try:
            return df.eval(expr, engine="python")
        except Exception as e:
            raise SchemaOpError(f"derive: pandas_eval failed: {e}") from e

    if engine == "numpy":
        env = {col: df[col].to_numpy() for col in columns}
        try:
            tree = ast.parse(expr, mode="eval")
            code = compile(tree, "<derived>", "eval")
            result = eval(code, {"__builtins__": {}}, env)  # noqa: S307 — AST-whitelisted
        except Exception as e:
            raise SchemaOpError(f"derive: numpy evaluation failed: {e}") from e
        if isinstance(result, np.ndarray):
            return pd.Series(result, index=df.index)
        return result

    # safe_eval (default): column Series in env
    env = {col: df[col] for col in columns}
    try:
        tree = ast.parse(expr, mode="eval")
        code = compile(tree, "<derived>", "eval")
        return eval(code, {"__builtins__": {}}, env)  # noqa: S307 — AST-whitelisted
    except Exception as e:
        raise SchemaOpError(f"derive: safe_eval failed: {e}") from e


def _apply_derive(df: pd.DataFrame, op: dict) -> pd.DataFrame:
    columns_spec = op.get("columns") or []
    if not columns_spec:
        return df
    strict = _strict(op)
    engine = op.get("engine", "safe_eval")
    out = df.copy()
    for spec in columns_spec:
        if not isinstance(spec, dict):
            continue
        name = (spec.get("name") or "").strip()
        expression = spec.get("expression") or ""
        if not name:
            if strict:
                raise SchemaOpError("derive: column name is required")
            continue
        if name in out.columns:
            raise SchemaOpError(f'derive: column "{name}" already exists')
        try:
            out[name] = _evaluate_derived_expression(out, expression, engine=engine)
        except SchemaOpError:
            raise
        except Exception as e:
            raise SchemaOpError(f"derive: failed for column {name!r}: {e}") from e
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
    stable = bool(op.get("stable_sort", True))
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
    stable = bool(op.get("stable_sort", True))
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
        has_partition = bool(spec.get("has_partition", partition_by))
        if has_partition and partition_by:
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


_OP_HANDLERS = {
    "rename": _apply_rename,
    "drop": _apply_drop,
    "duplicate": _apply_duplicate,
    "cast": _apply_cast,
    "derive": _apply_derive,
    "reorder": _apply_reorder,
    "sort": _apply_sort,
    "rank": _apply_rank,
}


def apply_schema_op(df: pd.DataFrame, op: dict) -> pd.DataFrame:
    if not isinstance(op, dict):
        raise SchemaOpError("Each compiled op must be an object.")
    name = op.get("op")
    if not name:
        raise SchemaOpError("Compiled op missing 'op' field.")
    handler = _OP_HANDLERS.get(name)
    if handler is None:
        raise SchemaOpError(f"Unknown schema op: {name!r}")
    try:
        return handler(df, op)
    except SchemaOpError:
        raise
    except Exception as e:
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
    ops = form_data.get("compiled") or []
    if not isinstance(ops, list):
        raise SchemaOpError("compiled must be a list of op objects.")
    for op in _order_ops(ops):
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

    df = _load_parent_dataframe(node_item)
    df_out = execute_schema_editor(df, form_data)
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
        },
        "parquet_file_id": out_doc.id,
        "parquet_file_url": out_doc.file.url,
        "parquet_file_title": out_doc.title,
    }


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
