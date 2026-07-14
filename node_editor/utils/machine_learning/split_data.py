"""
Split Data node — sklearn train_test_split on upstream parquet.

This node only splits rows into train and test sets. Other ML nodes own adjacent steps:
  - feature_select: modeling schema (target, features, passthrough, ignored columns)
  - preprocess: imputation, encoding, scaling, optional univariate feature selection
  - cross_validation: k-fold CV
  - train / evaluate / predict: modeling and metrics

formData (snake_case; camelCase aliases accepted):
  - node_item_id
  - test_size (default 0.25), train_size (optional)
  - random_state (default 42), shuffle (default true)
  - stratify_mode (auto|none|column, default auto)
  - stratify_column / target_column (for auto and column modes)
  - task_type (auto|classification|regression, default auto)

response_data:
  - parquet_file_id / parquet_file_url — train set (primary downstream contract)
  - test_parquet_file_id / test_parquet_file_url — holdout set
  - stats, test_stats, plotly_figure
  - split_config / splitConfig (includes stratify_mode, stratify_enabled, stratify_warning)
"""
from __future__ import annotations

import io
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import sklearn
from django.core.files.base import ContentFile
from sklearn.model_selection import train_test_split
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)

_STRATIFY_MODES = frozenset({"auto", "none", "column"})
_TASK_TYPES = frozenset({"classification", "regression"})
_STRATIFY_COLUMN_KEYS = (
    "stratify_column",
    "stratifyColumn",
    "target_column",
    "targetColumn",
)
_MAX_AUTO_CLASS_CARDINALITY = 50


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
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _parse_fraction_or_percent(raw, *, name: str) -> float:
    if isinstance(raw, str):
        text = raw.strip()
        if text.endswith("%"):
            text = text[:-1].strip()
        try:
            value = float(text)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{name} must be a number.") from e
    else:
        try:
            value = float(raw)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{name} must be a number.") from e
    if 0.0 < value < 1.0:
        return value
    if 1.0 <= value <= 100.0:
        return value / 100.0
    raise ValueError(f"{name} must be between 0 and 1, or a percent up to 100.")


def _normalize_test_size(raw) -> Any:
    """Accept sklearn fractions (0.25), percents (25), or integer sample counts."""
    if raw is None or str(raw).strip() == "":
        return 0.25
    if isinstance(raw, bool):
        raise ValueError("test_size must be a number.")
    if isinstance(raw, int):
        if raw < 1:
            raise ValueError("Integer test_size must be at least 1 sample.")
        return raw
    return _parse_fraction_or_percent(raw, name="test_size")


def _normalize_train_size(raw) -> Optional[float]:
    if raw is None or str(raw).strip() == "":
        return None
    return _parse_fraction_or_percent(raw, name="train_size")


def _detect_task_type(y: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(y):
        non_null = y.dropna()
        if non_null.empty:
            return "regression"
        if non_null.nunique() <= 20 and (non_null % 1 == 0).all():
            return "classification"
        return "regression"
    return "classification"


def _normalize_stratify_mode(form_data: dict) -> str:
    raw = _pick(form_data, "stratify_mode", "stratifyMode")
    if raw is None:
        legacy = _pick(form_data, "stratify")
        if legacy is not None:
            return "auto" if _truthy(legacy) else "none"
        return "auto"
    mode = str(raw).strip().lower()
    if mode not in _STRATIFY_MODES:
        raise ValueError(
            f'stratify_mode must be one of: {", ".join(sorted(_STRATIFY_MODES))}.'
        )
    return mode


def _normalize_task_type(raw, y: pd.Series) -> str:
    if raw is None or str(raw).strip() == "":
        return _detect_task_type(y)
    task_type = str(raw).strip().lower()
    if task_type == "auto":
        return _detect_task_type(y)
    if task_type not in _TASK_TYPES:
        raise ValueError('task_type must be "auto", "classification", or "regression".')
    return task_type


def _find_upstream_ml_config(node_item: Optional[NodeItem]) -> Dict[str, Any]:
    node = node_item.parent if node_item else None
    while node is not None:
        response = node.response_data or {}
        ml_config = response.get("ml_config") or response.get("mlConfig")
        if isinstance(ml_config, dict) and ml_config.get("target_column"):
            return ml_config
        node = node.parent
    return {}


def _resolve_stratify_column_name(
    form_data: dict,
    df: pd.DataFrame,
    node_item: Optional[NodeItem],
) -> Optional[str]:
    col = _pick(form_data, *_STRATIFY_COLUMN_KEYS)
    if col and str(col).strip() in df.columns:
        return str(col).strip()
    target = _find_upstream_ml_config(node_item).get("target_column")
    if target and str(target) in df.columns:
        return str(target)
    return None


def _stratify_form_defaults(form_data: dict) -> Dict[str, Any]:
    return {
        "stratify_mode": _pick(form_data, "stratify_mode", "stratifyMode", default="auto"),
        "stratify_enabled": False,
        "stratify_column": _pick(form_data, *_STRATIFY_COLUMN_KEYS),
        "stratify_warning": None,
        "task_type": _pick(form_data, "task_type", "taskType", default="auto"),
    }


def _stratify_skip(meta: Dict[str, Any], message: str) -> Tuple[None, Dict[str, Any]]:
    meta["stratify_warning"] = message
    return None, meta


def _stratify_class_check(series: pd.Series) -> Tuple[bool, Optional[str]]:
    if series.isna().any():
        return False, "stratify column contains null values"
    if series.nunique() < 2:
        return False, "stratify column must have at least 2 classes"
    if series.value_counts().min() < 2:
        return False, "each class needs at least 2 samples for stratified split"
    return True, None


def _resolve_stratify(
    df: pd.DataFrame,
    form_data: dict,
    node_item: Optional[NodeItem],
    *,
    shuffle: bool,
) -> Tuple[Optional[Any], Dict[str, Any]]:
    mode = _normalize_stratify_mode(form_data)
    meta = _stratify_form_defaults(form_data)
    meta["stratify_mode"] = mode

    if mode == "none":
        return None, meta

    col = _resolve_stratify_column_name(form_data, df, node_item)
    meta["stratify_column"] = col

    if mode == "column":
        if not col:
            raise ValueError(
                'stratify_mode is "column" but stratify_column was not found in the data.'
            )
        if not shuffle:
            raise ValueError('stratify_mode "column" requires shuffle=True.')
    elif not col:
        return _stratify_skip(meta, "Auto stratification skipped: no target column configured.")
    elif not shuffle:
        return _stratify_skip(meta, "Auto stratification skipped: shuffle=False.")

    series = df[col]
    task_type = _normalize_task_type(_pick(form_data, "task_type", "taskType"), series)
    meta["task_type"] = task_type

    if mode == "auto" and task_type != "classification":
        return _stratify_skip(
            meta, f"Auto stratification skipped: inferred task type is {task_type}."
        )
    if mode == "auto" and series.nunique() > _MAX_AUTO_CLASS_CARDINALITY:
        return _stratify_skip(
            meta,
            f"Auto stratification skipped: more than {_MAX_AUTO_CLASS_CARDINALITY} classes.",
        )

    ok, reason = _stratify_class_check(series)
    if not ok:
        if mode == "column":
            raise ValueError(f"Stratified split not possible: {reason}")
        return _stratify_skip(meta, f"Auto stratification skipped: {reason}")

    meta["stratify_enabled"] = True
    if pd.api.types.is_numeric_dtype(series):
        stratify_values = series.to_numpy()
    else:
        stratify_values, _ = pd.factorize(series.astype(str))
    return stratify_values, meta


def _split_config(
    form_data: dict,
    *,
    status: str = "pending",
    train_rows: int = 0,
    test_rows: int = 0,
    total_rows: int = 0,
    resolved_test_size: Any = None,
    resolved_train_size: Any = None,
    resolved_random_state: Any = None,
    resolved_shuffle: Optional[bool] = None,
    stratify_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    total = total_rows or train_rows + test_rows
    shuffle = (
        resolved_shuffle
        if resolved_shuffle is not None
        else _truthy(_pick(form_data, "shuffle", default=True))
    )
    cfg: Dict[str, Any] = {
        "test_size": resolved_test_size if resolved_test_size is not None else _pick(
            form_data, "test_size", "testSize", default=0.25
        ),
        "train_size": resolved_train_size if resolved_train_size is not None else _pick(
            form_data, "train_size", "trainSize"
        ),
        "random_state": (
            resolved_random_state
            if resolved_random_state is not None
            else _pick(form_data, "random_state", "randomState", default=42)
        ),
        "shuffle": shuffle,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "total_rows": total,
        "train_fraction": round(train_rows / total, 6) if total else None,
        "test_fraction": round(test_rows / total, 6) if total else None,
        "sklearn_version": sklearn.__version__,
        "status": status,
        **(stratify_meta or _stratify_form_defaults(form_data)),
    }
    return cfg


def _get_parquet_collection() -> Collection:
    collection = Collection.objects.filter(name="Parquet").first()
    if collection is not None:
        return collection
    root = Collection.get_first_root_node()
    if root is None:
        raise RuntimeError("Wagtail has no root collection.")
    return root.add_child(name="Parquet")


def _document_title(node_item: NodeItem, suffix: str = "") -> str:
    return f"{node_item.html_id}_{suffix}" if suffix else node_item.html_id


def _persist_parquet(
    node_item: NodeItem,
    df: pd.DataFrame,
    *,
    suffix: str = "",
) -> Document:
    parquet_buffer = io.BytesIO()
    df.to_parquet(parquet_buffer, index=False, engine="pyarrow")
    parquet_buffer.seek(0)

    collection = _get_parquet_collection()
    title = _document_title(node_item, suffix)
    parquet_filename = f"{title}.parquet"

    existing_doc = Document.objects.filter(title=title).first()
    parquet_file = ContentFile(parquet_buffer.read(), name=parquet_filename)

    if existing_doc:
        existing_doc.collection = collection
        existing_doc.file.save(parquet_filename, parquet_file, save=True)
        existing_doc.save(update_fields=["collection"])
        return existing_doc

    return Document.objects.create(
        title=title,
        file=parquet_file,
        collection=collection,
    )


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


def _load_parent_dataframe(
    node_item: NodeItem,
    form_data: Optional[dict] = None,
) -> pd.DataFrame:
    """Resolve upstream parquet id and load it.

    Raises ValueError when no input is wired or the document is missing.
    """
    try:
        return _load_dataframe(_resolve_parquet_file_id(node_item, form_data))
    except Document.DoesNotExist:
        raise ValueError("Parquet document for input data does not exist.") from None


def execute_split_data(
    df: pd.DataFrame,
    form_data: dict,
    node_item: Optional[NodeItem] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    if df.empty:
        raise ValueError("Cannot split an empty dataset.")

    test_size_raw = _pick(form_data, "test_size", "testSize", default=0.25)
    train_size_raw = _pick(form_data, "train_size", "trainSize")
    random_state = _pick(form_data, "random_state", "randomState", default=42)
    shuffle = _truthy(_pick(form_data, "shuffle", default=True))

    split_kwargs: Dict[str, Any] = {
        "random_state": int(random_state) if random_state is not None else None,
        "shuffle": shuffle,
    }

    train_size_val = _normalize_train_size(train_size_raw)
    if train_size_val is not None:
        split_kwargs["train_size"] = train_size_val
    else:
        split_kwargs["test_size"] = _normalize_test_size(test_size_raw)

    stratify_values, stratify_meta = _resolve_stratify(
        df, form_data, node_item, shuffle=shuffle
    )
    if stratify_values is not None:
        split_kwargs["stratify"] = stratify_values

    train_df, test_df = train_test_split(df, **split_kwargs)
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Split produced an empty train or test set. Adjust test_size / train_size."
        )

    split_config = _split_config(
        form_data,
        status="complete",
        train_rows=len(train_df),
        test_rows=len(test_df),
        total_rows=len(df),
        resolved_test_size=split_kwargs.get("test_size", test_size_raw),
        resolved_train_size=split_kwargs.get("train_size", train_size_raw),
        resolved_random_state=split_kwargs.get("random_state"),
        resolved_shuffle=shuffle,
        stratify_meta=stratify_meta,
    )
    return train_df, test_df, split_config


def _build_response_data(
    train_df: pd.DataFrame,
    form_data: dict,
    train_doc: Optional[Document],
    *,
    split_config: Dict[str, Any],
    test_df: Optional[pd.DataFrame] = None,
    test_doc: Optional[Document] = None,
    message: Optional[str] = None,
) -> dict:
    preview_max_rows = resolve_preview_max_rows(form_data)
    plotly_figure = dataframe_to_plotly_table(train_df, max_rows=preview_max_rows)

    result: Dict[str, Any] = {
        "plotly_figure": plotly_figure,
        "figure": plotly_figure,
        "preview_max_rows": preview_max_rows,
        "max_rows": preview_max_rows,
        "stats": {
            "rows": len(train_df),
            "columns": len(train_df.columns),
            "column_names": list(train_df.columns),
        },
        "split_config": split_config,
        "splitConfig": split_config,
    }
    if train_doc is not None:
        result["parquet_file_id"] = train_doc.id
        result["parquet_file_url"] = train_doc.file.url
        result["parquet_file_title"] = train_doc.title
    if message:
        result["message"] = message
    if test_df is not None:
        result["test_stats"] = {
            "rows": len(test_df),
            "columns": len(test_df.columns),
            "column_names": list(test_df.columns),
        }
    if test_doc is not None:
        result["test_parquet_file_id"] = test_doc.id
        result["test_parquet_file_url"] = test_doc.file.url
        result["test_parquet_file_title"] = test_doc.title
    return result


def _empty_response(message: str, form_data: Optional[dict] = None) -> dict:
    return _build_response_data(
        pd.DataFrame(),
        form_data or {},
        None,
        split_config=_split_config(form_data or {}, status="unavailable"),
        message=message,
    )


def init_split_data_from_parent(node_item: NodeItem) -> dict:
    """On connection: pass-through parent preview only — split is not executed yet."""
    if not node_item.parent:
        return _empty_response("No parent connected.")

    parent_response = node_item.parent.response_data or {}
    parquet_file_id = parent_response.get("parquet_file_id")
    if parquet_file_id is None:
        return _empty_response("Run the parent node first.")

    try:
        df = _load_dataframe(int(parquet_file_id))
    except Document.DoesNotExist:
        return _empty_response("Parent parquet document not found.")

    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    Document.objects.filter(title=_document_title(node_item, "test")).delete()
    train_doc = _persist_parquet(node_item, df)

    return _build_response_data(
        df,
        form_data,
        train_doc,
        split_config=_split_config(form_data, status="not_executed", total_rows=len(df)),
        message="Split not executed yet. Run the node to create train and test sets.",
    )


def split_data(form_data: dict) -> dict:
    """Dispatcher entry (original_id: split_data)."""
    try:
        node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
        if node_item_id is None:
            raise ValueError("node_item_id is required.")
        node_item = NodeItem.objects.get(id=node_item_id)

        df = _load_parent_dataframe(node_item, form_data)
        train_df, test_df, split_config = execute_split_data(df, form_data, node_item)

        return _build_response_data(
            train_df,
            form_data,
            _persist_parquet(node_item, train_df),
            test_df=test_df,
            test_doc=_persist_parquet(node_item, test_df, suffix="test"),
            split_config=split_config,
        )
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.") from None
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"An error occurred: {e}") from e
