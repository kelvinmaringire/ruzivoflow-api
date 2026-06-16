"""
Split Data node — sklearn train_test_split on upstream modeling parquet.

formData (snake_case; camelCase aliases accepted):
  - node_item_id
  - test_size (default 0.25), train_size (optional)
  - random_state (default 42), shuffle (default true)
  - stratify (bool), stratify_column / target_column (optional for stratified split)

response_data:
  - parquet_file_id / parquet_file_url — train set (primary downstream contract)
  - test_parquet_file_id / test_parquet_file_url — holdout set
  - stats, test_stats, plotly_figure
  - split_config / splitConfig
"""
from __future__ import annotations

import io
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import sklearn
from django.core.files.base import ContentFile
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)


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


def _normalize_test_size(raw) -> Any:
    """
    Accept sklearn-style fractions (0.25), percent-style values (25), or sample counts (int).
    """
    if raw is None or str(raw).strip() == "":
        return 0.25
    if isinstance(raw, str):
        text = raw.strip()
        if text.endswith("%"):
            text = text[:-1].strip()
        try:
            value = float(text)
        except (TypeError, ValueError) as e:
            raise ValueError("test_size must be a number.") from e
        if 0.0 < value < 1.0:
            return value
        if 1.0 <= value <= 100.0:
            return value / 100.0
        raise ValueError("test_size must be between 0 and 1, or a percent up to 100.")
    if isinstance(raw, bool):
        raise ValueError("test_size must be a number.")
    if isinstance(raw, int):
        if raw < 1:
            raise ValueError("Integer test_size must be at least 1 sample.")
        return raw
    try:
        value = float(raw)
    except (TypeError, ValueError) as e:
        raise ValueError("test_size must be a number.") from e
    if 0.0 < value < 1.0:
        return value
    if 1.0 <= value <= 100.0:
        return value / 100.0
    raise ValueError("test_size must be between 0 and 1, or a percent up to 100.")


def _normalize_train_size(raw) -> Optional[float]:
    if raw is None or str(raw).strip() == "":
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if text.endswith("%"):
            text = text[:-1].strip()
        try:
            value = float(text)
        except (TypeError, ValueError) as e:
            raise ValueError("train_size must be a number.") from e
    else:
        try:
            value = float(raw)
        except (TypeError, ValueError) as e:
            raise ValueError("train_size must be a number.") from e
    if 0.0 < value < 1.0:
        return value
    if 1.0 <= value <= 100.0:
        return value / 100.0
    raise ValueError("train_size must be between 0 and 1, or a percent up to 100.")


def _dataframe_stats(df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
    }


def _split_config_from_form(form_data: dict, *, status: str = "pending") -> Dict[str, Any]:
    test_size = _pick(form_data, "test_size", "testSize", default=0.25)
    train_size = _pick(form_data, "train_size", "trainSize")
    random_state = _pick(form_data, "random_state", "randomState", default=42)
    shuffle = _pick(form_data, "shuffle", default=True)
    stratify_col = _pick(
        form_data,
        "stratify_column",
        "stratifyColumn",
        "target_column",
        "targetColumn",
    )
    return {
        "test_size": test_size,
        "train_size": train_size,
        "random_state": random_state,
        "shuffle": _truthy(shuffle),
        "stratify": _truthy(_pick(form_data, "stratify", default=False)),
        "stratify_column": str(stratify_col).strip() if stratify_col else None,
        "train_rows": 0,
        "test_rows": 0,
        "total_rows": 0,
        "train_fraction": None,
        "test_fraction": None,
        "sklearn_version": sklearn.__version__,
        "status": status,
    }


def _attach_split_payload(
    result: Dict[str, Any],
    form_data: dict,
    extra: Optional[Dict[str, Any]] = None,
    *,
    status: Optional[str] = None,
) -> Dict[str, Any]:
    split_config = _split_config_from_form(form_data, status=status or "pending")
    if extra and extra.get("split_config"):
        split_config.update(extra["split_config"])
    result["split_config"] = _json_safe(split_config)
    result["splitConfig"] = result["split_config"]
    return result


def _get_parquet_collection() -> Collection:
    collection = Collection.objects.filter(name="Parquet").first()
    if collection is not None:
        return collection
    root = Collection.get_first_root_node()
    if root is None:
        raise RuntimeError("Wagtail has no root collection.")
    return root.add_child(name="Parquet")


def _document_title(node_item: NodeItem, suffix: str = "") -> str:
    if suffix:
        return f"{node_item.html_id}_{suffix}"
    return node_item.html_id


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


def _load_parent_dataframe(
    node_item: NodeItem,
    form_data: Optional[dict] = None,
) -> pd.DataFrame:
    parquet_file_id = _resolve_parquet_file_id(node_item, form_data)
    parquet_doc = Document.objects.get(id=parquet_file_id)
    with parquet_doc.file.open(mode="rb") as f:
        return pd.read_parquet(f)


def _resolve_stratify_column(
    form_data: dict,
    df: pd.DataFrame,
    node_item: NodeItem,
) -> Optional[str]:
    col = _pick(
        form_data,
        "stratify_column",
        "stratifyColumn",
        "target_column",
        "targetColumn",
    )
    if col and str(col).strip() in df.columns:
        return str(col).strip()

    parent = node_item.parent
    if parent and parent.response_data:
        parent_ml = parent.response_data.get("ml_config") or parent.response_data.get("mlConfig") or {}
        parent_target = parent_ml.get("target_column")
        if parent_target and parent_target in df.columns:
            return str(parent_target)

    return None


def _stratify_values(series: pd.Series):
    """Stratify labels for train_test_split (same length as input rows)."""
    if pd.api.types.is_numeric_dtype(series):
        return series.to_numpy()
    encoder = LabelEncoder()
    return encoder.fit_transform(series.astype(str))


def execute_split_data(
    df: pd.DataFrame,
    form_data: dict,
    node_item: NodeItem,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    if df.empty:
        raise ValueError("Cannot split an empty dataset.")

    test_size_raw = _pick(form_data, "test_size", "testSize", default=0.25)
    train_size_raw = _pick(form_data, "train_size", "trainSize")
    random_state = _pick(form_data, "random_state", "randomState", default=42)
    shuffle = _truthy(_pick(form_data, "shuffle", default=True))
    use_stratify = _truthy(_pick(form_data, "stratify", default=False))

    split_kwargs: Dict[str, Any] = {
        "random_state": int(random_state) if random_state is not None else None,
        "shuffle": shuffle,
    }

    train_size_val = _normalize_train_size(train_size_raw)
    if train_size_val is not None:
        split_kwargs["train_size"] = train_size_val
    else:
        split_kwargs["test_size"] = _normalize_test_size(test_size_raw)

    stratify_col = None
    if use_stratify:
        if not shuffle:
            raise ValueError("stratify requires shuffle=True.")
        stratify_col = _resolve_stratify_column(form_data, df, node_item)
        if not stratify_col:
            raise ValueError(
                "stratify is enabled but no stratify column was found. "
                "Set stratify_column or connect a Feature Selection node with a target."
            )
        stratify_series = df[stratify_col].dropna()
        if stratify_series.empty:
            raise ValueError(f'stratify column "{stratify_col}" has no non-null values.')
        if stratify_series.nunique() < 2:
            raise ValueError(
                f'stratify column "{stratify_col}" must have at least 2 classes.'
            )
        split_kwargs["stratify"] = _stratify_values(df[stratify_col])

    train_df, test_df = train_test_split(df, **split_kwargs)
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Split produced an empty train or test set. Adjust test_size / train_size."
        )

    total = len(df)
    split_config = {
        "test_size": split_kwargs.get("test_size", test_size_raw),
        "train_size": split_kwargs.get("train_size", train_size_raw),
        "random_state": split_kwargs.get("random_state"),
        "shuffle": shuffle,
        "stratify": use_stratify,
        "stratify_column": stratify_col,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "total_rows": total,
        "train_fraction": round(len(train_df) / total, 6),
        "test_fraction": round(len(test_df) / total, 6),
        "sklearn_version": sklearn.__version__,
        "status": "complete",
    }

    return train_df, test_df, {"split_config": split_config}


def _build_response_data(
    train_df: pd.DataFrame,
    form_data: dict,
    train_doc: Document,
    *,
    test_df: Optional[pd.DataFrame] = None,
    test_doc: Optional[Document] = None,
    extra: Optional[Dict[str, Any]] = None,
    status: Optional[str] = None,
    message: Optional[str] = None,
) -> dict:
    preview_max_rows = resolve_preview_max_rows(form_data)
    plotly_figure = dataframe_to_plotly_table(train_df, max_rows=preview_max_rows)

    result: Dict[str, Any] = {
        "plotly_figure": plotly_figure,
        "figure": plotly_figure,
        "preview_max_rows": preview_max_rows,
        "max_rows": preview_max_rows,
        "stats": _dataframe_stats(train_df),
        "parquet_file_id": train_doc.id,
        "parquet_file_url": train_doc.file.url,
        "parquet_file_title": train_doc.title,
    }
    if message:
        result["message"] = message
    if test_df is not None:
        result["test_stats"] = _dataframe_stats(test_df)
    if test_doc is not None:
        result["test_parquet_file_id"] = test_doc.id
        result["test_parquet_file_url"] = test_doc.file.url
        result["test_parquet_file_title"] = test_doc.title
    return _attach_split_payload(result, form_data, extra=extra, status=status)


def _empty_response(message: str) -> dict:
    split_config = _split_config_from_form({}, status="unavailable")
    return {
        "html_table": "",
        "stats": {"rows": 0, "columns": 0, "column_names": []},
        "test_stats": {"rows": 0, "columns": 0, "column_names": []},
        "message": message,
        "split_config": split_config,
        "splitConfig": split_config,
    }


def delete_split_data_parquets(node_item: NodeItem) -> None:
    """Delete train + test Wagtail documents owned by this split_data node."""
    Document.objects.filter(title=_document_title(node_item)).delete()
    Document.objects.filter(title=_document_title(node_item, "test")).delete()


def _delete_test_parquet(node_item: NodeItem) -> None:
    """Remove stale test document so init does not leave a misleading empty test set."""
    Document.objects.filter(title=_document_title(node_item, "test")).delete()


def init_split_data_from_parent(node_item: NodeItem) -> dict:
    """On connection: pass-through parent preview only — split is not executed yet."""
    if not node_item.parent:
        return _empty_response("No parent connected.")

    parent_response = node_item.parent.response_data or {}
    parquet_file_id = parent_response.get("parquet_file_id")
    if parquet_file_id is None:
        return _empty_response("Run the parent node first.")

    try:
        parquet_doc = Document.objects.get(id=parquet_file_id)
    except Document.DoesNotExist:
        return _empty_response("Parent parquet document not found.")

    with parquet_doc.file.open(mode="rb") as f:
        df = pd.read_parquet(f)

    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    _delete_test_parquet(node_item)
    train_doc = _persist_parquet(node_item, df)

    split_config = _split_config_from_form(form_data, status="not_executed")
    split_config["total_rows"] = len(df)

    return _build_response_data(
        df,
        form_data,
        train_doc,
        status="not_executed",
        message="Split not executed yet. Run the node to create train and test sets.",
        extra={"split_config": split_config},
    )


def run_split_data(form_data: dict) -> dict:
    """Load parent parquet → train_test_split → persist train + test → response_data."""
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    df = _load_parent_dataframe(node_item, form_data)
    train_df, test_df, extra = execute_split_data(df, form_data, node_item)

    train_doc = _persist_parquet(node_item, train_df)
    test_doc = _persist_parquet(node_item, test_df, suffix="test")

    return _build_response_data(
        train_df,
        form_data,
        train_doc,
        test_df=test_df,
        test_doc=test_doc,
        extra=extra,
    )


def split_data(form_data: dict) -> dict:
    """Dispatcher entry (original_id: split_data)."""
    try:
        return run_split_data(form_data)
    except Document.DoesNotExist:
        raise ValueError("Parquet document for input data does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
