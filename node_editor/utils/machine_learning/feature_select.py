"""
Feature Selection node — choose target (y), score candidate predictors (X) with scikit-learn,
persist modeling-ready parquet (target + selected features + passthrough columns).

FeatureSelectionNodePanel formData (snake_case; camelCase aliases accepted):
  - node_item_id, target_column, task_type (auto|classification|regression)
  - id_column, exclude_columns, feature_columns
  - method (select_k_best|select_percentile|variance_threshold)
  - k, percentile, score_func, variance_threshold
  - input_data (optional; ignored — parent parquet is the source of truth)

response_data contract (FeatureSelectionNodePanel reads):
  - parquet_file_id, parquet_file_url, stats, plotly_figure, figure
  - ml_config / mlConfig: target_column, task_type, method, n_selected, n_candidates,
    selected_features, candidate_features, passthrough_columns, status
  - feature_selection / featureSelection: scores[{ rank, feature, score, selected }]
"""
from __future__ import annotations

import io
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import sklearn
from django.core.files.base import ContentFile
from sklearn.feature_selection import (
    SelectKBest,
    SelectPercentile,
    VarianceThreshold,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.preprocessing import LabelEncoder
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)

_SCORE_FUNCS = {
    "f_classif": f_classif,
    "f_regression": f_regression,
    "mutual_info_classif": mutual_info_classif,
    "mutual_info_regression": mutual_info_regression,
}

_CLASSIFICATION_SCORES = ("f_classif", "mutual_info_classif")
_REGRESSION_SCORES = ("f_regression", "mutual_info_regression")

_METHODS = frozenset({"select_k_best", "select_percentile", "variance_threshold"})
_TASK_TYPES = frozenset({"auto", "classification", "regression"})


def _pick(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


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
    if callable(value):
        return getattr(value, "__name__", str(value))
    return value


def _candidate_features(
    df: pd.DataFrame,
    form_data: dict,
    target: Optional[str] = None,
) -> List[str]:
    target = (target or "").strip() or None
    passthrough = _passthrough_columns(form_data)
    explicit = _pick(form_data, "feature_columns", "featureColumns")
    if target:
        return _numeric_feature_columns(df, target, passthrough, explicit)
    skip = set(passthrough)
    if target:
        skip.add(target)
    if explicit:
        return [str(c) for c in explicit if str(c) in df.columns]
    return [
        c
        for c in df.columns
        if c not in skip and pd.api.types.is_numeric_dtype(df[c])
    ]


def _normalize_task_type(raw, *, default: str = "auto") -> str:
    task_type = str(raw or default).strip().lower()
    return task_type if task_type in _TASK_TYPES else default


def _normalize_method(raw) -> str:
    method = str(raw or "select_k_best").strip().lower()
    return method if method in _METHODS else "select_k_best"


def _exclude_columns_only(form_data: dict) -> List[str]:
    exclude = _pick(form_data, "exclude_columns", "excludeColumns") or []
    if isinstance(exclude, str):
        exclude = [c.strip() for c in exclude.split(",") if c.strip()]
    id_col = _pick(form_data, "id_column", "idColumn")
    id_col = str(id_col).strip() if id_col else None
    return [str(c).strip() for c in exclude if str(c).strip() and str(c).strip() != id_col]


def _ml_config_from_form(
    df: pd.DataFrame,
    form_data: dict,
    *,
    status: str = "pending",
) -> Dict[str, Any]:
    """Build ml_config shape expected by FeatureSelectionNodePanel."""
    target = _pick(form_data, "target_column", "targetColumn")
    target = str(target).strip() if target else None
    id_column = _pick(form_data, "id_column", "idColumn")
    id_column = str(id_column).strip() if id_column else None
    passthrough = _passthrough_columns(form_data)
    exclude_columns = _exclude_columns_only(form_data)
    explicit = _pick(form_data, "feature_columns", "featureColumns")
    if explicit is not None and not isinstance(explicit, list):
        explicit = None
    candidates = _candidate_features(df, form_data, target)

    return {
        "target_column": target,
        "task_type": _normalize_task_type(_pick(form_data, "task_type", "taskType")),
        "method": _normalize_method(_pick(form_data, "method")),
        "id_column": id_column,
        "exclude_columns": exclude_columns,
        "feature_columns": list(explicit) if explicit else candidates,
        "candidate_features": candidates,
        "selected_features": [],
        "passthrough_columns": passthrough,
        "n_candidates": len(candidates),
        "n_selected": 0,
        "status": status,
    }


def _empty_ml_config(
    df: pd.DataFrame,
    form_data: dict,
    *,
    status: str = "pending",
) -> Dict[str, Any]:
    return _ml_config_from_form(df, form_data, status=status)


def _empty_feature_selection(*, status: str = "pending") -> Dict[str, Any]:
    return {
        "scores": [],
        "selector_params": {},
        "sklearn_version": sklearn.__version__,
        "status": status,
    }


def _attach_ml_payload(
    result: Dict[str, Any],
    df: pd.DataFrame,
    form_data: dict,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ml_config = _empty_ml_config(df, form_data)
    feature_meta = _empty_feature_selection()

    if extra:
        if extra.get("ml_config"):
            ml_config.update(extra["ml_config"])
            ml_config["status"] = "complete"
        if extra.get("feature_selection"):
            feature_meta.update(extra["feature_selection"])
            feature_meta["status"] = "complete"

    result["ml_config"] = ml_config
    result["feature_selection"] = feature_meta
    # CamelCase aliases for frontend stores that expect them.
    result["mlConfig"] = ml_config
    result["featureSelection"] = feature_meta
    return _json_safe(result)


def _get_parquet_collection() -> Collection:
    """Return the Wagtail Parquet collection (child of root)."""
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


def _persist_parquet(node_item: NodeItem, df: pd.DataFrame) -> Document:
    parquet_buffer = io.BytesIO()
    df.to_parquet(parquet_buffer, index=False, engine="pyarrow")
    parquet_buffer.seek(0)

    collection = _get_parquet_collection()
    title = _document_title(node_item)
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


def _passthrough_columns(form_data: dict) -> List[str]:
    cols: List[str] = []
    id_col = _pick(form_data, "id_column", "idColumn")
    if id_col and str(id_col).strip():
        cols.append(str(id_col).strip())
    exclude = _pick(form_data, "exclude_columns", "excludeColumns") or []
    if isinstance(exclude, str):
        exclude = [c.strip() for c in exclude.split(",") if c.strip()]
    for col in exclude:
        s = str(col).strip()
        if s and s not in cols:
            cols.append(s)
    return cols


def _numeric_feature_columns(
    df: pd.DataFrame,
    target: str,
    passthrough: Sequence[str],
    explicit: Optional[Sequence[str]],
) -> List[str]:
    if explicit:
        return [str(c) for c in explicit if str(c) in df.columns]

    skip = {target, *passthrough}
    return [
        c
        for c in df.columns
        if c not in skip and pd.api.types.is_numeric_dtype(df[c])
    ]


def _detect_task_type(y: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(y):
        non_null = y.dropna()
        if non_null.empty:
            return "regression"
        n_unique = non_null.nunique()
        if n_unique <= 20 and (non_null % 1 == 0).all():
            return "classification"
        return "regression"
    return "classification"


def _normalize_target_series(y: pd.Series) -> pd.Series:
    """Treat blank strings as null for object/string targets."""
    if pd.api.types.is_string_dtype(y) or y.dtype == object:
        out = y.astype("string")
        return out.mask(out.str.strip() == "", pd.NA)
    return y


def _prepare_target_for_sklearn(
    y: pd.Series,
    task_type: str,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Encode target for sklearn. Original column values stay in the output parquet.
    String/category targets are label-encoded for classification only.
    """
    info: Dict[str, Any] = {"encoded": False}

    if task_type == "regression":
        if pd.api.types.is_numeric_dtype(y):
            y_fit = pd.to_numeric(y, errors="coerce")
        else:
            y_fit = pd.to_numeric(y.astype("string").str.strip(), errors="coerce")
        if y_fit.isna().any():
            raise ValueError(
                "target_column must be numeric for regression (could not convert all values)."
            )
        return y_fit.to_numpy(dtype=float), info

    if pd.api.types.is_numeric_dtype(y):
        return y.to_numpy(), info

    encoder = LabelEncoder()
    y_fit = encoder.fit_transform(y.astype(str))
    info["encoded"] = True
    info["target_classes"] = encoder.classes_.tolist()
    return y_fit, info


def _validate_selector_scores(selector, method: str) -> None:
    if method == "variance_threshold":
        return
    scores = getattr(selector, "scores_", None)
    if scores is None:
        return
    if np.all(np.isnan(scores)):
        raise ValueError(
            "Feature selection produced no valid scores. "
            "Check that the target column has usable values for the selected task type."
        )


def _resolve_score_func(form_data: dict, task_type: str):
    raw = _pick(form_data, "score_func", "scoreFunc")
    if raw:
        key = str(raw).strip().lower()
        if key not in _SCORE_FUNCS:
            raise ValueError(
                f'Unknown score_func "{raw}". '
                f'Use one of: {", ".join(sorted(_SCORE_FUNCS))}.'
            )
        if task_type == "classification" and key in _REGRESSION_SCORES:
            raise ValueError(f'score_func "{raw}" is for regression, not classification.')
        if task_type == "regression" and key in _CLASSIFICATION_SCORES:
            raise ValueError(f'score_func "{raw}" is for classification, not regression.')
        return _SCORE_FUNCS[key]

    return f_classif if task_type == "classification" else f_regression


def _build_selector(form_data: dict, task_type: str, n_features: int):
    method = _normalize_method(_pick(form_data, "method"))

    if method == "variance_threshold":
        threshold = _pick(form_data, "variance_threshold", "varianceThreshold", default=0.0)
        try:
            threshold = float(threshold)
        except (TypeError, ValueError) as e:
            raise ValueError("variance_threshold must be a number.") from e
        return method, VarianceThreshold(threshold=threshold)

    if method == "select_percentile":
        percentile = _pick(form_data, "percentile", default=25)
        try:
            percentile = float(percentile)
        except (TypeError, ValueError) as e:
            raise ValueError("percentile must be a number.") from e
        score_func = _resolve_score_func(form_data, task_type)
        return method, SelectPercentile(score_func=score_func, percentile=percentile)

    if method == "select_k_best":
        k = _pick(form_data, "k", default=10)
        try:
            k = int(k)
        except (TypeError, ValueError) as e:
            raise ValueError("k must be an integer.") from e
        if k < 1:
            raise ValueError("k must be at least 1.")
        k = min(k, n_features)
        score_func = _resolve_score_func(form_data, task_type)
        return method, SelectKBest(score_func=score_func, k=k)

    raise ValueError(
        f'Unknown method "{method}". '
        "Use select_k_best, select_percentile, or variance_threshold."
    )


def _feature_scores(
    selector,
    method: str,
    feature_names: List[str],
    support: np.ndarray,
) -> List[Dict[str, Any]]:
    scores_arr = getattr(selector, "scores_", None)
    rows: List[Dict[str, Any]] = []

    if scores_arr is not None:
        order = np.argsort(-np.nan_to_num(scores_arr, nan=-np.inf))
        rank_map = {int(idx): rank + 1 for rank, idx in enumerate(order)}
        for i, name in enumerate(feature_names):
            rows.append({
                "feature": name,
                "score": _json_safe(scores_arr[i]),
                "rank": rank_map.get(i, len(feature_names)),
                "selected": bool(support[i]),
            })
        rows.sort(key=lambda r: r["rank"])
        return rows

    for i, name in enumerate(feature_names):
        rows.append({
            "feature": name,
            "score": None,
            "rank": i + 1,
            "selected": bool(support[i]),
        })
    return rows


def execute_feature_selection(
    df: pd.DataFrame,
    form_data: dict,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    target = _pick(form_data, "target_column", "targetColumn")
    if not target or not str(target).strip():
        raise ValueError("target_column is required.")
    target = str(target).strip()

    if target not in df.columns:
        raise ValueError(f'target_column not found: "{target}"')

    passthrough = _passthrough_columns(form_data)
    for col in passthrough:
        if col not in df.columns:
            raise ValueError(f'passthrough column not found: "{col}"')

    explicit = _pick(form_data, "feature_columns", "featureColumns")
    if explicit is not None and not isinstance(explicit, list):
        raise ValueError("feature_columns must be a list of column names.")

    feature_cols = _numeric_feature_columns(df, target, passthrough, explicit)
    if not feature_cols:
        raise ValueError("No candidate feature columns found (use numeric columns or set feature_columns).")

    for col in feature_cols:
        if col not in df.columns:
            raise ValueError(f'feature column not found: "{col}"')

    work_cols = list(dict.fromkeys([*passthrough, target, *feature_cols]))
    work = df[work_cols].copy()
    work[target] = _normalize_target_series(work[target])
    work = work.dropna(subset=[target, *feature_cols])
    if work.empty:
        raise ValueError("No rows remain after dropping nulls in target and features.")

    y = work[target]
    X = work[feature_cols]

    task_raw = _pick(form_data, "task_type", "taskType", default="auto")
    task_type = (
        _detect_task_type(y)
        if _normalize_task_type(task_raw) == "auto"
        else _normalize_task_type(task_raw, default="classification")
    )

    y_fit, target_encoding = _prepare_target_for_sklearn(y, task_type)

    method, selector = _build_selector(form_data, task_type, len(feature_cols))

    if method == "variance_threshold":
        selector.fit(X)
    else:
        selector.fit(X, y_fit)

    _validate_selector_scores(selector, method)

    support = selector.get_support()
    if not support.any():
        raise ValueError("Feature selector returned no features. Relax parameters or add columns.")

    selected_features = [c for c, keep in zip(feature_cols, support) if keep]
    score_rows = _feature_scores(selector, method, feature_cols, support)

    out_cols = list(dict.fromkeys([*passthrough, target, *selected_features]))
    out_df = work[out_cols].copy()

    score_func_name = None
    if method != "variance_threshold":
        params = selector.get_params()
        raw_score = params.get("score_func")
        score_func_name = (
            raw_score if isinstance(raw_score, str) else getattr(raw_score, "__name__", None)
        )

    ml_config = {
        "target_column": target,
        "task_type": task_type,
        "method": method,
        "id_column": _pick(form_data, "id_column", "idColumn"),
        "exclude_columns": _exclude_columns_only(form_data),
        "feature_columns": feature_cols,
        "candidate_features": feature_cols,
        "selected_features": selected_features,
        "passthrough_columns": passthrough,
        "n_candidates": len(feature_cols),
        "n_selected": len(selected_features),
        "score_func": score_func_name,
        "target_encoding": target_encoding,
        "status": "complete",
    }

    meta = {
        "scores": score_rows,
        "selector_params": _json_safe(selector.get_params()),
        "sklearn_version": sklearn.__version__,
        "target_encoding": target_encoding,
        "status": "complete",
    }

    return out_df, {"ml_config": ml_config, "feature_selection": meta}


def _build_response_data(
    df: pd.DataFrame,
    form_data: dict,
    out_doc: Document,
    extra: Optional[Dict[str, Any]] = None,
) -> dict:
    """Build response_data from an already-persisted Wagtail Document."""
    preview_max_rows = resolve_preview_max_rows(form_data)
    plotly_figure = dataframe_to_plotly_table(df, max_rows=preview_max_rows)

    result = {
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
    return _attach_ml_payload(result, df, form_data, extra=extra)


def _empty_response(message: str) -> dict:
    stats = {"rows": 0, "columns": 0, "column_names": []}
    result = {
        "html_table": "",
        "stats": stats,
        "message": message,
        "ml_config": _empty_ml_config(
            pd.DataFrame(),
            {},
            status="unavailable",
        ),
        "feature_selection": _empty_feature_selection(status="unavailable"),
    }
    result["mlConfig"] = result["ml_config"]
    result["featureSelection"] = result["feature_selection"]
    return result


def init_feature_select_from_parent(node_item: NodeItem) -> dict:
    """On connection: copy parent's parquet to this node and set preview."""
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
    out_doc = _persist_parquet(node_item, df)
    return _build_response_data(df, form_data, out_doc)


def run_feature_select(form_data: dict) -> dict:
    """
    Load upstream parquet → execute selection → persist Wagtail Document → response_data.
    """
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    df = _load_parent_dataframe(node_item)

    target = _pick(form_data, "target_column", "targetColumn")
    extra = None
    if target and str(target).strip():
        df, extra = execute_feature_selection(df, form_data)

    out_doc = _persist_parquet(node_item, df)

    return _build_response_data(df, form_data, out_doc, extra=extra)


def feature_select(form_data: dict) -> dict:
    """Dispatcher entry (original_id: feature_select)."""
    try:
        return run_feature_select(form_data)
    except Document.DoesNotExist:
        raise ValueError("Parquet document for input data does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e


init_feature_selection_from_parent = init_feature_select_from_parent
run_feature_selection = run_feature_select
feature_selection = feature_select
