"""
Hyperparameter Tuning node — GridSearchCV / RandomizedSearchCV with LightGBM.

Searches a capped param grid on preprocessed modeling data, saves the best
estimator, and returns CV scores. Row count and grid size are limited for safety.

formData (snake_case; camelCase aliases accepted):
  - node_item_id, task_type, target_column, feature_columns
  - search_method (randomized|grid), param_grid, n_iter, n_splits, scoring
  - max_rows, max_grid_size, random_state

response_data:
  - model_file_id — best LightGBM booster (.txt)
  - tuning_results / tuningResults — best params, CV score, candidate summary
  - tune_config / tuneConfig, train_config / trainConfig (downstream-compatible)
  - parquet_file_id — pass-through from parent
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
import sklearn
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, KFold
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.machine_learning.train import _persist_model

_TASK_TYPES = frozenset({"classification", "regression"})
_SEARCH_METHODS = frozenset({"grid", "randomized"})

MAX_ROWS_DEFAULT = 10_000
MAX_GRID_SIZE_DEFAULT = 48
MAX_RANDOM_ITER_DEFAULT = 20

_DEFAULT_PARAM_GRID: Dict[str, List[Any]] = {
    "n_estimators": [50, 100],
    "learning_rate": [0.05, 0.1],
    "max_depth": [-1, 10],
    "num_leaves": [31, 63],
    "min_child_samples": [20, 40],
}

_CLASSIFICATION_SCORERS = {
    "accuracy": "accuracy",
    "f1": "f1_weighted",
    "f1_weighted": "f1_weighted",
    "roc_auc": "roc_auc",
}

_REGRESSION_SCORERS = {
    "r2": "r2",
    "neg_mean_absolute_error": "neg_mean_absolute_error",
    "mae": "neg_mean_absolute_error",
    "neg_mean_squared_error": "neg_mean_squared_error",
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


def _normalize_task_type(raw) -> Optional[str]:
    if raw is None or str(raw).strip() == "":
        return None
    task = str(raw).strip().lower()
    return task if task in _TASK_TYPES else None


def _normalize_search_method(raw) -> str:
    method = str(raw or "randomized").strip().lower()
    if method in ("random", "random_search", "randomizedsearchcv"):
        return "randomized"
    if method in ("grid", "grid_search", "gridsearchcv"):
        return "grid"
    return method if method in _SEARCH_METHODS else "randomized"


def _int_param(form_data: dict, *keys, default: int) -> int:
    raw = _pick(form_data, *keys, default=default)
    try:
        return int(raw)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{keys[0]} must be an integer.") from e


def _load_dataframe(parquet_file_id: int) -> pd.DataFrame:
    doc = Document.objects.get(id=parquet_file_id)
    with doc.file.open(mode="rb") as f:
        return pd.read_parquet(f)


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


def _find_upstream_ml_config(node_item: NodeItem) -> Dict[str, Any]:
    node = node_item.parent
    while node:
        response = node.response_data or {}
        ml_config = response.get("ml_config") or response.get("mlConfig")
        if isinstance(ml_config, dict) and ml_config.get("target_column"):
            return ml_config
        node = node.parent
    return {}


def _resolve_target_column(form_data: dict, node_item: NodeItem) -> str:
    target = _pick(form_data, "target_column", "targetColumn")
    if target and str(target).strip():
        return str(target).strip()
    ml_config = _find_upstream_ml_config(node_item)
    target = ml_config.get("target_column")
    if target:
        return str(target)
    raise ValueError("target_column is required.")


def _resolve_task_type(form_data: dict, node_item: NodeItem) -> str:
    task_type = _normalize_task_type(_pick(form_data, "task_type", "taskType"))
    if task_type:
        return task_type
    ml_config = _find_upstream_ml_config(node_item)
    task_type = _normalize_task_type(ml_config.get("task_type"))
    if task_type:
        return task_type
    raise ValueError('task_type must be "classification" or "regression".')


def _resolve_feature_columns(
    df: pd.DataFrame,
    form_data: dict,
    node_item: NodeItem,
    target: str,
) -> List[str]:
    explicit = _pick(form_data, "feature_columns", "featureColumns")
    if explicit is not None:
        if not isinstance(explicit, list):
            raise ValueError("feature_columns must be a list.")
        return [str(c) for c in explicit if str(c) in df.columns and str(c) != target]

    ml_config = _find_upstream_ml_config(node_item)
    selected = ml_config.get("selected_features")
    if selected:
        return [str(c) for c in selected if str(c) in df.columns and str(c) != target]

    return [
        c
        for c in df.columns
        if c != target and pd.api.types.is_numeric_dtype(df[c])
    ]


def _prepare_xy(
    df: pd.DataFrame,
    target: str,
    feature_cols: List[str],
    task_type: str,
) -> Tuple[pd.DataFrame, np.ndarray]:
    missing = [c for c in [target, *feature_cols] if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in data: {missing}")
    if not feature_cols:
        raise ValueError("No feature columns available for hyperparameter tuning.")

    work = df[[target, *feature_cols]].dropna(subset=[target, *feature_cols]).copy()
    if work.empty:
        raise ValueError("No rows remain after dropping nulls in target and features.")

    X = work[feature_cols]
    y_raw = work[target]
    if task_type == "classification":
        if not pd.api.types.is_numeric_dtype(y_raw):
            raise ValueError(
                "Classification target must be numeric. Encode labels in a preprocessing node."
            )
        y = y_raw.to_numpy()
    else:
        y = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
        if np.isnan(y).any():
            raise ValueError("Regression target must be numeric.")
    return X, y


def _cap_rows(df: pd.DataFrame, form_data: dict) -> Tuple[pd.DataFrame, int, Optional[int]]:
    """Return (possibly sampled df, rows after cap, cap limit if applied else None)."""
    max_rows = _int_param(form_data, "max_rows", "maxRows", default=MAX_ROWS_DEFAULT)
    if max_rows < 100:
        raise ValueError("max_rows must be at least 100.")
    if len(df) <= max_rows:
        return df, len(df), None
    random_state = _int_param(form_data, "random_state", "randomState", default=42)
    return df.sample(n=max_rows, random_state=random_state), max_rows, max_rows


def _parse_scoring(form_data: dict, task_type: str) -> str:
    raw = _pick(form_data, "scoring", "metric")
    if raw is None:
        return "f1_weighted" if task_type == "classification" else "r2"
    key = str(raw).strip().lower()
    mapping = _CLASSIFICATION_SCORERS if task_type == "classification" else _REGRESSION_SCORERS
    return mapping.get(key, str(raw).strip())


def _parse_param_grid(form_data: dict) -> Dict[str, List[Any]]:
    raw = _pick(form_data, "param_grid", "paramGrid", "hyperparameter_grid", "hyperparameterGrid")
    if raw is None:
        return {k: list(v) for k, v in _DEFAULT_PARAM_GRID.items()}

    if not isinstance(raw, dict):
        raise ValueError("param_grid must be an object mapping parameter names to value lists.")

    grid: Dict[str, List[Any]] = {}
    for key, values in raw.items():
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError(f"param_grid[{key!r}] must be a non-empty list.")
        grid[str(key)] = list(values)
    return grid


def _grid_combination_count(grid: Dict[str, List[Any]]) -> int:
    count = 1
    for values in grid.values():
        count *= len(values)
    return count


def _cap_param_grid(
    grid: Dict[str, List[Any]],
    *,
    max_grid_size: int,
) -> Dict[str, List[Any]]:
    """Trim list lengths so total combinations stay within max_grid_size."""
    if not grid:
        return dict(_DEFAULT_PARAM_GRID)

    keys = list(grid.keys())
    sizes = [len(grid[k]) for k in keys]
    total = math.prod(sizes)
    if total <= max_grid_size:
        return grid

    capped = {k: list(grid[k]) for k in keys}
    while math.prod(len(capped[k]) for k in keys) > max_grid_size:
        # Shrink the parameter with the most values (>1).
        key = max(keys, key=lambda k: len(capped[k]))
        if len(capped[key]) <= 1:
            raise ValueError(
                f"param_grid exceeds max_grid_size ({max_grid_size}). Reduce parameter lists in the UI."
            )
        capped[key] = capped[key][: max(1, len(capped[key]) - 1)]
    return capped


def _build_estimator(task_type: str, form_data: dict):
    random_state = _int_param(form_data, "random_state", "randomState", default=42)
    fixed = {
        "random_state": random_state,
        "verbosity": -1,
        "n_jobs": 1,
    }
    if task_type == "classification":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**fixed)
    from lightgbm import LGBMRegressor
    return LGBMRegressor(**fixed)


def _build_cv(task_type: str, form_data: dict):
    n_splits = _int_param(form_data, "n_splits", "nSplits", default=3)
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    random_state = _int_param(form_data, "random_state", "randomState", default=42)
    if task_type == "classification":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def _top_candidates(search, *, limit: int = 10) -> List[Dict[str, Any]]:
    results = search.cv_results_
    scores = np.asarray(results["mean_test_score"], dtype=float)
    order = np.argsort(scores)[::-1]
    top: List[Dict[str, Any]] = []
    for idx in order[:limit]:
        top.append({
            "rank": int(len(top) + 1),
            "mean_test_score": _json_safe(float(scores[idx])),
            "std_test_score": _json_safe(float(results["std_test_score"][idx])),
            "params": _json_safe(results["params"][idx]),
        })
    return top


def _results_bar_chart(candidates: List[Dict[str, Any]]) -> Optional[dict]:
    if not candidates:
        return None
    rows = []
    for row in candidates:
        label_parts = [f"{k}={v}" for k, v in (row.get("params") or {}).items()]
        rows.append({
            "label": ", ".join(label_parts[:3]) or f"rank {row.get('rank')}",
            "mean_test_score": row.get("mean_test_score"),
        })
    chart_df = pd.DataFrame(rows)
    fig = px.bar(
        chart_df,
        x="label",
        y="mean_test_score",
        title="Top hyperparameter candidates (CV score)",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=40, b=120),
        xaxis_tickangle=-35,
    )
    return fig.to_plotly_json()


def execute_hyper_tuning(
    df: pd.DataFrame,
    form_data: dict,
    node_item: NodeItem,
) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    task_type = _resolve_task_type(form_data, node_item)
    target = _resolve_target_column(form_data, node_item)
    feature_cols = _resolve_feature_columns(df, form_data, node_item, target)

    df, rows_used, rows_capped_to = _cap_rows(df, form_data)
    X, y = _prepare_xy(df, target, feature_cols, task_type)

    scoring = _parse_scoring(form_data, task_type)
    if scoring == "roc_auc" and len(np.unique(y)) < 2:
        raise ValueError("roc_auc scoring requires at least two classes.")

    max_grid_size = _int_param(
        form_data, "max_grid_size", "maxGridSize", default=MAX_GRID_SIZE_DEFAULT,
    )
    param_grid = _cap_param_grid(_parse_param_grid(form_data), max_grid_size=max_grid_size)
    grid_size = _grid_combination_count(param_grid)

    search_method = _normalize_search_method(
        _pick(form_data, "search_method", "searchMethod", "tuning_method", "tuningMethod"),
    )
    estimator = _build_estimator(task_type, form_data)
    cv = _build_cv(task_type, form_data)

    if search_method == "grid":
        if grid_size > max_grid_size:
            raise ValueError(
                f"Grid has {grid_size} combinations; max_grid_size is {max_grid_size}. "
                "Use search_method=randomized or reduce param_grid."
            )
        search = GridSearchCV(
            estimator,
            param_grid,
            scoring=scoring,
            cv=cv,
            n_jobs=1,
            refit=True,
            error_score="raise",
        )
        n_candidates = grid_size
    else:
        n_iter = _int_param(form_data, "n_iter", "nIter", default=min(MAX_RANDOM_ITER_DEFAULT, grid_size))
        n_iter = min(n_iter, max_grid_size, grid_size)
        if n_iter < 1:
            raise ValueError("n_iter must be at least 1.")
        search = RandomizedSearchCV(
            estimator,
            param_grid,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv,
            n_jobs=1,
            random_state=_int_param(form_data, "random_state", "randomState", default=42),
            refit=True,
            error_score="raise",
        )
        n_candidates = n_iter

    search.fit(X, y)

    top_candidates = _top_candidates(search)
    tuning_results = {
        "best_score": _json_safe(float(search.best_score_)),
        "best_params": _json_safe(search.best_params_),
        "scoring": scoring,
        "search_method": search_method,
        "n_candidates": n_candidates,
        "grid_size": grid_size,
        "n_splits": _int_param(form_data, "n_splits", "nSplits", default=3),
        "rows_used": rows_used,
        "rows_capped_to": rows_capped_to,
        "top_candidates": top_candidates,
        "status": "complete",
    }

    tune_config = {
        "task_type": task_type,
        "target_column": target,
        "feature_names": feature_cols,
        "search_method": search_method,
        "scoring": scoring,
        "param_grid": _json_safe(param_grid),
        "max_rows": rows_capped_to or rows_used,
        "max_grid_size": max_grid_size,
        "status": "complete",
        "library": "sklearn",
        "model_library": "lightgbm",
        "sklearn_version": sklearn.__version__,
        "lightgbm_version": lgb.__version__,
    }

    train_config = {
        "task_type": task_type,
        "target_column": target,
        "feature_names": feature_cols,
        "hyperparameters": _json_safe(search.best_params_),
        "status": "complete",
        "library": "lightgbm",
        "lightgbm_version": lgb.__version__,
        "model_format": "txt",
        "tuned": True,
        "tuning_scoring": scoring,
        "tuning_best_score": tuning_results["best_score"],
    }

    extra = {
        "tuning_results": tuning_results,
        "tune_config": tune_config,
        "train_config": train_config,
        "plotly_figure": _results_bar_chart(top_candidates) if _truthy(
            _pick(form_data, "show_results_chart", "showResultsChart", default=True),
        ) else None,
    }
    return search.best_estimator_, extra


def _tune_config_from_form(
    form_data: dict,
    node_item: NodeItem,
    *,
    status: str = "pending",
) -> Dict[str, Any]:
    ml_config = _find_upstream_ml_config(node_item)
    return {
        "task_type": _normalize_task_type(
            _pick(form_data, "task_type", "taskType") or ml_config.get("task_type"),
        ),
        "target_column": _pick(form_data, "target_column", "targetColumn") or ml_config.get("target_column"),
        "search_method": _normalize_search_method(_pick(form_data, "search_method", "searchMethod")),
        "n_splits": _pick(form_data, "n_splits", "nSplits", default=3),
        "max_rows": _pick(form_data, "max_rows", "maxRows", default=MAX_ROWS_DEFAULT),
        "status": status,
    }


def _build_response_data(
    node_item: NodeItem,
    form_data: dict,
    parquet_file_id: int,
    *,
    model_doc: Optional[Document] = None,
    extra: Optional[Dict[str, Any]] = None,
    status: str = "pending",
    message: Optional[str] = None,
) -> dict:
    parquet_doc = Document.objects.get(id=parquet_file_id)
    df = _load_dataframe(parquet_file_id)

    result: Dict[str, Any] = {
        "parquet_file_id": parquet_doc.id,
        "parquet_file_url": parquet_doc.file.url,
        "parquet_file_title": parquet_doc.title,
        "stats": {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
        },
    }
    if message:
        result["message"] = message

    tune_config = _tune_config_from_form(form_data, node_item, status=status)
    if extra:
        if extra.get("tune_config"):
            tune_config.update(extra["tune_config"])
        if extra.get("tuning_results"):
            result["tuning_results"] = _json_safe(extra["tuning_results"])
            result["tuningResults"] = result["tuning_results"]
        if extra.get("train_config"):
            result["train_config"] = _json_safe(extra["train_config"])
            result["trainConfig"] = result["train_config"]
            if extra["train_config"].get("feature_names"):
                result["feature_names"] = extra["train_config"]["feature_names"]
            if extra["train_config"].get("task_type"):
                result["task_type"] = extra["train_config"]["task_type"]
        if extra.get("plotly_figure"):
            fig = extra["plotly_figure"]
            result["plotly_figure"] = fig
            result["figure"] = fig

    result["tune_config"] = _json_safe(tune_config)
    result["tuneConfig"] = result["tune_config"]

    if model_doc is not None:
        result["model_file_id"] = model_doc.id
        result["model_file_url"] = model_doc.file.url
        result["model_file_title"] = model_doc.title

    return result


def _empty_response(message: str) -> dict:
    tune_config = {
        "task_type": None,
        "target_column": None,
        "search_method": "randomized",
        "status": "unavailable",
    }
    return {
        "message": message,
        "tune_config": tune_config,
        "tuneConfig": tune_config,
        "tuning_results": {},
        "tuningResults": {},
    }


def delete_hyper_tuning_artifacts(node_item: NodeItem) -> None:
    from node_editor.utils.machine_learning.train import _model_document_title
    Document.objects.filter(title=_model_document_title(node_item)).delete()


def init_hyper_tuning_from_parent(node_item: NodeItem) -> dict:
    if not node_item.parent:
        return _empty_response("No parent connected.")

    parent_response = node_item.parent.response_data or {}
    parquet_file_id = parent_response.get("parquet_file_id")
    if parquet_file_id is None:
        return _empty_response("Run the parent node first.")

    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    return _build_response_data(
        node_item,
        form_data,
        int(parquet_file_id),
        status="not_executed",
        message="Hyperparameter search not run yet. Run the node to tune and save the best model.",
    )


def run_hyper_tuning(form_data: dict) -> dict:
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    parquet_file_id = _resolve_parquet_file_id(node_item, form_data)
    df = _load_dataframe(parquet_file_id)

    task_type = _normalize_task_type(_pick(form_data, "task_type", "taskType"))
    if not task_type:
        return _build_response_data(
            node_item,
            form_data,
            parquet_file_id,
            status="not_executed",
            message="Select task type (classification or regression) and run hyperparameter tuning.",
        )

    best_estimator, extra = execute_hyper_tuning(df, form_data, node_item)
    model_doc = _persist_model(node_item, best_estimator)

    return _build_response_data(
        node_item,
        form_data,
        parquet_file_id,
        model_doc=model_doc,
        extra=extra,
        status="complete",
    )


def hyper_tuning(form_data: dict) -> dict:
    """Dispatcher entry (original_id: hyper_tuning)."""
    try:
        return run_hyper_tuning(form_data)
    except Document.DoesNotExist:
        raise ValueError("Parquet or model document does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
