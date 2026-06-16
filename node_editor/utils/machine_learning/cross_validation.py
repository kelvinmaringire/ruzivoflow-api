"""
Cross Validation node — sklearn CV on preprocessed modeling data with LightGBM.

Uses sklearn.model_selection.cross_validate (default) or manual StratifiedKFold /
KFold with per-fold LightGBM fits. Does not persist a final model.

formData (snake_case; camelCase aliases accepted):
  - node_item_id, task_type, target_column, feature_columns
  - cv_method (cross_validate|manual), n_splits, shuffle, random_state
  - scoring (list or comma-separated), show_box_plot
  - LightGBM hyperparameters (same as train node)

response_data:
  - cv_metrics / cvMetrics — mean ± std and per-fold scores
  - plotly_figure — optional box plot of fold scores
  - parquet_file_id — pass-through from parent
  - cv_config / cvConfig
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import sklearn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.machine_learning.train import (
    _DEFAULT_HYPERPARAMS,
    _build_model,
    _hyperparameters,
)

_TASK_TYPES = frozenset({"classification", "regression"})
_CV_METHODS = frozenset({"cross_validate", "manual"})

_CLASSIFICATION_SCORERS = {
    "accuracy": "accuracy",
    "f1": "f1_weighted",
    "f1_weighted": "f1_weighted",
    "f1_macro": "f1_macro",
    "precision": "precision_weighted",
    "precision_weighted": "precision_weighted",
    "recall": "recall_weighted",
    "recall_weighted": "recall_weighted",
    "roc_auc": "roc_auc",
}

_REGRESSION_SCORERS = {
    "r2": "r2",
    "neg_mean_squared_error": "neg_mean_squared_error",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "neg_mean_absolute_error": "neg_mean_absolute_error",
    "mae": "neg_mean_absolute_error",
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


def _normalize_cv_method(raw) -> str:
    method = str(raw or "cross_validate").strip().lower()
    if method in ("sklearn", "cv", "auto"):
        return "cross_validate"
    return method if method in _CV_METHODS else "cross_validate"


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
        raise ValueError("No feature columns available for cross-validation.")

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


def _parse_scoring_list(form_data: dict, task_type: str) -> List[str]:
    raw = _pick(form_data, "scoring", "metrics", "scorers")
    if raw is None:
        return ["accuracy", "f1_weighted"] if task_type == "classification" else ["r2", "neg_mean_absolute_error"]

    if isinstance(raw, str):
        items = [s.strip() for s in raw.replace(";", ",").split(",") if s.strip()]
    elif isinstance(raw, list):
        items = [str(s).strip() for s in raw if str(s).strip()]
    else:
        raise ValueError("scoring must be a list or comma-separated string.")

    mapping = _CLASSIFICATION_SCORERS if task_type == "classification" else _REGRESSION_SCORERS
    normalized: List[str] = []
    for item in items:
        key = item.lower()
        if key in mapping:
            normalized.append(mapping[key])
        elif item in mapping.values():
            normalized.append(item)
        else:
            normalized.append(item)
    return normalized or (["accuracy"] if task_type == "classification" else ["r2"])


def _build_cv(
    task_type: str,
    form_data: dict,
    y: np.ndarray,
):
    n_splits = _int_param(form_data, "n_splits", "nSplits", "cv", default=5)
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    shuffle = _truthy(_pick(form_data, "shuffle", default=False))
    random_state = _int_param(form_data, "random_state", "randomState", default=42)

    if task_type == "classification":
        return StratifiedKFold(
            n_splits=n_splits,
            shuffle=shuffle,
            random_state=random_state if shuffle else None,
        )
    return KFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state if shuffle else None,
    )


def _summarize_scores(scores: np.ndarray) -> Dict[str, Any]:
    scores = np.asarray(scores, dtype=float)
    return {
        "mean": _json_safe(float(np.mean(scores))),
        "std": _json_safe(float(np.std(scores))),
        "fold_scores": [_json_safe(float(v)) for v in scores],
    }


def _manual_metric(
    metric: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
) -> float:
    if metric in ("accuracy",):
        return float(accuracy_score(y_true, y_pred))
    if metric in ("f1_weighted",):
        return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    if metric in ("f1_macro",):
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    if metric in ("precision_weighted",):
        return float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    if metric in ("recall_weighted",):
        return float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    if metric == "roc_auc":
        if y_proba is None:
            raise ValueError("roc_auc requires predict_proba.")
        if y_proba.ndim == 2 and y_proba.shape[1] == 2:
            return float(roc_auc_score(y_true, y_proba[:, 1]))
        return float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"))
    if metric == "r2":
        return float(r2_score(y_true, y_pred))
    if metric == "neg_mean_squared_error":
        return float(-mean_squared_error(y_true, y_pred))
    if metric == "neg_root_mean_squared_error":
        return float(-math.sqrt(mean_squared_error(y_true, y_pred)))
    if metric == "neg_mean_absolute_error":
        return float(-mean_absolute_error(y_true, y_pred))
    raise ValueError(f"Unsupported manual metric: {metric}")


def _run_manual_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    task_type: str,
    form_data: dict,
    scoring: List[str],
) -> Dict[str, Dict[str, Any]]:
    cv = _build_cv(task_type, form_data, y)
    params = _hyperparameters(form_data, task_type)
    fold_metrics: Dict[str, List[float]] = {metric: [] for metric in scoring}

    for train_idx, test_idx in cv.split(X, y):
        model = _build_model(task_type, params)
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = None
        if task_type == "classification":
            try:
                y_proba = model.predict_proba(X_test)
            except Exception:
                y_proba = None

        for metric in scoring:
            if metric == "roc_auc" and (y_proba is None or len(np.unique(y_test)) < 2):
                continue
            try:
                fold_metrics[metric].append(
                    _manual_metric(metric, y_test, y_pred, y_proba),
                )
            except ValueError:
                continue

    return {
        metric: _summarize_scores(np.array(values))
        for metric, values in fold_metrics.items()
        if values
    }


def _run_sklearn_cross_validate(
    X: pd.DataFrame,
    y: np.ndarray,
    task_type: str,
    form_data: dict,
    scoring: List[str],
) -> Dict[str, Dict[str, Any]]:
    cv = _build_cv(task_type, form_data, y)
    params = _hyperparameters(form_data, task_type)
    estimator = _build_model(task_type, params)

    scoring_arg: Any
    if len(scoring) == 1:
        scoring_arg = scoring[0]
    else:
        scoring_arg = list(scoring)

    try:
        results = cross_validate(
            estimator,
            X,
            y,
            cv=cv,
            scoring=scoring_arg,
            return_train_score=False,
            n_jobs=1,
            error_score="raise",
        )
    except ValueError as exc:
        if "roc_auc" in str(exc).lower():
            scoring = [s for s in scoring if s != "roc_auc"]
            if not scoring:
                raise
            scoring_arg = scoring if len(scoring) > 1 else scoring[0]
            results = cross_validate(
                estimator,
                X,
                y,
                cv=cv,
                scoring=scoring_arg,
                return_train_score=False,
                n_jobs=1,
            )
        else:
            raise

    summary: Dict[str, Dict[str, Any]] = {}
    for key, values in results.items():
        if not key.startswith("test_"):
            continue
        metric = key.replace("test_", "", 1)
        summary[metric] = _summarize_scores(np.asarray(values))
    return summary


def _box_plot_figure(cv_metrics: Dict[str, Dict[str, Any]]) -> dict:
    fig = go.Figure()
    for metric, payload in cv_metrics.items():
        fold_scores = payload.get("fold_scores") or []
        if not fold_scores:
            continue
        fig.add_trace(go.Box(
            y=fold_scores,
            name=metric,
            boxmean="sd",
        ))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title="Cross-validation fold scores",
        margin=dict(l=8, r=8, t=40, b=8),
        yaxis_title="Score",
    )
    return fig.to_plotly_json()


def execute_cross_validation(
    df: pd.DataFrame,
    form_data: dict,
    node_item: NodeItem,
) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[dict]]:
    task_type = _resolve_task_type(form_data, node_item)
    target = _resolve_target_column(form_data, node_item)
    feature_cols = _resolve_feature_columns(df, form_data, node_item, target)
    X, y = _prepare_xy(df, target, feature_cols, task_type)

    scoring = _parse_scoring_list(form_data, task_type)
    method = _normalize_cv_method(_pick(form_data, "cv_method", "cvMethod", "method"))

    if method == "manual":
        cv_metrics = _run_manual_cv(X, y, task_type, form_data, scoring)
    else:
        cv_metrics = _run_sklearn_cross_validate(X, y, task_type, form_data, scoring)

    n_splits = _int_param(form_data, "n_splits", "nSplits", "cv", default=5)
    cv_config = {
        "task_type": task_type,
        "target_column": target,
        "feature_names": feature_cols,
        "cv_method": method,
        "n_splits": n_splits,
        "scoring": list(cv_metrics.keys()),
        "n_samples": len(y),
        "status": "complete",
        "library": "sklearn",
        "model_library": "lightgbm",
        "sklearn_version": sklearn.__version__,
    }

    plotly_figure = None
    if _truthy(_pick(form_data, "show_box_plot", "showBoxPlot", default=True)) and cv_metrics:
        plotly_figure = _box_plot_figure(cv_metrics)

    return cv_metrics, cv_config, plotly_figure


def _cv_config_from_form(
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
        "cv_method": _normalize_cv_method(_pick(form_data, "cv_method", "cvMethod")),
        "n_splits": _pick(form_data, "n_splits", "nSplits", default=5),
        "hyperparameters": {
            k: _pick(form_data, k, default=v) for k, v in _DEFAULT_HYPERPARAMS.items()
        },
        "status": status,
    }


def _build_response_data(
    node_item: NodeItem,
    form_data: dict,
    parquet_file_id: int,
    *,
    cv_metrics: Optional[Dict[str, Any]] = None,
    cv_config: Optional[Dict[str, Any]] = None,
    plotly_figure: Optional[dict] = None,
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

    config = _cv_config_from_form(form_data, node_item, status=status)
    if cv_config:
        config.update(cv_config)
    result["cv_config"] = _json_safe(config)
    result["cvConfig"] = result["cv_config"]

    if cv_metrics is not None:
        result["cv_metrics"] = _json_safe(cv_metrics)
        result["cvMetrics"] = result["cv_metrics"]

    if plotly_figure is not None:
        result["plotly_figure"] = plotly_figure
        result["figure"] = plotly_figure

    return result


def _empty_response(message: str) -> dict:
    cv_config = {
        "task_type": None,
        "target_column": None,
        "n_splits": 5,
        "status": "unavailable",
    }
    return {
        "message": message,
        "cv_config": cv_config,
        "cvConfig": cv_config,
        "cv_metrics": {},
        "cvMetrics": {},
    }


def init_cross_validation_from_parent(node_item: NodeItem) -> dict:
    """On connection: pass-through parent parquet; CV not run yet."""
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
        message="Cross-validation not run yet. Run the node to score folds.",
    )


def run_cross_validation(form_data: dict) -> dict:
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
            message="Select task type (classification or regression) and run cross-validation.",
        )

    cv_metrics, cv_config, plotly_figure = execute_cross_validation(df, form_data, node_item)

    return _build_response_data(
        node_item,
        form_data,
        parquet_file_id,
        cv_metrics=cv_metrics,
        cv_config=cv_config,
        plotly_figure=plotly_figure,
        status="complete",
    )


def cross_validation(form_data: dict) -> dict:
    """Dispatcher entry (original_id: cross_validation)."""
    try:
        return run_cross_validation(form_data)
    except Document.DoesNotExist:
        raise ValueError("Parquet document for input data does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
