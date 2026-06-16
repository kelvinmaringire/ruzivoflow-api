"""
Evaluate node — score a fitted model on holdout data with sklearn.metrics + Plotly.

Loads model_file_id (LightGBM .txt from train node) and test parquet (preprocessed
holdout from upstream). No retraining.

formData (snake_case; camelCase aliases accepted):
  - node_item_id, task_type, target_column, feature_columns
  - model_file_id, test_parquet_file_id (optional overrides)
  - average (micro|macro|weighted) for multiclass precision/recall/F1

response_data:
  - metrics / evaluation_metrics — sklearn scores
  - plotly_figures — confusion matrix, ROC, PR, parity, residuals
  - plotly_figure — primary chart for the panel
  - eval_config / evalConfig
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    precision_recall_curve,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from wagtail.documents.models import Document

from node_editor.models import NodeItem

_TASK_TYPES = frozenset({"classification", "regression"})
_AVERAGES = frozenset({"micro", "macro", "weighted"})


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
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    return value


def _normalize_task_type(raw) -> Optional[str]:
    if raw is None or str(raw).strip() == "":
        return None
    task = str(raw).strip().lower()
    return task if task in _TASK_TYPES else None


def _normalize_average(raw) -> str:
    avg = str(raw or "weighted").strip().lower()
    return avg if avg in _AVERAGES else "weighted"


def _load_dataframe(parquet_file_id: int) -> pd.DataFrame:
    doc = Document.objects.get(id=parquet_file_id)
    with doc.file.open(mode="rb") as f:
        return pd.read_parquet(f)


def _load_model_text(model_file_id: int) -> str:
    doc = Document.objects.get(id=model_file_id)
    with doc.file.open(mode="rb") as f:
        return f.read().decode("utf-8")


def _load_booster(model_file_id: int) -> lgb.Booster:
    return lgb.Booster(model_str=_load_model_text(model_file_id))


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _predict(
    booster: lgb.Booster,
    X: pd.DataFrame,
    task_type: str,
    y_true: np.ndarray,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if task_type == "regression":
        return booster.predict(X), None

    classes = sorted(np.unique(y_true).tolist())
    n_classes = len(classes)

    if n_classes <= 2:
        proba_pos = booster.predict(X)
        if proba_pos.ndim != 1:
            proba_pos = proba_pos.reshape(-1)
        y_proba = np.column_stack([1.0 - proba_pos, proba_pos])
        y_pred_idx = (proba_pos >= 0.5).astype(int)
        if len(classes) == 2:
            y_pred = np.where(y_pred_idx == 1, classes[1], classes[0])
        else:
            y_pred = y_pred_idx
        return y_pred, y_proba

    y_pred = booster.predict(X)
    if y_pred.ndim != 1:
        y_pred = y_pred.reshape(-1)
    y_pred = y_pred.astype(int)

    raw = booster.predict(X, raw_score=True)
    proba = _softmax(raw.reshape(len(X), n_classes))
    return y_pred, proba


def _find_train_context(node_item: NodeItem) -> Dict[str, Any]:
    """Walk ancestors for a trained model + train_config."""
    fallback: Optional[Dict[str, Any]] = None
    nodes: List[NodeItem] = []
    if node_item.parent:
        nodes.append(node_item.parent)
    nodes.extend(node_item.get_ancestors())

    for node in nodes:
        response = node.response_data or {}
        model_file_id = response.get("model_file_id")
        train_config = response.get("train_config") or response.get("trainConfig") or {}
        if model_file_id is None or train_config.get("status") != "complete":
            continue
        ctx = {
            "model_file_id": int(model_file_id),
            "train_config": train_config,
            "source_node_id": node.id,
        }
        if node.original_id == "train":
            return ctx
        if fallback is None:
            fallback = ctx
    return fallback or {}


def _find_split_test_parquet(node_item: NodeItem) -> Optional[int]:
    for node in node_item.get_ancestors():
        if node.original_id != "split_data":
            continue
        response = node.response_data or {}
        test_id = response.get("test_parquet_file_id")
        split_cfg = response.get("split_config") or response.get("splitConfig") or {}
        if test_id is not None and split_cfg.get("status") == "complete":
            return int(test_id)
    return None


def _resolve_model_context(node_item: NodeItem, form_data: dict) -> Dict[str, Any]:
    explicit = _pick(form_data, "model_file_id", "modelFileId")
    if explicit is not None:
        train_config = _pick(form_data, "train_config", "trainConfig") or {}
        if not train_config:
            ctx = _find_train_context(node_item)
            train_config = ctx.get("train_config", {})
        return {
            "model_file_id": int(explicit),
            "train_config": train_config,
            "source_node_id": None,
        }

    ctx = _find_train_context(node_item)
    if not ctx:
        raise ValueError(
            "No trained model found. Connect to a Train node (or set model_file_id)."
        )
    return ctx


def _resolve_test_parquet_id(node_item: NodeItem, form_data: dict) -> int:
    explicit = _pick(form_data, "test_parquet_file_id", "testParquetFileId")
    if explicit is not None:
        return int(explicit)

    if node_item.parent:
        parent_response = node_item.parent.response_data or {}
        parquet_file_id = parent_response.get("parquet_file_id")
        if parquet_file_id is not None:
            return int(parquet_file_id)

    split_test = _find_split_test_parquet(node_item)
    if split_test is not None:
        return split_test

    raise ValueError(
        "No test data. Connect preprocessed holdout parquet or set test_parquet_file_id."
    )


def _resolve_target_column(form_data: dict, train_config: dict) -> str:
    target = _pick(form_data, "target_column", "targetColumn")
    if target and str(target).strip():
        return str(target).strip()
    target = train_config.get("target_column")
    if target:
        return str(target)
    raise ValueError("target_column is required.")


def _resolve_feature_columns(
    df: pd.DataFrame,
    form_data: dict,
    train_config: dict,
    target: str,
) -> List[str]:
    explicit = _pick(form_data, "feature_columns", "featureColumns")
    if explicit is not None:
        if not isinstance(explicit, list):
            raise ValueError("feature_columns must be a list.")
        return [str(c) for c in explicit if str(c) in df.columns and str(c) != target]

    from_train = train_config.get("feature_names")
    if from_train:
        return [str(c) for c in from_train if str(c) in df.columns and str(c) != target]

    return [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c])]


def _resolve_task_type(form_data: dict, train_config: dict) -> str:
    task_type = _normalize_task_type(_pick(form_data, "task_type", "taskType"))
    if task_type:
        return task_type
    task_type = _normalize_task_type(train_config.get("task_type"))
    if task_type:
        return task_type
    raise ValueError('task_type must be "classification" or "regression".')


def _prepare_xy(
    df: pd.DataFrame,
    target: str,
    feature_cols: List[str],
    task_type: str,
) -> Tuple[pd.DataFrame, np.ndarray]:
    missing = [c for c in [target, *feature_cols] if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in test data: {missing}")
    if not feature_cols:
        raise ValueError("No feature columns available for evaluation.")

    work = df[[target, *feature_cols]].dropna(subset=[target, *feature_cols]).copy()
    if work.empty:
        raise ValueError("No rows remain after dropping nulls in target and features.")

    X = work[feature_cols]
    y_raw = work[target]
    if task_type == "classification":
        if not pd.api.types.is_numeric_dtype(y_raw):
            raise ValueError("Classification target must be numeric (use preprocessing upstream).")
        y = y_raw.to_numpy()
    else:
        y = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
        if np.isnan(y).any():
            raise ValueError("Regression target must be numeric.")
    return X, y


def _dark_layout(**kwargs) -> dict:
    base = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=40, b=8),
    )
    base.update(kwargs)
    return base


def _confusion_matrix_figure(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = sorted(np.unique(np.concatenate([y_true, y_pred])).tolist())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    text = [[str(v) for v in row] for row in cm]
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=[str(l) for l in labels],
        y=[str(l) for l in labels],
        text=text,
        texttemplate="%{text}",
        colorscale="Blues",
        showscale=True,
    ))
    fig.update_layout(
        **_dark_layout(title="Confusion matrix"),
        xaxis_title="Predicted",
        yaxis_title="Actual",
    )
    return fig.to_plotly_json()


def _roc_curve_figure(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash")))
    fig.update_layout(**_dark_layout(title="ROC curve"), xaxis_title="False positive rate", yaxis_title="True positive rate")
    return fig.to_plotly_json()


def _pr_curve_figure(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name="PR"))
    fig.update_layout(**_dark_layout(title="Precision–Recall curve"), xaxis_title="Recall", yaxis_title="Precision")
    return fig.to_plotly_json()


def _parity_plot_figure(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    plot_df = pd.DataFrame({"actual": y_true, "predicted": y_pred})
    lo = float(min(plot_df["actual"].min(), plot_df["predicted"].min()))
    hi = float(max(plot_df["actual"].max(), plot_df["predicted"].max()))
    fig = px.scatter(plot_df, x="actual", y="predicted", opacity=0.6, title="Predicted vs actual")
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal", line=dict(dash="dash")))
    fig.update_layout(**_dark_layout())
    return fig.to_plotly_json()


def _residual_figure(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    residuals = y_true - y_pred
    fig = px.histogram(residuals, nbins=30, title="Residual distribution")
    fig.update_layout(**_dark_layout(), xaxis_title="Residual (actual − predicted)", yaxis_title="Count")
    return fig.to_plotly_json()


def _classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    average: str,
) -> Dict[str, Any]:
    classes = np.unique(y_true)
    n_classes = len(classes)
    metrics: Dict[str, Any] = {
        "accuracy": _json_safe(accuracy_score(y_true, y_pred)),
        "precision": _json_safe(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": _json_safe(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1": _json_safe(f1_score(y_true, y_pred, average=average, zero_division=0)),
        "n_samples": int(len(y_true)),
        "n_classes": int(n_classes),
    }
    metrics["confusion_matrix"] = _json_safe(
        confusion_matrix(y_true, y_pred, labels=sorted(classes.tolist())).tolist(),
    )
    metrics["confusion_matrix_labels"] = [str(c) for c in sorted(classes.tolist())]

    if y_proba is not None and n_classes == 2:
        try:
            scores = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
            metrics["roc_auc"] = _json_safe(roc_auc_score(y_true, scores))
            metrics["pr_auc"] = _json_safe(average_precision_score(y_true, scores))
        except ValueError:
            pass
    elif y_proba is not None and n_classes > 2:
        try:
            metrics["roc_auc_ovr"] = _json_safe(
                roc_auc_score(y_true, y_proba, multi_class="ovr", average=average),
            )
        except ValueError:
            pass
    return metrics


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": _json_safe(mean_absolute_error(y_true, y_pred)),
        "mse": _json_safe(mse),
        "rmse": _json_safe(float(np.sqrt(mse))),
        "r2": _json_safe(r2_score(y_true, y_pred)),
        "n_samples": int(len(y_true)),
    }


def execute_evaluation(
    test_df: pd.DataFrame,
    form_data: dict,
    model_context: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], dict]:
    train_config = model_context["train_config"]
    task_type = _resolve_task_type(form_data, train_config)
    target = _resolve_target_column(form_data, train_config)
    feature_cols = _resolve_feature_columns(test_df, form_data, train_config, target)
    X, y_true = _prepare_xy(test_df, target, feature_cols, task_type)

    booster = _load_booster(model_context["model_file_id"])
    y_pred, y_proba = _predict(booster, X, task_type, y_true)
    metrics: Dict[str, Any]
    figures: Dict[str, Any] = {}

    if task_type == "classification":
        average = _normalize_average(_pick(form_data, "average", default="weighted"))
        n_classes = len(np.unique(y_true))
        metrics = _classification_metrics(y_true, y_pred, y_proba, average)
        figures["confusion_matrix"] = _confusion_matrix_figure(y_true, y_pred)
        if y_proba is not None and n_classes == 2:
            scores = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
            figures["roc_curve"] = _roc_curve_figure(y_true, scores)
            figures["pr_curve"] = _pr_curve_figure(y_true, scores)
        primary = figures["confusion_matrix"]
    else:
        metrics = _regression_metrics(y_true, y_pred)
        figures["parity_plot"] = _parity_plot_figure(y_true, y_pred)
        figures["residual_distribution"] = _residual_figure(y_true, y_pred)
        primary = figures["parity_plot"]

    eval_config = {
        "task_type": task_type,
        "target_column": target,
        "feature_names": feature_cols,
        "model_file_id": model_context["model_file_id"],
        "n_samples": len(y_true),
        "status": "complete",
        "library": "sklearn",
        "sklearn_version": sklearn.__version__,
        "model_library": train_config.get("library", "lightgbm"),
    }
    if model_context.get("source_node_id"):
        eval_config["train_node_id"] = model_context["source_node_id"]

    return metrics, figures, eval_config


def _eval_config_from_form(
    form_data: dict,
    node_item: NodeItem,
    *,
    status: str = "pending",
) -> Dict[str, Any]:
    ctx = _find_train_context(node_item)
    train_config = ctx.get("train_config", {})
    return {
        "task_type": _normalize_task_type(
            _pick(form_data, "task_type", "taskType") or train_config.get("task_type"),
        ),
        "target_column": _pick(form_data, "target_column", "targetColumn") or train_config.get("target_column"),
        "model_file_id": ctx.get("model_file_id") or _pick(form_data, "model_file_id", "modelFileId"),
        "status": status,
        "library": "sklearn",
        "sklearn_version": sklearn.__version__,
    }


def _build_response_data(
    form_data: dict,
    node_item: NodeItem,
    *,
    test_parquet_id: Optional[int] = None,
    metrics: Optional[Dict[str, Any]] = None,
    figures: Optional[Dict[str, Any]] = None,
    eval_config: Optional[Dict[str, Any]] = None,
    status: str = "pending",
    message: Optional[str] = None,
) -> dict:
    result: Dict[str, Any] = {}
    if message:
        result["message"] = message
    if test_parquet_id is not None:
        test_doc = Document.objects.get(id=test_parquet_id)
        test_df = _load_dataframe(test_parquet_id)
        result["test_parquet_file_id"] = test_doc.id
        result["test_parquet_file_url"] = test_doc.file.url
        result["test_parquet_file_title"] = test_doc.title
        result["stats"] = {
            "rows": len(test_df),
            "columns": len(test_df.columns),
            "column_names": list(test_df.columns),
        }

    cfg = _eval_config_from_form(form_data, node_item, status=status)
    if eval_config:
        cfg.update(eval_config)

    result["eval_config"] = _json_safe(cfg)
    result["evalConfig"] = result["eval_config"]

    if metrics is not None:
        result["metrics"] = _json_safe(metrics)
        result["evaluation_metrics"] = result["metrics"]

    if figures:
        result["plotly_figures"] = figures
        primary = (
            figures.get("confusion_matrix")
            or figures.get("parity_plot")
            or next(iter(figures.values()), None)
        )
        if primary is not None:
            result["plotly_figure"] = primary
            result["figure"] = primary

    return result


def _empty_response(message: str) -> dict:
    eval_config = {
        "task_type": None,
        "target_column": None,
        "model_file_id": None,
        "status": "unavailable",
        "library": "sklearn",
        "sklearn_version": sklearn.__version__,
    }
    return {
        "message": message,
        "eval_config": eval_config,
        "evalConfig": eval_config,
        "metrics": {},
        "evaluation_metrics": {},
    }


def init_evaluation_from_parent(node_item: NodeItem) -> dict:
    """On connection: expose test parquet metadata; evaluation not run yet."""
    if not node_item.parent:
        return _empty_response("No parent connected.")

    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    try:
        test_parquet_id = _resolve_test_parquet_id(node_item, form_data)
    except ValueError as e:
        return _empty_response(str(e))

    ctx = _find_train_context(node_item)
    message = "Model evaluation not run yet."
    if not ctx:
        message = "Connect upstream Train node with a saved model, then run evaluation."

    return _build_response_data(
        form_data,
        node_item,
        test_parquet_id=test_parquet_id,
        status="not_executed",
        message=message,
    )


def run_evaluation(form_data: dict) -> dict:
    """Load model + test parquet → predict → sklearn metrics + Plotly charts."""
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    model_context = _resolve_model_context(node_item, form_data)
    train_config = model_context.get("train_config") or {}
    if train_config.get("status") not in (None, "complete"):
        return _build_response_data(
            form_data,
            node_item,
            status="not_executed",
            message="Upstream model is not trained yet. Run the Train node first.",
        )

    test_parquet_id = _resolve_test_parquet_id(node_item, form_data)
    test_df = _load_dataframe(test_parquet_id)

    metrics, figures, eval_config = execute_evaluation(test_df, form_data, model_context)
    eval_config["test_parquet_file_id"] = test_parquet_id

    return _build_response_data(
        form_data,
        node_item,
        test_parquet_id=test_parquet_id,
        metrics=metrics,
        figures=figures,
        eval_config=eval_config,
        status="complete",
    )


def evaluation(form_data: dict) -> dict:
    """Dispatcher entry (original_id: evaluation)."""
    try:
        return run_evaluation(form_data)
    except Document.DoesNotExist:
        raise ValueError("Model or test parquet document does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
