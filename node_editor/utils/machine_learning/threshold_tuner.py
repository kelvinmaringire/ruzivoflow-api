"""
Threshold Tuner node — pick an optimal binary classification cutoff on holdout data.

Scores a trained LightGBM model on preprocessed holdout parquet, then searches
thresholds to maximize the chosen objective (f1, precision, recall, youden,
min_precision). Downstream Predict / Save Model can consume optimal_threshold.

formData (snake_case; camelCase aliases accepted):
  - node_item_id, model_file_id, test_parquet_file_id
  - objective (f1|precision|recall|youden|min_precision), min_precision
  - default_threshold (default 0.5) — baseline for comparison

response_data:
  - optimal_threshold, threshold_metrics
  - threshold_config / thresholdConfig
  - plotly_figure — PR curve with chosen cutoff marked
  - plotly_figures — pr_curve, roc_curve
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import sklearn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)
from wagtail.documents.models import Document

from node_editor.models import NodeItem

_OBJECTIVES = frozenset({"f1", "precision", "recall", "youden", "min_precision"})
_MODEL_SOURCES = frozenset({"train", "hyper_tuning", "hyperparameter_tuning", "load_model"})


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


def _normalize_objective(raw) -> str:
    obj = str(raw or "f1").strip().lower()
    return obj if obj in _OBJECTIVES else "f1"


def _float_param(form_data: dict, *keys, default: float) -> float:
    raw = _pick(form_data, *keys, default=default)
    try:
        return float(raw)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{keys[0]} must be a number.") from e


def _load_dataframe(parquet_file_id: int) -> pd.DataFrame:
    doc = Document.objects.get(id=parquet_file_id)
    with doc.file.open(mode="rb") as f:
        return pd.read_parquet(f)


def _load_booster(model_file_id: int) -> lgb.Booster:
    doc = Document.objects.get(id=model_file_id)
    with doc.file.open(mode="rb") as f:
        model_str = f.read().decode("utf-8")
    return lgb.Booster(model_str=model_str)


def _node_response(node_item_id: int, workflow_id: int) -> dict:
    node = NodeItem.objects.get(id=node_item_id)
    if node.workflow_id != workflow_id:
        raise ValueError(f"NodeItem {node_item_id} is not in the same workflow.")
    return node.response_data or {}


def _find_model_context(node_item: NodeItem) -> Dict[str, Any]:
    fallback: Optional[Dict[str, Any]] = None
    nodes: List[NodeItem] = []
    if node_item.parent:
        nodes.append(node_item.parent)
    nodes.extend(node_item.get_ancestors())

    for node in nodes:
        response = node.response_data or {}
        model_file_id = response.get("model_file_id")
        train_config = response.get("train_config") or response.get("trainConfig") or {}
        if model_file_id is None:
            continue
        if train_config.get("status") not in (None, "complete"):
            continue
        ctx = {
            "model_file_id": int(model_file_id),
            "train_config": train_config,
            "source_node_id": node.id,
            "source_original_id": node.original_id,
        }
        if node.original_id in _MODEL_SOURCES:
            return ctx
        if fallback is None:
            fallback = ctx
    return fallback or {}


def _resolve_model_context(node_item: NodeItem, form_data: dict) -> Dict[str, Any]:
    model_node_id = _pick(
        form_data,
        "model_node_item_id",
        "modelNodeItemId",
        "train_node_item_id",
        "trainNodeItemId",
    )
    if model_node_id is not None:
        response = _node_response(int(model_node_id), node_item.workflow_id)
        train_config = response.get("train_config") or response.get("trainConfig") or {}
        model_file_id = response.get("model_file_id") or _pick(form_data, "model_file_id", "modelFileId")
        if model_file_id is None:
            raise ValueError("Selected model node has no saved model.")
        return {
            "model_file_id": int(model_file_id),
            "train_config": train_config,
            "source_node_id": int(model_node_id),
        }

    explicit = _pick(form_data, "model_file_id", "modelFileId")
    if explicit is not None:
        ctx = _find_model_context(node_item)
        train_config = _pick(form_data, "train_config", "trainConfig") or ctx.get("train_config", {})
        return {
            "model_file_id": int(explicit),
            "train_config": train_config,
            "source_node_id": ctx.get("source_node_id"),
        }

    ctx = _find_model_context(node_item)
    if not ctx:
        raise ValueError(
            "No trained model found. Connect Train / Hyperparameter Tuning / Load Model "
            "or set model_node_item_id."
        )
    return ctx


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
        "No holdout data. Connect preprocessed test parquet or set test_parquet_file_id."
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


def _prepare_xy(
    df: pd.DataFrame,
    target: str,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, np.ndarray]:
    missing = [c for c in [target, *feature_cols] if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in holdout data: {missing}")
    if not feature_cols:
        raise ValueError("No feature columns available for threshold tuning.")

    work = df[[target, *feature_cols]].dropna(subset=[target, *feature_cols]).copy()
    if work.empty:
        raise ValueError("No rows remain after dropping nulls in target and features.")

    X = work[feature_cols]
    y_raw = work[target]
    if not pd.api.types.is_numeric_dtype(y_raw):
        raise ValueError("Classification target must be numeric (use preprocessing upstream).")
    return X, y_raw.to_numpy()


def _binary_positive_scores(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, int]:
    classes = sorted(np.unique(y_true).tolist())
    if len(classes) != 2:
        raise ValueError(
            f"Threshold tuning requires binary classification (found {len(classes)} classes)."
        )
    positive_class = classes[1]
    y_bin = (y_true == positive_class).astype(int)
    return y_bin, positive_class


def _metrics_at_threshold(y_bin: np.ndarray, y_score: np.ndarray, threshold: float) -> Dict[str, Any]:
    y_pred = (y_score >= threshold).astype(int)
    return {
        "threshold": _json_safe(threshold),
        "precision": _json_safe(precision_score(y_bin, y_pred, zero_division=0)),
        "recall": _json_safe(recall_score(y_bin, y_pred, zero_division=0)),
        "f1": _json_safe(f1_score(y_bin, y_pred, zero_division=0)),
        "accuracy": _json_safe(accuracy_score(y_bin, y_pred)),
    }


def _find_optimal_threshold(
    y_bin: np.ndarray,
    y_score: np.ndarray,
    objective: str,
    *,
    min_precision: float,
) -> Tuple[float, Dict[str, Any]]:
    precision, recall, thresholds = precision_recall_curve(y_bin, y_score)
    fpr, tpr, thresholds_roc = roc_curve(y_bin, y_score)

    if len(thresholds) == 0:
        threshold = 0.5
        return threshold, _metrics_at_threshold(y_bin, y_score, threshold)

    if objective == "f1":
        f1_vals = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
        idx = int(np.argmax(f1_vals))
        threshold = float(thresholds[idx])
    elif objective == "precision":
        idx = int(np.argmax(precision[:-1]))
        threshold = float(thresholds[idx])
    elif objective == "recall":
        idx = int(np.argmax(recall[:-1]))
        threshold = float(thresholds[idx])
    elif objective == "youden":
        youden = tpr - fpr
        idx = int(np.argmax(youden))
        threshold = float(thresholds_roc[idx])
    elif objective == "min_precision":
        valid = np.where(precision[:-1] >= min_precision)[0]
        if len(valid) == 0:
            raise ValueError(
                f"No threshold achieves min_precision={min_precision}. "
                "Lower min_precision or choose another objective."
            )
        recall_at_valid = recall[:-1][valid]
        idx = int(valid[int(np.argmax(recall_at_valid))])
        threshold = float(thresholds[idx])
    else:
        threshold = 0.5

    threshold = float(np.clip(threshold, 0.0, 1.0))
    return threshold, _metrics_at_threshold(y_bin, y_score, threshold)


def _dark_layout(**kwargs) -> dict:
    base = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=40, b=8),
    )
    base.update(kwargs)
    return base


def _pr_curve_with_threshold(
    y_bin: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    metrics: Dict[str, Any],
) -> dict:
    precision, recall, _thresholds = precision_recall_curve(y_bin, y_score)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=recall,
        y=precision,
        mode="lines",
        name="PR curve",
    ))
    fig.add_trace(go.Scatter(
        x=[metrics.get("recall")],
        y=[metrics.get("precision")],
        mode="markers",
        name=f"Threshold {threshold:.3f}",
        marker=dict(size=12, color="#f59e0b", symbol="diamond"),
    ))
    fig.update_layout(
        **_dark_layout(title="Precision–Recall curve"),
        xaxis_title="Recall",
        yaxis_title="Precision",
    )
    return fig.to_plotly_json()


def _roc_curve_with_threshold(
    y_bin: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict:
    fpr, tpr, thresholds = roc_curve(y_bin, y_score)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash")))
    if len(thresholds):
        idx = int(np.argmin(np.abs(thresholds - threshold)))
        fig.add_trace(go.Scatter(
            x=[fpr[idx]],
            y=[tpr[idx]],
            mode="markers",
            name=f"Threshold {threshold:.3f}",
            marker=dict(size=12, color="#f59e0b", symbol="diamond"),
        ))
    fig.update_layout(
        **_dark_layout(title="ROC curve"),
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
    )
    return fig.to_plotly_json()


def execute_threshold_tuner(
    test_df: pd.DataFrame,
    form_data: dict,
    model_ctx: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], dict, Dict[str, Any]]:
    train_config = model_ctx["train_config"]
    task_type = str(train_config.get("task_type") or "").strip().lower()
    if task_type != "classification":
        raise ValueError('Threshold tuning requires task_type "classification".')

    target = _resolve_target_column(form_data, train_config)
    feature_cols = _resolve_feature_columns(test_df, form_data, train_config, target)
    X, y_true = _prepare_xy(test_df, target, feature_cols)

    booster = _load_booster(model_ctx["model_file_id"])
    y_score = booster.predict(X)
    if y_score.ndim != 1:
        y_score = y_score.reshape(-1)

    y_bin, positive_class = _binary_positive_scores(y_true, y_score)

    objective = _normalize_objective(_pick(form_data, "objective", "tuning_objective", "tuningObjective"))
    min_precision = _float_param(form_data, "min_precision", "minPrecision", default=0.8)
    if not 0.0 <= min_precision <= 1.0:
        raise ValueError("min_precision must be between 0 and 1.")

    default_threshold = _float_param(
        form_data, "default_threshold", "defaultThreshold", default=0.5,
    )
    if not 0.0 <= default_threshold <= 1.0:
        raise ValueError("default_threshold must be between 0 and 1.")

    optimal_threshold, threshold_metrics = _find_optimal_threshold(
        y_bin,
        y_score,
        objective,
        min_precision=min_precision,
    )
    default_metrics = _metrics_at_threshold(y_bin, y_score, default_threshold)

    figures = {
        "pr_curve": _pr_curve_with_threshold(y_bin, y_score, optimal_threshold, threshold_metrics),
        "roc_curve": _roc_curve_with_threshold(y_bin, y_score, optimal_threshold),
    }

    threshold_config = {
        "objective": objective,
        "min_precision": min_precision if objective == "min_precision" else None,
        "optimal_threshold": optimal_threshold,
        "default_threshold": default_threshold,
        "positive_class": positive_class,
        "target_column": target,
        "feature_names": feature_cols,
        "model_file_id": model_ctx["model_file_id"],
        "n_samples": len(y_true),
        "status": "complete",
        "library": "sklearn",
        "sklearn_version": sklearn.__version__,
        "model_library": train_config.get("library", "lightgbm"),
    }
    if model_ctx.get("source_node_id"):
        threshold_config["model_node_item_id"] = model_ctx["source_node_id"]

    threshold_result = {
        "optimal_threshold": _json_safe(optimal_threshold),
        "threshold_metrics": _json_safe(threshold_metrics),
        "default_metrics": _json_safe(default_metrics),
        "objective": objective,
        "positive_class": positive_class,
        "status": "complete",
    }

    return threshold_result, figures, threshold_config, threshold_metrics


def _threshold_config_from_form(
    form_data: dict,
    node_item: NodeItem,
    *,
    status: str = "pending",
) -> Dict[str, Any]:
    ctx = _find_model_context(node_item)
    train_config = ctx.get("train_config", {})
    return {
        "objective": _normalize_objective(_pick(form_data, "objective", "tuning_objective", "tuningObjective")),
        "min_precision": _pick(form_data, "min_precision", "minPrecision", default=0.8),
        "default_threshold": _pick(form_data, "default_threshold", "defaultThreshold", default=0.5),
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
    model_ctx: Optional[dict] = None,
    threshold_result: Optional[Dict[str, Any]] = None,
    figures: Optional[Dict[str, Any]] = None,
    threshold_config: Optional[Dict[str, Any]] = None,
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

    if model_ctx:
        result["model_file_id"] = model_ctx["model_file_id"]
        train_config = model_ctx.get("train_config") or {}
        if train_config:
            result["train_config"] = _json_safe(train_config)
            result["trainConfig"] = result["train_config"]

    cfg = _threshold_config_from_form(form_data, node_item, status=status)
    if threshold_config:
        cfg.update(threshold_config)
    result["threshold_config"] = _json_safe(cfg)
    result["thresholdConfig"] = result["threshold_config"]

    if threshold_result is not None:
        result["threshold_result"] = _json_safe(threshold_result)
        result["thresholdResult"] = result["threshold_result"]
        result["optimal_threshold"] = threshold_result.get("optimal_threshold")
        result["threshold_metrics"] = threshold_result.get("threshold_metrics")
        result["thresholdMetrics"] = result["threshold_metrics"]

    if figures:
        result["plotly_figures"] = figures
        primary = figures.get("pr_curve") or next(iter(figures.values()), None)
        if primary is not None:
            result["plotly_figure"] = primary
            result["figure"] = primary

    return result


def _empty_response(message: str) -> dict:
    threshold_config = {
        "objective": "f1",
        "default_threshold": 0.5,
        "status": "unavailable",
        "library": "sklearn",
        "sklearn_version": sklearn.__version__,
    }
    return {
        "message": message,
        "threshold_config": threshold_config,
        "thresholdConfig": threshold_config,
        "threshold_result": {"status": "unavailable"},
        "thresholdResult": {"status": "unavailable"},
    }


def init_threshold_tuner_from_parent(node_item: NodeItem) -> dict:
    """On connection: expose holdout metadata; threshold not tuned yet."""
    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    model_ctx = _find_model_context(node_item)
    if not model_ctx:
        return _empty_response(
            "Connect to a trained classification model (Train, Hyper Tuning, or Load Model)."
        )

    try:
        test_parquet_id = _resolve_test_parquet_id(node_item, form_data)
    except ValueError as e:
        return _empty_response(str(e))

    train_config = model_ctx.get("train_config") or {}
    if train_config.get("task_type") != "classification":
        return _empty_response("Threshold tuning applies to classification models only.")

    return _build_response_data(
        form_data,
        node_item,
        test_parquet_id=test_parquet_id,
        model_ctx=model_ctx,
        status="not_executed",
        message="Threshold not tuned yet. Run the node to find the optimal cutoff.",
    )


def run_threshold_tuner(form_data: dict) -> dict:
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    model_ctx = _resolve_model_context(node_item, form_data)
    train_config = model_ctx.get("train_config") or {}
    if train_config.get("status") not in (None, "complete"):
        return _build_response_data(
            form_data,
            node_item,
            model_ctx=model_ctx,
            status="not_executed",
            message="Upstream model is not ready. Run the training node first.",
        )
    if train_config.get("task_type") != "classification":
        return _build_response_data(
            form_data,
            node_item,
            model_ctx=model_ctx,
            status="not_executed",
            message="Threshold tuning applies to classification models only.",
        )

    test_parquet_id = _resolve_test_parquet_id(node_item, form_data)
    test_df = _load_dataframe(test_parquet_id)

    threshold_result, figures, threshold_config, _ = execute_threshold_tuner(
        test_df,
        form_data,
        model_ctx,
    )
    threshold_config["test_parquet_file_id"] = test_parquet_id

    return _build_response_data(
        form_data,
        node_item,
        test_parquet_id=test_parquet_id,
        model_ctx=model_ctx,
        threshold_result=threshold_result,
        figures=figures,
        threshold_config=threshold_config,
        status="complete",
    )


def threshold_tuner(form_data: dict) -> dict:
    """Dispatcher entry (original_id: threshold_tuner)."""
    try:
        return run_threshold_tuner(form_data)
    except Document.DoesNotExist:
        raise ValueError("Model or test parquet document does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
