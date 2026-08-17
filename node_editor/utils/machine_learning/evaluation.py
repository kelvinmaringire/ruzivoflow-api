"""
Evaluate node — holdout metrics for a model trained on the upstream ML pipeline.

Expected workflow chain:
  Split Data → Feature Select → Preprocess → Train → Evaluation → Predict (new data)

Evaluation resolves:
  - model + train_config from parent Train
  - raw test parquet from ancestor Split Data
  - fitted preprocessor joblib from Train's preprocessor_file_id (Preprocess node)
  - applies transform only (no refit), scores holdout, returns sklearn metrics + Plotly charts

Target leakage contract (preprocess transform on holdout):
  - pipeline.transform / feature_selector.transform receive ONLY artifact.feature_columns
  - target_column must not appear in feature_columns or passthrough_columns
  - target is encoded separately after feature transform (same as Preprocess fit path)
  - model scoring uses train_config.feature_names only; target is never a model input

formData:
  - node_item_id
  - average (micro|macro|weighted) — multiclass precision/recall/F1 only
  - classification_threshold (0–1, default 0.5) — decision threshold for holdout
    predictions / confusion matrix; ROC and PR curves use probabilities only
  - preview_max_rows (5|10) — rows in the holdout table preview

response_data:
  - metrics, plotly_figures, warnings, eval_config / evalConfig
  - holdout_preview / preview_max_rows — Plotly table of the raw holdout rows
    (kept off `plotly_figure`, which carries the evaluation chart)
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import joblib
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
from node_editor.utils.machine_learning.predict import _resolve_classification_threshold
from node_editor.utils.machine_learning.utils.lgb_inference import (
    binary_positive_scores,
    booster_num_classes,
    classification_predict,
    normalize_classification_proba,
)
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)

logger = logging.getLogger(__name__)

_TASK_TYPES = frozenset({"classification", "regression"})
_AVERAGES = frozenset({"micro", "macro", "weighted"})
_PREPROCESS_ORIGINAL_IDS = frozenset({"preprocess", "Preprocess", "preprocessing"})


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


def _normalize_average(raw) -> str:
    avg = str(raw or "weighted").strip().lower()
    return avg if avg in _AVERAGES else "weighted"


def _load_dataframe(parquet_file_id: int) -> pd.DataFrame:
    doc = Document.objects.get(id=parquet_file_id)
    with doc.file.open(mode="rb") as f:
        return pd.read_parquet(f)


def _load_booster(model_file_id: int) -> lgb.Booster:
    doc = Document.objects.get(id=model_file_id)
    with doc.file.open(mode="rb") as f:
        return lgb.Booster(model_str=f.read().decode("utf-8"))


def _load_preprocessor_artifact(preprocessor_file_id: int) -> dict:
    doc = Document.objects.get(id=preprocessor_file_id)
    with doc.file.open(mode="rb") as f:
        artifact = joblib.load(f)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError("Invalid preprocessor artifact.")
    return artifact


def _assert_artifact_leak_safe(artifact: dict) -> None:
    """Target must stay out of the feature transform path (pipeline + feature_selector)."""
    target = str(artifact.get("target_column") or "")
    feature_cols = [str(c) for c in (artifact.get("feature_columns") or [])]
    if not target:
        raise ValueError("Preprocessor artifact is missing target_column.")
    if not feature_cols:
        raise ValueError("Preprocessor artifact is missing feature_columns.")
    if target in feature_cols:
        raise ValueError(
            f"Preprocessor artifact lists target_column '{target}' in feature_columns; "
            "refit Preprocess upstream."
        )
    passthrough = [str(c) for c in (artifact.get("passthrough_columns") or [])]
    if target in passthrough:
        raise ValueError(
            f"Preprocessor artifact lists target_column '{target}' in passthrough_columns."
        )


def _train_context_from_parent(node_item: NodeItem) -> Dict[str, Any]:
    parent = node_item.parent
    if parent is None or parent.original_id != "train":
        raise ValueError("Evaluation must connect directly to a Train node.")
    response = parent.response_data or {}
    model_file_id = response.get("model_file_id")
    train_config = response.get("train_config") or response.get("trainConfig") or {}
    if model_file_id is None or train_config.get("status") != "complete":
        raise ValueError("Parent Train node has no completed model. Run Train first.")
    return {
        "model_file_id": int(model_file_id),
        "train_config": train_config,
        "source_node_id": parent.id,
    }


def _split_holdout_metadata(response: dict) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Return (test_parquet_id, train_parquet_id, expected_test_rows) from Split Data response."""
    test_id = _pick(response, "test_parquet_file_id", "testParquetFileId")
    train_id = _pick(response, "parquet_file_id", "parquetFileId")
    test_stats = response.get("test_stats") or response.get("testStats") or {}
    split_cfg = response.get("split_config") or response.get("splitConfig") or {}
    expected_rows = split_cfg.get("test_rows") or test_stats.get("rows")
    return (
        int(test_id) if test_id is not None else None,
        int(train_id) if train_id is not None else None,
        int(expected_rows) if expected_rows is not None else None,
    )


def _split_test_parquet_from_ancestors(node_item: NodeItem) -> Tuple[int, int]:
    for node in node_item.get_ancestors():
        if node.original_id != "split_data":
            continue
        response = node.response_data or {}
        split_cfg = response.get("split_config") or response.get("splitConfig") or {}
        if split_cfg.get("status") != "complete":
            continue

        test_id, train_id, expected_test_rows = _split_holdout_metadata(response)
        if test_id is None:
            continue

        if train_id is not None and test_id == train_id:
            raise ValueError(
                "Split Data holdout file matches the train file. Re-run Split Data to "
                "create a separate test parquet."
            )

        raw_test_df = _load_dataframe(test_id)
        actual_rows = len(raw_test_df)
        train_rows = split_cfg.get("train_rows")

        if expected_test_rows is not None and actual_rows != expected_test_rows:
            raise ValueError(
                f"Holdout parquet has {actual_rows} rows but Split Data reports "
                f"{expected_test_rows} test rows. Re-run Split Data upstream."
            )

        if train_rows is not None and actual_rows == int(train_rows):
            raise ValueError(
                f"Holdout parquet has {actual_rows} rows, matching the train split size "
                f"({train_rows}). Evaluation must score the test split, not train data."
            )

        return test_id, node.id
    raise ValueError(
        "No completed test split found upstream. Run Split Data before Train in the pipeline."
    )


def _preprocessor_id_from_node_response(response: dict) -> Optional[int]:
    prep_id = _pick(response, "preprocessor_file_id", "preprocessorFileId")
    if prep_id is None:
        return None
    cfg = response.get("preprocess_config") or response.get("preprocessConfig") or {}
    status = cfg.get("status")
    if status is not None and status != "complete":
        return None
    return int(prep_id)


def _resolve_preprocessor_file_id(node_item: NodeItem, train_config: dict) -> int:
    """Return the first existing preprocessor document from upstream Preprocess or Train config."""
    candidates: List[Tuple[int, str]] = []

    for node in node_item.get_ancestors():
        if node.original_id not in _PREPROCESS_ORIGINAL_IDS:
            continue
        prep_id = _preprocessor_id_from_node_response(node.response_data or {})
        if prep_id is not None:
            candidates.append((prep_id, f"Preprocess node {node.id}"))

    pid = _pick(train_config, "preprocessor_file_id", "preprocessorFileId")
    if pid is not None:
        candidates.append((int(pid), "Train train_config"))

    seen: set = set()
    missing: List[int] = []
    for prep_id, _source in candidates:
        if prep_id in seen:
            continue
        seen.add(prep_id)
        if Document.objects.filter(id=prep_id).exists():
            return prep_id
        missing.append(prep_id)

    if not candidates:
        raise ValueError(
            "No preprocessor_file_id found upstream. Run Preprocess before Train."
        )
    raise ValueError(
        f"Preprocessor document not found (tried ids={missing}). "
        "Re-run the Preprocess node to save a new preprocessor artifact, then re-run Train."
    )


def _task_type_from_train_config(train_config: dict) -> str:
    task_type = str(train_config.get("task_type") or "").strip().lower()
    if task_type in _TASK_TYPES:
        return task_type
    raise ValueError('train_config.task_type must be "classification" or "regression".')


def _target_from_train_config(train_config: dict) -> str:
    target = train_config.get("target_column")
    if not target:
        raise ValueError("train_config.target_column is missing.")
    return str(target)


def _encode_target_from_artifact(df: pd.DataFrame, target: str, artifact: dict) -> np.ndarray:
    target_encoder = artifact.get("target_encoder")
    cfg = artifact.get("config") or {}
    ml_config = artifact.get("ml_config") or {}
    task_type = str(cfg.get("task_type") or ml_config.get("task_type") or "classification").lower()

    if target_encoder is not None:
        return target_encoder.transform(df[target].astype(str))

    if task_type == "regression":
        values = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=float)
        if np.isnan(values).any():
            raise ValueError("Regression target must be numeric.")
        return values

    if not pd.api.types.is_numeric_dtype(df[target]):
        raise ValueError(
            "Classification target must be numeric in test data after Preprocess transform."
        )
    return df[target].to_numpy()


def _assemble_preprocessed_frame(
    transformed: np.ndarray,
    output_names: List[str],
    source_df: pd.DataFrame,
    target: str,
    target_values: np.ndarray,
    passthrough_columns: List[str],
) -> pd.DataFrame:
    out = pd.DataFrame(transformed, columns=output_names, index=source_df.index)
    out[target] = target_values
    for col in passthrough_columns:
        if col in source_df.columns and col not in out.columns:
            out[col] = source_df[col].values
    cols = [*output_names, target, *[c for c in passthrough_columns if c in out.columns and c != target]]
    seen: set = set()
    ordered: List[str] = []
    for col in cols:
        if col not in seen:
            ordered.append(col)
            seen.add(col)
    return out[ordered]


def _transform_test_with_preprocessor(raw_df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """Apply saved Preprocess artifact (transform only) to raw Split test rows.

    Only artifact.feature_columns are passed to pipeline.transform and
    feature_selector.transform. Target encoding runs afterward on raw_df[target].
    """
    _assert_artifact_leak_safe(artifact)

    target = artifact["target_column"]
    feature_cols = [str(c) for c in artifact["feature_columns"]]
    passthrough = artifact.get("passthrough_columns") or []
    output_names = artifact["output_feature_names"]

    if target not in raw_df.columns:
        raise ValueError(f"target_column '{target}' not found in test data.")
    missing = [c for c in feature_cols if c not in raw_df.columns]
    if missing:
        raise ValueError(f"Columns missing for preprocessing test data: {missing}")

    X = raw_df[feature_cols].copy()
    transformed = artifact["pipeline"].transform(X)

    feature_selector = artifact.get("feature_selector")
    if feature_selector is not None:
        transformed = feature_selector.transform(transformed)

    target_values = _encode_target_from_artifact(raw_df, target, artifact)
    return _assemble_preprocessed_frame(
        transformed,
        output_names,
        raw_df,
        target,
        target_values,
        passthrough,
    )


def _feature_names_from_train_config(
    train_config: dict,
    target: str,
    preprocessor_output_names: Optional[List[str]] = None,
) -> Tuple[List[str], List[Dict[str, str]]]:
    from_train = train_config.get("feature_names")
    if not from_train:
        raise ValueError(
            "train_config.feature_names is required. Run Train on preprocessed data first."
        )
    names = [str(c) for c in from_train if str(c) != target]
    if not names:
        raise ValueError("train_config.feature_names is empty.")

    warnings: List[Dict[str, str]] = []
    if not preprocessor_output_names:
        return names, warnings

    train_set = set(names)
    prep_set = {str(c) for c in preprocessor_output_names}
    missing = sorted(train_set - prep_set)
    if missing:
        raise ValueError(
            f"train_config.feature_names not found in preprocessor output: {missing}"
        )
    unused = sorted(prep_set - train_set)
    if unused:
        warnings.append({
            "code": "preprocessor_features_unused",
            "severity": "info",
            "message": (
                f"Preprocessor outputs {len(unused)} column(s) not used by the trained model; "
                "using train_config.feature_names for inference."
            ),
        })
    prep_features = [str(c) for c in preprocessor_output_names]
    if train_set == prep_set and names != prep_features:
        warnings.append({
            "code": "feature_order_differs",
            "severity": "info",
            "message": (
                "Feature column order differs between train_config.feature_names and "
                "preprocessor output_feature_names; using train column order for the model."
            ),
        })
    return names, warnings


def _prepare_xy(
    df: pd.DataFrame,
    target: str,
    feature_cols: List[str],
    task_type: str,
) -> Tuple[pd.DataFrame, np.ndarray]:
    if target in feature_cols:
        raise ValueError("target_column must not appear in model feature columns.")

    missing = [c for c in [target, *feature_cols] if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in test data: {missing}")

    row_ok = df[target].notna() & df[feature_cols].notna().all(axis=1)
    work = df.loc[row_ok]
    if work.empty:
        raise ValueError("No rows remain after dropping nulls in target and features.")

    X = work[feature_cols]
    y_raw = work[target]
    if task_type == "classification":
        if not pd.api.types.is_numeric_dtype(y_raw):
            raise ValueError("Classification target must be numeric after Preprocess transform.")
        y = y_raw.to_numpy()
    else:
        y = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
        if np.isnan(y).any():
            raise ValueError("Regression target must be numeric.")
    return X, y


def _label_classes_from_artifact(artifact: dict) -> List[str]:
    encoder = artifact.get("target_encoder")
    if encoder is None:
        return []
    classes = getattr(encoder, "classes_", None)
    if classes is None:
        return []
    return [str(c) for c in classes]


def _resolve_evaluation_class_labels(
    booster: lgb.Booster,
    prep_meta: Dict[str, Any],
) -> Tuple[List[int], List[str]]:
    display = list(prep_meta.get("label_classes") or [])
    n_model = booster_num_classes(booster)

    if display:
        encoded = list(range(len(display)))
        if n_model > 2 and len(display) != n_model:
            raise ValueError(
                f"Target encoder defines {len(display)} classes but the model expects {n_model}."
            )
        return encoded, display

    if n_model > 2:
        encoded = list(range(n_model))
        return encoded, [str(i) for i in encoded]
    return [0, 1], ["0", "1"]


def _dark_layout(**kwargs) -> dict:
    base = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=40, b=8),
    )
    base.update(kwargs)
    return base


def _confusion_matrix_figure(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    class_labels: List[int],
    display_labels: List[str],
) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=class_labels)
    text = [[str(v) for v in row] for row in cm]
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=display_labels,
        y=display_labels,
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


def _classification_curve_metadata(
    n_classes: int,
    y_proba: Optional[np.ndarray],
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    warnings: List[Dict[str, str]] = []
    skipped: List[Dict[str, str]] = []

    if n_classes > 2:
        reason = (
            f"ROC and PR curves are only generated for binary classification "
            f"({n_classes} classes detected). Use roc_auc_ovr in metrics for multiclass."
        )
        warnings.append({"code": "roc_pr_binary_only", "severity": "info", "message": reason})
        for figure in ("roc_curve", "pr_curve"):
            skipped.append({"figure": figure, "reason": reason})
    elif n_classes == 2 and y_proba is None:
        reason = "ROC and PR curves require class probabilities; the model returned none."
        warnings.append({"code": "roc_pr_no_probabilities", "severity": "info", "message": reason})
        for figure in ("roc_curve", "pr_curve"):
            skipped.append({"figure": figure, "reason": reason})

    return warnings, skipped


def _classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str,
    *,
    class_labels: List[int],
    display_labels: List[str],
    y_score: Optional[np.ndarray] = None,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    n_classes = len(class_labels)
    n_samples = len(y_true)
    metrics: Dict[str, Any] = {
        "accuracy": _json_safe(accuracy_score(y_true, y_pred)),
        "precision": _json_safe(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": _json_safe(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1": _json_safe(f1_score(y_true, y_pred, average=average, zero_division=0)),
        "n_samples": n_samples,
        "n_classes": n_classes,
    }
    metrics["confusion_matrix"] = _json_safe(
        confusion_matrix(y_true, y_pred, labels=class_labels).tolist(),
    )
    metrics["confusion_matrix_labels"] = list(display_labels)

    if len(np.unique(y_true)) < 2:
        return metrics
    if y_score is not None and n_classes == 2:
        metrics["roc_auc"] = _json_safe(roc_auc_score(y_true, y_score))
        metrics["pr_auc"] = _json_safe(average_precision_score(y_true, y_score))
    elif y_proba is not None and n_classes > 2:
        metrics["roc_auc_ovr"] = _json_safe(
            roc_auc_score(y_true, y_proba, multi_class="ovr", average=average),
        )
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


def _prepare_test_dataframe(
    node_item: NodeItem,
    train_ctx: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    train_config = train_ctx["train_config"]
    test_parquet_id, split_source_id = _split_test_parquet_from_ancestors(node_item)
    raw_test_df = _load_dataframe(test_parquet_id)

    prep_id = _resolve_preprocessor_file_id(node_item, train_config)
    artifact = _load_preprocessor_artifact(prep_id)
    test_df = _transform_test_with_preprocessor(raw_test_df, artifact)

    prep_meta: Dict[str, Any] = {
        "test_parquet_file_id": test_parquet_id,
        "split_node_item_id": split_source_id,
        "preprocessor_file_id": prep_id,
        "output_feature_names": [str(c) for c in (artifact.get("output_feature_names") or [])],
        "label_classes": _label_classes_from_artifact(artifact),
    }
    return test_df, prep_meta


def _build_eval_config(
    *,
    status: str,
    train_ctx: Optional[Dict[str, Any]] = None,
    prep_meta: Optional[Dict[str, Any]] = None,
    **fields: Any,
) -> Dict[str, Any]:
    """Single builder for eval_config across pending, complete, and unavailable states."""
    if train_ctx is None:
        return {
            "task_type": None,
            "target_column": None,
            "model_file_id": None,
            "status": status,
            "library": "sklearn",
            "sklearn_version": sklearn.__version__,
            **fields,
        }

    train_config = train_ctx.get("train_config") or {}
    prep_meta = prep_meta or {}
    cfg: Dict[str, Any] = {
        "task_type": train_config.get("task_type"),
        "target_column": train_config.get("target_column"),
        "model_file_id": train_ctx.get("model_file_id"),
        "train_node_id": train_ctx.get("source_node_id"),
        "preprocessor_file_id": prep_meta.get("preprocessor_file_id") or _pick(
            train_config, "preprocessor_file_id", "preprocessorFileId",
        ),
        "status": status,
        "library": "sklearn",
        "sklearn_version": sklearn.__version__,
        "model_library": train_config.get("library", "lightgbm"),
    }
    if prep_meta.get("test_parquet_file_id") is not None:
        cfg["test_parquet_file_id"] = prep_meta["test_parquet_file_id"]
    if prep_meta.get("split_node_item_id") is not None:
        cfg["split_node_item_id"] = prep_meta["split_node_item_id"]
    cfg.update(fields)
    return cfg


def execute_evaluation(
    test_df: pd.DataFrame,
    train_ctx: Dict[str, Any],
    prep_meta: Dict[str, Any],
    *,
    average: str = "weighted",
    classification_threshold: float = 0.5,
    threshold_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], dict]:
    train_config = train_ctx["train_config"]
    task_type = _task_type_from_train_config(train_config)
    target = _target_from_train_config(train_config)
    feature_cols, feature_warnings = _feature_names_from_train_config(
        train_config,
        target,
        prep_meta.get("output_feature_names"),
    )
    X, y_true = _prepare_xy(test_df, target, feature_cols, task_type)
    n_samples = len(X)
    booster = _load_booster(train_ctx["model_file_id"])
    n_model_classes = booster_num_classes(booster)
    if task_type == "regression":
        y_pred, y_proba = booster.predict(X), None
    else:
        y_pred, y_proba = classification_predict(
            booster, X, classification_threshold=classification_threshold,
        )
        if y_proba is not None:
            y_proba = normalize_classification_proba(y_proba, n_samples, n_model_classes)

    figures: Dict[str, Any] = {}
    eval_warnings: List[Dict[str, str]] = list(feature_warnings)
    curve_warnings: List[Dict[str, str]] = []
    skipped_figures: List[Dict[str, str]] = []

    if task_type == "classification":
        class_labels, display_labels = _resolve_evaluation_class_labels(booster, prep_meta)
        n_classes = len(class_labels)
        curve_warnings, skipped_figures = _classification_curve_metadata(n_classes, y_proba)
        y_score = (
            binary_positive_scores(y_proba, n_samples)
            if n_classes == 2 and y_proba is not None
            else None
        )
        metrics = _classification_metrics(
            y_true, y_pred, average,
            class_labels=class_labels,
            display_labels=display_labels,
            y_score=y_score,
            y_proba=y_proba if n_classes > 2 else None,
        )
        figures["confusion_matrix"] = _confusion_matrix_figure(
            y_true, y_pred,
            class_labels=class_labels,
            display_labels=display_labels,
        )
        if y_score is not None:
            figures["roc_curve"] = _roc_curve_figure(y_true, y_score)
            figures["pr_curve"] = _pr_curve_figure(y_true, y_score)
    else:
        metrics = _regression_metrics(y_true, y_pred)
        figures["parity_plot"] = _parity_plot_figure(y_true, y_pred)
        figures["residual_distribution"] = _residual_figure(y_true, y_pred)

    runtime: Dict[str, Any] = {
        "feature_names": feature_cols,
        "n_samples": n_samples,
        "average": average,
    }
    if task_type == "classification":
        runtime["classification_threshold"] = classification_threshold
        if threshold_meta:
            if threshold_meta.get("source_node_id") is not None:
                runtime["threshold_node_item_id"] = threshold_meta["source_node_id"]
            if threshold_meta.get("threshold_objective") is not None:
                runtime["threshold_objective"] = threshold_meta["threshold_objective"]
        eval_warnings.extend(curve_warnings)
        runtime["n_classes"] = n_classes
        runtime["roc_pr_charts_available"] = y_score is not None
        if skipped_figures:
            runtime["skipped_plotly_figures"] = skipped_figures
    if eval_warnings:
        runtime["warnings"] = eval_warnings

    eval_config = _build_eval_config(
        status="complete",
        train_ctx=train_ctx,
        prep_meta=prep_meta,
        **runtime,
    )
    return metrics, figures, eval_config


def _build_response_data(
    eval_config: Dict[str, Any],
    *,
    metrics: Optional[Dict[str, Any]] = None,
    figures: Optional[Dict[str, Any]] = None,
    message: Optional[str] = None,
    form_data: Optional[dict] = None,
) -> dict:
    result: Dict[str, Any] = {}
    if message:
        result["message"] = message

    cfg = _json_safe(eval_config)
    test_parquet_id = cfg.get("test_parquet_file_id")
    if test_parquet_id is not None:
        test_doc = Document.objects.get(id=test_parquet_id)
        with test_doc.file.open(mode="rb") as f:
            test_df = pd.read_parquet(f)
        result["test_parquet_file_id"] = test_doc.id
        result["test_parquet_file_url"] = test_doc.file.url
        result["test_parquet_file_title"] = test_doc.title
        result["stats"] = {
            "rows": len(test_df),
            "columns": len(test_df.columns),
            "column_names": list(test_df.columns),
        }
        if cfg.get("n_samples") is not None:
            result["stats"]["rows"] = cfg["n_samples"]

        # Raw holdout rows, previewed under their own key: `plotly_figure` on this
        # node is the evaluation chart (confusion matrix / parity plot), so the
        # table cannot share it without the panel showing one in place of the other.
        preview_max_rows = resolve_preview_max_rows(form_data)
        result["holdout_preview"] = dataframe_to_plotly_table(
            test_df,
            max_rows=preview_max_rows,
        )
        result["preview_max_rows"] = preview_max_rows

    result["eval_config"] = cfg
    result["evalConfig"] = cfg
    if cfg.get("model_file_id") is not None:
        result["model_file_id"] = cfg["model_file_id"]

    if metrics is not None:
        result["metrics"] = _json_safe(metrics)
    if cfg.get("warnings"):
        result["warnings"] = cfg["warnings"]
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
    return _build_response_data(
        _build_eval_config(status="unavailable"),
        message=message,
        metrics={},
    )


def init_evaluation_from_parent(node_item: NodeItem) -> dict:
    """On connection: expose upstream test split metadata; evaluation not run yet."""
    if not node_item.parent or node_item.parent.original_id != "train":
        return _empty_response("Connect Evaluation directly to a Train node.")

    try:
        train_ctx = _train_context_from_parent(node_item)
        test_parquet_id, split_source_id = _split_test_parquet_from_ancestors(node_item)
    except ValueError as e:
        return _empty_response(str(e))

    prep_meta = {
        "test_parquet_file_id": test_parquet_id,
        "split_node_item_id": split_source_id,
    }
    try:
        prep_meta["preprocessor_file_id"] = _resolve_preprocessor_file_id(
            node_item,
            train_ctx["train_config"],
        )
    except ValueError:
        pass
    eval_config = _build_eval_config(
        status="not_executed",
        train_ctx=train_ctx,
        prep_meta=prep_meta,
    )
    return _build_response_data(
        eval_config,
        message="Model evaluation not run yet.",
        form_data=node_item.formData,
    )


def run_evaluation(form_data: dict) -> dict:
    """Split test → Preprocess transform → score with Train model → metrics."""
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    train_ctx = _train_context_from_parent(node_item)
    average = _normalize_average(_pick(form_data, "average", default="weighted"))
    classification_threshold, threshold_meta = _resolve_classification_threshold(node_item, form_data)

    test_df, prep_meta = _prepare_test_dataframe(node_item, train_ctx)
    metrics, figures, eval_config = execute_evaluation(
        test_df,
        train_ctx,
        prep_meta,
        average=average,
        classification_threshold=classification_threshold,
        threshold_meta=threshold_meta,
    )

    return _build_response_data(
        eval_config,
        metrics=metrics,
        figures=figures,
        form_data=form_data,
    )


def _evaluation_node_context(form_data: dict) -> str:
    parts: List[str] = []
    nid = _pick(form_data, "node_item_id", "nodeItemId")
    if nid is not None:
        parts.append(f"node_item_id={nid}")
        try:
            node = NodeItem.objects.only("workflow_id", "original_id", "html_id").get(id=nid)
            parts.append(f"workflow_id={node.workflow_id}")
            parts.append(f"original_id={node.original_id}")
            if node.html_id:
                parts.append(f"html_id={node.html_id}")
        except NodeItem.DoesNotExist:
            pass
    return " ".join(parts) if parts else "node context unavailable"


def evaluation(form_data: dict) -> dict:
    """Dispatcher entry (original_id: evaluation)."""
    try:
        return run_evaluation(form_data)
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        return _empty_response(f"NodeItem with id {nid} does not exist.")
    except Document.DoesNotExist:
        logger.warning(
            "Evaluation missing document | %s",
            _evaluation_node_context(form_data),
        )
        return _empty_response(
            "Preprocessor, model, or test parquet document was not found. "
            "Re-run Split Data, Preprocess, and Train upstream."
        )
    except ValueError as e:
        logger.warning(
            "Evaluation validation error | %s | %s",
            _evaluation_node_context(form_data),
            e,
        )
        return _empty_response(str(e))
    except Exception:
        logger.exception("Evaluation failed | %s", _evaluation_node_context(form_data))
        raise
