"""
Predict node — score new rows with fitted preprocessor + LightGBM model.

Parent supplies input parquet (raw or preprocessed). Model and preprocessor
resolve from formData node IDs or upstream train chain (merge-style).

formData (snake_case; camelCase aliases accepted):
  - node_item_id
  - model_node_item_id / model_file_id — trained model source
  - preprocessor_node_item_id / preprocessor_file_id — fitted preprocessor source
  - apply_preprocessor (auto|true|false) — auto detects preprocessed columns

response_data:
  - parquet_file_id — input rows + prediction columns
  - predict_config / predictConfig, stats, plotly_figure
"""
from __future__ import annotations

import io
import math
from typing import Any, Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)

_TASK_TYPES = frozenset({"classification", "regression"})
_APPLY_PREPROCESS = frozenset({"auto", "true", "false", "yes", "no", "on", "off", "1", "0"})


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


def _normalize_apply_preprocessor(raw) -> str:
    val = str(raw or "auto").strip().lower()
    if val in ("true", "yes", "on", "1"):
        return "true"
    if val in ("false", "no", "off", "0"):
        return "false"
    return "auto"


def _get_parquet_collection() -> Collection:
    collection = Collection.objects.filter(name="Parquet").first()
    if collection is not None:
        return collection
    root = Collection.get_first_root_node()
    if root is None:
        raise RuntimeError("Wagtail has no root collection.")
    return root.add_child(name="Parquet")


def _persist_parquet(node_item: NodeItem, df: pd.DataFrame) -> Document:
    parquet_buffer = io.BytesIO()
    df.to_parquet(parquet_buffer, index=False, engine="pyarrow")
    parquet_buffer.seek(0)

    collection = _get_parquet_collection()
    title = node_item.html_id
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


def delete_predict_artifacts(node_item: NodeItem) -> None:
    Document.objects.filter(title=node_item.html_id).delete()


def _load_dataframe(parquet_file_id: int) -> pd.DataFrame:
    doc = Document.objects.get(id=parquet_file_id)
    with doc.file.open(mode="rb") as f:
        return pd.read_parquet(f)


def _load_preprocessor_artifact(preprocessor_file_id: int) -> dict:
    doc = Document.objects.get(id=preprocessor_file_id)
    with doc.file.open(mode="rb") as f:
        artifact = joblib.load(f)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError("Invalid preprocessor artifact.")
    return artifact


def _load_booster(model_file_id: int) -> lgb.Booster:
    doc = Document.objects.get(id=model_file_id)
    with doc.file.open(mode="rb") as f:
        model_str = f.read().decode("utf-8")
    return lgb.Booster(model_str=model_str)


def _node_response(node_item_id: int, workflow_id: int) -> dict:
    try:
        node = NodeItem.objects.get(id=node_item_id)
    except NodeItem.DoesNotExist as e:
        raise ValueError(f"NodeItem {node_item_id} does not exist.") from e
    if node.workflow_id != workflow_id:
        raise ValueError(f"NodeItem {node_item_id} is not in the same workflow.")
    return node.response_data or {}


def _find_train_context(node_item: NodeItem) -> Dict[str, Any]:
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
            "preprocessor_file_id": train_config.get("preprocessor_file_id")
            or train_config.get("preprocessorFileId"),
            "source_node_id": node.id,
        }
        if node.original_id == "train":
            return ctx
        if fallback is None:
            fallback = ctx
    return fallback or {}


def _find_preprocessor_file_id(node_item: NodeItem) -> Optional[int]:
    for node in node_item.get_ancestors():
        if node.original_id not in ("preprocess", "Preprocess", "preprocessing"):
            continue
        response = node.response_data or {}
        pid = response.get("preprocessor_file_id") or response.get("preprocessorFileId")
        cfg = response.get("preprocess_config") or response.get("preprocessConfig") or {}
        if pid is not None and cfg.get("status") == "complete":
            return int(pid)
    return None


def _threshold_from_response(response: dict) -> Optional[float]:
    cfg = response.get("threshold_config") or response.get("thresholdConfig") or {}
    if cfg.get("status") == "complete":
        raw = cfg.get("optimal_threshold")
        if raw is not None:
            return float(raw)
    raw = response.get("optimal_threshold")
    if raw is not None:
        return float(raw)
    result = response.get("threshold_result") or response.get("thresholdResult") or {}
    raw = result.get("optimal_threshold")
    return float(raw) if raw is not None else None


def _find_threshold_context(node_item: NodeItem) -> Optional[Dict[str, Any]]:
    for node in node_item.get_ancestors():
        if node.original_id != "threshold_tuner":
            continue
        response = node.response_data or {}
        threshold = _threshold_from_response(response)
        if threshold is None:
            continue
        cfg = response.get("threshold_config") or response.get("thresholdConfig") or {}
        return {
            "classification_threshold": threshold,
            "threshold_objective": cfg.get("objective"),
            "source_node_id": node.id,
        }
    return None


def _resolve_classification_threshold(
    node_item: NodeItem,
    form_data: dict,
) -> Tuple[float, Optional[Dict[str, Any]]]:
    explicit = _pick(
        form_data,
        "classification_threshold",
        "classificationThreshold",
        "decision_threshold",
        "decisionThreshold",
        "threshold",
    )
    if explicit is not None:
        return float(explicit), None

    tuner_node_id = _pick(
        form_data,
        "threshold_node_item_id",
        "thresholdNodeItemId",
        "threshold_tuner_node_item_id",
        "thresholdTunerNodeItemId",
    )
    if tuner_node_id is not None:
        response = _node_response(int(tuner_node_id), node_item.workflow_id)
        threshold = _threshold_from_response(response)
        if threshold is None:
            raise ValueError("Selected threshold tuner node has no optimal_threshold. Run it first.")
        cfg = response.get("threshold_config") or response.get("thresholdConfig") or {}
        return threshold, {
            "classification_threshold": threshold,
            "threshold_objective": cfg.get("objective"),
            "source_node_id": int(tuner_node_id),
        }

    ctx = _find_threshold_context(node_item)
    if ctx:
        return ctx["classification_threshold"], ctx
    return 0.5, None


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
            raise ValueError("Selected model node has no saved model. Run Train first.")
        return {
            "model_file_id": int(model_file_id),
            "train_config": train_config,
            "preprocessor_file_id": (
                train_config.get("preprocessor_file_id")
                or train_config.get("preprocessorFileId")
                or response.get("preprocessor_file_id")
            ),
            "source_node_id": int(model_node_id),
        }

    explicit_model = _pick(form_data, "model_file_id", "modelFileId")
    if explicit_model is not None:
        ctx = _find_train_context(node_item)
        train_config = _pick(form_data, "train_config", "trainConfig") or ctx.get("train_config", {})
        return {
            "model_file_id": int(explicit_model),
            "train_config": train_config,
            "preprocessor_file_id": _pick(form_data, "preprocessor_file_id", "preprocessorFileId")
            or ctx.get("preprocessor_file_id"),
            "source_node_id": ctx.get("source_node_id"),
        }

    ctx = _find_train_context(node_item)
    if not ctx:
        raise ValueError(
            "No trained model found. Connect to a Train node or set model_node_item_id."
        )
    return ctx


def _resolve_preprocessor_file_id(node_item: NodeItem, form_data: dict, model_ctx: dict) -> Optional[int]:
    prep_node_id = _pick(
        form_data,
        "preprocessor_node_item_id",
        "preprocessorNodeItemId",
    )
    if prep_node_id is not None:
        response = _node_response(int(prep_node_id), node_item.workflow_id)
        pid = response.get("preprocessor_file_id") or response.get("preprocessorFileId")
        if pid is None:
            raise ValueError("Selected preprocessor node has no saved artifact. Run Preprocess first.")
        return int(pid)

    explicit = _pick(form_data, "preprocessor_file_id", "preprocessorFileId")
    if explicit is not None:
        return int(explicit)

    pid = model_ctx.get("preprocessor_file_id")
    if pid is not None:
        return int(pid)

    return _find_preprocessor_file_id(node_item)


def _resolve_input_parquet_id(node_item: NodeItem, form_data: dict) -> int:
    if node_item.parent:
        parent_response = node_item.parent.response_data or {}
        parquet_file_id = parent_response.get("parquet_file_id")
        if parquet_file_id is not None:
            return int(parquet_file_id)

    input_data = form_data.get("input_data")
    if isinstance(input_data, dict) and input_data.get("parquet_file_id") is not None:
        return int(input_data["parquet_file_id"])

    raise ValueError("No input data. Connect a data source and run the parent node first.")


def _features_already_preprocessed(df: pd.DataFrame, feature_names: List[str]) -> bool:
    return bool(feature_names) and all(name in df.columns for name in feature_names)


def _transform_features_for_predict(df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    feature_cols = artifact["feature_columns"]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing for preprocessing: {missing}")

    pipeline = artifact["pipeline"]
    work = df[feature_cols].copy()
    transformed = pipeline.transform(work)
    output_names = artifact["output_feature_names"]
    return pd.DataFrame(transformed, columns=output_names, index=df.index)


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _booster_num_classes(booster: lgb.Booster) -> int:
    raw = booster.params.get("num_class")
    if raw is not None:
        try:
            return max(int(raw), 2)
        except (TypeError, ValueError):
            pass
    return 2


def _predict_inference(
    booster: lgb.Booster,
    X: pd.DataFrame,
    task_type: str,
    *,
    target_encoder=None,
    classification_threshold: float = 0.5,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if task_type == "regression":
        return booster.predict(X), None

    n_classes = _booster_num_classes(booster)

    if n_classes <= 2:
        proba_pos = booster.predict(X)
        if proba_pos.ndim != 1:
            proba_pos = proba_pos.reshape(-1)
        proba = np.column_stack([1.0 - proba_pos, proba_pos])
        pred_idx = (proba_pos >= classification_threshold).astype(int)
        if target_encoder is not None:
            prediction = target_encoder.inverse_transform(pred_idx)
        else:
            prediction = pred_idx
        return prediction, proba

    y_pred = booster.predict(X)
    if y_pred.ndim != 1:
        y_pred = y_pred.reshape(-1)
    y_pred = y_pred.astype(int)
    raw = booster.predict(X, raw_score=True)
    proba = _softmax(raw.reshape(len(X), n_classes))
    if target_encoder is not None:
        prediction = target_encoder.inverse_transform(y_pred)
    else:
        prediction = y_pred
    return prediction, proba


def _append_prediction_columns(
    df: pd.DataFrame,
    prediction: np.ndarray,
    proba: Optional[np.ndarray],
    *,
    target_encoder=None,
) -> pd.DataFrame:
    out = df.copy()
    out["prediction"] = prediction
    out["predicted"] = prediction

    if proba is None:
        return out

    n_cols = proba.shape[1]
    if target_encoder is not None and len(target_encoder.classes_) == n_cols:
        for i, label in enumerate(target_encoder.classes_):
            out[f"probability_class_{i}"] = proba[:, i]
            out[f"probability_{label}"] = proba[:, i]
    else:
        for i in range(n_cols):
            out[f"probability_class_{i}"] = proba[:, i]

    if n_cols == 2:
        out["predicted_proba"] = proba[:, 1]
    return out


def _prediction_stats(prediction: np.ndarray, task_type: str) -> Dict[str, Any]:
    if task_type == "regression":
        pred = pd.to_numeric(pd.Series(prediction), errors="coerce")
        return {
            "task_type": "regression",
            "count": int(pred.notna().sum()),
            "min": _json_safe(float(pred.min())) if pred.notna().any() else None,
            "max": _json_safe(float(pred.max())) if pred.notna().any() else None,
            "mean": _json_safe(float(pred.mean())) if pred.notna().any() else None,
        }

    series = pd.Series(prediction)
    counts = series.value_counts(dropna=False)
    return {
        "task_type": "classification",
        "count": int(len(series)),
        "class_distribution": {
            str(k): int(v) for k, v in counts.items()
        },
    }


def execute_predict(
    df: pd.DataFrame,
    form_data: dict,
    model_ctx: Dict[str, Any],
    preprocessor_artifact: Optional[dict],
    *,
    node_item: Optional[NodeItem] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    train_config = model_ctx["train_config"]
    task_type = _normalize_task_type(train_config.get("task_type"))
    if not task_type:
        raise ValueError('train_config.task_type must be "classification" or "regression".')

    feature_names = [str(c) for c in (train_config.get("feature_names") or [])]
    apply_mode = _normalize_apply_preprocessor(_pick(form_data, "apply_preprocessor", "applyPreprocessor"))

    if apply_mode == "false" or _features_already_preprocessed(df, feature_names):
        if not feature_names:
            raise ValueError("train_config.feature_names is required when skipping preprocessor.")
        missing = [c for c in feature_names if c not in df.columns]
        if missing:
            raise ValueError(f"Preprocessed feature columns missing: {missing}")
        X = df[feature_names].copy()
        used_preprocessor = False
    else:
        if preprocessor_artifact is None:
            raise ValueError(
                "Input is not preprocessed and no preprocessor_file_id was found. "
                "Run Preprocess on train and apply transform_only on scoring data, "
                "or set preprocessor_node_item_id."
            )
        X = _transform_features_for_predict(df, preprocessor_artifact)
        model_features = feature_names or preprocessor_artifact.get("output_feature_names", [])
        if model_features:
            missing = [c for c in model_features if c not in X.columns]
            if missing:
                raise ValueError(f"Model feature columns missing after preprocessing: {missing}")
            X = X[model_features]
        used_preprocessor = True

    booster = _load_booster(model_ctx["model_file_id"])
    target_encoder = preprocessor_artifact.get("target_encoder") if preprocessor_artifact else None

    classification_threshold = 0.5
    threshold_ctx: Optional[Dict[str, Any]] = None
    if task_type == "classification" and node_item is not None:
        classification_threshold, threshold_ctx = _resolve_classification_threshold(node_item, form_data)

    prediction, proba = _predict_inference(
        booster,
        X,
        task_type,
        target_encoder=target_encoder,
        classification_threshold=classification_threshold,
    )

    scored_df = _append_prediction_columns(df, prediction, proba, target_encoder=target_encoder)
    stats = _prediction_stats(prediction, task_type)

    predict_config = {
        "task_type": task_type,
        "model_file_id": model_ctx["model_file_id"],
        "preprocessor_file_id": model_ctx.get("preprocessor_file_id"),
        "feature_names": list(X.columns),
        "used_preprocessor": used_preprocessor,
        "n_rows_scored": len(scored_df),
        "status": "complete",
        "library": "lightgbm",
        "sklearn_version": sklearn.__version__,
    }
    if task_type == "classification":
        predict_config["classification_threshold"] = _json_safe(classification_threshold)
    if threshold_ctx:
        if threshold_ctx.get("source_node_id"):
            predict_config["threshold_node_item_id"] = threshold_ctx["source_node_id"]
        if threshold_ctx.get("threshold_objective"):
            predict_config["threshold_objective"] = threshold_ctx["threshold_objective"]
    if model_ctx.get("source_node_id"):
        predict_config["model_node_item_id"] = model_ctx["source_node_id"]

    return scored_df, {"predict_config": predict_config, "stats": stats}


def _predict_config_from_form(
    form_data: dict,
    node_item: NodeItem,
    *,
    status: str = "pending",
) -> Dict[str, Any]:
    ctx = _find_train_context(node_item)
    train_config = ctx.get("train_config", {})
    return {
        "task_type": _normalize_task_type(train_config.get("task_type")),
        "model_file_id": ctx.get("model_file_id") or _pick(form_data, "model_file_id", "modelFileId"),
        "preprocessor_file_id": (
            _pick(form_data, "preprocessor_file_id", "preprocessorFileId")
            or ctx.get("preprocessor_file_id")
        ),
        "model_node_item_id": _pick(
            form_data, "model_node_item_id", "modelNodeItemId", "train_node_item_id", "trainNodeItemId",
        ),
        "preprocessor_node_item_id": _pick(
            form_data, "preprocessor_node_item_id", "preprocessorNodeItemId",
        ),
        "apply_preprocessor": _normalize_apply_preprocessor(
            _pick(form_data, "apply_preprocessor", "applyPreprocessor"),
        ),
        "status": status,
    }


def _build_response_data(
    df: pd.DataFrame,
    form_data: dict,
    node_item: NodeItem,
    out_doc: Document,
    *,
    extra: Optional[Dict[str, Any]] = None,
    status: str = "pending",
    message: Optional[str] = None,
) -> dict:
    preview_max_rows = resolve_preview_max_rows(form_data)
    plotly_figure = dataframe_to_plotly_table(df, max_rows=preview_max_rows)

    predict_config = _predict_config_from_form(form_data, node_item, status=status)
    stats: Dict[str, Any] = {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
    }

    if extra:
        if extra.get("predict_config"):
            predict_config.update(extra["predict_config"])
        if extra.get("stats"):
            stats.update(extra["stats"])

    result: Dict[str, Any] = {
        "parquet_file_id": out_doc.id,
        "parquet_file_url": out_doc.file.url,
        "parquet_file_title": out_doc.title,
        "plotly_figure": plotly_figure,
        "figure": plotly_figure,
        "preview_max_rows": preview_max_rows,
        "max_rows": preview_max_rows,
        "stats": _json_safe(stats),
        "predict_config": _json_safe(predict_config),
        "predictConfig": _json_safe(predict_config),
    }
    if message:
        result["message"] = message
    return result


def _empty_response(message: str) -> dict:
    predict_config = {
        "task_type": None,
        "model_file_id": None,
        "preprocessor_file_id": None,
        "status": "unavailable",
    }
    return {
        "message": message,
        "predict_config": predict_config,
        "predictConfig": predict_config,
        "stats": {"rows": 0, "columns": 0, "column_names": []},
    }


def init_predict_from_parent(node_item: NodeItem) -> dict:
    """On connection: copy parent parquet; predictions not run yet."""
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
    out_doc = _persist_parquet(node_item, df)

    ctx = _find_train_context(node_item)
    message = "Predictions not generated yet. Run the node to score rows."
    if not ctx:
        message = (
            "Connect a Train node with a saved model (or set model_node_item_id), "
            "then run predict."
        )

    return _build_response_data(
        df,
        form_data,
        node_item,
        out_doc,
        status="not_executed",
        message=message,
    )


def run_predict(form_data: dict) -> dict:
    """Load input → preprocess (if needed) → predict → persist scored parquet."""
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    model_ctx = _resolve_model_context(node_item, form_data)
    train_config = model_ctx.get("train_config") or {}
    if train_config.get("status") not in (None, "complete"):
        input_parquet_id = _resolve_input_parquet_id(node_item, form_data)
        df = _load_dataframe(input_parquet_id)
        out_doc = _persist_parquet(node_item, df)
        return _build_response_data(
            df,
            form_data,
            node_item,
            out_doc,
            status="not_executed",
            message="Upstream model is not trained yet. Run the Train node first.",
        )

    input_parquet_id = _resolve_input_parquet_id(node_item, form_data)
    df = _load_dataframe(input_parquet_id)

    preprocessor_artifact = None
    prep_id = _resolve_preprocessor_file_id(node_item, form_data, model_ctx)
    if prep_id is not None:
        model_ctx["preprocessor_file_id"] = prep_id
        preprocessor_artifact = _load_preprocessor_artifact(prep_id)

    scored_df, extra = execute_predict(
        df, form_data, model_ctx, preprocessor_artifact, node_item=node_item,
    )
    out_doc = _persist_parquet(node_item, scored_df)

    return _build_response_data(
        scored_df,
        form_data,
        node_item,
        out_doc,
        extra=extra,
        status="complete",
    )


def predict(form_data: dict) -> dict:
    """Dispatcher entry (original_id: predict)."""
    try:
        return run_predict(form_data)
    except Document.DoesNotExist:
        raise ValueError("Model, preprocessor, or input parquet document does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
