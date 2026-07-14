"""
Predict node — score new rows with a fitted LightGBM model.

Dual-input workflow:
  - Model source: Evaluation or Train (model + train_config)
  - Data source: prepared tabular node (Read CSV/JSON/Excel, Get API, Cleaning, etc.)

Inference rows are transformed with the saved preprocessor artifact when needed,
then scored.

formData (snake_case; camelCase aliases accepted):
  - node_item_id
  - model_source_html_id / model_node_item_id — auto from connected model source
  - data_node_item_id / data_source_html_id — auto from connected data source
  - model_file_id — resolved from model source response_data (or ancestors)
  - classification_threshold — optional manual override (classification only, default 0.5)
  - input_data — optional upstream response_data snapshot for data source

response_data:
  - parquet_file_id — original input columns + prediction columns (original order preserved)
  - predict_config / predictConfig, stats, plotly_figure
  - classification label column is named train_config.target_column (e.g. churned)
  - classification probabilities: probability_class_0, probability_class_1, ... (4 dp)
  - classification predictions use target_encoder inverse labels when available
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

from node_editor.models import Connection, NodeItem
from node_editor.utils.machine_learning.utils.lgb_inference import classification_predict
from node_editor.utils.plotly_table import (
    VALID_PREVIEW_MAX_ROWS,
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)

_TASK_TYPES = frozenset({"classification", "regression"})
_MODEL_SOURCE_IDS = frozenset({
    "train",
    "evaluation",
    "evaluate",
})
_PREPROCESS_ORIGINAL_IDS = frozenset({"preprocess", "Preprocess", "preprocessing"})
# Four decimal places — common ML scoring convention (sklearn reports, credit/risk scorecards).
_PROBABILITY_DECIMAL_PLACES = 4


def _round_probabilities(proba: np.ndarray) -> np.ndarray:
    return np.round(proba, _PROBABILITY_DECIMAL_PLACES)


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
    return value


def _normalize_task_type(raw) -> Optional[str]:
    if raw is None or str(raw).strip() == "":
        return None
    task = str(raw).strip().lower()
    return task if task in _TASK_TYPES else None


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


def _load_dataframe(parquet_file_id: int) -> pd.DataFrame:
    doc = Document.objects.get(id=parquet_file_id)
    with doc.file.open(mode="rb") as f:
        return pd.read_parquet(f)


def _load_booster(model_file_id: int) -> lgb.Booster:
    doc = Document.objects.get(id=model_file_id)
    with doc.file.open(mode="rb") as f:
        model_str = f.read().decode("utf-8")
    return lgb.Booster(model_str=model_str)


def _load_preprocessor_artifact(preprocessor_file_id: int) -> dict:
    doc = Document.objects.get(id=preprocessor_file_id)
    with doc.file.open(mode="rb") as f:
        artifact = joblib.load(f)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError("Invalid preprocessor artifact.")
    return artifact


def _node_response(node_item_id: int, workflow_id: int) -> dict:
    try:
        node = NodeItem.objects.get(id=node_item_id)
    except NodeItem.DoesNotExist as e:
        raise ValueError(f"NodeItem {node_item_id} does not exist.") from e
    if node.workflow_id != workflow_id:
        raise ValueError(f"NodeItem {node_item_id} is not in the same workflow.")
    return node.response_data or {}


def _node_original_id(node: NodeItem) -> str:
    return str(node.original_id or "").strip().lower()


def _is_model_source_node(node: NodeItem) -> bool:
    oid = _node_original_id(node)
    if oid in _MODEL_SOURCE_IDS:
        return True
    response = node.response_data or {}
    if response.get("model_file_id") and (
        response.get("train_config")
        or response.get("trainConfig")
        or response.get("eval_config")
        or response.get("evalConfig")
    ):
        return True
    return False


def _is_data_source_node(node: NodeItem) -> bool:
    if _is_model_source_node(node):
        return False
    response = node.response_data or {}
    return response.get("parquet_file_id") is not None


def _parquet_id_from_response(response: dict) -> Optional[int]:
    pid = _pick(response, "parquet_file_id", "parquetFileId")
    return int(pid) if pid is not None else None


def _train_config_from_train_node_id(train_node_id: int) -> dict:
    try:
        train_node = NodeItem.objects.get(id=int(train_node_id))
    except NodeItem.DoesNotExist:
        return {}
    train_response = train_node.response_data or {}
    return train_response.get("train_config") or train_response.get("trainConfig") or {}


def _train_config_from_eval_config(eval_config: dict) -> dict:
    """Map eval_config fields onto train_config shape for downstream predict."""
    return {
        k: v
        for k, v in {
            "task_type": eval_config.get("task_type"),
            "target_column": eval_config.get("target_column"),
            "preprocessor_file_id": eval_config.get("preprocessor_file_id"),
            "feature_names": eval_config.get("feature_names"),
            "status": eval_config.get("status"),
        }.items()
        if v is not None
    }


def _train_config_from_model_node(node: NodeItem, response: dict) -> dict:
    train_config = response.get("train_config") or response.get("trainConfig") or {}
    if train_config.get("feature_names"):
        return train_config

    oid = _node_original_id(node)
    if oid in ("evaluation", "evaluate"):
        eval_config = response.get("eval_config") or response.get("evalConfig") or {}
        from_eval = _train_config_from_eval_config(eval_config)
        if from_eval:
            train_config = {**from_eval, **train_config}
        if train_config.get("feature_names"):
            if eval_config.get("model_file_id") or eval_config.get("status") == "complete":
                train_config["status"] = "complete"
            return train_config

        train_node_id = eval_config.get("train_node_id")
        if train_node_id is not None:
            from_train = _train_config_from_train_node_id(int(train_node_id))
            if from_train.get("feature_names"):
                merged = {**from_train, **{k: v for k, v in train_config.items() if v is not None}}
                merged["status"] = from_train.get("status") or "complete"
                return merged

    parent = node.parent
    if parent and _node_original_id(parent) == "train":
        parent_cfg = (parent.response_data or {}).get("train_config") or {}
        if parent_cfg.get("feature_names"):
            return {**parent_cfg, **{k: v for k, v in train_config.items() if v is not None}}

    for anc in node.get_ancestors():
        if _node_original_id(anc) != "train":
            continue
        anc_cfg = (anc.response_data or {}).get("train_config") or {}
        if anc_cfg.get("feature_names"):
            return {**anc_cfg, **{k: v for k, v in train_config.items() if v is not None}}

    return train_config


def _model_context_from_node(node: NodeItem) -> Dict[str, Any]:
    response = node.response_data or {}
    eval_config = response.get("eval_config") or response.get("evalConfig") or {}
    model_file_id = response.get("model_file_id") or eval_config.get("model_file_id")
    train_config = _train_config_from_model_node(node, response)

    if model_file_id is None:
        raise ValueError(
            f"Model source node {node.id} ({node.original_id}) has no saved model. "
            "Run Train or Evaluation first."
        )
    model_status = train_config.get("status")
    if _node_original_id(node) in ("evaluation", "evaluate"):
        eval_status = (response.get("eval_config") or response.get("evalConfig") or {}).get("status")
        if model_file_id and train_config.get("feature_names"):
            model_status = "complete"
        elif eval_status == "complete":
            model_status = "complete"
    if model_status not in (None, "complete"):
        raise ValueError("Upstream model is not trained yet. Run the model source node first.")
    if not train_config.get("feature_names"):
        raise ValueError(
            "Model source is missing train_config.feature_names. "
            "Connect Train with a completed training run."
        )

    return {
        "model_file_id": int(model_file_id),
        "train_config": train_config,
        "source_node_id": node.id,
    }


def _resolve_upstream_node_ids(form_data: dict, predict_node: NodeItem) -> Tuple[Optional[int], Optional[int]]:
    model_html = _pick(form_data, "model_source_html_id", "modelSourceHtmlId")
    data_html = _pick(form_data, "data_source_html_id", "dataSourceHtmlId")
    if model_html and data_html and str(model_html).strip() == str(data_html).strip():
        raise ValueError("Model and data sources must be different nodes.")

    model_id = _pick(
        form_data,
        "model_node_item_id",
        "modelNodeItemId",
        "train_node_item_id",
        "trainNodeItemId",
    )
    data_id = _pick(form_data, "data_node_item_id", "dataNodeItemId")

    if model_id is not None and data_id is not None:
        model_id, data_id = int(model_id), int(data_id)
        if model_id == data_id:
            raise ValueError("Model and data sources must be different nodes.")
        return model_id, data_id

    conns = list(
        Connection.objects.filter(
            workflow=predict_node.workflow,
            targetId=predict_node.html_id,
        ).order_by("id")
    )

    def _node_for_html(html_id: str) -> Optional[NodeItem]:
        return NodeItem.objects.filter(
            workflow=predict_node.workflow,
            html_id=html_id,
        ).first()

    if model_html:
        model_node = _node_for_html(str(model_html))
        if model_node:
            model_id = model_node.id
    if data_html:
        data_node = _node_for_html(str(data_html))
        if data_node:
            data_id = data_node.id

    if model_id is not None and data_id is not None:
        if int(model_id) == int(data_id):
            raise ValueError("Model and data sources must be different nodes.")
        return int(model_id), int(data_id)

    connected_nodes = [
        _node_for_html(c.sourceId)
        for c in conns
        if _node_for_html(c.sourceId) is not None
    ]

    model_node = None
    data_node = None
    for node in connected_nodes:
        if model_node is None and _is_model_source_node(node):
            model_node = node
        if data_node is None and _is_data_source_node(node):
            data_node = node

    if model_node is None and len(connected_nodes) == 1 and _is_model_source_node(connected_nodes[0]):
        model_node = connected_nodes[0]
    if data_node is None and len(connected_nodes) == 1 and _is_data_source_node(connected_nodes[0]):
        data_node = connected_nodes[0]

    if model_node is None and model_id is not None:
        model_node = NodeItem.objects.filter(id=int(model_id), workflow=predict_node.workflow).first()
    if data_node is None and data_id is not None:
        data_node = NodeItem.objects.filter(id=int(data_id), workflow=predict_node.workflow).first()

    return (
        model_node.id if model_node else (int(model_id) if model_id is not None else None),
        data_node.id if data_node else (int(data_id) if data_id is not None else None),
    )


def _find_train_context(node_item: NodeItem) -> Dict[str, Any]:
    fallback: Optional[Dict[str, Any]] = None
    nodes: List[NodeItem] = []
    if node_item.parent:
        nodes.append(node_item.parent)
    nodes.extend(node_item.get_ancestors())

    for node in nodes:
        if not _is_model_source_node(node):
            continue
        try:
            ctx = _model_context_from_node(node)
        except ValueError:
            continue
        if _node_original_id(node) == "train":
            return ctx
        if fallback is None:
            fallback = ctx
    return fallback or {}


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
    return 0.5, None


def _resolve_model_context(node_item: NodeItem, form_data: dict) -> Dict[str, Any]:
    model_node_id = _pick(
        form_data,
        "model_node_item_id",
        "modelNodeItemId",
        "train_node_item_id",
        "trainNodeItemId",
    )
    model_html = _pick(form_data, "model_source_html_id", "modelSourceHtmlId")

    if model_node_id is not None:
        model_node = NodeItem.objects.get(
            id=int(model_node_id),
            workflow_id=node_item.workflow_id,
        )
        return _model_context_from_node(model_node)

    if model_html:
        model_node = NodeItem.objects.filter(
            workflow=node_item.workflow,
            html_id=str(model_html),
        ).first()
        if model_node:
            return _model_context_from_node(model_node)

    upstream_model_id, _ = _resolve_upstream_node_ids(form_data, node_item)
    if upstream_model_id is not None:
        model_node = NodeItem.objects.get(
            id=upstream_model_id,
            workflow_id=node_item.workflow_id,
        )
        return _model_context_from_node(model_node)

    explicit_model = _pick(form_data, "model_file_id", "modelFileId")
    if explicit_model is not None:
        ctx = _find_train_context(node_item)
        train_config = _pick(form_data, "train_config", "trainConfig") or ctx.get("train_config", {})
        return {
            "model_file_id": int(explicit_model),
            "train_config": train_config,
            "source_node_id": ctx.get("source_node_id"),
        }

    ctx = _find_train_context(node_item)
    if not ctx:
        raise ValueError(
            "No trained model found. Connect Evaluation or Train."
        )
    return ctx


def _preprocessor_id_from_node_response(response: dict) -> Optional[int]:
    prep_id = _pick(response, "preprocessor_file_id", "preprocessorFileId")
    if prep_id is None:
        return None
    cfg = response.get("preprocess_config") or response.get("preprocessConfig") or {}
    status = cfg.get("status")
    if status is not None and status != "complete":
        return None
    return int(prep_id)


def _resolve_preprocessor_file_id(
    node_item: NodeItem,
    train_config: dict,
    model_source_id: Optional[int] = None,
) -> Optional[int]:
    candidates: List[Tuple[int, str]] = []

    if model_source_id is not None:
        try:
            model_node = NodeItem.objects.get(id=model_source_id)
            for node in [model_node, *model_node.get_ancestors()]:
                if _node_original_id(node) not in _PREPROCESS_ORIGINAL_IDS:
                    continue
                prep_id = _preprocessor_id_from_node_response(node.response_data or {})
                if prep_id is not None:
                    candidates.append((prep_id, f"Preprocess node {node.id}"))
        except NodeItem.DoesNotExist:
            pass

    for node in node_item.get_ancestors():
        if _node_original_id(node) not in _PREPROCESS_ORIGINAL_IDS:
            continue
        prep_id = _preprocessor_id_from_node_response(node.response_data or {})
        if prep_id is not None:
            candidates.append((prep_id, f"Preprocess node {node.id}"))

    pid = _pick(train_config, "preprocessor_file_id", "preprocessorFileId")
    if pid is not None:
        candidates.append((int(pid), "Train train_config"))

    seen: set = set()
    for prep_id, _source in candidates:
        if prep_id in seen:
            continue
        seen.add(prep_id)
        if Document.objects.filter(id=prep_id).exists():
            return prep_id
    return None


def _load_raw_inference_dataframe(
    node_item: NodeItem,
    form_data: dict,
) -> Tuple[pd.DataFrame, Optional[int]]:
    _, data_node_id = _resolve_upstream_node_ids(form_data, node_item)
    if data_node_id is not None:
        data_node = NodeItem.objects.get(id=data_node_id, workflow_id=node_item.workflow_id)
        response = data_node.response_data or {}
        parquet_file_id = _parquet_id_from_response(response)
        if parquet_file_id is None:
            raise ValueError(
                f"Data source node {data_node.id} has no parquet output. Run it first."
            )
        return _load_dataframe(parquet_file_id), data_node_id

    input_data = form_data.get("input_data")
    if isinstance(input_data, dict):
        parquet_file_id = _parquet_id_from_response(input_data)
        if parquet_file_id is not None:
            return _load_dataframe(parquet_file_id), None

    if node_item.parent and not _is_model_source_node(node_item.parent):
        parent_response = node_item.parent.response_data or {}
        parquet_file_id = _parquet_id_from_response(parent_response)
        if parquet_file_id is not None:
            return _load_dataframe(parquet_file_id), node_item.parent.id

    raise ValueError(
        "No inference data found. Connect a prepared data node and run it, "
        "or set data_node_item_id."
    )


def _transform_inference_with_preprocessor(raw_df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    feature_cols = [str(c) for c in (artifact.get("feature_columns") or [])]
    passthrough = artifact.get("passthrough_columns") or []
    output_names = artifact.get("output_feature_names") or []

    if not feature_cols:
        raise ValueError("Preprocessor artifact is missing feature_columns.")
    if not output_names:
        raise ValueError("Preprocessor artifact is missing output_feature_names.")

    missing = [c for c in feature_cols if c not in raw_df.columns]
    if missing:
        raise ValueError(f"Columns missing for preprocessing inference data: {missing}")

    X = raw_df[feature_cols].copy()
    transformed = artifact["pipeline"].transform(X)

    feature_selector = artifact.get("feature_selector")
    if feature_selector is not None:
        transformed = feature_selector.transform(transformed)

    out = pd.DataFrame(transformed, columns=output_names, index=raw_df.index)
    for col in passthrough:
        if col in raw_df.columns and col not in out.columns:
            out[col] = raw_df[col].values
    return out


def _prepare_inference_dataframe(
    node_item: NodeItem,
    form_data: dict,
    model_ctx: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[dict]]:
    raw_df, _data_source_id = _load_raw_inference_dataframe(node_item, form_data)
    train_config = model_ctx.get("train_config") or {}
    feature_names = [str(c) for c in (train_config.get("feature_names") or [])]

    missing_in_raw = [c for c in feature_names if c not in raw_df.columns]
    if not missing_in_raw:
        return raw_df, raw_df, None

    prep_id = _resolve_preprocessor_file_id(
        node_item,
        train_config,
        model_source_id=model_ctx.get("source_node_id"),
    )
    if prep_id is None:
        raise ValueError(f"Model feature columns missing in input data: {missing_in_raw}")

    artifact = _load_preprocessor_artifact(prep_id)
    prepared_df = _transform_inference_with_preprocessor(raw_df, artifact)
    return raw_df, prepared_df, artifact


def _predict_inference(
    booster: lgb.Booster,
    X: pd.DataFrame,
    task_type: str,
    *,
    classification_threshold: float = 0.5,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if task_type == "regression":
        return booster.predict(X), None

    prediction, proba = classification_predict(
        booster,
        X,
        classification_threshold=classification_threshold,
    )
    return prediction, proba


def _label_classes_from_artifact(artifact: Optional[dict]) -> List[str]:
    if not artifact:
        return []
    encoder = artifact.get("target_encoder")
    if encoder is None:
        return []
    classes = getattr(encoder, "classes_", None)
    if classes is None:
        return []
    return [str(c) for c in classes]


def _decode_class_predictions(
    prediction: np.ndarray,
    *,
    task_type: str,
    preprocessor_artifact: Optional[dict] = None,
) -> np.ndarray:
    if task_type != "classification":
        return prediction

    encoder = (preprocessor_artifact or {}).get("target_encoder")
    label_classes = _label_classes_from_artifact(preprocessor_artifact)

    pred_idx = np.asarray(prediction)
    if pred_idx.dtype.kind == "f":
        pred_idx = np.rint(pred_idx).astype(int)
    else:
        pred_idx = pred_idx.astype(int)

    if encoder is not None:
        try:
            return encoder.inverse_transform(pred_idx)
        except (ValueError, IndexError):
            pass

    if label_classes:
        return np.array([
            label_classes[i] if 0 <= i < len(label_classes) else str(i)
            for i in pred_idx
        ])

    return pred_idx


def _prediction_output_column(target_column: Optional[str]) -> str:
    name = str(target_column or "").strip()
    return name or "prediction"


def _append_prediction_columns(
    raw_df: pd.DataFrame,
    prediction: np.ndarray,
    proba: Optional[np.ndarray],
    *,
    decoded_prediction: Optional[np.ndarray] = None,
    target_column: Optional[str] = None,
) -> pd.DataFrame:
    """Append prediction columns to the original input frame, preserving column order."""
    out = raw_df.copy()
    display_pred = decoded_prediction if decoded_prediction is not None else prediction
    out[_prediction_output_column(target_column)] = display_pred

    if proba is None:
        return out

    rounded = _round_probabilities(proba)
    n_cols = rounded.shape[1]
    for i in range(n_cols):
        out[f"probability_class_{i}"] = rounded[:, i]
    return out


def _prediction_stats(
    prediction: np.ndarray,
    task_type: str,
    *,
    decoded_prediction: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    display = decoded_prediction if decoded_prediction is not None else prediction
    if task_type == "regression":
        pred = pd.to_numeric(pd.Series(display), errors="coerce")
        return {
            "task_type": "regression",
            "count": int(pred.notna().sum()),
            "min": _json_safe(float(pred.min())) if pred.notna().any() else None,
            "max": _json_safe(float(pred.max())) if pred.notna().any() else None,
            "mean": _json_safe(float(pred.mean())) if pred.notna().any() else None,
        }

    series = pd.Series(display)
    counts = series.value_counts(dropna=False)
    return {
        "task_type": "classification",
        "count": int(len(series)),
        "class_distribution": {
            str(k): int(v) for k, v in counts.items()
        },
    }


def execute_predict(
    prepared_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    form_data: dict,
    model_ctx: Dict[str, Any],
    *,
    node_item: Optional[NodeItem] = None,
    preprocessor_artifact: Optional[dict] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    train_config = model_ctx["train_config"]
    task_type = _normalize_task_type(train_config.get("task_type"))
    if not task_type:
        raise ValueError('train_config.task_type must be "classification" or "regression".')

    feature_names = [str(c) for c in (train_config.get("feature_names") or [])]
    if not feature_names:
        raise ValueError("train_config.feature_names is required. Run Train on preprocessed data first.")
    missing = [c for c in feature_names if c not in prepared_df.columns]
    if missing:
        raise ValueError(f"Model feature columns missing in input data: {missing}")
    X = prepared_df[feature_names].copy()

    booster = _load_booster(model_ctx["model_file_id"])

    classification_threshold = 0.5
    if task_type == "classification" and node_item is not None:
        classification_threshold, _ = _resolve_classification_threshold(node_item, form_data)

    prediction, proba = _predict_inference(
        booster,
        X,
        task_type,
        classification_threshold=classification_threshold,
    )

    target_column = train_config.get("target_column")
    decoded_prediction = _decode_class_predictions(
        prediction,
        task_type=task_type,
        preprocessor_artifact=preprocessor_artifact,
    )
    scored_df = _append_prediction_columns(
        raw_df,
        prediction,
        proba,
        decoded_prediction=decoded_prediction,
        target_column=target_column,
    )
    stats = _prediction_stats(
        prediction,
        task_type,
        decoded_prediction=decoded_prediction,
    )

    label_classes = _label_classes_from_artifact(preprocessor_artifact)
    prediction_column = _prediction_output_column(target_column)
    predict_config = {
        "task_type": task_type,
        "target_column": target_column,
        "prediction_column": prediction_column,
        "model_file_id": model_ctx["model_file_id"],
        "feature_names": list(X.columns),
        "n_rows_scored": len(scored_df),
        "status": "complete",
        "library": "lightgbm",
        "sklearn_version": sklearn.__version__,
    }
    if label_classes:
        predict_config["label_classes"] = label_classes
    if task_type == "classification":
        predict_config["classification_threshold"] = _json_safe(classification_threshold)
    if model_ctx.get("source_node_id"):
        predict_config["model_node_item_id"] = model_ctx["source_node_id"]

    return scored_df, {"predict_config": predict_config, "stats": stats}


def _predict_config_from_form(
    form_data: dict,
    node_item: NodeItem,
    *,
    status: str = "pending",
    train_ctx: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ctx = train_ctx if train_ctx is not None else _find_train_context(node_item)
    train_config = ctx.get("train_config", {})
    model_id, data_id = _resolve_upstream_node_ids(form_data, node_item)
    return {
        "task_type": _normalize_task_type(train_config.get("task_type")),
        "model_file_id": ctx.get("model_file_id") or _pick(form_data, "model_file_id", "modelFileId"),
        "model_node_item_id": model_id or _pick(
            form_data, "model_node_item_id", "modelNodeItemId", "train_node_item_id", "trainNodeItemId",
        ),
        "data_node_item_id": data_id or _pick(form_data, "data_node_item_id", "dataNodeItemId"),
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
    train_ctx: Optional[Dict[str, Any]] = None,
) -> dict:
    preview_max_rows = resolve_preview_max_rows(form_data)
    # Always embed the max preview row count; the frontend slices to 5/10 locally.
    plotly_figure = dataframe_to_plotly_table(df, max_rows=max(VALID_PREVIEW_MAX_ROWS))

    predict_config = _predict_config_from_form(
        form_data, node_item, status=status, train_ctx=train_ctx,
    )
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
        "max_rows": max(VALID_PREVIEW_MAX_ROWS),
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
        "status": "unavailable",
    }
    return {
        "message": message,
        "predict_config": predict_config,
        "predictConfig": predict_config,
        "stats": {"rows": 0, "columns": 0, "column_names": []},
    }


def init_predict_from_parent(node_item: NodeItem) -> dict:
    """On connection: placeholder until model + data sources are ready."""
    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    incoming = Connection.objects.filter(
        workflow=node_item.workflow,
        targetId=node_item.html_id,
    ).count()

    if incoming == 0:
        return _empty_response(
            "Connect Evaluation (model) and a prepared data node "
            "(Read CSV/JSON/Excel, Get API, Cleaning, etc.)."
        )
    if incoming == 1:
        return _empty_response(
            "Connect the second input — Evaluation and a prepared data node — "
            "then run both upstream nodes."
        )

    try:
        model_ctx = _resolve_model_context(node_item, form_data)
    except ValueError as e:
        return _empty_response(str(e))

    try:
        raw_df, prepared_df, _ = _prepare_inference_dataframe(node_item, form_data, model_ctx)
    except ValueError as e:
        return _empty_response(str(e))

    out_doc = _persist_parquet(node_item, raw_df)
    return _build_response_data(
        raw_df,
        form_data,
        node_item,
        out_doc,
        status="not_executed",
        message="Predictions not generated yet. Run the node to score rows.",
        train_ctx=model_ctx,
    )


def _resolve_preprocessor_artifact(
    node_item: NodeItem,
    train_config: dict,
    model_source_id: Optional[int] = None,
) -> Optional[dict]:
    prep_id = _resolve_preprocessor_file_id(node_item, train_config, model_source_id)
    if prep_id is None:
        return None
    return _load_preprocessor_artifact(prep_id)


def run_refresh_predict_preview(form_data: dict) -> dict:
    """Rebuild plotly table preview from saved prediction parquet (no re-score)."""
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    response = node_item.response_data or {}
    parquet_file_id = _parquet_id_from_response(response)
    if parquet_file_id is None:
        raise ValueError("No prediction output to preview. Run Apply prediction first.")

    predict_config = response.get("predict_config") or response.get("predictConfig") or {}
    if predict_config.get("status") != "complete":
        raise ValueError("Predictions are not ready yet. Run Apply prediction first.")

    df = _load_dataframe(int(parquet_file_id))
    out_doc = Document.objects.get(id=int(parquet_file_id))

    extra = {
        "predict_config": predict_config,
        "stats": response.get("stats") or {},
    }
    train_ctx = _find_train_context(node_item)

    return _build_response_data(
        df,
        form_data,
        node_item,
        out_doc,
        extra=extra,
        status="complete",
        train_ctx=train_ctx or None,
    )


def run_predict(form_data: dict) -> dict:
    """Load inference data → optional preprocess → predict → persist scored parquet."""
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    model_ctx = _resolve_model_context(node_item, form_data)
    train_config = model_ctx.get("train_config") or {}

    if train_config.get("status") not in (None, "complete"):
        raw_df, prepared_df, _ = _prepare_inference_dataframe(node_item, form_data, model_ctx)
        out_doc = _persist_parquet(node_item, raw_df)
        return _build_response_data(
            raw_df,
            form_data,
            node_item,
            out_doc,
            status="not_executed",
            message="Upstream model is not trained yet. Run the model source node first.",
        )

    raw_df, prepared_df, preprocessor_artifact = _prepare_inference_dataframe(
        node_item, form_data, model_ctx,
    )
    if preprocessor_artifact is None:
        preprocessor_artifact = _resolve_preprocessor_artifact(
            node_item,
            train_config,
            model_source_id=model_ctx.get("source_node_id"),
        )

    scored_df, extra = execute_predict(
        prepared_df,
        raw_df,
        form_data,
        model_ctx,
        node_item=node_item,
        preprocessor_artifact=preprocessor_artifact,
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
    action = str(_pick(form_data, "action", default="predict") or "predict").strip().lower()
    try:
        if action in ("refresh_preview", "refresh_table_preview"):
            return run_refresh_predict_preview(form_data)
        return run_predict(form_data)
    except Document.DoesNotExist:
        raise ValueError("Model or input parquet document does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except ValueError as e:
        return _empty_response(str(e))
    except Exception as e:
        raise RuntimeError(f"An error occurred: {e}") from e
