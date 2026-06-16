"""
Shared ML pipeline bundle format for save_model / load_model nodes.

Single joblib artifact containing LightGBM booster text, sklearn preprocessor,
and deployment metadata for use outside Ruzivoflow or across workflows.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import lightgbm as lgb
import sklearn

BUNDLE_VERSION = 1
BUNDLE_FORMAT = "ruzivoflow_ml_pipeline"


def _label_classes(preprocessor_artifact: Optional[dict]) -> List[str]:
    if not preprocessor_artifact:
        return []
    encoder = preprocessor_artifact.get("target_encoder")
    if encoder is None:
        return []
    classes = getattr(encoder, "classes_", None)
    if classes is None:
        return []
    return [str(c) for c in classes]


def build_pipeline_bundle(
    *,
    model_text: str,
    train_config: dict,
    preprocessor_artifact: Optional[dict] = None,
    preprocess_config: Optional[dict] = None,
    source_workflow_id: Optional[int] = None,
    source_node_id: Optional[int] = None,
    export_name: Optional[str] = None,
    classification_threshold: Optional[float] = None,
    threshold_objective: Optional[str] = None,
) -> dict:
    """Assemble a deployment-ready pipeline bundle dict for joblib serialization."""
    feature_names = list(train_config.get("feature_names") or [])
    raw_features = []
    if preprocessor_artifact:
        raw_features = list(preprocessor_artifact.get("feature_columns") or [])

    metadata = {
        "task_type": train_config.get("task_type"),
        "target_column": train_config.get("target_column"),
        "feature_names": feature_names,
        "raw_feature_columns": raw_features,
        "label_classes": _label_classes(preprocessor_artifact),
        "train_config": dict(train_config),
        "preprocess_config": dict(preprocess_config or {}),
        "hyperparameters": train_config.get("hyperparameters"),
        "lightgbm_version": train_config.get("lightgbm_version") or lgb.__version__,
        "sklearn_version": sklearn.__version__,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "source_workflow_id": source_workflow_id,
        "source_train_node_id": source_node_id,
        "export_name": export_name,
    }
    if classification_threshold is not None:
        metadata["classification_threshold"] = classification_threshold
    if threshold_objective is not None:
        metadata["threshold_objective"] = threshold_objective

    return {
        "version": BUNDLE_VERSION,
        "format": BUNDLE_FORMAT,
        "model_library": train_config.get("library", "lightgbm"),
        "model_format": train_config.get("model_format", "txt"),
        "model_text": model_text,
        "preprocessor": preprocessor_artifact,
        "metadata": metadata,
    }


def pipeline_metadata_dict(bundle: dict) -> Dict[str, Any]:
    """JSON-safe metadata summary for response_data (no heavy objects)."""
    meta = dict(bundle.get("metadata") or {})
    summary = {
        "bundle_version": bundle.get("version"),
        "bundle_format": bundle.get("format"),
        "task_type": meta.get("task_type"),
        "target_column": meta.get("target_column"),
        "feature_names": meta.get("feature_names") or [],
        "raw_feature_columns": meta.get("raw_feature_columns") or [],
        "label_classes": meta.get("label_classes") or [],
        "model_library": bundle.get("model_library"),
        "model_format": bundle.get("model_format"),
        "lightgbm_version": meta.get("lightgbm_version"),
        "sklearn_version": meta.get("sklearn_version"),
        "exported_at": meta.get("exported_at"),
        "export_name": meta.get("export_name"),
        "source_workflow_id": meta.get("source_workflow_id"),
        "source_train_node_id": meta.get("source_train_node_id"),
        "has_preprocessor": bundle.get("preprocessor") is not None,
    }
    if meta.get("classification_threshold") is not None:
        summary["classification_threshold"] = meta.get("classification_threshold")
    if meta.get("threshold_objective") is not None:
        summary["threshold_objective"] = meta.get("threshold_objective")
    return summary


def train_config_from_bundle(bundle: dict) -> Dict[str, Any]:
    """Shape compatible with Train node response for downstream predict/evaluate."""
    meta = bundle.get("metadata") or {}
    train_config = dict(meta.get("train_config") or {})
    train_config.setdefault("task_type", meta.get("task_type"))
    train_config.setdefault("target_column", meta.get("target_column"))
    train_config.setdefault("feature_names", meta.get("feature_names") or [])
    train_config["status"] = "complete"
    train_config["library"] = bundle.get("model_library", "lightgbm")
    train_config["model_format"] = bundle.get("model_format", "txt")
    train_config["loaded_from_bundle"] = True
    return train_config
