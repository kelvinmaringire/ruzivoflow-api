"""
Save Model node (targetAnchor) — export preprocessor + LightGBM model + metadata.

Bundles the fitted sklearn preprocessor, LightGBM booster (.txt), and deployment
metadata into one joblib pipeline artifact for download or cross-workflow load.

formData:
  - node_item_id, train_node_item_id (optional), export_name
  - model_file_id, preprocessor_file_id (optional overrides)

response_data:
  - pipeline_file_id / pipeline_file_url — downloadable joblib bundle
  - pipeline_metadata / pipelineMetadata — JSON metadata summary
  - model_file_id, preprocessor_file_id — pass-through source artifact ids
"""
from __future__ import annotations

import io
from typing import Any, Dict, Optional, Tuple

import joblib
from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.machine_learning.ml_pipeline_bundle import (
    BUNDLE_FORMAT,
    build_pipeline_bundle,
    pipeline_metadata_dict,
)

_PIPELINE_SUFFIX = "_pipeline"


def _pick(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _get_models_collection() -> Collection:
    collection = Collection.objects.filter(name="Models").first()
    if collection is not None:
        return collection
    root = Collection.get_first_root_node()
    if root is None:
        raise RuntimeError("Wagtail has no root collection.")
    try:
        return root.add_child(name="Models")
    except Exception:
        fallback = Collection.objects.filter(name="Parquet").first()
        if fallback is not None:
            return fallback
        raise RuntimeError("Could not resolve a Wagtail collection for pipeline artifacts.")


def _pipeline_document_title(node_item: NodeItem) -> str:
    return f"{node_item.html_id}{_PIPELINE_SUFFIX}"


def _persist_pipeline_bundle(node_item: NodeItem, bundle: dict) -> Document:
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    buffer.seek(0)

    collection = _get_models_collection()
    title = _pipeline_document_title(node_item)
    filename = f"{title}.joblib"
    existing = Document.objects.filter(title=title).first()
    content = ContentFile(buffer.read(), name=filename)

    if existing:
        existing.collection = collection
        existing.file.save(filename, content, save=True)
        existing.save(update_fields=["collection"])
        return existing

    return Document.objects.create(title=title, file=content, collection=collection)


def delete_save_model_artifacts(node_item: NodeItem) -> None:
    Document.objects.filter(title=_pipeline_document_title(node_item)).delete()


def _load_model_text(model_file_id: int) -> str:
    doc = Document.objects.get(id=model_file_id)
    with doc.file.open(mode="rb") as f:
        return f.read().decode("utf-8")


def _load_preprocessor_artifact(preprocessor_file_id: int) -> dict:
    doc = Document.objects.get(id=preprocessor_file_id)
    with doc.file.open(mode="rb") as f:
        artifact = joblib.load(f)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError("Invalid preprocessor artifact.")
    return artifact


def _node_response(node_item_id: int, workflow_id: int) -> dict:
    node = NodeItem.objects.get(id=node_item_id)
    if node.workflow_id != workflow_id:
        raise ValueError(f"NodeItem {node_item_id} is not in the same workflow.")
    return node.response_data or {}


def _find_train_context(node_item: NodeItem) -> Dict[str, Any]:
    fallback: Optional[Dict[str, Any]] = None
    nodes = []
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
            "preprocessor_file_id": (
                train_config.get("preprocessor_file_id")
                or train_config.get("preprocessorFileId")
            ),
            "source_node_id": node.id,
            "preprocess_config": response.get("preprocess_config")
            or response.get("preprocessConfig"),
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


def _find_threshold_metadata(node_item: NodeItem) -> Tuple[Optional[float], Optional[str]]:
    for node in node_item.get_ancestors():
        if node.original_id != "threshold_tuner":
            continue
        response = node.response_data or {}
        cfg = response.get("threshold_config") or response.get("thresholdConfig") or {}
        if cfg.get("status") != "complete":
            continue
        threshold = cfg.get("optimal_threshold") or response.get("optimal_threshold")
        if threshold is None:
            result = response.get("threshold_result") or response.get("thresholdResult") or {}
            threshold = result.get("optimal_threshold")
        if threshold is not None:
            return float(threshold), cfg.get("objective")
    return None, None


def _resolve_export_context(node_item: NodeItem, form_data: dict) -> Dict[str, Any]:
    train_node_id = _pick(
        form_data, "train_node_item_id", "trainNodeItemId", "model_node_item_id", "modelNodeItemId",
    )
    if train_node_id is not None:
        response = _node_response(int(train_node_id), node_item.workflow_id)
        train_config = response.get("train_config") or response.get("trainConfig") or {}
        model_file_id = response.get("model_file_id") or _pick(form_data, "model_file_id", "modelFileId")
        if model_file_id is None:
            raise ValueError("Selected train node has no saved model.")
        return {
            "model_file_id": int(model_file_id),
            "train_config": train_config,
            "preprocessor_file_id": (
                _pick(form_data, "preprocessor_file_id", "preprocessorFileId")
                or train_config.get("preprocessor_file_id")
                or response.get("preprocessor_file_id")
            ),
            "preprocess_config": response.get("preprocess_config") or response.get("preprocessConfig"),
            "source_node_id": int(train_node_id),
        }

    ctx = _find_train_context(node_item)
    if not ctx:
        raise ValueError(
            "No trained model found. Connect a Train node or set train_node_item_id."
        )

    if ctx.get("preprocessor_file_id") is None:
        ctx["preprocessor_file_id"] = _pick(form_data, "preprocessor_file_id", "preprocessorFileId")
    if ctx.get("preprocessor_file_id") is None:
        ctx["preprocessor_file_id"] = _find_preprocessor_file_id(node_item)
    return ctx


def execute_save_model(
    node_item: NodeItem,
    form_data: dict,
    export_ctx: Dict[str, Any],
) -> Tuple[dict, Document]:
    model_text = _load_model_text(export_ctx["model_file_id"])
    train_config = export_ctx["train_config"]

    preprocessor_artifact = None
    preprocess_config = export_ctx.get("preprocess_config")
    prep_id = export_ctx.get("preprocessor_file_id")
    if prep_id is not None:
        preprocessor_artifact = _load_preprocessor_artifact(int(prep_id))
        if not preprocess_config and isinstance(preprocessor_artifact.get("config"), dict):
            preprocess_config = preprocessor_artifact["config"]

    export_name = _pick(form_data, "export_name", "exportName", "pipeline_name", "pipelineName")
    classification_threshold, threshold_objective = _find_threshold_metadata(node_item)
    explicit_threshold = _pick(
        form_data,
        "classification_threshold",
        "classificationThreshold",
        "optimal_threshold",
        "optimalThreshold",
    )
    if explicit_threshold is not None:
        classification_threshold = float(explicit_threshold)

    bundle = build_pipeline_bundle(
        model_text=model_text,
        train_config=train_config,
        preprocessor_artifact=preprocessor_artifact,
        preprocess_config=preprocess_config,
        source_workflow_id=node_item.workflow_id,
        source_node_id=export_ctx.get("source_node_id"),
        export_name=str(export_name).strip() if export_name else None,
        classification_threshold=classification_threshold,
        threshold_objective=threshold_objective,
    )
    pipeline_doc = _persist_pipeline_bundle(node_item, bundle)
    return bundle, pipeline_doc


def _build_response_data(
    node_item: NodeItem,
    form_data: dict,
    *,
    pipeline_doc: Optional[Document] = None,
    bundle: Optional[dict] = None,
    export_ctx: Optional[dict] = None,
    status: str = "pending",
    message: Optional[str] = None,
) -> dict:
    metadata = pipeline_metadata_dict(bundle) if bundle else {
        "bundle_format": BUNDLE_FORMAT,
        "status": status,
    }
    metadata["status"] = status

    result: Dict[str, Any] = {
        "pipeline_metadata": _json_safe(metadata),
        "pipelineMetadata": _json_safe(metadata),
    }
    if message:
        result["message"] = message

    if export_ctx:
        if export_ctx.get("model_file_id"):
            result["model_file_id"] = export_ctx["model_file_id"]
        if export_ctx.get("preprocessor_file_id"):
            result["preprocessor_file_id"] = export_ctx["preprocessor_file_id"]

    if pipeline_doc is not None:
        result["pipeline_file_id"] = pipeline_doc.id
        result["pipeline_file_url"] = pipeline_doc.file.url
        result["pipeline_file_title"] = pipeline_doc.title
        result["file_id"] = pipeline_doc.id
        result["file_url"] = pipeline_doc.file.url

    return result


def _empty_response(message: str) -> dict:
    metadata = {"bundle_format": BUNDLE_FORMAT, "status": "unavailable"}
    return {
        "message": message,
        "pipeline_metadata": metadata,
        "pipelineMetadata": metadata,
    }


def init_save_model_from_parent(node_item: NodeItem) -> dict:
    """On connection (targetAnchor): preview upstream train metadata."""
    if not node_item.parent:
        return _empty_response("No parent connected. Connect a Train node.")

    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    ctx = _find_train_context(node_item)
    if not ctx:
        return _build_response_data(
            node_item,
            form_data,
            export_ctx=ctx,
            status="not_executed",
            message="Upstream model not ready. Run Train (and Preprocess) first.",
        )

    train_config = ctx.get("train_config") or {}
    preview_bundle = build_pipeline_bundle(
        model_text="",
        train_config=train_config,
        preprocessor_artifact=None,
        source_workflow_id=node_item.workflow_id,
        source_node_id=ctx.get("source_node_id"),
    )
    return _build_response_data(
        node_item,
        form_data,
        export_ctx=ctx,
        bundle=preview_bundle,
        status="not_executed",
        message="Pipeline not exported yet. Run the node to create a downloadable bundle.",
    )


def run_save_model(form_data: dict) -> dict:
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    export_ctx = _resolve_export_context(node_item, form_data)
    train_config = export_ctx.get("train_config") or {}
    if train_config.get("status") not in (None, "complete"):
        return _build_response_data(
            node_item,
            form_data,
            export_ctx=export_ctx,
            status="not_executed",
            message="Upstream model is not trained yet. Run the Train node first.",
        )

    bundle, pipeline_doc = execute_save_model(node_item, form_data, export_ctx)
    return _build_response_data(
        node_item,
        form_data,
        pipeline_doc=pipeline_doc,
        bundle=bundle,
        export_ctx=export_ctx,
        status="complete",
    )


def save_model(form_data: dict) -> dict:
    """Dispatcher entry (original_id: save_model)."""
    try:
        return run_save_model(form_data)
    except Document.DoesNotExist:
        raise ValueError("Model or preprocessor document does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
