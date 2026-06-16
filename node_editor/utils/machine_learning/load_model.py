"""
Load Model node (sourceAnchor) — import a saved ML pipeline bundle for reuse.

Loads a joblib pipeline bundle (from save_model or external upload) and restores
model + preprocessor Wagtail documents so downstream nodes (predict, evaluate)
can use model_file_id / preprocessor_file_id like a Train node.

formData:
  - node_item_id, pipeline_file_id (required unless already in response_data)

response_data:
  - pipeline_file_id — source bundle
  - model_file_id, preprocessor_file_id — restored artifacts
  - train_config / trainConfig — downstream-compatible config
  - pipeline_metadata / pipelineMetadata
"""
from __future__ import annotations

import io
from typing import Any, Dict, Optional

import joblib
from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.machine_learning.ml_pipeline_bundle import (
    BUNDLE_FORMAT,
    pipeline_metadata_dict,
    train_config_from_bundle,
)
from node_editor.utils.machine_learning.save_model import _get_models_collection

_MODEL_SUFFIX = "_model"
_PREPROCESSOR_SUFFIX = "_preprocessor"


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


def _model_document_title(node_item: NodeItem) -> str:
    return f"{node_item.html_id}{_MODEL_SUFFIX}"


def _preprocessor_document_title(node_item: NodeItem) -> str:
    return f"{node_item.html_id}{_PREPROCESSOR_SUFFIX}"


def _persist_model_text(node_item: NodeItem, model_text: str) -> Document:
    collection = _get_models_collection()
    title = _model_document_title(node_item)
    filename = f"{title}.txt"
    content = ContentFile(model_text.encode("utf-8"), name=filename)
    existing = Document.objects.filter(title=title).first()
    if existing:
        existing.collection = collection
        existing.file.save(filename, content, save=True)
        existing.save(update_fields=["collection"])
        return existing
    return Document.objects.create(title=title, file=content, collection=collection)


def _persist_preprocessor(node_item: NodeItem, artifact: dict) -> Document:
    buffer = io.BytesIO()
    joblib.dump(artifact, buffer)
    buffer.seek(0)
    collection = _get_models_collection()
    title = _preprocessor_document_title(node_item)
    filename = f"{title}.joblib"
    content = ContentFile(buffer.read(), name=filename)
    existing = Document.objects.filter(title=title).first()
    if existing:
        existing.collection = collection
        existing.file.save(filename, content, save=True)
        existing.save(update_fields=["collection"])
        return existing
    return Document.objects.create(title=title, file=content, collection=collection)


def delete_load_model_artifacts(node_item: NodeItem) -> None:
    Document.objects.filter(title=_model_document_title(node_item)).delete()
    Document.objects.filter(title=_preprocessor_document_title(node_item)).delete()


def load_pipeline_bundle(pipeline_file_id: int) -> dict:
    doc = Document.objects.get(id=pipeline_file_id)
    with doc.file.open(mode="rb") as f:
        bundle = joblib.load(f)
    if not isinstance(bundle, dict) or bundle.get("format") != BUNDLE_FORMAT:
        raise ValueError(
            f"Invalid pipeline bundle. Expected format {BUNDLE_FORMAT!r}."
        )
    if not bundle.get("model_text"):
        raise ValueError("Pipeline bundle is missing model_text.")
    return bundle


def _resolve_pipeline_file_id(node_item: NodeItem, form_data: dict) -> int:
    explicit = _pick(form_data, "pipeline_file_id", "pipelineFileId", "file_id", "fileId")
    if explicit is not None:
        return int(explicit)

    response = node_item.response_data or {}
    pid = response.get("pipeline_file_id") or response.get("file_id")
    if pid is not None:
        return int(pid)

    raise ValueError(
        "pipeline_file_id is required. Select a saved pipeline bundle or run Save Model first."
    )


def execute_load_model(node_item: NodeItem, bundle: dict) -> Dict[str, Any]:
    model_doc = _persist_model_text(node_item, bundle["model_text"])

    preprocessor_doc = None
    preprocessor = bundle.get("preprocessor")
    if preprocessor is not None:
        preprocessor_doc = _persist_preprocessor(node_item, preprocessor)

    train_config = train_config_from_bundle(bundle)
    if preprocessor_doc is not None:
        train_config["preprocessor_file_id"] = preprocessor_doc.id

    metadata = pipeline_metadata_dict(bundle)
    metadata["status"] = "complete"

    return {
        "model_doc": model_doc,
        "preprocessor_doc": preprocessor_doc,
        "train_config": train_config,
        "metadata": metadata,
    }


def _build_response_data(
    *,
    pipeline_file_id: Optional[int] = None,
    pipeline_doc: Optional[Document] = None,
    model_doc: Optional[Document] = None,
    preprocessor_doc: Optional[Document] = None,
    train_config: Optional[dict] = None,
    metadata: Optional[dict] = None,
    status: str = "pending",
    message: Optional[str] = None,
) -> dict:
    result: Dict[str, Any] = {}

    if message:
        result["message"] = message

    if pipeline_file_id is not None:
        result["pipeline_file_id"] = pipeline_file_id
    if pipeline_doc is not None:
        result["pipeline_file_id"] = pipeline_doc.id
        result["pipeline_file_url"] = pipeline_doc.file.url
        result["pipeline_file_title"] = pipeline_doc.title
        result["file_id"] = pipeline_doc.id
        result["file_url"] = pipeline_doc.file.url

    if model_doc is not None:
        result["model_file_id"] = model_doc.id
        result["model_file_url"] = model_doc.file.url
        result["model_file_title"] = model_doc.title

    if preprocessor_doc is not None:
        result["preprocessor_file_id"] = preprocessor_doc.id
        result["preprocessor_file_url"] = preprocessor_doc.file.url
        result["preprocessor_file_title"] = preprocessor_doc.title

    meta = dict(metadata or {"bundle_format": BUNDLE_FORMAT, "status": status})
    meta["status"] = status
    result["pipeline_metadata"] = _json_safe(meta)
    result["pipelineMetadata"] = result["pipeline_metadata"]

    if train_config:
        result["train_config"] = _json_safe(train_config)
        result["trainConfig"] = result["train_config"]
        if train_config.get("task_type"):
            result["task_type"] = train_config["task_type"]
        if train_config.get("feature_names"):
            result["feature_names"] = train_config["feature_names"]

    return result


def init_load_model(node_item: NodeItem) -> dict:
    """Source anchor init — metadata preview when pipeline_file_id is already set."""
    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    try:
        pipeline_file_id = _resolve_pipeline_file_id(node_item, form_data)
    except ValueError as e:
        return _build_response_data(
            status="not_executed",
            message=str(e),
        )

    try:
        bundle = load_pipeline_bundle(pipeline_file_id)
        metadata = pipeline_metadata_dict(bundle)
        pipeline_doc = Document.objects.get(id=pipeline_file_id)
    except (Document.DoesNotExist, ValueError) as e:
        return _build_response_data(
            status="unavailable",
            message=str(e),
        )

    return _build_response_data(
        pipeline_doc=pipeline_doc,
        metadata=metadata,
        status="not_executed",
        message="Pipeline bundle selected. Run the node to restore model and preprocessor.",
    )


def run_load_model(form_data: dict) -> dict:
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    pipeline_file_id = _resolve_pipeline_file_id(node_item, form_data)
    pipeline_doc = Document.objects.get(id=pipeline_file_id)
    bundle = load_pipeline_bundle(pipeline_file_id)

    loaded = execute_load_model(node_item, bundle)
    return _build_response_data(
        pipeline_doc=pipeline_doc,
        model_doc=loaded["model_doc"],
        preprocessor_doc=loaded["preprocessor_doc"],
        train_config=loaded["train_config"],
        metadata=loaded["metadata"],
        status="complete",
    )


def load_model(form_data: dict) -> dict:
    """Dispatcher entry (original_id: load_model)."""
    try:
        return run_load_model(form_data)
    except Document.DoesNotExist:
        raise ValueError("Pipeline bundle document does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
