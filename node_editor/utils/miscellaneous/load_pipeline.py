"""
Load Pipeline node — import .rfw/.json/.ipynb/.py/.zip and reconstruct graph + parameters.

Accepts a Wagtail document upload and parses Ruzivoflow pipeline exports produced by
save_pipeline (or compatible JSON). Returns graph, parameters, and workflow metadata for
the editor. Optionally materializes nodes and connections into the target workflow.
"""
from __future__ import annotations

import io
import json
import re
import uuid
import zipfile
from typing import Any, Dict, List, Optional, Tuple

from django.db import transaction
from wagtail.documents.models import Document

from node_editor.models import Connection, Node, NodeItem, Workflow

RFW_FORMAT = "rfw"
_PIPELINE_SPEC_PATH_RE = re.compile(
    r"""PIPELINE_SPEC_PATH\s*=\s*Path\(__file__\)\.with_name\(['"]([^'"]+)['"]\)"""
)
_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\"format\"\s*:\s*\"rfw\"[^{}]*\}", re.DOTALL)


def _pick(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _truthy(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if value is True:
        return True
    if value is False:
        return False
    if isinstance(value, (int, float)):
        return value == 1
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return str(value)


def _decode_bytes(content: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def _looks_like_pipeline_spec(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    if data.get("format") == RFW_FORMAT:
        return True
    graph = data.get("graph")
    if isinstance(graph, dict) and isinstance(graph.get("nodes"), list):
        return True
    if isinstance(data.get("parameters"), dict) and isinstance(data.get("graph"), dict):
        return True
    return False


def _normalize_graph(graph: Any) -> Dict[str, Any]:
    if not isinstance(graph, dict):
        return {"nodes": [], "edges": []}
    nodes = graph.get("nodes")
    edges = graph.get("edges")
    normalized_nodes: List[Dict[str, Any]] = []
    if isinstance(nodes, list):
        for node in nodes:
            if not isinstance(node, dict):
                continue
            node_id = _pick(node, "id", "html_id", "htmlId")
            node_type = _pick(node, "type", "original_id", "originalId", "node_type", "nodeType")
            if not node_id or not node_type:
                continue
            position = node.get("position") if isinstance(node.get("position"), dict) else {}
            x = _pick(position, "x", "left", default=0)
            y = _pick(position, "y", "top", default=0)
            try:
                x = float(x)
            except Exception:
                x = 0.0
            try:
                y = float(y)
            except Exception:
                y = 0.0
            normalized_nodes.append({
                "id": str(node_id),
                "type": str(node_type),
                "name": str(_pick(node, "name", default=node_type)),
                "position": {"x": x, "y": y},
                "node_id": node.get("node_id"),
                "node_type": node.get("node_type") or node.get("type"),
            })
    normalized_edges: List[Dict[str, Any]] = []
    if isinstance(edges, list):
        for edge in edges:
            if not isinstance(edge, dict):
                continue
            source = _pick(edge, "source", "sourceId", "source_id")
            target = _pick(edge, "target", "targetId", "target_id")
            if source and target:
                normalized_edges.append({"source": str(source), "target": str(target)})
    return {"nodes": normalized_nodes, "edges": normalized_edges}


def _execution_order_from_graph(graph: Dict[str, Any], explicit: Any) -> List[str]:
    if isinstance(explicit, list) and explicit:
        return [str(nid) for nid in explicit]
    node_ids = [n["id"] for n in graph.get("nodes", [])]
    indegree = {nid: 0 for nid in node_ids}
    outgoing: Dict[str, List[str]] = {nid: [] for nid in node_ids}
    for edge in graph.get("edges", []):
        source = edge.get("source")
        target = edge.get("target")
        if source in indegree and target in indegree:
            outgoing[source].append(target)
            indegree[target] += 1
    queue = [nid for nid, deg in indegree.items() if deg == 0]
    ordered: List[str] = []
    while queue:
        current = queue.pop(0)
        ordered.append(current)
        for nxt in outgoing.get(current, []):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    if len(ordered) == len(node_ids):
        return ordered
    return node_ids


def normalize_pipeline_spec(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize heterogeneous pipeline payloads into a single RFW-shaped spec."""
    graph = _normalize_graph(raw.get("graph") or raw.get("workflow_graph") or {})
    parameters = raw.get("parameters") if isinstance(raw.get("parameters"), dict) else {}
    workflow_json = raw.get("workflow_json") if isinstance(raw.get("workflow_json"), dict) else {}
    execution_order = _execution_order_from_graph(graph, raw.get("execution_order"))

    dependencies = raw.get("dependencies")
    if not isinstance(dependencies, dict):
        dependencies = {"requirements": []}
    requirements = dependencies.get("requirements")
    if not isinstance(requirements, list):
        requirements = []

    metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    imports = raw.get("imports") if isinstance(raw.get("imports"), list) else []
    generated_code = raw.get("generated_code") if isinstance(raw.get("generated_code"), str) else ""

    return {
        "id": str(_pick(raw, "id", default="imported_pipeline")),
        "name": str(_pick(raw, "name", "pipeline_name", default="Imported Pipeline")),
        "format": RFW_FORMAT,
        "version": str(_pick(raw, "version", default="1.0")),
        "graph": graph,
        "workflow_json": _json_safe(workflow_json),
        "parameters": _json_safe(parameters),
        "imports": _json_safe(imports),
        "generated_code": generated_code,
        "execution_order": execution_order,
        "dependencies": {"requirements": _json_safe(requirements)},
        "execution_state": _json_safe(raw.get("execution_state") or {"status": "imported"}),
        "metadata": _json_safe(metadata),
        "versions": _json_safe(raw.get("versions") or {}),
        "cells": _json_safe(raw.get("cells") or []),
        "files": _json_safe(raw.get("files") or {}),
    }


def _parse_json_payload(data: Any, *, source: str) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"{source} does not contain a JSON object.")
    if not _looks_like_pipeline_spec(data):
        raise ValueError(
            f"{source} is not a recognized Ruzivoflow pipeline export "
            "(expected format 'rfw' or graph/parameters fields)."
        )
    return normalize_pipeline_spec(data)


def parse_rfw_json_bytes(content: bytes) -> Dict[str, Any]:
    text = _decode_bytes(content)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in pipeline file: {exc}") from exc
    return _parse_json_payload(data, source="Pipeline JSON")


def _find_rfw_member_names(members: List[str]) -> List[str]:
    candidates = []
    for name in members:
        lower = name.lower().replace("\\", "/")
        if lower.endswith(".rfw.json") or lower.endswith(".json"):
            candidates.append(name)
    candidates.sort(key=lambda n: (0 if n.lower().endswith(".rfw.json") else 1, n))
    return candidates


def parse_zip_bytes(content: bytes) -> Dict[str, Any]:
    try:
        with zipfile.ZipFile(io.BytesIO(content), mode="r") as zf:
            members = [m for m in zf.namelist() if not m.endswith("/")]
            if not members:
                raise ValueError("ZIP archive is empty.")
            for member in _find_rfw_member_names(members):
                with zf.open(member, mode="r") as fh:
                    return parse_rfw_json_bytes(fh.read())
            raise ValueError(
                "ZIP archive does not contain a .rfw.json or pipeline .json file."
            )
    except zipfile.BadZipFile as exc:
        raise ValueError("The uploaded file is not a valid ZIP archive.") from exc


def _extract_json_from_notebook(notebook: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    metadata = notebook.get("metadata")
    if isinstance(metadata, dict):
        for key in ("ruzivoflow_pipeline", "pipeline", "rfw_pipeline", "workflow"):
            candidate = metadata.get(key)
            if isinstance(candidate, dict) and _looks_like_pipeline_spec(candidate):
                return candidate

    for cell in notebook.get("cells", []):
        if not isinstance(cell, dict):
            continue
        cell_meta = cell.get("metadata")
        if isinstance(cell_meta, dict):
            for key in ("pipeline", "ruzivoflow_pipeline", "rfw"):
                candidate = cell_meta.get(key)
                if isinstance(candidate, dict) and _looks_like_pipeline_spec(candidate):
                    return candidate

        source = cell.get("source")
        if isinstance(source, list):
            text = "".join(str(line) for line in source)
        elif isinstance(source, str):
            text = source
        else:
            continue
        text = text.strip()
        if not text:
            continue
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
                if _looks_like_pipeline_spec(parsed):
                    return parsed
            except json.JSONDecodeError:
                pass
        for match in _JSON_BLOCK_RE.finditer(text):
            try:
                parsed = json.loads(match.group(0))
                if _looks_like_pipeline_spec(parsed):
                    return parsed
            except json.JSONDecodeError:
                continue
    return None


def parse_ipynb_bytes(content: bytes) -> Dict[str, Any]:
    text = _decode_bytes(content)
    try:
        notebook = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid notebook JSON: {exc}") from exc
    if not isinstance(notebook, dict) or "cells" not in notebook:
        raise ValueError("File is not a valid Jupyter notebook (.ipynb).")

    embedded = _extract_json_from_notebook(notebook)
    if embedded is not None:
        spec = _parse_json_payload(embedded, source="Notebook-embedded pipeline")
        if not spec.get("cells"):
            spec["cells"] = _json_safe(notebook.get("cells", []))
        return spec

    # Notebook exports from save_pipeline embed the spec via companion .rfw.json only.
    code_cells = [
        c for c in notebook.get("cells", [])
        if isinstance(c, dict) and c.get("cell_type") == "code"
    ]
    if code_cells:
        source = code_cells[0].get("source")
        if isinstance(source, list):
            py_text = "".join(str(line) for line in source)
        else:
            py_text = str(source or "")
        match = _PIPELINE_SPEC_PATH_RE.search(py_text)
        if match:
            raise ValueError(
                "Notebook references an external pipeline spec "
                f"({match.group(1)}). Import the .rfw.json or .zip export instead."
            )

    raise ValueError(
        "Notebook does not contain an embedded Ruzivoflow pipeline spec. "
        "Use the .rfw.json or .zip export from Save Pipeline."
    )


def parse_py_bytes(content: bytes) -> Dict[str, Any]:
    text = _decode_bytes(content)
    match = _PIPELINE_SPEC_PATH_RE.search(text)
    if match:
        raise ValueError(
            "Python export references an external pipeline spec "
            f"({match.group(1)}). Import the .rfw.json or .zip export instead."
        )

    # Allow a trailing JSON block comment produced by external tooling.
    json_start = text.rfind("\n# RUZIVOFLOW_PIPELINE_JSON\n")
    if json_start >= 0:
        payload_text = text[json_start:].split("\n", 2)[-1].strip()
        try:
            data = json.loads(payload_text)
            return _parse_json_payload(data, source="Python-embedded pipeline")
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid embedded pipeline JSON in .py file: {exc}") from exc

    raise ValueError(
        "Python export does not embed a pipeline spec. "
        "Import the .rfw.json or .zip export from Save Pipeline."
    )


def parse_pipeline_bytes(content: bytes, *, filename: str = "") -> Dict[str, Any]:
    """Detect file type from name/content and return a normalized pipeline spec."""
    name = (filename or "").lower().replace("\\", "/")
    if name.endswith(".zip"):
        return parse_zip_bytes(content)
    if name.endswith(".ipynb"):
        return parse_ipynb_bytes(content)
    if name.endswith(".py"):
        return parse_py_bytes(content)
    if name.endswith(".rfw.json") or name.endswith(".json"):
        return parse_rfw_json_bytes(content)

    # Content-based fallback when the Wagtail title lacks an extension.
    stripped = content.lstrip()
    if stripped[:1] in (b"{", b"["):
        try:
            return parse_rfw_json_bytes(content)
        except ValueError:
            pass
    if stripped[:2] == b"PK":
        return parse_zip_bytes(content)
    if b"\"cells\"" in content and b"\"nbformat\"" in content:
        return parse_ipynb_bytes(content)
    if b"PIPELINE_SPEC_PATH" in content or b"def run_pipeline" in content:
        return parse_py_bytes(content)
    raise ValueError(
        "Unsupported pipeline file type. Upload .rfw.json, .json, .ipynb, .py, or .zip."
    )


def load_pipeline_document(pipeline_file_id: int) -> Tuple[Document, Dict[str, Any]]:
    doc = Document.objects.get(id=pipeline_file_id)
    with doc.file.open(mode="rb") as fh:
        content = fh.read()
    filename = doc.file.name or doc.title or ""
    spec = parse_pipeline_bytes(content, filename=filename)
    return doc, spec


def _resolve_pipeline_file_id(node_item: NodeItem, form_data: dict) -> int:
    explicit = _pick(
        form_data,
        "pipeline_file_id",
        "pipelineFileId",
        "file_id",
        "fileId",
    )
    if explicit is not None:
        return int(explicit)

    response = node_item.response_data or {}
    pid = response.get("pipeline_file_id") or response.get("file_id")
    if pid is not None:
        return int(pid)

    raise ValueError(
        "pipeline_file_id is required. Upload a .rfw.json, .json, .ipynb, .py, or .zip export."
    )


def _unique_html_id(base: str) -> str:
    candidate = str(base)[:24]
    if not NodeItem.objects.filter(html_id=candidate).exists():
        return candidate
    suffix = uuid.uuid4().hex[:8]
    trimmed = candidate[: max(1, 30 - len(suffix) - 1)]
    return f"{trimmed}_{suffix}"


def _resolve_node_template(node_type: str) -> Optional[Node]:
    from node_editor.dispatcher import READER_FUNCTIONS

    node_type = str(node_type)
    candidates = [node_type]
    handler = READER_FUNCTIONS.get(node_type)
    if handler is not None:
        for key, fn in READER_FUNCTIONS.items():
            if fn is handler and key not in candidates:
                candidates.append(key)

    for candidate in candidates:
        node = Node.objects.filter(html_id=candidate).first()
        if node is not None:
            return node
        node = Node.objects.filter(type=candidate).first()
        if node is not None:
            return node
    return None


def _remap_graph_ids(graph: Dict[str, Any], parameters: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, str]]:
    id_map: Dict[str, str] = {}
    for gnode in graph.get("nodes", []):
        old_id = gnode.get("id")
        if not old_id:
            continue
        id_map[str(old_id)] = _unique_html_id(str(old_id))

    new_nodes = []
    for gnode in graph.get("nodes", []):
        old_id = str(gnode.get("id", ""))
        new_id = id_map.get(old_id, _unique_html_id(old_id or "node"))
        new_nodes.append({**gnode, "id": new_id})

    new_edges = []
    for edge in graph.get("edges", []):
        source = id_map.get(str(edge.get("source", "")))
        target = id_map.get(str(edge.get("target", "")))
        if source and target:
            new_edges.append({"source": source, "target": target})

    new_parameters = {
        id_map.get(str(k), str(k)): v
        for k, v in parameters.items()
    }

    new_graph = {"nodes": new_nodes, "edges": new_edges}
    return new_graph, new_parameters, id_map


def reconstruct_workflow_from_spec(
    workflow: Workflow,
    spec: Dict[str, Any],
    *,
    exclude_node_item_ids: Optional[List[int]] = None,
    clear_existing: bool = False,
) -> Dict[str, Any]:
    """
    Materialize graph nodes, connections, and per-node formData into a workflow.
    Returns summary with created node/connection counts and html_id remap.
    """
    exclude = set(exclude_node_item_ids or [])
    graph = spec.get("graph") or {"nodes": [], "edges": []}
    parameters = spec.get("parameters") if isinstance(spec.get("parameters"), dict) else {}

    remapped_graph, remapped_parameters, id_map = _remap_graph_ids(graph, parameters)
    execution_order = [
        id_map.get(str(nid), str(nid))
        for nid in spec.get("execution_order", [])
    ]

    created_nodes: List[NodeItem] = []
    skipped: List[Dict[str, str]] = []

    with transaction.atomic():
        if clear_existing:
            qs = NodeItem.objects.filter(workflow=workflow)
            if exclude:
                qs = qs.exclude(id__in=exclude)
            Connection.objects.filter(workflow=workflow).delete()
            qs.delete()

        for gnode in remapped_graph.get("nodes", []):
            node_type = gnode.get("type")
            template = _resolve_node_template(str(node_type))
            if template is None:
                skipped.append({"id": gnode.get("id", ""), "type": str(node_type), "reason": "unknown_node_type"})
                continue

            position = gnode.get("position") if isinstance(gnode.get("position"), dict) else {}
            style_object = {
                "x": position.get("x", 0),
                "y": position.get("y", 0),
            }
            html_id = str(gnode.get("id"))
            form_data = remapped_parameters.get(html_id, {})
            if isinstance(form_data, dict):
                form_data = dict(form_data)
                form_data.pop("node_item_id", None)
                form_data.pop("response", None)

            node_item = NodeItem.objects.create(
                workflow=workflow,
                node=template,
                original_name=template.name,
                original_id=str(node_type)[:20],
                name=str(gnode.get("name") or template.name)[:20],
                html_id=html_id[:30],
                icon=template.icon,
                type=template.type,
                style_object=style_object,
                formData=_json_safe(form_data),
                response_data=None,
            )
            created_nodes.append(node_item)

        created_node_ids = {n.html_id for n in created_nodes}
        created_connections = 0
        for edge in remapped_graph.get("edges", []):
            source = edge.get("source")
            target = edge.get("target")
            if source not in created_node_ids or target not in created_node_ids:
                continue
            _, was_created = Connection.objects.get_or_create(
                workflow=workflow,
                sourceId=source,
                targetId=target,
            )
            if was_created:
                created_connections += 1

    return {
        "workflow_id": workflow.id,
        "created_node_count": len(created_nodes),
        "created_connection_count": created_connections,
        "skipped_nodes": skipped,
        "id_map": id_map,
        "graph": remapped_graph,
        "parameters": remapped_parameters,
        "execution_order": execution_order,
        "created_nodes": [
            {"id": n.id, "html_id": n.html_id, "name": n.name, "original_id": n.original_id}
            for n in created_nodes
        ],
    }


def _detect_source_format(filename: str, spec: Dict[str, Any]) -> str:
    name = (filename or "").lower()
    if name.endswith(".zip"):
        return "zip"
    if name.endswith(".ipynb"):
        return "ipynb"
    if name.endswith(".py"):
        return "python"
    if name.endswith(".rfw.json"):
        return "rfw_json"
    if name.endswith(".json"):
        return "json"
    if spec.get("generated_code"):
        return "python"
    if spec.get("cells"):
        return "ipynb"
    return "rfw_json"


def _build_response_data(
    *,
    spec: Dict[str, Any],
    pipeline_doc: Optional[Document] = None,
    source_format: Optional[str] = None,
    reconstruction: Optional[Dict[str, Any]] = None,
    status: str = "complete",
    message: Optional[str] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "status": status,
        "format": RFW_FORMAT,
        "source_format": source_format or RFW_FORMAT,
        "pipeline": _json_safe(spec),
        "graph": _json_safe(spec.get("graph")),
        "workflow_json": _json_safe(spec.get("workflow_json")),
        "parameters": _json_safe(spec.get("parameters")),
        "imports": _json_safe(spec.get("imports")),
        "generated_code": spec.get("generated_code") or "",
        "dependencies": _json_safe(spec.get("dependencies")),
        "execution_order": _json_safe(spec.get("execution_order", [])),
        "metadata": _json_safe(spec.get("metadata", {})),
        "pipeline_id": spec.get("id"),
        "pipeline_name": spec.get("name"),
        "version": spec.get("version"),
    }
    if message:
        result["message"] = message
    if pipeline_doc is not None:
        result["pipeline_file_id"] = pipeline_doc.id
        result["file_id"] = pipeline_doc.id
        result["pipeline_file_url"] = pipeline_doc.file.url
        result["pipeline_file_title"] = pipeline_doc.title
        result["file_url"] = pipeline_doc.file.url
        result["file_title"] = pipeline_doc.title
    if reconstruction is not None:
        result["reconstruction"] = _json_safe(reconstruction)
        result["created_node_count"] = reconstruction.get("created_node_count", 0)
        result["created_connection_count"] = reconstruction.get("created_connection_count", 0)
    return result


def init_load_pipeline(node_item: NodeItem) -> Dict[str, Any]:
    """Source-anchor init — parse preview when a pipeline file is already selected."""
    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    try:
        pipeline_file_id = _resolve_pipeline_file_id(node_item, form_data)
    except ValueError as exc:
        return _build_response_data(
            spec=normalize_pipeline_spec({}),
            status="not_executed",
            message=str(exc),
        )

    try:
        pipeline_doc, spec = load_pipeline_document(pipeline_file_id)
        source_format = _detect_source_format(pipeline_doc.file.name or pipeline_doc.title, spec)
    except (Document.DoesNotExist, ValueError) as exc:
        return _build_response_data(
            spec=normalize_pipeline_spec({}),
            status="unavailable",
            message=str(exc),
        )

    return _build_response_data(
        spec=spec,
        pipeline_doc=pipeline_doc,
        source_format=source_format,
        status="not_executed",
        message="Pipeline file loaded. Run the node to reconstruct graph and parameters.",
    )


def run_load_pipeline(form_data: dict) -> Dict[str, Any]:
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    pipeline_file_id = _resolve_pipeline_file_id(node_item, form_data)
    pipeline_doc, spec = load_pipeline_document(pipeline_file_id)
    source_format = _detect_source_format(pipeline_doc.file.name or pipeline_doc.title, spec)

    reconstruction = None
    should_reconstruct = _truthy(
        _pick(
            form_data,
            "reconstruct_workflow",
            "reconstructWorkflow",
            "apply_to_workflow",
            "applyToWorkflow",
        ),
        default=True,
    )
    if should_reconstruct:
        clear_existing = _truthy(
            _pick(form_data, "clear_existing", "clearExisting", "replace_workflow", "replaceWorkflow"),
            default=False,
        )
        reconstruction = reconstruct_workflow_from_spec(
            node_item.workflow,
            spec,
            exclude_node_item_ids=[node_item.id],
            clear_existing=clear_existing,
        )
        spec = {
            **spec,
            "graph": reconstruction.get("graph", spec.get("graph")),
            "parameters": reconstruction.get("parameters", spec.get("parameters")),
            "execution_order": reconstruction.get("execution_order", spec.get("execution_order")),
        }

    return _build_response_data(
        spec=spec,
        pipeline_doc=pipeline_doc,
        source_format=source_format,
        reconstruction=reconstruction,
        status="complete",
        message="Pipeline imported and graph/parameters reconstructed.",
    )


def load_pipeline(form_data: dict) -> Dict[str, Any]:
    """Dispatcher entry (original_id: load_pipeline)."""
    try:
        return run_load_pipeline(form_data)
    except Document.DoesNotExist:
        raise ValueError("Pipeline document does not exist.")
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Workflow.DoesNotExist:
        raise ValueError("Workflow does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
