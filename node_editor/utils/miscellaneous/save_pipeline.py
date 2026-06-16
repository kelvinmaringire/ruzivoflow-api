"""
Save Pipeline node — export workflow graph + notebook-like pipeline package.

The node persists a reusable workflow artifact that includes:
- graph (nodes + edges + positions)
- workflow JSON (single source of truth for reload)
- generated executable Python code
- notebook-like cells (.ipynb format)
- dependency list (requirements)
- parameters and lightweight execution metadata

Artifacts are exported as:
- <node_html_id>_pipeline.rfw.json
- <node_html_id>_pipeline.ipynb
- <node_html_id>_pipeline.py
- <node_html_id>_requirements.txt
- <node_html_id>_pipeline_export.zip
"""
from __future__ import annotations

import io
import json
import zipfile
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import Connection, NodeItem, Workflow

_PIPELINE_JSON_SUFFIX = "_pipeline"
_PIPELINE_NB_SUFFIX = "_pipeline_notebook"
_PIPELINE_PY_SUFFIX = "_pipeline_code"
_PIPELINE_REQ_SUFFIX = "_pipeline_requirements"
_PIPELINE_ZIP_SUFFIX = "_pipeline_export"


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


def _doc_title(node_item: NodeItem, suffix: str) -> str:
    return f"{node_item.html_id}{suffix}"


def _persist_document(node_item: NodeItem, *, suffix: str, ext: str, content: bytes) -> Document:
    collection = _get_models_collection()
    title = _doc_title(node_item, suffix)
    filename = f"{title}{ext}"
    existing = Document.objects.filter(title=title).first()
    file_content = ContentFile(content, name=filename)
    if existing:
        existing.collection = collection
        existing.file.save(filename, file_content, save=True)
        existing.save(update_fields=["collection"])
        return existing
    return Document.objects.create(title=title, file=file_content, collection=collection)


def delete_save_pipeline_artifacts(node_item: NodeItem) -> None:
    titles = [
        _doc_title(node_item, _PIPELINE_JSON_SUFFIX),
        _doc_title(node_item, _PIPELINE_NB_SUFFIX),
        _doc_title(node_item, _PIPELINE_PY_SUFFIX),
        _doc_title(node_item, _PIPELINE_REQ_SUFFIX),
        _doc_title(node_item, _PIPELINE_ZIP_SUFFIX),
    ]
    Document.objects.filter(title__in=titles).delete()


def _node_position(node: NodeItem) -> Dict[str, float]:
    style = node.style_object if isinstance(node.style_object, dict) else {}
    x = _pick(style, "x", "left", default=0)
    y = _pick(style, "y", "top", default=0)
    try:
        x = float(x)
    except Exception:
        x = 0.0
    try:
        y = float(y)
    except Exception:
        y = 0.0
    return {"x": x, "y": y}


def _build_graph_payload(workflow: Workflow) -> Dict[str, Any]:
    nodes = list(NodeItem.objects.filter(workflow=workflow).select_related("node"))
    edges = list(Connection.objects.filter(workflow=workflow))

    graph_nodes: List[Dict[str, Any]] = []
    for n in nodes:
        graph_nodes.append({
            "id": n.html_id,
            "type": n.original_id,
            "name": n.name,
            "position": _node_position(n),
            "node_id": n.id,
            "node_type": n.type,
        })

    graph_edges: List[Dict[str, Any]] = []
    for e in edges:
        graph_edges.append({
            "source": e.sourceId,
            "target": e.targetId,
        })

    return {"nodes": graph_nodes, "edges": graph_edges}


def _topological_order(graph: Dict[str, Any]) -> List[str]:
    node_ids = [n["id"] for n in graph.get("nodes", [])]
    indegree: Dict[str, int] = {nid: 0 for nid in node_ids}
    outgoing: Dict[str, List[str]] = defaultdict(list)

    for edge in graph.get("edges", []):
        source = edge.get("source")
        target = edge.get("target")
        if source not in indegree or target not in indegree:
            continue
        outgoing[source].append(target)
        indegree[target] += 1

    queue = deque([nid for nid, d in indegree.items() if d == 0])
    ordered: List[str] = []
    while queue:
        current = queue.popleft()
        ordered.append(current)
        for nxt in outgoing.get(current, []):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    if len(ordered) == len(node_ids):
        return ordered
    # Cycle fallback: preserve deterministic order from graph.nodes.
    return node_ids


def _extract_parameters(workflow: Workflow) -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    for n in NodeItem.objects.filter(workflow=workflow):
        form_data = n.formData if isinstance(n.formData, dict) else {}
        cleaned = {
            k: _json_safe(v)
            for k, v in form_data.items()
            if k not in {"input_data", "response", "node_item_id"}
        }
        params[n.html_id] = cleaned
    return params


def _requirements_for_nodes(node_types: List[str]) -> List[str]:
    req = {
        "pandas>=2.0.0",
        "numpy>=1.24.0",
    }
    node_set = set(node_types)
    if {"read_excel", "save_file"} & node_set:
        req.add("openpyxl>=3.1.0")
    if {"train", "predict", "evaluation", "cross_validation", "hyper_tuning", "threshold_tuner"} & node_set:
        req.add("scikit-learn>=1.3.0")
        req.add("lightgbm>=4.0.0")
    if {"rest_api", "api", "get_api"} & node_set:
        req.add("requests>=2.31.0")
    if {"read_csv", "save_file", "python_code"} & node_set:
        req.add("pyarrow>=12.0.0")
    if "scraper" in node_set:
        req.add("playwright>=1.45.0")
    return sorted(req)


def _import_lines(node_types: List[str]) -> List[str]:
    imports = [
        "import json",
        "from pathlib import Path",
        "import pandas as pd",
        "import numpy as np",
    ]
    node_set = set(node_types)
    if {"rest_api", "api", "get_api"} & node_set:
        imports.append("import requests")
    if {"train", "predict", "evaluation", "cross_validation", "hyper_tuning", "threshold_tuner"} & node_set:
        imports.append("from sklearn.model_selection import train_test_split")
    return imports


def _node_code_snippet(node_type: str, node_id: str) -> List[str]:
    step_var = f"step_params_{node_id.replace('-', '_')}"
    code: List[str] = [f"{step_var} = parameters.get('{node_id}', {{}})"]
    if node_type == "read_csv":
        code += [
            "csv_path = step_params.get('filepath') or step_params.get('path')",
            "if csv_path:",
            "    df = pd.read_csv(csv_path)",
            "    context['df'] = df",
        ]
    elif node_type == "read_excel":
        code += [
            "xlsx_path = step_params.get('filepath') or step_params.get('path')",
            "if xlsx_path:",
            "    df = pd.read_excel(xlsx_path)",
            "    context['df'] = df",
        ]
    elif node_type == "read_json":
        code += [
            "json_path = step_params.get('filepath') or step_params.get('path')",
            "if json_path:",
            "    df = pd.read_json(json_path)",
            "    context['df'] = df",
        ]
    elif node_type == "python_code":
        code += [
            "user_code = step_params.get('code') or ''",
            "if user_code.strip():",
            "    local_scope = {'pd': pd, 'np': np, 'input_df': context.get('df')}",
            "    exec(user_code, {}, local_scope)",
            "    if isinstance(local_scope.get('output_df'), pd.DataFrame):",
            "        context['df'] = local_scope['output_df']",
        ]
    elif node_type == "save_file":
        code += [
            "export_path = step_params.get('filepath') or 'pipeline_output.csv'",
            "if isinstance(context.get('df'), pd.DataFrame):",
            "    context['df'].to_csv(export_path, index=False)",
        ]
    else:
        code += [f"print('[INFO] Step {node_id} ({node_type}) requires Ruzivoflow runtime; skipping.')"]
    return code


def _build_generated_python(pipeline_json_filename: str, graph: Dict[str, Any]) -> str:
    node_by_id = {n["id"]: n for n in graph.get("nodes", [])}
    order = _topological_order(graph)
    node_types = [node_by_id[nid]["type"] for nid in order if nid in node_by_id]
    imports = _import_lines(node_types)

    lines: List[str] = []
    lines.extend(imports)
    lines.append("")
    lines.append(f"PIPELINE_SPEC_PATH = Path(__file__).with_name('{pipeline_json_filename}')")
    lines.append("")
    lines.append("def load_pipeline_spec(path=PIPELINE_SPEC_PATH):")
    lines.append("    with open(path, 'r', encoding='utf-8') as f:")
    lines.append("        return json.load(f)")
    lines.append("")
    lines.append("def run_pipeline(spec=None):")
    lines.append("    spec = spec or load_pipeline_spec()")
    lines.append("    parameters = spec.get('parameters', {})")
    lines.append("    execution_order = spec.get('execution_order', [])")
    lines.append("    context = {}")
    lines.append("    for node_id in execution_order:")
    lines.append("        node = next((n for n in spec.get('graph', {}).get('nodes', []) if n.get('id') == node_id), None)")
    lines.append("        if not node:")
    lines.append("            continue")
    lines.append("        node_type = node.get('type')")
    lines.append("        try:")
    lines.append("            if False:")
    lines.append("                pass")
    for nid in order:
        node = node_by_id.get(nid)
        if not node:
            continue
        ntype = node.get("type")
        lines.append(f"            elif node_type == {json.dumps(ntype)}:")
        for snippet_line in _node_code_snippet(ntype, nid):
            lines.append(f"                {snippet_line}")
    lines.append("        except Exception as exc:")
    lines.append("            print(f'[WARN] Failed step {node_id}: {exc}')")
    lines.append("    return context")
    lines.append("")
    lines.append("if __name__ == '__main__':")
    lines.append("    result = run_pipeline()")
    lines.append("    print('Pipeline finished. Context keys:', list(result.keys()))")
    return "\n".join(lines) + "\n"


def _build_notebook(pipeline_json_filename: str, generated_code: str, graph: Dict[str, Any]) -> Dict[str, Any]:
    order = _topological_order(graph)
    cells: List[Dict[str, Any]] = [{
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Ruzivoflow Pipeline Export\n",
            "This notebook was generated by the Save Pipeline node.\n",
        ],
    }]
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in generated_code.splitlines()],
    })
    for node_id in order:
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {"node_id": node_id},
            "outputs": [],
            "source": [
                f"# Node: {node_id}\n",
                f"# Parameters are loaded from {pipeline_json_filename}\n",
            ],
        })
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _build_pipeline_payload(node_item: NodeItem, form_data: dict) -> Dict[str, Any]:
    workflow = node_item.workflow
    graph = _build_graph_payload(workflow)
    parameters = _extract_parameters(workflow)
    order = _topological_order(graph)
    node_types = [n.get("type", "") for n in graph.get("nodes", [])]
    requirements = _requirements_for_nodes(node_types)
    imports = _import_lines(node_types)

    pipeline_id = _pick(form_data, "pipeline_id", "id", default=f"workflow_{workflow.id}")
    pipeline_name = _pick(form_data, "pipeline_name", "name", default=workflow.name)
    version = str(_pick(form_data, "version", default="1.0"))
    export_name = str(_pick(form_data, "export_name", "exportName", default=node_item.html_id))

    rfw_filename = f"{export_name}.rfw.json"
    py_filename = f"{export_name}.py"
    ipynb_filename = f"{export_name}.ipynb"
    req_filename = "requirements.txt"
    readme_filename = "README.md"

    generated_code = _build_generated_python(rfw_filename, graph)
    notebook = _build_notebook(rfw_filename, generated_code, graph)

    pipeline_payload = {
        "id": str(pipeline_id),
        "name": str(pipeline_name),
        "format": "rfw",
        "version": version,
        "graph": graph,
        "workflow_json": {
            "workflow_id": workflow.id,
            "workflow_name": workflow.name,
            "node_count": len(graph.get("nodes", [])),
            "edge_count": len(graph.get("edges", [])),
        },
        "parameters": _json_safe(parameters),
        "imports": imports,
        "generated_code": generated_code,
        "execution_order": order,
        "dependencies": {"requirements": requirements},
        "execution_state": {
            "status": "exported",
            "exported_at": datetime.now(timezone.utc).isoformat(),
        },
        "metadata": {
            "source_workflow_id": workflow.id,
            "source_node_id": node_item.id,
            "source_node_html_id": node_item.html_id,
            "ruzivoflow_format_version": version,
        },
        "versions": {
            "workflow": workflow.updated.isoformat() if getattr(workflow, "updated", None) else None,
            "node_item": node_item.updated.isoformat() if getattr(node_item, "updated", None) else None,
        },
        "cells": notebook.get("cells", []),
        "files": {
            "rfw_json": rfw_filename,
            "python": py_filename,
            "notebook": ipynb_filename,
            "requirements": req_filename,
            "readme": readme_filename,
        },
    }
    return {
        "payload": pipeline_payload,
        "generated_code": generated_code,
        "notebook": notebook,
        "requirements": requirements,
        "filenames": {
            "rfw_json": rfw_filename,
            "python": py_filename,
            "notebook": ipynb_filename,
            "requirements": req_filename,
            "readme": readme_filename,
        },
    }


def _zip_export(
    *,
    payload: Dict[str, Any],
    generated_code: str,
    notebook: Dict[str, Any],
    requirements: List[str],
    filenames: Dict[str, str],
) -> bytes:
    readme = (
        "# Ruzivoflow Pipeline Export\n\n"
        "Run locally:\n\n"
        "```bash\n"
        "pip install -r requirements.txt\n"
        f"python {filenames['python']}\n"
        "```\n"
    )
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filenames["rfw_json"], json.dumps(payload, indent=2, ensure_ascii=True))
        zf.writestr(filenames["python"], generated_code)
        zf.writestr(filenames["notebook"], json.dumps(notebook, indent=2, ensure_ascii=True))
        zf.writestr(filenames["requirements"], "\n".join(requirements) + "\n")
        zf.writestr(filenames["readme"], readme)
    zip_buffer.seek(0)
    return zip_buffer.read()


def _build_response_data(
    *,
    payload: Dict[str, Any],
    generated_code: str,
    requirements: List[str],
    export_docs: Optional[Dict[str, Document]] = None,
    status: str = "complete",
    message: Optional[str] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "status": status,
        "format": "rfw",
        "pipeline": _json_safe(payload),
        "graph": _json_safe(payload.get("graph")),
        "workflow_json": _json_safe(payload.get("workflow_json")),
        "parameters": _json_safe(payload.get("parameters")),
        "imports": _json_safe(payload.get("imports")),
        "generated_code": generated_code,
        "dependencies": {"requirements": requirements},
        "execution_order": _json_safe(payload.get("execution_order", [])),
        "metadata": _json_safe(payload.get("metadata", {})),
    }
    if message:
        result["message"] = message
    if export_docs:
        zip_doc = export_docs.get("zip")
        rfw_doc = export_docs.get("rfw")
        py_doc = export_docs.get("python")
        ipynb_doc = export_docs.get("notebook")
        req_doc = export_docs.get("requirements")
        if zip_doc is not None:
            result["file_id"] = zip_doc.id
            result["file_url"] = zip_doc.file.url
            result["file_title"] = zip_doc.title
            result["pipeline_file_id"] = zip_doc.id
            result["pipeline_file_url"] = zip_doc.file.url
            result["pipeline_file_title"] = zip_doc.title
        if rfw_doc is not None:
            result["rfw_file_id"] = rfw_doc.id
            result["rfw_file_url"] = rfw_doc.file.url
        if py_doc is not None:
            result["python_file_id"] = py_doc.id
            result["python_file_url"] = py_doc.file.url
        if ipynb_doc is not None:
            result["notebook_file_id"] = ipynb_doc.id
            result["notebook_file_url"] = ipynb_doc.file.url
        if req_doc is not None:
            result["requirements_file_id"] = req_doc.id
            result["requirements_file_url"] = req_doc.file.url
    return result


def init_save_pipeline(node_item: NodeItem) -> Dict[str, Any]:
    payload_bundle = _build_pipeline_payload(node_item, node_item.formData or {})
    return _build_response_data(
        payload=payload_bundle["payload"],
        generated_code=payload_bundle["generated_code"],
        requirements=payload_bundle["requirements"],
        export_docs=None,
        status="not_executed",
        message="Pipeline snapshot prepared. Run node/export to generate downloadable files.",
    )


def run_save_pipeline(form_data: dict) -> Dict[str, Any]:
    node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    payload_bundle = _build_pipeline_payload(node_item, form_data)
    payload = payload_bundle["payload"]
    generated_code = payload_bundle["generated_code"]
    notebook = payload_bundle["notebook"]
    requirements = payload_bundle["requirements"]
    filenames = payload_bundle["filenames"]

    execute_export = _truthy(_pick(form_data, "execute_export", "run_export", "export"), default=True)
    if not execute_export:
        return _build_response_data(
            payload=payload,
            generated_code=generated_code,
            requirements=requirements,
            export_docs=None,
            status="preview",
            message="Preview generated. Set execute_export=true to persist downloadable artifacts.",
        )

    rfw_bytes = json.dumps(payload, indent=2, ensure_ascii=True).encode("utf-8")
    py_bytes = generated_code.encode("utf-8")
    ipynb_bytes = json.dumps(notebook, indent=2, ensure_ascii=True).encode("utf-8")
    req_bytes = ("\n".join(requirements) + "\n").encode("utf-8")
    zip_bytes = _zip_export(
        payload=payload,
        generated_code=generated_code,
        notebook=notebook,
        requirements=requirements,
        filenames=filenames,
    )

    rfw_doc = _persist_document(node_item, suffix=_PIPELINE_JSON_SUFFIX, ext=".rfw.json", content=rfw_bytes)
    py_doc = _persist_document(node_item, suffix=_PIPELINE_PY_SUFFIX, ext=".py", content=py_bytes)
    ipynb_doc = _persist_document(node_item, suffix=_PIPELINE_NB_SUFFIX, ext=".ipynb", content=ipynb_bytes)
    req_doc = _persist_document(node_item, suffix=_PIPELINE_REQ_SUFFIX, ext=".txt", content=req_bytes)
    zip_doc = _persist_document(node_item, suffix=_PIPELINE_ZIP_SUFFIX, ext=".zip", content=zip_bytes)

    return _build_response_data(
        payload=payload,
        generated_code=generated_code,
        requirements=requirements,
        export_docs={
            "rfw": rfw_doc,
            "python": py_doc,
            "notebook": ipynb_doc,
            "requirements": req_doc,
            "zip": zip_doc,
        },
        status="complete",
    )


def save_pipeline(form_data: dict) -> Dict[str, Any]:
    """Dispatcher entry (original_id: save_pipeline)."""
    try:
        return run_save_pipeline(form_data)
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Workflow.DoesNotExist:
        raise ValueError("Workflow does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
