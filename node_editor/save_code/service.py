"""
Save Code service: bundle build, init/run entrypoints, API response shaping.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from node_editor.save_code.constants import (
    CODE_NB_SUFFIX,
    CODE_PY_SUFFIX,
    CODE_REQ_SUFFIX,
    normalize_type,
)
from node_editor.save_code.emitters import emit_plan
from node_editor.save_code.form_utils import pick, truthy
from node_editor.save_code.generate import (
    build_generated_python,
    build_notebook,
    requirements_for_types,
)
from node_editor.save_code.ir import build_export_ir
from node_editor.save_code.persist import (
    delete_save_code_artifacts,
    delete_workflow_save_code_artifacts,
    persist_document,
    workflow_export_filenames,
)


def normalize_export_format(value: Any) -> str:
    fmt = str(value or "both").strip().lower()
    if fmt in {"py", "python", ".py"}:
        return "py"
    if fmt in {"ipynb", "notebook", ".ipynb"}:
        return "ipynb"
    return "both"


def _bundle_from_workflow(workflow, form_data: dict, *, default_export_name: str) -> Dict[str, Any]:
    ir = build_export_ir(workflow)
    plan = emit_plan(ir)
    node_types = [step["type"] for step in plan]
    requirements = requirements_for_types(node_types)
    export_name = str(pick(form_data, "export_name", "exportName", default=default_export_name))
    export_format = normalize_export_format(pick(form_data, "export_format", "format", default="both"))

    generated_code = build_generated_python(ir, plan)
    notebook = build_notebook(ir, plan)
    filenames = workflow_export_filenames(export_name, workflow_id=workflow.id)

    return {
        "graph": ir["graph"],
        "parameters": ir["parameters"],
        "execution_order": ir["order"],
        "incoming": ir["incoming"],
        "generated_code": generated_code,
        "notebook": notebook,
        "requirements": requirements,
        "export_format": export_format,
        "filenames": filenames,
        "metadata": {
            "source_workflow_id": workflow.id,
            "source_workflow_name": workflow.name,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "schema_version": 2,
            "compiled_node_types": sorted({normalize_type(t) for t in node_types}),
        },
    }


def build_code_bundle(node_item, form_data: dict) -> Dict[str, Any]:
    bundle = _bundle_from_workflow(
        node_item.workflow,
        form_data,
        default_export_name=node_item.html_id,
    )
    bundle["metadata"]["source_node_id"] = node_item.id
    bundle["metadata"]["source_node_html_id"] = node_item.html_id
    return bundle


def build_workflow_code_bundle(workflow, form_data: dict) -> Dict[str, Any]:
    return _bundle_from_workflow(
        workflow,
        form_data,
        default_export_name=f"workflow_{workflow.id}",
    )


def _attach_doc_fields(result: dict, *, kind: str, doc) -> None:
    if doc is None:
        return
    if kind == "python":
        result["python_file_id"] = doc.id
        result["python_file_url"] = doc.file.url
        result["file_id"] = doc.id
        result["file_url"] = doc.file.url
        result["file_title"] = doc.title
    elif kind == "notebook":
        result["notebook_file_id"] = doc.id
        result["notebook_file_url"] = doc.file.url
        if "file_id" not in result:
            result["file_id"] = doc.id
            result["file_url"] = doc.file.url
            result["file_title"] = doc.title
    elif kind == "requirements":
        result["requirements_file_id"] = doc.id
        result["requirements_file_url"] = doc.file.url


def build_response_data(
    *,
    bundle: Dict[str, Any],
    export_docs: Optional[Dict[str, Any]] = None,
    status: str = "complete",
    message: Optional[str] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "status": status,
        "generated_code": bundle["generated_code"],
        "graph": bundle["graph"],
        "parameters": bundle["parameters"],
        "execution_order": bundle["execution_order"],
        "dependencies": {"requirements": bundle["requirements"]},
        "metadata": bundle["metadata"],
        "export_format": bundle["export_format"],
        "filenames": bundle["filenames"],
    }
    if message:
        result["message"] = message
    if export_docs:
        _attach_doc_fields(result, kind="python", doc=export_docs.get("python"))
        _attach_doc_fields(result, kind="notebook", doc=export_docs.get("notebook"))
        _attach_doc_fields(result, kind="requirements", doc=export_docs.get("requirements"))
    return result


def _persist_bundle_artifacts(owner, bundle: Dict[str, Any], *, scope: str) -> Dict[str, Any]:
    export_format = bundle["export_format"]
    filenames = bundle.get("filenames") if isinstance(bundle.get("filenames"), dict) else {}
    export_docs: Dict[str, Any] = {}

    def _save(*, key: str, suffix: str, ext: str, content: bytes):
        name = filenames.get(key)
        if scope == "workflow" and name:
            return persist_document(
                owner,
                suffix=suffix,
                ext=ext,
                content=content,
                scope=scope,
                title=str(name),
                filename=str(name),
            )
        return persist_document(
            owner, suffix=suffix, ext=ext, content=content, scope=scope,
        )

    if export_format in {"py", "both"}:
        export_docs["python"] = _save(
            key="python",
            suffix=CODE_PY_SUFFIX,
            ext=".py",
            content=bundle["generated_code"].encode("utf-8"),
        )
    if export_format in {"ipynb", "both"}:
        export_docs["notebook"] = _save(
            key="notebook",
            suffix=CODE_NB_SUFFIX,
            ext=".ipynb",
            content=json.dumps(bundle["notebook"], indent=2, ensure_ascii=True).encode("utf-8"),
        )
    req_text = "\n".join(bundle["requirements"]) + "\n"
    export_docs["requirements"] = _save(
        key="requirements",
        suffix=CODE_REQ_SUFFIX,
        ext=".txt",
        content=req_text.encode("utf-8"),
    )
    return export_docs


def init_save_code(node_item) -> Dict[str, Any]:
    bundle = build_code_bundle(node_item, node_item.formData or {})
    return build_response_data(
        bundle=bundle,
        export_docs=None,
        status="not_executed",
        message="Code preview prepared. Run node/export to generate downloadable files.",
    )


def run_save_code(form_data: dict) -> Dict[str, Any]:
    from node_editor.models import NodeItem

    node_item_id = pick(form_data, "node_item_id", "nodeItemId")
    if node_item_id is None:
        raise ValueError("node_item_id is required.")
    node_item = NodeItem.objects.get(id=node_item_id)

    bundle = build_code_bundle(node_item, form_data)
    execute_export = truthy(pick(form_data, "execute_export", "run_export", "export"), default=True)
    if not execute_export:
        return build_response_data(
            bundle=bundle,
            export_docs=None,
            status="preview",
            message="Preview generated. Set execute_export=true to persist downloadable artifacts.",
        )

    export_docs = _persist_bundle_artifacts(node_item, bundle, scope="node")
    return build_response_data(
        bundle=bundle,
        export_docs=export_docs,
        status="complete",
    )


def load_workflow_save_code_docs(workflow) -> Dict[str, Any]:
    """Lightweight payload from existing export documents (no regenerated IR)."""
    from wagtail.documents.models import Document

    from node_editor.save_code.node_item import find_workflow_save_code_node
    from node_editor.save_code.persist import workflow_code_artifact_titles

    titles = workflow_code_artifact_titles(workflow)
    docs_by_title = {d.title: d for d in Document.objects.filter(title__in=titles)}
    if not docs_by_title:
        # Fall back to ids stored on the NodeItem.
        ids = []
        node_item = find_workflow_save_code_node(workflow)
        if node_item and isinstance(node_item.response_data, dict):
            for key in ("python_file_id", "notebook_file_id", "requirements_file_id"):
                raw = node_item.response_data.get(key)
                if raw is not None:
                    try:
                        ids.append(int(raw))
                    except (TypeError, ValueError):
                        pass
        docs = list(Document.objects.filter(id__in=ids)) if ids else []
        if not docs:
            return {"status": "empty"}
        docs_by_title = {d.title: d for d in docs}

    node_item = find_workflow_save_code_node(workflow)
    form_data = (
        node_item.formData
        if node_item is not None and isinstance(node_item.formData, dict)
        else {}
    )
    export_name = form_data.get("export_name") or f"workflow_{workflow.id}"
    names = workflow_export_filenames(export_name, workflow_id=workflow.id)

    # Prefer export-name titles; also accept legacy wf_* titles already in docs_by_title.
    py_doc = docs_by_title.get(names["python"])
    nb_doc = docs_by_title.get(names["notebook"])
    req_doc = docs_by_title.get(names["requirements"])
    if not any((py_doc, nb_doc, req_doc)):
        # Map whatever we found by extension / known titles.
        for title, doc in docs_by_title.items():
            lower = title.lower()
            if py_doc is None and lower.endswith(".py"):
                py_doc = doc
            elif nb_doc is None and lower.endswith(".ipynb"):
                nb_doc = doc
            elif req_doc is None and ("requirement" in lower or lower.endswith(".txt")):
                req_doc = doc

    if not any((py_doc, nb_doc, req_doc)):
        return {"status": "empty"}

    result: Dict[str, Any] = {
        "status": "complete",
        "generated_code": "",
        "graph": {"nodes": [], "edges": []},
        "parameters": {},
        "execution_order": [],
        "dependencies": {"requirements": []},
        "metadata": {
            "source_workflow_id": workflow.id,
            "source_workflow_name": workflow.name,
            "schema_version": 2,
        },
        "export_format": "both",
        "filenames": names,
        "message": "Artifacts found on disk. Re-run export to restore full generated code IR.",
    }
    _attach_doc_fields(result, kind="python", doc=py_doc)
    _attach_doc_fields(result, kind="notebook", doc=nb_doc)
    _attach_doc_fields(result, kind="requirements", doc=req_doc)
    return result


def get_workflow_save_code_state(workflow) -> Dict[str, Any]:
    """GET payload: stored NodeItem IR, or regenerate IR when only docs remain."""
    from node_editor.save_code.node_item import (
        find_workflow_save_code_node,
        persist_save_code_node_state,
    )

    node_item = find_workflow_save_code_node(workflow)
    form_data: Dict[str, Any] = {}
    if node_item is not None and isinstance(node_item.formData, dict):
        form_data = dict(node_item.formData)

    stored: Optional[Dict[str, Any]] = None
    if node_item is not None and isinstance(node_item.response_data, dict) and node_item.response_data:
        stored = dict(node_item.response_data)

    docs_payload = load_workflow_save_code_docs(workflow)

    payload = stored if stored is not None else docs_payload
    if not payload or payload.get("status") == "empty":
        return {"status": "empty"}

    code = str(payload.get("generated_code") or "").strip()
    order = payload.get("execution_order")
    needs_ir = not code or not isinstance(order, list)

    if needs_ir:
        export_name = form_data.get("export_name")
        if not export_name:
            py_name = (payload.get("filenames") or {}).get("python") or ""
            export_name = (
                str(py_name).removesuffix(".py") if py_name else f"workflow_{workflow.id}"
            )
        form_for_bundle = {
            "export_format": form_data.get("export_format")
            or payload.get("export_format")
            or "both",
            "export_name": export_name,
        }
        bundle = build_workflow_code_bundle(workflow, form_for_bundle)
        rebuilt = build_response_data(
            bundle=bundle,
            export_docs=None,
            status=payload.get("status") or "complete",
            message=None,
        )
        # Keep any existing downloadable urls/ids from stored IR or docs.
        for source in (stored, docs_payload, payload):
            if not isinstance(source, dict):
                continue
            for key in (
                "python_file_id",
                "python_file_url",
                "notebook_file_id",
                "notebook_file_url",
                "requirements_file_id",
                "requirements_file_url",
                "file_id",
                "file_url",
                "file_title",
            ):
                if source.get(key) and not rebuilt.get(key):
                    rebuilt[key] = source[key]
        payload = rebuilt
        if node_item is not None:
            stored_form = {
                "export_format": form_for_bundle["export_format"],
                "execute_export": bool(form_data.get("execute_export", True)),
                "export_name": form_for_bundle["export_name"],
                "node_item_id": node_item.id,
            }
            persist_save_code_node_state(
                node_item,
                form_data=stored_form,
                response_data={**payload, "node_item_id": node_item.id},
            )
            form_data = stored_form

    if node_item is not None:
        payload["node_item_id"] = node_item.id
        payload["form_data"] = form_data
    return payload


def clear_workflow_save_code(workflow) -> Dict[str, Any]:
    """DELETE: remove wf_* docs and clear NodeItem IR (keep the row)."""
    from node_editor.save_code.node_item import (
        clear_save_code_node_state,
        find_workflow_save_code_node,
    )

    delete_workflow_save_code_artifacts(workflow)
    node_item = find_workflow_save_code_node(workflow)
    if node_item is not None:
        clear_save_code_node_state(node_item)
        return {"status": "empty", "node_item_id": node_item.id}
    return {"status": "empty"}


def export_workflow_code(workflow, form_data: dict) -> Dict[str, Any]:
    """Toolbar / API export: compile workflow, upsert wf_* docs, persist on hidden NodeItem."""
    from node_editor.save_code.node_item import (
        get_or_create_workflow_save_code_node,
        persist_save_code_node_state,
    )

    form_data = dict(form_data or {})
    node_item = get_or_create_workflow_save_code_node(workflow)
    bundle = build_workflow_code_bundle(workflow, form_data)
    execute_export = truthy(
        pick(form_data, "execute_export", "run_export", "export"),
        default=True,
    )

    if not execute_export:
        payload = build_response_data(
            bundle=bundle,
            export_docs=None,
            status="preview",
            message="Preview generated. Set execute_export=true to persist downloadable artifacts.",
        )
    else:
        # Drop previous names/ids for this workflow so rename (zzz → yyy) does not orphan docs.
        delete_workflow_save_code_artifacts(workflow)
        export_docs = _persist_bundle_artifacts(workflow, bundle, scope="workflow")
        payload = build_response_data(
            bundle=bundle,
            export_docs=export_docs,
            status="complete",
        )

    payload["node_item_id"] = node_item.id
    stored_form = {
        "export_format": bundle["export_format"],
        "execute_export": execute_export,
        "export_name": str(
            pick(form_data, "export_name", "exportName", default=f"workflow_{workflow.id}")
        ),
        "node_item_id": node_item.id,
    }
    persist_save_code_node_state(node_item, form_data=stored_form, response_data=payload)
    payload["form_data"] = stored_form
    return payload


def save_code(form_data: dict) -> Dict[str, Any]:
    """Dispatcher entry (original_id: save_code)."""
    from node_editor.models import NodeItem, Workflow

    try:
        return run_save_code(form_data)
    except NodeItem.DoesNotExist:
        nid = pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.")
    except Workflow.DoesNotExist:
        raise ValueError("Workflow does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e


__all__ = [
    "save_code",
    "init_save_code",
    "run_save_code",
    "export_workflow_code",
    "get_workflow_save_code_state",
    "clear_workflow_save_code",
    "delete_save_code_artifacts",
    "delete_workflow_save_code_artifacts",
    "build_code_bundle",
    "build_workflow_code_bundle",
    "build_response_data",
]
