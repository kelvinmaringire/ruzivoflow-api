"""
AI workflow assistant — Gemini-powered graph generation and help.

Modes:
  start — build a new DAG from prompt + uploaded documents
  help  — analyze/improve existing workflow graph
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from django.db import transaction
from wagtail.documents.models import Document

from node_editor.models import Connection, Node, NodeItem, Workflow
from node_editor.utils.miscellaneous.load_pipeline import _resolve_node_template

logger = logging.getLogger(__name__)

RUZIVOFLOW_DATA_COLLECTION_ID = 4
ALLOWED_EXTENSIONS = frozenset({".json", ".csv", ".xlsx", ".xls", ".txt", ".pdf", ".md"})
TABULAR_EXTENSIONS = frozenset({".json", ".csv", ".xlsx", ".xls"})

EXT_TO_READER = {
    ".csv": "read_csv",
    ".xlsx": "read_excel",
    ".xls": "read_excel",
    ".json": "read_json",
}

START_PROMPT_MIN = 50
START_PROMPT_MAX = 300
HELP_PROMPT_MIN = 100
HELP_PROMPT_MAX = 500
PREVIEW_ROWS = 10

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

_PROMPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_START_PROMPT_FILE = os.path.join(_PROMPTS_DIR, "assistant_prompt_start.txt")
_HELP_PROMPT_FILE = os.path.join(_PROMPTS_DIR, "assistant_prompt_help.txt")


class AssistantValidationError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


class AssistantGeminiError(Exception):
    pass


def _pick(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def validate_assistant_request(
    *,
    mode: str,
    prompt: str,
    document_ids: List[int],
) -> str:
    mode = (mode or "").strip().lower()
    if mode not in ("start", "help"):
        raise AssistantValidationError("mode must be 'start' or 'help'.")
    text = (prompt or "").strip()
    if not text:
        raise AssistantValidationError("prompt is required.")

    if mode == "start":
        if len(text) < START_PROMPT_MIN or len(text) > START_PROMPT_MAX:
            raise AssistantValidationError(
                f"Prompt must be between {START_PROMPT_MIN} and {START_PROMPT_MAX} characters for start mode."
            )
        if not document_ids:
            raise AssistantValidationError("At least one document_id is required for start mode.")
    else:
        if len(text) < HELP_PROMPT_MIN or len(text) > HELP_PROMPT_MAX:
            raise AssistantValidationError(
                f"Prompt must be between {HELP_PROMPT_MIN} and {HELP_PROMPT_MAX} characters for help mode."
            )
        if document_ids:
            raise AssistantValidationError("document_ids must be empty for help mode.")
    return text


def _document_extension(doc: Document) -> str:
    name = (doc.file.name or doc.title or "").lower()
    for ext in ALLOWED_EXTENSIONS:
        if name.endswith(ext):
            return ext
    return os.path.splitext(name)[1].lower()


def user_can_access_document(user, doc: Document) -> bool:
    owner_id = getattr(doc, "uploaded_by_user_id", None)
    if owner_id is not None and owner_id == user.id:
        return True
    if doc.collection_id == RUZIVOFLOW_DATA_COLLECTION_ID:
        return True
    return False


def load_user_documents(user, document_ids: List[int]) -> List[Document]:
    docs: List[Document] = []
    for doc_id in document_ids:
        try:
            doc = Document.objects.get(pk=doc_id)
        except Document.DoesNotExist:
            raise AssistantValidationError(f"Document {doc_id} not found.", 404)
        if not user_can_access_document(user, doc):
            raise AssistantValidationError(f"You do not have access to document {doc_id}.", 403)
        ext = _document_extension(doc)
        if ext not in ALLOWED_EXTENSIONS:
            raise AssistantValidationError(
                f"Document {doc_id} has unsupported extension '{ext}'. "
                f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
            )
        docs.append(doc)
    return docs


def _read_text_excerpt(doc: Document, limit: int = 2000) -> str:
    with doc.file.open("rb") as f:
        raw = f.read(limit + 1)
    text = raw[:limit].decode("utf-8", errors="replace")
    if len(raw) > limit:
        text += "\n…(truncated)"
    return text


def preview_document(doc: Document, *, max_rows: int = PREVIEW_ROWS) -> Dict[str, Any]:
    ext = _document_extension(doc)
    meta: Dict[str, Any] = {
        "id": doc.id,
        "title": doc.title,
        "extension": ext,
        "file_name": os.path.basename(doc.file.name or ""),
    }
    if ext in TABULAR_EXTENSIONS:
        try:
            with doc.file.open("rb") as f:
                if ext == ".csv":
                    df = pd.read_csv(f, nrows=max_rows)
                elif ext == ".json":
                    df = pd.read_json(f)
                    df = df.head(max_rows)
                else:
                    df = pd.read_excel(f, nrows=max_rows)
            meta["columns"] = list(df.columns.astype(str))
            meta["preview_rows"] = json.loads(
                df.head(max_rows).astype(str).to_json(orient="records")
            )
            meta["suggested_reader_node"] = EXT_TO_READER.get(ext)
            with doc.file.open("rb") as f2:
                if ext == ".csv":
                    full = pd.read_csv(f2)
                elif ext == ".json":
                    full = pd.read_json(f2)
                else:
                    full = pd.read_excel(f2)
            meta["row_count"] = int(len(full))
            meta["column_count"] = int(len(full.columns))
        except Exception as exc:
            meta["preview_error"] = str(exc)
            meta["text_excerpt"] = _read_text_excerpt(doc)
    else:
        meta["text_excerpt"] = _read_text_excerpt(doc)
        meta["suggested_reader_node"] = None
    return meta


def build_node_catalog() -> List[Dict[str, Any]]:
    catalog: List[Dict[str, Any]] = []
    for node in Node.objects.filter(show=True, disabled=False).select_related("category").order_by("order", "name"):
        catalog.append({
            "name": node.name,
            "html_id": node.html_id,
            "type": node.type,
            "category": node.category.name if node.category else "",
        })
    return catalog


def build_workflow_snapshot(workflow: Workflow) -> Dict[str, Any]:
    nodes = list(NodeItem.objects.filter(workflow=workflow).select_related("node"))
    edges = list(Connection.objects.filter(workflow=workflow))
    snapshot_nodes: List[Dict[str, Any]] = []
    for n in nodes:
        style = n.style_object if isinstance(n.style_object, dict) else {}
        stats = {}
        if isinstance(n.response_data, dict):
            stats = n.response_data.get("stats") or {}
        snapshot_nodes.append({
            "html_id": n.html_id,
            "name": n.name,
            "original_id": n.original_id,
            "type": n.type,
            "position": {
                "left": _pick(style, "left", "x", default="0px"),
                "top": _pick(style, "top", "y", default="0px"),
            },
            "formData_keys": list((n.formData or {}).keys()),
            "stats": stats,
        })
    return {
        "workflow_id": workflow.id,
        "workflow_name": workflow.name,
        "nodes": snapshot_nodes,
        "edges": [
            {"sourceId": e.sourceId, "targetId": e.targetId}
            for e in edges
        ],
    }


def _load_prompt_template(filename: str) -> str:
    with open(filename, encoding="utf-8") as f:
        return f.read()


def _system_prompt_start(catalog: List[Dict[str, Any]], doc_previews: List[Dict[str, Any]]) -> str:
    template = _load_prompt_template(_START_PROMPT_FILE)
    return template.format(
        catalog_json=json.dumps(catalog, indent=2),
        docs_json=json.dumps(doc_previews, indent=2),
        preview_rows=PREVIEW_ROWS,
    )


def _system_prompt_help(catalog: List[Dict[str, Any]], snapshot: Dict[str, Any]) -> str:
    template = _load_prompt_template(_HELP_PROMPT_FILE)
    return template.format(
        catalog_json=json.dumps(catalog, indent=2),
        snapshot_json=json.dumps(snapshot, indent=2),
    )


def _extract_json(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        raise AssistantGeminiError("Empty response from Gemini.")
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            data = json.loads(text[start : end + 1])
        else:
            raise AssistantGeminiError("Gemini did not return valid JSON.") from None
    if not isinstance(data, dict):
        raise AssistantGeminiError("Gemini response must be a JSON object.")
    return data


def _call_gemini(system: str, user_prompt: str) -> Dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise AssistantGeminiError("GEMINI_API_KEY is not configured on the server.")

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise AssistantGeminiError("google-genai package is not installed.") from exc

    client = genai.Client(api_key=api_key)
    full_prompt = f"{system}\n\nUser request:\n{user_prompt}"

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=full_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
    except Exception as exc:
        logger.exception("Gemini API call failed")
        raise AssistantGeminiError(f"Gemini API error: {exc}") from exc

    text = getattr(response, "text", None) or ""
    if not text and response.candidates:
        parts = response.candidates[0].content.parts
        text = "".join(getattr(p, "text", "") or "" for p in parts)
    return _extract_json(text)


def _position_style(position: Any) -> Dict[str, str]:
    if not isinstance(position, dict):
        position = {}
    left = _pick(position, "left", "x", default=80)
    top = _pick(position, "top", "y", default=120)
    try:
        left_num = int(float(str(left).replace("px", "").strip()))
    except (TypeError, ValueError):
        left_num = 80
    try:
        top_num = int(float(str(top).replace("px", "").strip()))
    except (TypeError, ValueError):
        top_num = 120
    return {"left": f"{left_num}px", "top": f"{top_num}px"}


def _unique_html_id(base: str, used: set[str]) -> str:
    ts = int(time.time() * 1000)
    for i in range(100):
        candidate = f"{base}{ts + i}"[:30]
        if candidate not in used and not NodeItem.objects.filter(html_id=candidate).exists():
            used.add(candidate)
            return candidate
    suffix = ts % 100000
    candidate = f"{base[:20]}{suffix}"[:30]
    used.add(candidate)
    return candidate


def materialize_graph(
    workflow: Workflow,
    spec: Dict[str, Any],
    *,
    primary_file_id: Optional[int] = None,
    default_reader: Optional[str] = None,
) -> Tuple[List[NodeItem], List[Connection]]:
    raw_nodes = spec.get("nodes") or []
    raw_edges = spec.get("edges") or []
    if not isinstance(raw_nodes, list):
        raw_nodes = []
    if not isinstance(raw_edges, list):
        raw_edges = []

    ref_to_html: Dict[str, str] = {}
    used_html_ids: set[str] = set()
    created_items: List[NodeItem] = []
    created_connections: List[Connection] = []

    with transaction.atomic():
        for gnode in raw_nodes:
            if not isinstance(gnode, dict):
                continue
            ref = str(_pick(gnode, "ref", "id", default=""))
            node_html_id = str(_pick(gnode, "node_html_id", "original_id", "type", default=""))
            if not node_html_id:
                continue
            template = _resolve_node_template(node_html_id)
            if template is None:
                logger.warning("Skipping unknown node type: %s", node_html_id)
                continue

            html_id = _unique_html_id(node_html_id, used_html_ids)
            if ref:
                ref_to_html[ref] = html_id

            form_data = dict(_pick(gnode, "form_data", "formData", default={}) or {})
            if node_html_id in EXT_TO_READER.values() and primary_file_id and "file_id" not in form_data:
                form_data["file_id"] = primary_file_id
            elif (
                default_reader
                and node_html_id == default_reader
                and primary_file_id
                and "file_id" not in form_data
            ):
                form_data["file_id"] = primary_file_id

            node_item = NodeItem.objects.create(
                workflow=workflow,
                node=template,
                original_name=template.name,
                original_id=template.html_id[:20],
                name=str(_pick(gnode, "name", default=template.name))[:20],
                html_id=html_id,
                icon=template.icon,
                type=template.type,
                style_object=_position_style(gnode.get("position")),
                formData=form_data,
                response_data={},
            )
            form_data["node_item_id"] = node_item.id
            node_item.formData = form_data
            node_item.save(update_fields=["formData"])
            created_items.append(node_item)

        existing_html_ids = set(
            NodeItem.objects.filter(workflow=workflow).values_list("html_id", flat=True)
        )

        def _resolve_endpoint(ref: str) -> Optional[str]:
            ref = str(ref).strip()
            if ref in ref_to_html:
                return ref_to_html[ref]
            if ref in existing_html_ids:
                return ref
            return None

        for edge in raw_edges:
            if not isinstance(edge, dict):
                continue
            source_ref = _pick(edge, "from", "source", "sourceId", default="")
            target_ref = _pick(edge, "to", "target", "targetId", default="")
            source_id = _resolve_endpoint(str(source_ref))
            target_id = _resolve_endpoint(str(target_ref))
            if not source_id or not target_id:
                continue
            conn, created = Connection.objects.get_or_create(
                workflow=workflow,
                sourceId=source_id,
                targetId=target_id,
            )
            if created or conn not in created_connections:
                created_connections.append(conn)

    return created_items, created_connections


def run_assistant(
    workflow: Workflow,
    user,
    *,
    prompt: str,
    document_ids: List[int],
    mode: str,
) -> Dict[str, Any]:
    mode = mode.strip().lower()
    prompt = validate_assistant_request(mode=mode, prompt=prompt, document_ids=document_ids)

    if workflow.user_id != user.id:
        raise AssistantValidationError("You do not have access to this workflow.", 403)

    catalog = build_node_catalog()

    if mode == "start":
        docs = load_user_documents(user, document_ids)
        previews = [preview_document(d) for d in docs]
        primary_doc = docs[0]
        primary_ext = _document_extension(primary_doc)
        default_reader = EXT_TO_READER.get(primary_ext)
        if not default_reader and primary_ext in TABULAR_EXTENSIONS:
            default_reader = "read_csv"

        system = _system_prompt_start(catalog, previews)
        gemini_out = _call_gemini(system, prompt)

        node_items, connections = materialize_graph(
            workflow,
            gemini_out,
            primary_file_id=primary_doc.id,
            default_reader=default_reader,
        )
        summary = gemini_out.get("summary") or f"Created {len(node_items)} nodes for your workflow."
        return {
            "mode": "start",
            "message": summary,
            "summary": summary,
            "request": {
                "prompt": prompt,
                "document_ids": document_ids,
                "mode": mode,
            },
            "gemini": {
                "nodes_planned": len(gemini_out.get("nodes") or []),
                "edges_planned": len(gemini_out.get("edges") or []),
            },
            "node_items": node_items,
            "connections": connections,
        }

    snapshot = build_workflow_snapshot(workflow)
    system = _system_prompt_help(catalog, snapshot)
    gemini_out = _call_gemini(system, prompt)

    message = str(gemini_out.get("message") or gemini_out.get("summary") or "No suggestions.")
    node_items: List[NodeItem] = []
    connections: List[Connection] = []
    raw_nodes = gemini_out.get("nodes") or []
    if isinstance(raw_nodes, list) and raw_nodes:
        node_items, connections = materialize_graph(workflow, gemini_out)

    return {
        "mode": "help",
        "message": message,
        "summary": gemini_out.get("summary") or "",
        "request": {
            "prompt": prompt,
            "document_ids": [],
            "mode": mode,
        },
        "gemini": {
            "nodes_added": len(node_items),
            "edges_added": len(connections),
        },
        "node_items": node_items,
        "connections": connections,
    }
