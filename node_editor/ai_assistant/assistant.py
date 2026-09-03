"""
AI workflow assistant — Gemini-powered graph generation and help.

Pipeline: validate → build_context → build_prompt → Gemini → apply_result
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
from django.db import transaction
from wagtail.documents.models import Document

from node_editor.models import Connection, Node, NodeItem, Workflow
from node_editor.utils.node_schemas import default_form_data
from node_editor.utils.node_schemas import field_schema as node_field_shape
from node_editor.utils.node_templates import resolve_node_template

from .connection_rules import evaluate_connection
from .node_field_schema import NODE_FIELD_SCHEMA, missing_required_fields

logger = logging.getLogger(__name__)

RUZIVOFLOW_DATA_COLLECTION_ID = 4
ALLOWED_EXTENSIONS = frozenset(
    {".json", ".csv", ".xlsx", ".xls", ".txt", ".pdf", ".md", ".docx"}
)
TABULAR_EXTENSIONS = frozenset({".json", ".csv", ".xlsx", ".xls"})

EXT_TO_READER = {
    ".csv": "read_csv",
    ".xlsx": "read_excel",
    ".xls": "read_excel",
    ".json": "read_json",
    # Prose formats. Before Text Loader existed these had no reader at all, so
    # attaching a PDF told the Planner about the file and gave it nothing that
    # could open one — it would reach for read_csv and build a workflow that
    # failed on the first node.
    ".txt": "text_loader",
    ".md": "text_loader",
    ".pdf": "text_loader",
    ".docx": "text_loader",
}

PROMPT_MIN = 20
PROMPT_MAX = 2000
PREVIEW_ROWS = 10

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MAX_CORRECTION_ATTEMPTS = 2

# Visible node-editor canvas for a 1440×900 viewport (~930×800 px workflow panel).
CANVAS_WIDTH = 930
CANVAS_HEIGHT = 800
CANVAS_PADDING = 20
NODE_ESTIMATE_WIDTH = 200
NODE_ESTIMATE_HEIGHT = 88

_PROMPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROMPT_FILE = os.path.join(_PROMPTS_DIR, "prompt.txt")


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


def validate_assistant_request(*, prompt: str) -> str:
    text = (prompt or "").strip()
    if not text:
        raise AssistantValidationError("prompt is required.")
    if len(text) < PROMPT_MIN or len(text) > PROMPT_MAX:
        raise AssistantValidationError(
            f"Prompt must be between {PROMPT_MIN} and {PROMPT_MAX} characters."
        )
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
    """First ``limit`` characters of the document, as text.

    PDF and Word files are containers, not text: decoding their bytes directly
    yields a header and then binary noise, which is what the Planner used to be
    shown of an attached report. Text Loader already knows how to open both, so
    the excerpt comes from the same extractor the workflow itself would use —
    and falls back to a raw decode if extraction fails, since a rough excerpt
    is still better context than none.
    """
    from node_editor.utils.text_ai.text_loader import (
        SUPPORTED_EXTENSIONS,
        EXTRACTORS,
        document_extension,
    )

    file_type = SUPPORTED_EXTENSIONS.get(document_extension(doc))
    if file_type in ("pdf", "docx"):
        try:
            with doc.file.open("rb") as f:
                pages = EXTRACTORS[file_type](f)
            text = "\n\n".join(page_text for _, page_text in pages).strip()
            return text[:limit] + ("\n…(truncated)" if len(text) > limit else "")
        except Exception:
            logger.warning("Text extraction failed for document %s", doc.id, exc_info=True)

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
        meta["suggested_reader_node"] = EXT_TO_READER.get(ext)
    return meta


def _required_field_names(schema: Dict[str, List]) -> set:
    names = set(schema.get("required", []))
    for group in schema.get("required_one_of", []):
        names.update(group)
    return names


def build_node_catalog(user=None) -> List[Dict[str, Any]]:
    """
    Catalog handed to the Planner: node types to pick from, plus (for nodes
    with a NODE_FIELD_SCHEMA entry) a required_fields hint so it knows which
    fields on a step are worth filling in, and required_field_shapes — each
    of those fields' own JSON-schema property (type/items/enum/stepOptions)
    pulled from node_schemas.py. That shape is what lets the Planner build a
    correctly-structured aggregation_rules entry or flip the right
    cleaning_pipeline step to enabled, without handing it every other,
    already-defaulted field on the node (the old single-shot catalog's
    mistake). Builder (plan_to_spec + materialize_graph) fills everything
    else from node_schemas.default_form_data() and flags anything still
    missing afterwards via missing_required_fields() — none of this is the
    source of truth for validation, only a hint.
    """
    from pricing.entitlements import node_disabled_for_user

    catalog: List[Dict[str, Any]] = []
    for node in Node.objects.filter(show=True).select_related("category").order_by("order", "name"):
        if node_disabled_for_user(user, node.html_id):
            continue
        entry = {
            "name": node.name,
            "html_id": node.html_id,
            "type": node.type,
            "category": node.category.name if node.category else "",
        }
        schema = NODE_FIELD_SCHEMA.get(node.html_id)
        if schema:
            entry["required_fields"] = schema
            shapes = {}
            for field in _required_field_names(schema):
                shape = node_field_shape(node.html_id, field)
                if shape:
                    shapes[field] = shape
            if shapes:
                entry["required_field_shapes"] = shapes
        catalog.append(entry)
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


def build_context(
    workflow: Workflow,
    user,
    *,
    document_ids: List[int],
) -> Dict[str, Any]:
    catalog = build_node_catalog(user)
    docs = load_user_documents(user, document_ids) if document_ids else []
    previews = [preview_document(d) for d in docs]
    snapshot = build_workflow_snapshot(workflow)

    primary_doc = docs[0] if docs else None
    default_reader = None
    if primary_doc is not None:
        primary_ext = _document_extension(primary_doc)
        default_reader = EXT_TO_READER.get(primary_ext)
        if not default_reader and primary_ext in TABULAR_EXTENSIONS:
            default_reader = "read_csv"

    return {
        "catalog": catalog,
        "docs": docs,
        "previews": previews,
        "snapshot": snapshot,
        "document_ids": list(document_ids),
        "primary_file_id": primary_doc.id if primary_doc is not None else None,
        "default_reader": default_reader,
    }


def _load_prompt_template() -> str:
    with open(_PROMPT_FILE, encoding="utf-8") as f:
        return f.read()


def build_prompt(context: Dict[str, Any]) -> str:
    template = _load_prompt_template()
    return template.format(
        catalog_json=json.dumps(context["catalog"], indent=2),
        docs_json=json.dumps(context["previews"], indent=2),
        snapshot_json=json.dumps(context["snapshot"], indent=2),
        preview_rows=PREVIEW_ROWS,
        canvas_width=CANVAS_WIDTH,
        canvas_height=CANVAS_HEIGHT,
        canvas_padding=CANVAS_PADDING,
        node_width=NODE_ESTIMATE_WIDTH,
        node_height=NODE_ESTIMATE_HEIGHT,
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


def _call_gemini(
    system: str, user_prompt: str, *, usage_sink: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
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

    if usage_sink is not None:
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            usage_sink.append(
                {
                    "prompt_tokens": getattr(usage, "prompt_token_count", 0) or 0,
                    "completion_tokens": getattr(usage, "candidates_token_count", 0) or 0,
                    "total_tokens": getattr(usage, "total_token_count", 0) or 0,
                }
            )

    text = getattr(response, "text", None) or ""
    if not text and response.candidates:
        parts = response.candidates[0].content.parts
        text = "".join(getattr(p, "text", "") or "" for p in parts)
    return _extract_json(text)


def _parse_position_pixels(
    position: Any,
    *,
    default_left: int = 80,
    default_top: int = 120,
) -> Tuple[int, int]:
    if not isinstance(position, dict):
        position = {}
    left = _pick(position, "left", "x", default=default_left)
    top = _pick(position, "top", "y", default=default_top)
    try:
        left_num = int(float(str(left).replace("px", "").strip()))
    except (TypeError, ValueError):
        left_num = default_left
    try:
        top_num = int(float(str(top).replace("px", "").strip()))
    except (TypeError, ValueError):
        top_num = default_top
    return left_num, top_num


def _fit_positions_to_canvas(positions: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Translate/scale a batch of node positions so the group fits the canvas."""
    if not positions:
        return positions

    pad = CANVAS_PADDING
    inner_right = CANVAS_WIDTH - pad - NODE_ESTIMATE_WIDTH
    inner_bottom = CANVAS_HEIGHT - pad - NODE_ESTIMATE_HEIGHT
    if inner_right < pad or inner_bottom < pad:
        return [(pad, pad) for _ in positions]

    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    min_x, min_y = min(xs), min(ys)
    max_x = max(x + NODE_ESTIMATE_WIDTH for x in xs)
    max_y = max(y + NODE_ESTIMATE_HEIGHT for y in ys)
    box_w = max(max_x - min_x, 1)
    box_h = max(max_y - min_y, 1)
    avail_w = inner_right - pad + 1
    avail_h = inner_bottom - pad + 1

    scale = 1.0
    if box_w > avail_w or box_h > avail_h:
        scale = min(avail_w / box_w, avail_h / box_h, 1.0)

    fitted: List[Tuple[int, int]] = []
    for x, y in positions:
        nx = int((x - min_x) * scale + pad)
        ny = int((y - min_y) * scale + pad)
        nx = max(pad, min(nx, inner_right))
        ny = max(pad, min(ny, inner_bottom))
        fitted.append((nx, ny))
    return fitted


def _position_style(
    position: Any,
    *,
    fitted_xy: Optional[Tuple[int, int]] = None,
) -> Dict[str, str]:
    if fitted_xy is not None:
        left_num, top_num = fitted_xy
    else:
        left_num, top_num = _fit_positions_to_canvas([_parse_position_pixels(position)])[0]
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


def _validate_edges(
    raw_edges: List[Dict[str, Any]],
    *,
    resolve_ref: Callable[[str], Optional[str]],
    resolve_type: Callable[[str], Optional[str]],
    target_incoming: Dict[str, List[str]],
) -> Tuple[List[Tuple[str, str, str, str]], List[Dict[str, str]]]:
    """Shared connection-rule validation core, used both as a DB-free pre-flight
    check (find_invalid_edges) and as materialize_graph's final gate before a
    Connection row is created. resolve_ref maps an edge's raw from/to ref to a
    resolved node id (or None if unresolvable — such edges are silently
    skipped, matching historical behavior); resolve_type maps that resolved id
    to a canonical node type for the rule lookup. target_incoming is mutated
    in place as edges are accepted, so cardinality rules see prior edges too.

    Returns (accepted, rejected): accepted is a list of
    (source_ref, target_ref, source_id, target_id) for edges that passed;
    rejected is [{"from", "to", "reason"}, ...] for edges that didn't.
    """
    accepted: List[Tuple[str, str, str, str]] = []
    rejected: List[Dict[str, str]] = []

    for edge in raw_edges:
        if not isinstance(edge, dict):
            continue
        source_ref = str(_pick(edge, "from", "source", "sourceId", default=""))
        target_ref = str(_pick(edge, "to", "target", "targetId", default=""))
        source_id = resolve_ref(source_ref)
        target_id = resolve_ref(target_ref)
        if not source_id or not target_id:
            continue

        existing_sources = target_incoming.get(target_id, [])
        allowed, reason = evaluate_connection(
            resolve_type(source_id),
            resolve_type(target_id),
            (resolve_type(s) for s in existing_sources),
        )
        if not allowed:
            rejected.append({"from": source_ref, "to": target_ref, "reason": reason or ""})
            continue

        target_incoming.setdefault(target_id, []).append(source_id)
        accepted.append((source_ref, target_ref, source_id, target_id))

    return accepted, rejected


def find_invalid_edges(spec: Dict[str, Any], snapshot: Dict[str, Any]) -> List[Dict[str, str]]:
    """Pure pre-flight check: same rules as materialize_graph's edge gate, run
    against Gemini's raw proposed spec with no DB writes. Used by run_assistant
    to detect bad connections before anything is persisted, so it can ask
    Gemini to self-correct instead of silently dropping them later."""
    raw_nodes = spec.get("nodes") or []
    raw_edges = spec.get("edges") or []
    if not isinstance(raw_nodes, list):
        raw_nodes = []
    if not isinstance(raw_edges, list):
        raw_edges = []

    ref_to_type: Dict[str, str] = {}
    for gnode in raw_nodes:
        if not isinstance(gnode, dict):
            continue
        ref = str(_pick(gnode, "ref", "id", default=""))
        node_html_id = str(_pick(gnode, "node_html_id", "original_id", "type", default=""))
        if not ref or not node_html_id:
            continue
        template = resolve_node_template(node_html_id)
        if template is not None:
            ref_to_type[ref] = template.html_id

    existing_types: Dict[str, str] = {}
    for n in snapshot.get("nodes") or []:
        html_id = n.get("html_id")
        original_id = n.get("original_id")
        if html_id and original_id:
            existing_types[html_id] = original_id

    def _resolve_ref(ref: str) -> Optional[str]:
        ref = str(ref).strip()
        if ref in ref_to_type or ref in existing_types:
            return ref
        return None

    def _resolve_type(node_id: str) -> Optional[str]:
        return ref_to_type.get(node_id) or existing_types.get(node_id)

    target_incoming: Dict[str, List[str]] = {}
    for e in snapshot.get("edges") or []:
        target = e.get("targetId")
        if target:
            target_incoming.setdefault(target, []).append(e.get("sourceId"))

    _, rejected = _validate_edges(
        raw_edges,
        resolve_ref=_resolve_ref,
        resolve_type=_resolve_type,
        target_incoming=target_incoming,
    )
    return rejected


def _build_correction_prompt(
    original_prompt: str,
    prior_spec: Dict[str, Any],
    invalid_edges: List[Dict[str, str]],
) -> str:
    errors = "\n".join(f'- {e["from"]} -> {e["to"]}: {e["reason"]}' for e in invalid_edges)
    return (
        f"{original_prompt}\n\n"
        "Your previous JSON response proposed connections that violate the connection "
        "rules and cannot be created:\n"
        f"{errors}\n\n"
        "Return a corrected, COMPLETE JSON response (same schema as before) that fixes "
        "these specific connections — remove the invalid wire, or restructure so each "
        "target's inputs respect the rules (e.g. chain single-input nodes sequentially "
        "instead of fanning multiple sources into one). Keep every other node and edge "
        "from your previous response unchanged unless it also needs to shift to fix this.\n\n"
        "Your previous response:\n"
        f"{json.dumps(prior_spec, indent=2)}"
    )


_PLAN_LAYOUT_COLS = 4
_PLAN_LAYOUT_X_GAP = 240
_PLAN_LAYOUT_Y_GAP = 160


def _default_step_positions(count: int) -> List[Dict[str, int]]:
    """Rough grid layout for a freshly-planned batch of steps — the Planner never
    proposes pixel coordinates (that's an instantiation detail, not a planning
    one), so Builder lays them out itself. materialize_graph's own
    _fit_positions_to_canvas() rescales/clamps this into the visible canvas
    afterwards, so this only needs to keep steps visually distinct and roughly
    in reading order, not already in-bounds."""
    return [
        {
            "left": CANVAS_PADDING + (i % _PLAN_LAYOUT_COLS) * _PLAN_LAYOUT_X_GAP,
            "top": CANVAS_PADDING + (i // _PLAN_LAYOUT_COLS) * _PLAN_LAYOUT_Y_GAP,
        }
        for i in range(count)
    ]


def plan_to_spec(plan: Dict[str, Any]) -> Dict[str, Any]:
    """
    Builder: turn the Planner's Workflow Plan (an ordered list of steps —
    {ref, node_html_id, purpose, from, form_data}) into the {"nodes": [...],
    "edges": [...]} shape materialize_graph/find_invalid_edges already
    consume. Pure structural translation: no node-type validation and no
    connection-rule checks here (find_invalid_edges right after this call is
    the Validator for that).

    form_data is passed through as-is, untouched — materialize_graph layers
    node_schemas.default_form_data() underneath whatever a step provides, so
    a step only ever needs to specify values it's actually confident about
    (typically the required fields a schema default can't supply, like real
    column names): everything else is filled in deterministically. A step
    with no form_data at all still gets a fully-defaulted node; it just may
    be flagged incomplete afterwards if a required field was never set.
    """
    raw_steps = plan.get("steps") or []
    if not isinstance(raw_steps, list):
        raw_steps = []

    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, str]] = []
    positions = _default_step_positions(len(raw_steps))

    for i, step in enumerate(raw_steps):
        if not isinstance(step, dict):
            continue
        ref = str(_pick(step, "ref", "id", default="")).strip()
        node_html_id = str(_pick(step, "node_html_id", "type", default="")).strip()
        if not ref or not node_html_id:
            continue

        form_data = step.get("form_data")
        if not isinstance(form_data, dict):
            form_data = {}

        name = str(_pick(step, "name", default="")).strip()

        nodes.append({
            "ref": ref,
            "node_html_id": node_html_id,
            "name": name,
            "position": positions[i],
            "form_data": form_data,
        })

        sources = step.get("from") or []
        if not isinstance(sources, list):
            sources = [sources]
        for source_ref in sources:
            source_ref = str(source_ref).strip()
            if source_ref:
                edges.append({"from": source_ref, "to": ref})

    return {"nodes": nodes, "edges": edges}


def materialize_graph(
    workflow: Workflow,
    spec: Dict[str, Any],
    *,
    primary_file_id: Optional[int] = None,
    default_reader: Optional[str] = None,
) -> Tuple[List[NodeItem], List[Connection], List[Dict[str, str]], List[Dict[str, Any]]]:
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
    incomplete_nodes: List[Dict[str, Any]] = []

    pending_nodes: List[Dict[str, Any]] = []
    for gnode in raw_nodes:
        if not isinstance(gnode, dict):
            continue
        node_html_id = str(_pick(gnode, "node_html_id", "original_id", "type", default=""))
        if not node_html_id:
            continue
        template = resolve_node_template(node_html_id)
        if template is None:
            logger.warning("Skipping unknown node type: %s", node_html_id)
            continue
        pending_nodes.append(gnode)

    fitted_positions = _fit_positions_to_canvas(
        [_parse_position_pixels(gnode.get("position")) for gnode in pending_nodes]
    )

    with transaction.atomic():
        for idx, gnode in enumerate(pending_nodes):
            ref = str(_pick(gnode, "ref", "id", default=""))
            node_html_id = str(_pick(gnode, "node_html_id", "original_id", "type", default=""))
            template = resolve_node_template(node_html_id)
            if template is None:
                continue

            html_id = _unique_html_id(node_html_id, used_html_ids)
            if ref:
                ref_to_html[ref] = html_id

            # Start from the schema's known defaults, then layer Gemini's output on
            # top — Gemini only has to specify the fields it actually cares about
            # (usually just the required ones) instead of the full argument set.
            form_data = {
                **default_form_data(node_html_id),
                **(dict(_pick(gnode, "form_data", "formData", default={}) or {})),
            }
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
                name=(str(_pick(gnode, "name", default="")).strip() or template.name)[:15],
                html_id=html_id,
                icon=template.icon,
                type=template.type,
                style_object=_position_style(gnode.get("position"), fitted_xy=fitted_positions[idx]),
                formData=form_data,
                response_data={},
            )
            form_data["node_item_id"] = node_item.id
            node_item.formData = form_data
            node_item.save(update_fields=["formData"])
            created_items.append(node_item)

            missing = missing_required_fields(template.html_id, form_data)
            if missing:
                incomplete_nodes.append({
                    "html_id": html_id,
                    "name": node_item.name,
                    "missing": missing,
                })

        # condition_router steps set their OWN true_branch/false_branch using the
        # Planner's step refs (e.g. "n2"), not the generated html_id — a ref is
        # only resolvable once every step in this batch has been created, since a
        # router is typically listed before the steps it points to. Remap those
        # refs to the real html_id now that ref_to_html is complete, so the stored
        # values match the Connection rows created below (condition_router.py's
        # run-time check compares true_branch/false_branch against exactly those
        # direct downstream connections, and the node panel's dropdown shows
        # whatever html_id is stored here).
        for node_item in created_items:
            if node_item.original_id != "condition_router":
                continue
            form_data = node_item.formData or {}
            changed = False
            for branch_key in ("true_branch", "false_branch"):
                branch_refs = form_data.get(branch_key)
                if not isinstance(branch_refs, list):
                    continue
                remapped = [ref_to_html.get(str(r).strip(), r) for r in branch_refs]
                if remapped != branch_refs:
                    form_data[branch_key] = remapped
                    changed = True
            if changed:
                node_item.formData = form_data
                node_item.save(update_fields=["formData"])

        existing_html_ids = set(
            NodeItem.objects.filter(workflow=workflow).values_list("html_id", flat=True)
        )
        # html_id -> canonical node type (e.g. "read_csv"), for both pre-existing and
        # newly-created nodes, used to look up connection rules by type rather than
        # by the ai-generated per-instance html_id.
        html_id_to_type: Dict[str, str] = dict(
            NodeItem.objects.filter(workflow=workflow).values_list("html_id", "original_id")
        )

        def _resolve_endpoint(ref: str) -> Optional[str]:
            ref = str(ref).strip()
            if ref in ref_to_html:
                return ref_to_html[ref]
            if ref in existing_html_ids:
                return ref
            return None

        # Seed with connections that already exist in the DB so cardinality rules
        # (e.g. "merge accepts 2 incoming wires") account for prior edges too.
        target_incoming: Dict[str, List[str]] = {}
        for conn in Connection.objects.filter(workflow=workflow):
            target_incoming.setdefault(conn.targetId, []).append(conn.sourceId)

        accepted, rejected_edges = _validate_edges(
            raw_edges,
            resolve_ref=_resolve_endpoint,
            resolve_type=lambda node_id: html_id_to_type.get(node_id),
            target_incoming=target_incoming,
        )
        for source_ref, target_ref, source_id, target_id in accepted:
            conn, created = Connection.objects.get_or_create(
                workflow=workflow,
                sourceId=source_id,
                targetId=target_id,
            )
            if created or conn not in created_connections:
                created_connections.append(conn)
        for rejected in rejected_edges:
            logger.warning(
                "Rejecting AI-proposed edge %s -> %s: %s",
                rejected["from"], rejected["to"], rejected["reason"],
            )

    return created_items, created_connections, rejected_edges, incomplete_nodes


def apply_result(
    workflow: Workflow,
    spec: Dict[str, Any],
    context: Dict[str, Any],
    *,
    prompt: str,
    correction_attempts: int = 0,
) -> Dict[str, Any]:
    """spec is Builder's output (plan_to_spec), carrying the Planner's message/
    summary — never Gemini's raw response. Canvas stage: materialize it and
    shape the API response."""
    node_items: List[NodeItem] = []
    connections: List[Connection] = []
    rejected_edges: List[Dict[str, str]] = []
    incomplete_nodes: List[Dict[str, Any]] = []
    raw_nodes = spec.get("nodes") or []
    if isinstance(raw_nodes, list) and raw_nodes:
        node_items, connections, rejected_edges, incomplete_nodes = materialize_graph(
            workflow,
            spec,
            primary_file_id=context.get("primary_file_id"),
            default_reader=context.get("default_reader"),
        )

    summary = str(spec.get("summary") or "")
    message = str(
        spec.get("message")
        or summary
        or (f"Created {len(node_items)} nodes for your workflow." if node_items else "No suggestions.")
    )
    if not summary and node_items:
        summary = f"Created {len(node_items)} nodes for your workflow."
    # run_assistant already gave the Planner a chance to self-correct any connection-rule
    # violation before calling materialize_graph (see the correction loop there), so
    # by this point a rejection means the correction attempts didn't fully resolve it.
    # It's still never persisted (materialize_graph's own gate is the final backstop),
    # but isn't worth a chat warning — full detail stays in gemini.edges_rejected.
    if incomplete_nodes:
        details = "; ".join(f"{n['name']} (missing {', '.join(n['missing'])})" for n in incomplete_nodes)
        message += f"\n\n**Note:** {len(incomplete_nodes)} node(s) still need configuration before they'll run — {details}"

    return {
        "message": message,
        "summary": summary,
        "request": {
            "prompt": prompt,
            "document_ids": context.get("document_ids") or [],
        },
        "gemini": {
            "nodes_planned": len(spec.get("nodes") or []),
            "edges_planned": len(spec.get("edges") or []),
            "nodes_added": len(node_items),
            "edges_added": len(connections),
            "edges_rejected": rejected_edges,
            "nodes_incomplete": incomplete_nodes,
            "correction_attempts": correction_attempts,
        },
        "node_items": node_items,
        "connections": connections,
    }


def run_assistant(
    workflow: Workflow,
    user,
    *,
    prompt: str,
    document_ids: List[int],
) -> Dict[str, Any]:
    """
    Planner -> Builder -> Validator -> Canvas.

    Planner (Gemini, via build_prompt's template) only decides what the
    workflow should do: a "Workflow Plan" — an ordered list of steps
    ({ref, node_html_id, purpose, from}) with no argument values. Builder
    (plan_to_spec + materialize_graph, both deterministic) turns that into
    real NodeItem/Connection rows: catalog lookup, schema defaults
    (node_schemas.default_form_data), required-field validation
    (missing_required_fields), and connection-rule enforcement
    (evaluate_connection) all happen here, never inside the Planner call.
    Keeping argument values out of the Plan entirely is the point: Gemini
    can't hallucinate a wrong column name or enum value for a field it was
    never asked to fill in.
    """
    prompt = validate_assistant_request(prompt=prompt)

    if workflow.user_id != user.id:
        raise AssistantValidationError("You do not have access to this workflow.", 403)

    context = build_context(workflow, user, document_ids=document_ids)
    system = build_prompt(context)
    usage_events: List[Dict[str, Any]] = []
    plan = _call_gemini(system, prompt, usage_sink=usage_events)
    spec = plan_to_spec(plan)

    # Give the Planner a chance to fix its own connection-rule violations before
    # anything is persisted, instead of just materializing a graph with
    # silently-dropped edges. Re-validated against the same rules
    # materialize_graph enforces, so a plan that passes here is guaranteed to
    # keep every edge it proposed.
    attempts = 0
    invalid_edges = find_invalid_edges(spec, context["snapshot"])
    while invalid_edges and attempts < MAX_CORRECTION_ATTEMPTS:
        attempts += 1
        logger.info(
            "AI assistant correction attempt %d/%d for workflow_id=%s: %s",
            attempts, MAX_CORRECTION_ATTEMPTS, workflow.id, invalid_edges,
        )
        correction_prompt = _build_correction_prompt(prompt, plan, invalid_edges)
        plan = _call_gemini(system, correction_prompt, usage_sink=usage_events)
        spec = plan_to_spec(plan)
        invalid_edges = find_invalid_edges(spec, context["snapshot"])

    # message/summary are the Planner's to write; everything else in spec came
    # from Builder, not from Gemini directly.
    spec["message"] = plan.get("message")
    spec["summary"] = plan.get("summary")

    result = apply_result(workflow, spec, context, prompt=prompt, correction_attempts=attempts)
    result["_usage"] = {
        "prompt_tokens": sum(e["prompt_tokens"] for e in usage_events),
        "completion_tokens": sum(e["completion_tokens"] for e in usage_events),
        "total_tokens": sum(e["total_tokens"] for e in usage_events),
        "model_name": GEMINI_MODEL,
    }
    return result
