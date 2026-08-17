"""
Report node — turn the workflow into a finished PDF or Word document.

It reads what every other node on the canvas already published (their saved
formData, stats, tables and Plotly figures), assembles that into a structured
report — cover, executive summary, introduction, data sources, methodology,
charts, result tables, model metrics, findings, conclusion, appendix — and
saves it as a downloadable Document, the same way Save File does.

Two things are worth knowing about how it sits in the graph:

- It runs LAST. A Report summarizes finished work, and chart nodes are graph
  leaves, so a plain topological sort would run the report alongside them and
  it would pick up the previous run's figures. run_workflow.constants
  RUN_LAST_IDS defers it; nothing consumes a Report's output, so deferring is
  free.
- Its input port is the report's SUBJECT, not its scope. The table wired in
  becomes the primary dataset shown under Results; the rest of the report
  covers the whole workflow (or just this node's ancestry, with
  ``scope="upstream"``), because a report about one table and none of the
  charts around it is not a report.

Generation is opt-in via ``execute_report``, for the same reason write_sql
guards its writes: every panel save runs the handler, and regenerating a
document — including a paid Gemini call — on each keystroke-driven save would
be both slow and expensive. The Generate button sets the flag, and a workflow
run sets it too.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional

from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.data.save_file import DATA_DOCUMENTS_COLLECTION_ID
from node_editor.utils.reporting import (
    build_narrative,
    collect_report_model,
    render_docx,
    render_pdf,
)
from node_editor.utils.reporting.sections import resolve_sections

logger = logging.getLogger(__name__)

VALID_FORMATS = ("pdf", "docx")
EXTENSIONS = {"pdf": ".pdf", "docx": ".docx"}
MIME_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def normalize_format(raw: Any) -> str:
    fmt = str(raw or "").strip().lower()
    if not fmt:
        return "pdf"
    if fmt in ("word", "doc"):
        fmt = "docx"
    if fmt not in VALID_FORMATS:
        raise ValueError(
            f'Unsupported report format "{raw}". Expected one of: {", ".join(VALID_FORMATS)}.'
        )
    return fmt


def resolve_file_stem(form_data: dict, node_item: NodeItem) -> str:
    """A safe filename stem from the node's config, falling back to its id."""
    raw = str(form_data.get("file_name") or "").strip()
    if not raw:
        raw = str(form_data.get("title") or "").strip()
    if raw:
        for ext in EXTENSIONS.values():
            if raw.lower().endswith(ext):
                raw = raw[: -len(ext)]
                break
        stem = re.sub(r"[^\w.\- ]+", "", raw).strip().strip(".")
        stem = re.sub(r"\s+", "_", stem)
        if stem:
            return stem[:80]
    return node_item.html_id


def _existing_document(node_item: NodeItem, collection) -> Optional[Document]:
    """
    Reuse this node's own previous report so regenerating replaces it.

    Matched only by the file_id this node recorded itself — never by title,
    which could silently adopt and overwrite a document the user uploaded.
    Same rule as save_file._resolve_existing_document.
    """
    response = node_item.response_data or {}
    file_id = response.get("file_id")
    if file_id:
        return Document.objects.filter(id=file_id, collection=collection).first()
    return None


def _persist_report(node_item: NodeItem, content: bytes, *, stem: str, fmt: str) -> Document:
    filename = f"{stem}{EXTENSIONS[fmt]}"
    collection = Collection.objects.get(id=DATA_DOCUMENTS_COLLECTION_ID)
    file_content = ContentFile(content, name=filename)

    existing = _existing_document(node_item, collection)
    if existing is not None:
        if existing.title != stem:
            existing.title = stem
        existing.file.save(filename, file_content, save=True)
        return existing

    return Document.objects.create(title=stem, file=file_content, collection=collection)


def report(form_data: dict) -> dict:
    """
    Build response_data for the Report node.

    Without ``execute_report`` this is a config-only save that preserves the
    previously generated document, so editing the title or toggling a section
    never re-renders (or re-bills a Gemini call).
    """
    try:
        node_item_id = form_data.get("node_item_id")
        if node_item_id is None:
            raise ValueError("node_item_id is required.")

        if not form_data.get("execute_report"):
            return {"preserve_previous_output": True}

        node_item = NodeItem.objects.select_related("workflow", "parent").get(id=node_item_id)
        workflow = node_item.workflow

        fmt = normalize_format(form_data.get("format"))
        sections = resolve_sections(form_data)

        model = collect_report_model(workflow, node_item, form_data)
        if not model.has_content:
            return {
                "pipeline_status": "error",
                "message": (
                    "There is nothing to report on yet. Add nodes to the workflow and run "
                    "them, then generate the report."
                ),
                "error": "The workflow has no completed nodes to report on.",
            }

        narrative = build_narrative(
            model,
            use_ai=bool(form_data.get("use_ai", True)),
            instructions=str(form_data.get("ai_instructions") or ""),
        )

        chart_theme = "canvas" if str(form_data.get("chart_theme") or "") == "canvas" else "print"
        renderer = render_pdf if fmt == "pdf" else render_docx
        content = renderer(model, narrative, sections=sections, chart_theme=chart_theme)

        stem = resolve_file_stem(form_data, node_item)
        document = _persist_report(node_item, content, stem=stem, fmt=fmt)

        payload: Dict[str, Any] = {
            "file_id": document.id,
            "file_url": document.file.url,
            "file_title": document.title,
            "file_name": stem,
            "format": fmt,
            "mime_type": MIME_TYPES[fmt],
            "size_bytes": len(content),
            "report": {
                # Title, subtitle, author and workflow are echoed back rather
                # than left to the panel's own form state: the panel draws a
                # preview of the cover from these, and after someone edits the
                # subtitle without regenerating, the form says one thing while
                # the document on disk says another. What is reported is what
                # was rendered.
                "title": model.title,
                "subtitle": model.subtitle,
                "author": model.author,
                "workflow_name": model.workflow_name,
                "generated_at": model.generated_at.isoformat(),
                "sections": [key for key, enabled in sections.items() if enabled],
                "source_count": len(model.sources),
                "step_count": len(model.steps),
                "chart_count": len(model.charts),
                "table_count": len(model.tables) + (1 if model.primary_dataset else 0),
                "metric_count": len(model.metrics),
                "node_count": model.node_count,
                "narrative_by": narrative.generated_by,
                "chart_theme": chart_theme,
            },
            "executive_summary": narrative.executive_summary,
            "findings": narrative.findings,
            "conclusion": narrative.conclusion,
            "stats": {
                "rows": model.primary_dataset.total_rows if model.primary_dataset else 0,
                "columns": model.primary_dataset.total_columns if model.primary_dataset else 0,
                "column_names": model.primary_dataset.columns if model.primary_dataset else [],
            },
            "message": (
                f'Generated a {fmt.upper()} report covering {model.node_count} node(s), '
                f"{len(model.charts)} chart(s) and {len(model.tables)} table(s)."
            ),
        }
        if model.warnings:
            payload["warnings"] = model.warnings
        if narrative.error:
            # The document still generated — say why the prose is the plainer
            # rules-written version rather than failing the node over it.
            payload["narrative_error"] = narrative.error
        if narrative.usage:
            payload["_usage"] = narrative.usage
        return payload

    except NodeItem.DoesNotExist:
        raise ValueError(f"NodeItem with id {form_data.get('node_item_id')} does not exist.")
    except Collection.DoesNotExist:
        raise ValueError(f"Collection with id {DATA_DOCUMENTS_COLLECTION_ID} does not exist.")
    except ValueError:
        raise
    except Exception as exc:
        logger.exception("Report generation failed node_item_id=%s", form_data.get("node_item_id"))
        raise RuntimeError(f"An error occurred: {exc}") from exc
