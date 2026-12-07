"""
Save Document node — turn a table of text back into a document.

The mirror of Text Loader. That node takes a .txt, .pdf or .docx apart into
rows; this one puts rows back together into a .txt, .pdf or .docx. Between the
two sits everything else in Text AI, which is the point: clean a contract,
redact it, annotate it, then hand back something a person can open.

Terminal node — it has an input and no output, like Save File.

One decision about what the document says, three about how it looks
--------------------------------------------------------------------
``document_blocks`` turns the frame into an ordered list of titles, headings
and paragraphs. The three renderers then lay that same list out for their own
format. Keeping them apart is what lets the tests prove all three formats say
the same thing, rather than checking each one's bytes and hoping.

Headings change, they do not repeat
------------------------------------
A heading column emits a heading when its value *changes*, not once per row.
Text Loader hands over one row per paragraph, each carrying the file it came
from; a heading per row would put the filename above every paragraph. This way
twelve segments from two files produce two headings.

Escaping is not optional here
------------------------------
ReportLab's Paragraph parses a small HTML dialect, so a document containing
``if a < b`` or ``Marks & Spencer`` either renders wrong or raises from inside
the parser. Text arriving here has been through a cleaner, a classifier or a
person, and any of them can produce an angle bracket. Every string is escaped
before it reaches a flowable.
"""
from __future__ import annotations

import io
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.data.get_api import persist_node_parquet
from node_editor.utils.plotly_table import table_preview_payload

FORMATS = ("txt", "pdf", "docx")
DEFAULT_FORMAT = "txt"
EXTENSIONS = {"txt": ".txt", "pdf": ".pdf", "docx": ".docx"}
CONTENT_TYPES = {
    "txt": "text/plain",
    "pdf": "application/pdf",
    "docx": (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    ),
}

DEFAULT_TEXT_COLUMN = "text"

#: Where Save File puts its exports, so both nodes' output lands in one place.
DATA_DOCUMENTS_COLLECTION_ID = 4

#: A4 with 18mm margins, matching the Report node's page furniture so two
#: documents from the same workflow do not look like they came from different
#: applications.
PAGE_MARGIN_MM = 18

#: Block kinds ``document_blocks`` can emit.
BLOCK_TITLE = "title"
BLOCK_HEADING = "heading"
BLOCK_BODY = "body"
BLOCK_PAGE_BREAK = "page_break"

#: Blank line between paragraphs in the plain-text rendering.
TXT_PARAGRAPH_SEPARATOR = "\n\n"

#: Characters that cannot appear in a file name on the platforms this runs on.
_UNSAFE_FILENAME = re.compile(r"[^\w.\- ]+")

#: A paragraph break is a blank line; a single newline stays a line break
#: inside the paragraph.
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")

#: Longer than this in one cell and the document stops being a document. The
#: limit is generous — a whole novel is about 3MB of text — and exists so a
#: runaway upstream node fails with a sentence rather than an out-of-memory.
MAX_TEXT_CHARS = 5_000_000


class SaveDocumentError(ValueError):
    """A configuration this node cannot run. Message is user-facing."""


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("1", "true", "yes", "on"):
            return True
        if normalized in ("0", "false", "no", "off", ""):
            return False
        return default
    return bool(value)


def resolve_format(form_data: dict) -> str:
    fmt = str(form_data.get("format") or DEFAULT_FORMAT).strip().lower()
    if fmt not in FORMATS:
        raise SaveDocumentError(
            f'Unknown document format "{fmt}". Available: {", ".join(FORMATS)}.'
        )
    return fmt


def resolve_file_stem(form_data: dict, fallback: str = "document") -> str:
    """A safe file name without its extension.

    The extension is stripped if the user typed one, so choosing PDF after
    typing "contract.docx" does not produce "contract.docx.pdf".
    """
    raw = str(
        form_data.get("file_name") or form_data.get("filename") or "",
    ).strip()
    if raw:
        for extension in EXTENSIONS.values():
            if raw.lower().endswith(extension):
                raw = raw[: -len(extension)]
                break
        stem = _UNSAFE_FILENAME.sub("", raw).strip().strip(".")
        if stem:
            return stem
    return fallback


def text_like_columns(df: pd.DataFrame) -> List[str]:
    return [
        column for column in df.columns
        if pd.api.types.is_string_dtype(df[column])
        or isinstance(df[column].dtype, pd.CategoricalDtype)
        or df[column].dtype == object
    ]


def resolve_text_column(df: pd.DataFrame, form_data: dict) -> str:
    """Which column holds the prose. Prefers one called "text"."""
    requested = form_data.get("text_column")
    if requested:
        if requested not in df.columns:
            raise SaveDocumentError(
                f'Column "{requested}" is not in the input data. '
                f'Available: {", ".join(str(c) for c in df.columns)}.'
            )
        return str(requested)

    candidates = text_like_columns(df)
    if not candidates:
        raise SaveDocumentError("The input data has no text column to write.")
    return DEFAULT_TEXT_COLUMN if DEFAULT_TEXT_COLUMN in candidates else candidates[0]


def resolve_heading_column(df: pd.DataFrame, form_data: dict) -> Optional[str]:
    requested = form_data.get("heading_column")
    if not requested:
        return None
    if requested not in df.columns:
        raise SaveDocumentError(
            f'Heading column "{requested}" is not in the input data. '
            f'Available: {", ".join(str(c) for c in df.columns)}.'
        )
    return str(requested)


# --------------------------------------------------------------------------- #
# What the document says
# --------------------------------------------------------------------------- #

def split_paragraphs(text: str) -> List[str]:
    """One cell into paragraphs. A blank line starts a new one.

    A single newline is left alone: in "Dear Sir,\\nI write to..." the break is
    part of the sentence, and turning it into a paragraph would double-space a
    letter.
    """
    return [
        block.strip() for block in _PARAGRAPH_SPLIT.split(text) if block.strip()
    ]


def document_blocks(df: pd.DataFrame, form_data: dict) -> Tuple[List[dict], Dict[str, Any]]:
    """The document as an ordered list of blocks, plus what it is made of.

    Pure: no rendering, no I/O. The three renderers all read this, so a change
    to what the document says cannot land in one format and miss the others.
    """
    text_column = resolve_text_column(df, form_data)
    heading_column = resolve_heading_column(df, form_data)
    title = str(form_data.get("title") or "").strip()
    page_break = _as_bool(form_data.get("page_break_between_sections"), False)

    blocks: List[dict] = []
    if title:
        blocks.append({"kind": BLOCK_TITLE, "text": title})

    rows_written = 0
    rows_skipped = 0
    current_heading: Optional[str] = None
    sections = 0

    for position in range(len(df)):
        value = df[text_column].iloc[position]
        text = value if isinstance(value, str) else ("" if pd.isna(value) else str(value))
        paragraphs = split_paragraphs(text[:MAX_TEXT_CHARS])
        if not paragraphs:
            # A blank row is a gap in the source, not a blank page. Counted so
            # the panel can say how many were left out.
            rows_skipped += 1
            continue

        if heading_column is not None:
            heading_value = df[heading_column].iloc[position]
            heading = (
                heading_value if isinstance(heading_value, str)
                else ("" if pd.isna(heading_value) else str(heading_value))
            ).strip()
            # Only when it changes — Text Loader hands over many rows per file,
            # and a heading on each would be the filename twelve times.
            if heading and heading != current_heading:
                if page_break and sections:
                    blocks.append({"kind": BLOCK_PAGE_BREAK})
                blocks.append({"kind": BLOCK_HEADING, "text": heading})
                current_heading = heading
                sections += 1

        for paragraph in paragraphs:
            blocks.append({"kind": BLOCK_BODY, "text": paragraph})
        rows_written += 1

    if not rows_written:
        raise SaveDocumentError(
            f'Every row of "{text_column}" is empty, so there is nothing to '
            f"write. Check that the column is the right one."
        )

    body_blocks = [block for block in blocks if block["kind"] == BLOCK_BODY]
    stats = {
        "text_column": text_column,
        "heading_column": heading_column,
        "title": title or None,
        "rows": int(len(df)),
        "rows_written": rows_written,
        "rows_skipped": rows_skipped,
        "sections": sections,
        "paragraphs": len(body_blocks),
        "characters": sum(len(block["text"]) for block in body_blocks),
    }
    return blocks, stats


# --------------------------------------------------------------------------- #
# How it looks
# --------------------------------------------------------------------------- #

def render_txt(blocks: Sequence[dict]) -> bytes:
    """Plain text, UTF-8.

    A title is underlined with = and a heading with -, which is both readable
    in a terminal and valid Markdown, so the file keeps its structure if
    anything downstream decides to treat it as Markdown. Page breaks have no
    meaning here and are dropped.
    """
    parts: List[str] = []
    for block in blocks:
        kind, text = block["kind"], block.get("text", "")
        if kind == BLOCK_TITLE:
            parts.append(f"{text}\n{'=' * len(text)}")
        elif kind == BLOCK_HEADING:
            parts.append(f"{text}\n{'-' * len(text)}")
        elif kind == BLOCK_BODY:
            parts.append(text)
    return (TXT_PARAGRAPH_SEPARATOR.join(parts) + "\n").encode("utf-8")


def _pdf_markup(text: str) -> str:
    """Escape for ReportLab, then put the line breaks back as its own tag.

    Order matters: escaping after inserting <br/> would turn the tag into
    &lt;br/&gt; and print it.
    """
    from xml.sax.saxutils import escape

    return escape(text).replace("\n", "<br/>")


def render_pdf(blocks: Sequence[dict], title: Optional[str] = None) -> Tuple[bytes, int]:
    """A paginated PDF. Returns the bytes and how many pages it came to."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
    )

    styles = getSampleStyleSheet()
    body_style = ParagraphStyle(
        "SaveDocumentBody",
        parent=styles["BodyText"],
        spaceAfter=8,
        leading=14,
    )

    buffer = io.BytesIO()
    margin = PAGE_MARGIN_MM * mm
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=margin,
        title=title or "",
    )

    flowables: List[Any] = []
    for block in blocks:
        kind = block["kind"]
        if kind == BLOCK_PAGE_BREAK:
            flowables.append(PageBreak())
            continue
        markup = _pdf_markup(block.get("text", ""))
        if kind == BLOCK_TITLE:
            flowables.append(Paragraph(markup, styles["Title"]))
            flowables.append(Spacer(1, 6))
        elif kind == BLOCK_HEADING:
            flowables.append(Paragraph(markup, styles["Heading2"]))
        else:
            flowables.append(Paragraph(markup, body_style))

    document.build(flowables)
    buffer.seek(0)
    # ``page`` is the last page number the template drew, which is the page
    # count. Read after build, because before it there is nothing to count.
    return buffer.read(), int(getattr(document, "page", 1) or 1)


def render_docx(blocks: Sequence[dict]) -> bytes:
    """A Word document with real heading styles.

    Real styles rather than bold text, so Word's navigation pane and any
    generated table of contents work — which is most of the reason to choose
    .docx over .pdf in the first place.
    """
    from docx import Document as DocxDocument
    from docx.enum.text import WD_BREAK

    document = DocxDocument()
    for block in blocks:
        kind = block["kind"]
        if kind == BLOCK_PAGE_BREAK:
            document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        elif kind == BLOCK_TITLE:
            document.add_heading(block.get("text", ""), level=0)
        elif kind == BLOCK_HEADING:
            document.add_heading(block.get("text", ""), level=1)
        else:
            document.add_paragraph(block.get("text", ""))

    buffer = io.BytesIO()
    document.save(buffer)
    buffer.seek(0)
    return buffer.read()


# --------------------------------------------------------------------------- #
# Building the file
# --------------------------------------------------------------------------- #

def build_document(df: pd.DataFrame, form_data: dict) -> Tuple[bytes, Dict[str, Any]]:
    """The whole node as one pure function: a frame in, a file's bytes out.

    Pure apart from the rendering libraries, so a Save Code export writes the
    same file this node does rather than a paraphrase of it.
    """
    fmt = resolve_format(form_data)

    # Checked before the column is resolved: an empty frame's columns come back
    # as float64 whatever they were meant to hold, so resolving first reports
    # "no text column" for a table whose real problem is that it is empty.
    if len(df) == 0:
        raise SaveDocumentError("There is nothing to save — the input table is empty.")

    blocks, stats = document_blocks(df, form_data)

    pages = None
    if fmt == "txt":
        content = render_txt(blocks)
    elif fmt == "pdf":
        content, pages = render_pdf(blocks, stats.get("title"))
    else:
        content = render_docx(blocks)

    stats = {
        **stats,
        "format": fmt,
        "extension": EXTENSIONS[fmt],
        "bytes": len(content),
    }
    if pages is not None:
        stats["pages"] = pages
    return content, stats


# --------------------------------------------------------------------------- #
# Node plumbing
# --------------------------------------------------------------------------- #

def _empty_init_response(message: str) -> dict:
    return {
        "stats": {"rows": 0, "columns": 0, "column_names": []},
        "file_id": None,
        "message": message,
    }


def _read_parent_frame(node_item: NodeItem) -> pd.DataFrame:
    parent_response = (node_item.parent.response_data or {}) if node_item.parent else {}
    parquet_file_id = parent_response.get("parquet_file_id")
    if parquet_file_id is None:
        raise SaveDocumentError("No input data. Run the parent node first.")
    parquet_doc = Document.objects.get(id=parquet_file_id)
    with parquet_doc.file.open(mode="rb") as handle:
        return pd.read_parquet(handle)


def _resolve_existing_document(node_item: NodeItem, collection) -> Optional[Document]:
    """Reuse this node's own previous export, so repeated saves replace one
    document instead of piling up copies.

    Only ever matched by the file_id this node itself recorded. Matching on
    title would let the node adopt — and then overwrite — an unrelated document
    that happens to share a name, including one the user uploaded.
    """
    file_id = (node_item.response_data or {}).get("file_id")
    if file_id:
        return Document.objects.filter(id=file_id, collection=collection).first()
    return None


def _node_response(df: pd.DataFrame, form_data: dict, parquet_doc: Document, **extra) -> dict:
    return {
        **table_preview_payload(df, form_data),
        "stats": {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
        },
        "parquet_file_id": parquet_doc.id,
        "parquet_file_url": parquet_doc.file.url,
        "parquet_file_title": parquet_doc.title,
        **extra,
    }


def init_save_document_from_parent(node_item: NodeItem) -> dict:
    """On connection: copy the parent's frame through so the panel can offer
    real column names before anything has been written."""
    if not node_item.parent:
        return _empty_init_response("No parent connected.")

    try:
        df = _read_parent_frame(node_item)
    except SaveDocumentError as exc:
        return _empty_init_response(str(exc))
    except Document.DoesNotExist:
        return _empty_init_response("Parent parquet document not found.")

    out_doc = persist_node_parquet(node_item, df)
    response = _node_response(df, node_item.formData, out_doc, file_id=None)
    response["text_columns_available"] = text_like_columns(df)
    return response


def save_document(form_data: dict) -> dict:
    """Dispatcher entry (original_id: save_document)."""
    try:
        node_item = NodeItem.objects.get(id=form_data.get("node_item_id"))

        if not node_item.parent:
            raise SaveDocumentError(
                "No input data. Connect this node to the text you want to save."
            )

        df = _read_parent_frame(node_item)
        content, stats = build_document(df, form_data)

        stem = resolve_file_stem(form_data, node_item.html_id)
        filename = f"{stem}{stats['extension']}"
        stats["file_name"] = stem

        try:
            collection = Collection.objects.get(id=DATA_DOCUMENTS_COLLECTION_ID)
        except Collection.DoesNotExist:
            raise SaveDocumentError(
                f"Documents collection {DATA_DOCUMENTS_COLLECTION_ID} does not exist."
            )

        file_content = ContentFile(content, name=filename)
        existing = _resolve_existing_document(node_item, collection)
        if existing:
            existing.title = stem
            existing.file.save(filename, file_content, save=True)
            document = existing
        else:
            document = Document.objects.create(
                title=stem, file=file_content, collection=collection,
            )

        out_doc = persist_node_parquet(node_item, df)
        result = _node_response(
            df, form_data, out_doc,
            file_id=document.id,
            file_url=document.file.url,
            file_title=document.title,
            file_name=filename,
            content_type=CONTENT_TYPES[stats["format"]],
        )
        result["document_stats"] = stats
        result["text_columns_available"] = text_like_columns(df)
        return result
    except NodeItem.DoesNotExist:
        raise SaveDocumentError(
            f"NodeItem with id {form_data.get('node_item_id')} does not exist."
        )
    except Document.DoesNotExist:
        raise SaveDocumentError("Parquet document for input data does not exist.")
    except SaveDocumentError:
        raise
    except Exception as exc:
        raise RuntimeError(f"An error occurred: {exc}") from exc
