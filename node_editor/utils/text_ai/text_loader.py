"""
Text Loader node — read a .txt, .pdf or .docx document into a table of text.

Every other source node in the editor produces a dataframe, and everything
downstream (parquet hand-off, plotly preview, Save File, the Text AI nodes that
follow this one) is built around that shape. So this node does not invent a
"text" data type: it extracts the document's text and returns it as a table of
segments, one row per segment, with the same parquet artifact and preview
payload a Read CSV produces.

What a segment is depends on ``split_mode``:

- ``document``  one row holding the whole document (the default — "load this
               file" should give you the file, not a chopping strategy you
               didn't ask for).
- ``page``      one row per PDF page. Formats with no page structure (.txt,
               .docx) have exactly one page, so this collapses to ``document``
               for them rather than failing.
- ``paragraph`` one row per blank-line-separated block, page numbers preserved.
- ``chunk``     fixed-size character windows with overlap, cut across the whole
               document — the shape a retrieval/embedding step downstream wants.

Extraction is per format and deliberately thin:

- ``.txt``/``.md``  decoded as UTF-8 with a BOM-tolerant codec, falling back to
                    latin-1 so a mis-encoded export still loads instead of
                    raising (the text is what the user came for; refusing the
                    whole file over one bad byte is not an improvement).
- ``.pdf``          pypdf's text extraction, page by page. Scanned PDFs hold
                    images, not text, and legitimately extract to nothing —
                    that is reported as an explicit error rather than an empty
                    table, because an empty table downstream looks like a bug.
- ``.docx``         python-docx, walking the body in document order so table
                    cells land between the paragraphs that surround them
                    instead of being appended at the end (or dropped, which is
                    what iterating ``doc.paragraphs`` alone would do).
"""
from __future__ import annotations

import io
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from django.core.files.base import ContentFile
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.parquet_io import (
    dataframe_to_parquet_buffer,
    get_parquet_collection,
)
from node_editor.utils.plotly_table import table_preview_payload

#: Extensions this node knows how to read, mapped to the format label reported
#: back to the panel. Kept as a mapping rather than a set because ``.md`` and
#: ``.txt`` share one reader but the panel should still say which was loaded.
SUPPORTED_EXTENSIONS: Dict[str, str] = {
    ".txt": "txt",
    ".md": "txt",
    ".pdf": "pdf",
    ".docx": "docx",
}

SPLIT_MODES = ("document", "page", "paragraph", "chunk")
DEFAULT_SPLIT_MODE = "document"

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 100
MIN_CHUNK_SIZE = 50
MAX_CHUNK_SIZE = 20000

#: How much of each segment the plotly preview shows. The parquet keeps the
#: full text — this only stops one 40-page segment from rendering as a single
#: unreadable cell in the panel.
PREVIEW_TEXT_CHARS = 300

#: How much of the document itself travels back to the panel as readable prose.
#: The table preview answers "what will the next node receive"; it shortens every
#: cell and shows five rows, so it cannot also answer "what does this document
#: actually say". This excerpt does, and is capped because response_data is
#: stored per node and shipped with the workflow on every load.
PREVIEW_EXCERPT_CHARS = 4000

#: Columns of the emitted table, in order. Stable because downstream nodes
#: (and generated Save Code exports) address them by name.
OUTPUT_COLUMNS = ("segment_index", "source", "page", "text", "characters", "words")

#: One extracted unit of the source: its 1-based page number (None for formats
#: with no pages) and its text.
_Page = Tuple[Optional[int], str]

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n+")
_WORD = re.compile(r"\S+")


class TextLoaderError(ValueError):
    """A document this node cannot turn into text. Message is user-facing."""


# --------------------------------------------------------------------------- #
# Text normalization
# --------------------------------------------------------------------------- #

def normalize_text(raw: str) -> str:
    """Unify line endings and drop the control characters extraction leaves behind.

    PDF extraction in particular emits form feeds at page joins and the odd
    NUL; parquet stores those happily and then they surface as mojibake in a
    preview or a downstream LLM prompt. Tabs and newlines are kept — they carry
    the document's layout.
    """
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    # Form feed is how PDF extraction marks a page join, and the non-breaking
    # space is what Word writes between a number and its unit — both read as
    # ordinary whitespace to a person and as a stray glyph to everything else.
    text = text.replace("\x0c", "\n").replace("\xa0", " ")
    return "".join(ch for ch in text if ch in "\n\t" or ch >= " ")


def count_words(text: str) -> int:
    return len(_WORD.findall(text))


# --------------------------------------------------------------------------- #
# Per-format extraction
# --------------------------------------------------------------------------- #

def extract_txt(handle) -> List[_Page]:
    """Decode a plain-text file. One page, because .txt has no page structure."""
    raw = handle.read()
    if isinstance(raw, str):
        return [(None, normalize_text(raw))]
    # utf-8-sig strips the BOM Windows editors write; latin-1 cannot fail, so a
    # file in some other single-byte encoding still loads (mangled accents beat
    # a hard error on a node whose whole job is "give me the text").
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return [(None, normalize_text(text))]


_LINE_PADDING = re.compile(r"[ \t]{2,}")


def _collapse_layout_padding(text: str) -> str:
    """Squash the positional padding layout-mode extraction adds to each line.

    Applied only to PDF text. A .txt file's indentation is content — a pasted
    code sample, a hand-made table — and is left alone; a PDF's is an artifact
    of where the glyphs sit on the page, and would otherwise survive into every
    downstream prompt as runs of meaningless spaces.
    """
    return "\n".join(_LINE_PADDING.sub(" ", line).strip() for line in text.split("\n"))


def _pdf_page_text(page) -> str:
    """One PDF page's text, with its paragraph breaks intact.

    pypdf's default extraction emits a newline per visual line and nothing
    between paragraphs, so a PDF reached `paragraph` split mode as a single
    unsplittable block and quietly produced page-sized segments instead.
    Layout mode reconstructs the page's vertical whitespace — which is exactly
    where the paragraph breaks are — at the cost of the line padding
    _collapse_layout_padding takes back off. Falls back to the default mode,
    because layout reconstruction can fail on a page whose text plain
    extraction still reads.
    """
    try:
        return _collapse_layout_padding(page.extract_text(extraction_mode="layout") or "")
    except Exception:
        return page.extract_text() or ""


def extract_pdf(handle) -> List[_Page]:
    """Extract each PDF page's text, 1-based page numbers preserved."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - depends on the deployment
        raise TextLoaderError(
            "Reading PDF files needs the 'pypdf' package, which is not installed "
            "on this server."
        ) from exc

    data = handle.read()
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            # An empty password covers the common "owner password only" case
            # (printing/copying restricted, reading not). Anything else needs a
            # password this node has no field for, so say so plainly.
            try:
                opened = reader.decrypt("")
            except Exception:
                opened = 0
            if not opened:
                raise TextLoaderError(
                    "This PDF is password protected, so its text cannot be read."
                )
        pages = [
            (index, normalize_text(_pdf_page_text(page)))
            for index, page in enumerate(reader.pages, start=1)
        ]
    except TextLoaderError:
        raise
    except Exception as exc:
        raise TextLoaderError(f"This PDF could not be read: {exc}") from exc

    if not pages:
        raise TextLoaderError("This PDF has no pages.")
    return pages


def _docx_table_text(table) -> str:
    """A docx table as text: cells tab-separated, rows newline-separated."""
    rows = []
    for row in table.rows:
        cells = [" ".join(cell.text.split()) for cell in row.cells]
        if any(cells):
            rows.append("\t".join(cells))
    return "\n".join(rows)


def extract_docx(handle) -> List[_Page]:
    """Extract a .docx in body order — paragraphs and tables interleaved.

    ``doc.paragraphs`` skips tables entirely and ``doc.tables`` gives no
    position, so neither alone reproduces the document. Walking the body
    element keeps a table where the reader would expect to find it.
    """
    try:
        from docx import Document as DocxDocument
        from docx.oxml.ns import qn
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:  # pragma: no cover - depends on the deployment
        raise TextLoaderError(
            "Reading Word files needs the 'python-docx' package, which is not "
            "installed on this server."
        ) from exc

    try:
        document = DocxDocument(io.BytesIO(handle.read()))
    except Exception as exc:
        raise TextLoaderError(
            f"This Word file could not be read: {exc}. Note that the older .doc "
            f"format is not supported — save it as .docx first."
        ) from exc

    blocks: List[str] = []
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            text = Paragraph(child, document).text.strip()
            if text:
                blocks.append(text)
        elif child.tag == qn("w:tbl"):
            text = _docx_table_text(Table(child, document))
            if text:
                blocks.append(text)

    # Blank line between blocks so paragraph mode can split them back apart.
    return [(None, normalize_text("\n\n".join(blocks)))]


EXTRACTORS = {
    "txt": extract_txt,
    "pdf": extract_pdf,
    "docx": extract_docx,
}


def document_extension(document: Document) -> str:
    """Lowercased extension, preferring the stored file over the Wagtail title.

    Wagtail routinely stores a document titled "Q3 report" whose file is
    ``q3_report_a8Kd2.pdf``; the file name is the one that always carries the
    real extension.
    """
    stored = os.path.splitext(getattr(document.file, "name", "") or "")[1]
    if stored:
        return stored.lower()
    return os.path.splitext(document.title or "")[1].lower()


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #

def resolve_split_mode(form_data: dict) -> str:
    mode = str(form_data.get("split_mode") or DEFAULT_SPLIT_MODE).strip().lower()
    return mode if mode in SPLIT_MODES else DEFAULT_SPLIT_MODE


def resolve_chunk_settings(form_data: dict) -> Tuple[int, int]:
    """Chunk size and overlap, clamped to a range that can actually terminate.

    An overlap greater than or equal to the size would make each window start
    at or before the previous one, so the loop never advances — clamping is
    what keeps a bad config a bad result instead of a hung worker.
    """
    def _as_int(key: str, default: int) -> int:
        try:
            return int(form_data.get(key, default))
        except (TypeError, ValueError):
            return default

    size = _as_int("chunk_size", DEFAULT_CHUNK_SIZE)
    size = max(MIN_CHUNK_SIZE, min(size, MAX_CHUNK_SIZE))

    overlap = _as_int("chunk_overlap", DEFAULT_CHUNK_OVERLAP)
    overlap = max(0, min(overlap, size - 1))
    return size, overlap


def chunk_text(text: str, size: int, overlap: int) -> List[str]:
    """Fixed-size character windows advancing by ``size - overlap``."""
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + size, length)
        chunks.append(text[start:end])
        if end >= length:
            break
        start = end - overlap
    return chunks


def split_pages(pages: List[_Page], form_data: dict) -> List[_Page]:
    """Turn extracted pages into the node's output segments."""
    mode = resolve_split_mode(form_data)

    if mode == "page":
        return list(pages)

    if mode == "paragraph":
        segments: List[_Page] = []
        for page_number, text in pages:
            for block in _PARAGRAPH_BREAK.split(text):
                segments.append((page_number, block))
        return segments

    joined = "\n\n".join(text for _, text in pages)
    if mode == "chunk":
        size, overlap = resolve_chunk_settings(form_data)
        return [(None, chunk) for chunk in chunk_text(joined, size, overlap)]

    return [(None, joined)]


# --------------------------------------------------------------------------- #
# Table assembly
# --------------------------------------------------------------------------- #

def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "on")
    return bool(value)


def build_dataframe(segments: List[_Page], source: str, form_data: dict) -> pd.DataFrame:
    """Assemble the output table, applying the whitespace/empty-row options."""
    strip_whitespace = _as_bool(form_data.get("strip_whitespace"), True)
    drop_empty = _as_bool(form_data.get("drop_empty_segments"), True)

    rows: List[Dict[str, Any]] = []
    for page_number, text in segments:
        if strip_whitespace:
            text = text.strip()
        if drop_empty and not text.strip():
            continue
        rows.append({
            "segment_index": len(rows),
            "source": source,
            "page": page_number,
            "text": text,
            "characters": len(text),
            "words": count_words(text),
        })

    df = pd.DataFrame(rows, columns=list(OUTPUT_COLUMNS))
    # `page` is null for formats with no pages, so it has to be a nullable
    # integer dtype: a plain object column of ints-and-Nones is exactly the
    # mixed-type shape parquet_io has to rewrite to text, which would then make
    # a downstream filter on page number compare strings.
    df["page"] = pd.array(df["page"], dtype="Int64")
    df["segment_index"] = df["segment_index"].astype("int64")
    df["characters"] = df["characters"].astype("int64")
    df["words"] = df["words"].astype("int64")
    df["source"] = df["source"].astype("string")
    df["text"] = df["text"].astype("string")
    return df


def build_text_excerpt(pages: List[_Page]) -> Dict[str, Any]:
    """The document's own text, capped, for the panel's reader.

    Built from the extracted pages rather than from the output frame, so it
    reads the same whatever the split mode is: chunking repeats its overlap in
    every window, and paragraph mode drops the blank lines between blocks —
    neither is what the document says.
    """
    document_text = "\n\n".join(text for _, text in pages).strip()
    return {
        "text": document_text[:PREVIEW_EXCERPT_CHARS],
        "characters": len(document_text),
        "truncated": len(document_text) > PREVIEW_EXCERPT_CHARS,
    }


def preview_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """The frame the plotly table renders — same rows, text truncated."""
    if df.empty:
        return df
    preview = df.copy()
    preview["text"] = preview["text"].map(
        lambda value: value if len(value) <= PREVIEW_TEXT_CHARS
        else f"{value[:PREVIEW_TEXT_CHARS]}…"
    )
    return preview


# --------------------------------------------------------------------------- #
# Parquet artifact
# --------------------------------------------------------------------------- #

def write_parquet_document(df: pd.DataFrame, node_item: NodeItem) -> Document:
    """Persist ``df`` as this node's one parquet document, replacing any previous one.

    Same identity rule as every other source node: the document is titled after
    the node's html_id, so re-running replaces it instead of leaving a new file
    behind on every run.
    """
    parquet_buffer = dataframe_to_parquet_buffer(df)
    collection = get_parquet_collection()
    parquet_filename = f"{node_item.html_id}.parquet"

    existing = Document.objects.filter(
        title=node_item.html_id, collection=collection
    ).first()
    parquet_file = ContentFile(parquet_buffer.read(), name=parquet_filename)

    if existing:
        existing.file.save(parquet_filename, parquet_file, save=True)
        return existing
    return Document.objects.create(
        title=node_item.html_id, file=parquet_file, collection=collection
    )


# --------------------------------------------------------------------------- #
# Node handler
# --------------------------------------------------------------------------- #

def text_loader(form_data: dict) -> Dict[str, Any]:
    """Load a text/PDF/Word document into a table of text segments."""
    document_id = form_data.get("file_id")
    node_item_id = form_data.get("node_item_id")

    if not document_id:
        raise TextLoaderError("Select a text, PDF or Word file to load.")

    try:
        source_doc = Document.objects.get(id=document_id)
    except Document.DoesNotExist:
        raise TextLoaderError(f"Document with id {document_id} does not exist.")

    try:
        node_item = NodeItem.objects.get(id=node_item_id)
    except NodeItem.DoesNotExist:
        raise TextLoaderError(f"NodeItem with id {node_item_id} does not exist.")

    extension = document_extension(source_doc)
    file_type = SUPPORTED_EXTENSIONS.get(extension)
    if file_type is None:
        raise TextLoaderError(
            f'"{source_doc.title}" is a {extension or "no-extension"} file. '
            f"This node reads {', '.join(sorted(SUPPORTED_EXTENSIONS))} files."
        )

    with source_doc.file.open(mode="rb") as handle:
        pages = EXTRACTORS[file_type](handle)

    if not any(text.strip() for _, text in pages):
        # The common cause for a PDF is a scan: the pages hold images, and
        # there is no text layer to extract. Returning an empty table here
        # would surface much later as "why is my workflow empty?".
        detail = (
            " If it is a scanned document, its pages are images and need OCR first."
            if file_type == "pdf" else ""
        )
        raise TextLoaderError(f'No text could be read from "{source_doc.title}".{detail}')

    segments = split_pages(pages, form_data)
    df = build_dataframe(segments, source_doc.title, form_data)

    if df.empty:
        raise TextLoaderError(
            f'"{source_doc.title}" produced no text segments with the current '
            f"split settings."
        )

    parquet_doc = write_parquet_document(df, node_item)

    total_characters = int(df["characters"].sum())
    page_count = sum(1 for _, text in pages if text.strip())

    return {
        **table_preview_payload(preview_dataframe(df), form_data),
        "stats": {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "column_names": list(df.columns),
        },
        "text_stats": {
            "segments": int(len(df)),
            "characters": total_characters,
            "words": int(df["words"].sum()),
            "pages": page_count,
            "longest_segment": int(df["characters"].max()),
        },
        "text_preview": build_text_excerpt(pages),
        "file_type": file_type,
        "file_name": source_doc.title,
        "split_mode": resolve_split_mode(form_data),
        "parquet_file_id": parquet_doc.id,
        "parquet_file_url": parquet_doc.file.url,
        "parquet_file_title": parquet_doc.title,
    }
