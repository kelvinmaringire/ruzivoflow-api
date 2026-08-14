"""
Send Mail node — email the upstream node's output as an attachment.

This is the delivery end of a workflow. It takes whatever the node before it
produced and puts it in someone's inbox:

- A **Report** upstream hands over a finished PDF/DOCX. That file is attached
  byte-for-byte — it was already rendered, and re-deriving it here would risk
  sending something subtly different from what the Report panel shows.
- A **table** upstream (any data node) is serialized on the way out, in the
  format the user picked: CSV, JSON or Excel. Same three formats as Save File,
  produced by the same pandas calls, so "email it" and "save it" never disagree
  about what the file looks like.

Both cases are reached through one input port typed ``attachment`` (see
node_connection_rules.json), which "table" and "document" both widen into. One
port rather than two because the node takes exactly one thing to send, and a
two-port node would have let someone wire a table AND a report into it and then
wonder which one went out.

The node's own output is the upstream table passed through unchanged, so
``Aggregation → Send Mail → Save File`` works and the send sits mid-pipeline
rather than truncating it. When the upstream was a Report there is no table to
pass through, so it publishes a one-row delivery receipt instead — which is
what makes ``Report → Send Mail → Save File`` a send log.

Sending is opt-in via ``execute_send``, and more strictly than write_sql's or
report's equivalent: saving a node panel PUTs its formData, which runs this
handler. A node that mailed on every save would send a copy of the report to
the client each time someone fixed a typo in the subject line. There is no
undo on a delivered email, so the flag is set in exactly two places — the
panel's Send button, and run_workflow's _prepare_form_data for a workflow or
scheduled run.
"""
from __future__ import annotations

import io
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.mail import gmail
from node_editor.utils.mail.signature import footer_contact, signature_html, signature_text
from node_editor.utils.plotly_table import table_preview_payload

logger = logging.getLogger(__name__)

#: Table serialization formats, matching save_file.VALID_FORMATS so the two
#: nodes produce identical files for identical data.
TABLE_FORMATS = ("csv", "json", "excel")
TABLE_EXTENSIONS = {"csv": ".csv", "json": ".json", "excel": ".xlsx"}
TABLE_MIME_TYPES = {
    "csv": "text/csv",
    "json": "application/json",
    "excel": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}

DOCUMENT_MIME_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}

#: original_id values that mean "the upstream node emits a document, not a table".
REPORT_TYPES = frozenset({"report", "Report"})


# --------------------------------------------------------------------------
# Configuration normalization
# --------------------------------------------------------------------------

def normalize_attachment_format(raw: Any) -> str:
    """The table serialization format, defaulting to the most portable one."""
    fmt = str(raw or "").strip().lower()
    if not fmt:
        return "csv"
    if fmt in ("xlsx", "xls"):
        fmt = "excel"
    if fmt not in TABLE_FORMATS:
        raise ValueError(
            f'Unsupported attachment format "{raw}". Expected one of: {", ".join(TABLE_FORMATS)}.'
        )
    return fmt


def resolve_file_stem(form_data: dict, node_item: NodeItem) -> str:
    """A safe filename stem for a serialized table, falling back to the node id."""
    raw = str(form_data.get("attachment_name") or "").strip()
    if raw:
        for ext in (*TABLE_EXTENSIONS.values(), ".xls"):
            if raw.lower().endswith(ext):
                raw = raw[: -len(ext)]
                break
        stem = re.sub(r"[^\w.\- ]+", "", raw).strip().strip(".")
        stem = re.sub(r"\s+", "_", stem)
        if stem:
            return stem[:80]
    return node_item.html_id


def _clean(value: Any) -> str:
    return str(value or "").strip()


def _subject(form_data: dict) -> str:
    subject = _clean(form_data.get("subject"))
    if not subject:
        raise ValueError("Subject is required.")
    # A newline in a header would let a crafted subject inject further headers
    # (Bcc: someone-else) into the message. Collapsed rather than rejected —
    # a pasted multi-line subject is a mistake, not an attack, and folding it
    # to one line is what the user meant.
    return re.sub(r"\s*[\r\n]+\s*", " ", subject)[:400]


# --------------------------------------------------------------------------
# Upstream resolution
# --------------------------------------------------------------------------

def _upstream_node(node_item: NodeItem) -> Optional[NodeItem]:
    return node_item.parent


def _upstream_document(upstream: NodeItem) -> Optional[Document]:
    """
    The rendered file a Report upstream published, or None.

    Only a real ``file_id`` on the upstream's response_data counts — that is
    the id the Report node recorded for the document it itself wrote.
    """
    response = upstream.response_data or {}
    file_id = response.get("file_id")
    if not file_id:
        return None
    return Document.objects.filter(id=file_id).first()


def _upstream_dataframe(form_data: dict) -> Optional[pd.DataFrame]:
    """The upstream table, or None when the upstream published no parquet."""
    from node_editor.utils.miscellaneous.python_code.node import _load_input_dataframe

    df, err = _load_input_dataframe(form_data)
    if err is not None:
        return None
    return df


def _report_attachment_name(upstream: NodeItem, document: Document) -> str:
    """
    What the report should be CALLED in the recipient's inbox.

    Preferred over document.filename because Django's storage de-duplicates on
    write: regenerating a report saves over the same Document, but a name
    collision in MEDIA_ROOT gets a random suffix, so the stored file can end up
    as "q1_review_ff3ZQxz.pdf". The Report node records the stem the user
    actually chose (file_name) and the format alongside it — that pair is the
    name they expect to see attached, every time.
    """
    response = upstream.response_data or {}
    stem = str(response.get("file_name") or "").strip()
    fmt = str(response.get("format") or "").strip().lower()
    extension = {"pdf": ".pdf", "docx": ".docx"}.get(fmt, "")
    if stem and extension:
        return f"{stem}{extension}"
    return document.filename or document.title


def _document_attachment(upstream: NodeItem, document: Document) -> Dict[str, Any]:
    name = _report_attachment_name(upstream, document)
    extension = ""
    for ext in DOCUMENT_MIME_TYPES:
        if name.lower().endswith(ext):
            extension = ext
            break
    with document.file.open(mode="rb") as handle:
        content = handle.read()
    return {
        "filename": name,
        "content": content,
        "mime_type": DOCUMENT_MIME_TYPES.get(extension, "application/octet-stream"),
        "source": "report",
    }


def serialize_table(df: pd.DataFrame, fmt: str, stem: str) -> Dict[str, Any]:
    """A table as attachment bytes, using save_file's exact pandas calls."""
    if fmt == "json":
        content = df.to_json(orient="records").encode("utf-8")
    elif fmt == "excel":
        buffer = io.BytesIO()
        df.to_excel(buffer, index=False, engine="openpyxl")
        buffer.seek(0)
        content = buffer.read()
    else:
        content = df.to_csv(index=False).encode("utf-8")

    return {
        "filename": f"{stem}{TABLE_EXTENSIONS[fmt]}",
        "content": content,
        "mime_type": TABLE_MIME_TYPES[fmt],
        "source": "table",
    }


def resolve_attachment(
    form_data: dict,
    node_item: NodeItem,
) -> Tuple[Optional[Dict[str, Any]], Optional[pd.DataFrame], str]:
    """
    Work out what to attach.

    Returns ``(attachment, dataframe, kind)`` where kind is "report", "table"
    or "none". ``dataframe`` is the upstream table when there was one, so the
    caller can pass it through as this node's output.

    ``attach_output=False`` sends a plain message with no attachment — a
    "the pipeline finished" notification, which is a real use of this node.
    """
    if not form_data.get("attach_output", True):
        return None, _upstream_dataframe(form_data), "none"

    upstream = _upstream_node(node_item)
    if upstream is None:
        raise ValueError(
            "Nothing to attach. Connect a Report or a table to this node's left "
            "port, or turn off \"Attach the upstream output\" to send just a message."
        )

    if upstream.original_id in REPORT_TYPES:
        document = _upstream_document(upstream)
        if document is None:
            raise ValueError(
                "The upstream Report has not generated a document yet. Press "
                "Generate report on that node first, then send."
            )
        return _document_attachment(upstream, document), None, "report"

    df = _upstream_dataframe(form_data)
    if df is None:
        raise ValueError(
            "No input data. Run the upstream node first — there is nothing to attach yet."
        )
    if df.empty:
        raise ValueError(
            "The upstream table is empty. There is nothing to attach; run the "
            "upstream node again or turn off the attachment."
        )

    fmt = normalize_attachment_format(form_data.get("attachment_format"))
    stem = resolve_file_stem(form_data, node_item)
    return serialize_table(df, fmt, stem), df, "table"


# --------------------------------------------------------------------------
# Body
# --------------------------------------------------------------------------

_PARAGRAPH_STYLE = "margin:0 0 12px;font-size:14px;line-height:1.6;color:#0f172a;"


def build_bodies(message: str, attachment: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    """
    The text and HTML bodies: the user's own message, then the signature.

    The user's message is treated as plain text in both — it is escaped before
    going into the HTML alternative, so a message that happens to contain
    ``<`` or ``&`` reads the same in both halves and cannot inject markup into
    the mail we send on their behalf.
    """
    from html import escape

    contact = footer_contact()
    body = message.strip()

    text_parts = [body] if body else []
    if attachment:
        text_parts.append(f'Attached: {attachment["filename"]}')
    text_parts.append(signature_text(contact))
    text_body = "\n\n".join(part for part in text_parts if part)

    html_paragraphs = "".join(
        f'<p style="{_PARAGRAPH_STYLE}">{escape(para).replace(chr(10), "<br>")}</p>'
        for para in re.split(r"\n\s*\n", body)
        if para.strip()
    )
    if attachment:
        html_paragraphs += (
            f'<p style="{_PARAGRAPH_STYLE}color:#475569;font-size:13px;">'
            f'Attached: <strong>{escape(attachment["filename"])}</strong></p>'
        )

    html_body = (
        '<div style="font-family:Arial,Helvetica,sans-serif;color:#0f172a;'
        'max-width:640px;">'
        f"{html_paragraphs}"
        f"{signature_html(contact)}"
        "</div>"
    )
    return text_body, html_body


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def _receipt_frame(payload: Dict[str, Any]) -> pd.DataFrame:
    """
    A one-row table describing the send.

    This is the node's output when the upstream was a Report, so that a
    Save File wired after it records a send log rather than nothing at all.
    """
    return pd.DataFrame(
        [
            {
                "sent_at": payload.get("sent_at", ""),
                "to": ", ".join(payload.get("to", [])),
                "cc": ", ".join(payload.get("cc", [])),
                "bcc_count": len(payload.get("bcc", [])),
                "subject": payload.get("subject", ""),
                "attachment": payload.get("attachment_name", ""),
                "attachment_bytes": payload.get("attachment_bytes", 0),
                "from": payload.get("from", ""),
                "message_id": payload.get("message_id", ""),
            }
        ]
    )


def _publish_output(node_item: NodeItem, df: pd.DataFrame, form_data: dict) -> Dict[str, Any]:
    from node_editor.utils.data.get_api import persist_node_parquet

    parquet_doc = persist_node_parquet(node_item, df)
    return {
        **table_preview_payload(df, form_data),
        "stats": {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "column_names": list(df.columns),
        },
        "parquet_file_id": parquet_doc.id,
        "parquet_file_url": parquet_doc.file.url,
        "parquet_file_title": parquet_doc.title,
    }


# --------------------------------------------------------------------------
# Handler
# --------------------------------------------------------------------------

def send_mail(form_data: dict) -> dict:
    """
    Build response_data for the Send Mail node.

    Without ``execute_send`` this is a config-only save that preserves the
    previous result — see the module docstring for why that guard is stricter
    here than on any other node.
    """
    try:
        node_item_id = form_data.get("node_item_id")
        if node_item_id is None:
            raise ValueError("node_item_id is required.")

        if not form_data.get("execute_send"):
            return {"preserve_previous_output": True}

        node_item = NodeItem.objects.select_related("parent").get(id=node_item_id)

        to = gmail.parse_recipients(form_data.get("to"))
        cc = gmail.parse_recipients(form_data.get("cc"))
        bcc = gmail.parse_recipients(form_data.get("bcc"))
        if not to:
            raise ValueError("At least one recipient is required in the To field.")
        gmail.validate_recipients(to, field="To")
        gmail.validate_recipients(cc, field="Cc")
        gmail.validate_recipients(bcc, field="Bcc")

        subject = _subject(form_data)
        attachment, df, kind = resolve_attachment(form_data, node_item)
        text_body, html_body = build_bodies(_clean(form_data.get("body")), attachment)

        message = gmail.build_message(
            to=to,
            cc=cc,
            bcc=bcc,
            subject=subject,
            body_text=text_body,
            body_html=html_body,
            attachments=[attachment] if attachment else (),
        )

        try:
            result = gmail.send_message(message)
        except gmail.GmailError as exc:
            # A delivery failure is the user's problem to fix (a wrong address,
            # an oversized attachment, an expired token) — surface it inline on
            # the node like write_sql does with a bad connection, rather than
            # aborting the whole workflow run around it.
            logger.warning("Send Mail failed node_item_id=%s: %s", node_item_id, exc)
            return {
                "pipeline_status": "error",
                "message": str(exc),
                "error": str(exc),
                "to": to,
                "subject": subject,
            }

        sent_at = datetime.now(timezone.utc).isoformat()
        payload: Dict[str, Any] = {
            "sent": True,
            "sent_at": sent_at,
            "to": to,
            "cc": cc,
            "bcc": bcc,
            "subject": subject,
            "from": gmail.from_header(),
            "attachment_kind": kind,
            "attachment_name": attachment["filename"] if attachment else "",
            "attachment_bytes": len(attachment["content"]) if attachment else 0,
            "message_id": result.get("message_id", ""),
            "size_bytes": result.get("size_bytes", 0),
            "message": (
                f'Sent "{subject}" to {len(to) + len(cc) + len(bcc)} recipient(s)'
                + (f' with {attachment["filename"]}.' if attachment else " with no attachment.")
            ),
        }

        # Checked after the send, not before: the alias only affects what
        # recipients SEE, the mail goes out either way, and a settings-scope
        # failure must not stop a send that would otherwise succeed.
        alias = _sender_alias_warning()
        if alias:
            payload["sender_warning"] = alias

        output_df = df if df is not None else _receipt_frame(payload)
        payload.update(_publish_output(node_item, output_df, form_data))
        return payload

    except NodeItem.DoesNotExist:
        raise ValueError(f"NodeItem with id {form_data.get('node_item_id')} does not exist.")
    except ValueError:
        raise
    except Exception as exc:
        logger.exception("Send Mail failed node_item_id=%s", form_data.get("node_item_id"))
        raise RuntimeError(f"An error occurred: {exc}") from exc


def _sender_alias_warning() -> str:
    """The send-as alias problem to show on the node, or "" when there is none."""
    try:
        status = gmail.verify_sender_alias()
    except Exception:  # noqa: BLE001
        return ""
    return "" if status.get("ok") in (True, None) else str(status.get("detail") or "")


def init_send_mail_from_parent(node_item: NodeItem) -> dict:
    """
    On connection: describe what this node would attach, without sending.

    Purely informational — the panel uses it to show "a PDF report" vs. "a
    table, sent as CSV" before the user has configured anything.
    """
    parent = node_item.parent
    if parent is None:
        return {"attachment_kind": "none", "message": "No parent connected."}

    if parent.original_id in REPORT_TYPES:
        document = _upstream_document(parent)
        name = _report_attachment_name(parent, document) if document else ""
        return {
            "attachment_kind": "report",
            "attachment_name": name,
            "message": (
                f"Will attach the report {name}." if name
                else "Connected to a Report — generate it, then send."
            ),
        }

    stats = (parent.response_data or {}).get("stats") or {}
    rows = stats.get("rows")
    return {
        "attachment_kind": "table",
        "message": (
            f"Will attach the upstream table ({rows} rows)." if rows
            else "Connected to a table — run the upstream node, then send."
        ),
    }
