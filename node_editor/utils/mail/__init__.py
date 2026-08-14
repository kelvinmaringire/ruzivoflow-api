"""Outbound mail for the Send Mail node — Gmail API transport and signature."""
from node_editor.utils.mail.gmail import (
    GmailError,
    build_message,
    send_message,
)
from node_editor.utils.mail.signature import signature_html, signature_text

__all__ = [
    "GmailError",
    "build_message",
    "send_message",
    "signature_html",
    "signature_text",
]
