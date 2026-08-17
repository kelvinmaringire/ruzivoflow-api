"""Outbound mail for the Send Mail node — Gmail SMTP transport and signature."""
from node_editor.utils.mail.smtp import (
    MailError,
    build_message,
    send_message,
)
from node_editor.utils.mail.signature import signature_html, signature_text

__all__ = [
    "MailError",
    "build_message",
    "send_message",
    "signature_html",
    "signature_text",
]
