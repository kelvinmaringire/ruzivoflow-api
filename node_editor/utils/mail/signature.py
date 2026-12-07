"""
The Ruzivoflow email signature footer.

Contact details are read from Wagtail's FooterSettings — the same record that
renders the site footer on ruzivoflow.com (home/models.py, served to the SPA by
/api/home/footer/). Reading it rather than hard-coding means an editor who
changes the phone number in the admin changes it in outgoing mail too, instead
of leaving the two to drift.

The fallbacks below mirror ruzivoflow-web/src/stores/footer-store.js's
DEFAULT_FOOTER for the same reason it exists there: a signature is not worth
failing a send over, so a database that is unreachable (or a settings row that
was never created) still produces a correct-looking footer.

Every message carries the do-not-reply notice. The From address is an
unmonitored no-reply mailbox, so a recipient who does not know that will send
their question into a void — telling them where to go instead is the whole
point of putting contact details on the message.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from html import escape
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULTS = {
    "brand": "Ruzivoflow",
    "tagline": "Visual node editor for data workflows — drag, connect, and run.",
    "email": "ruzivoflow@gmail.com",
    "phone": "065 826 1000",
    "phone_href": "tel:+27658261000",
    "address": "Beach Club, Hermanus, Western Cape, South Africa",
    "website": "https://ruzivoflow.com",
}

NO_REPLY_NOTICE = (
    "This message was sent automatically from an unmonitored address. "
    "Please do not reply to it — use the contact details below to reach us."
)


@dataclass(frozen=True)
class FooterContact:
    brand: str
    tagline: str
    email: str
    phone: str
    phone_href: str
    address: str
    website: str
    copyright_line: str


def _default_copyright(brand: str) -> str:
    return f"© {date.today().year} {brand}. All rights reserved."


def footer_contact() -> FooterContact:
    """Contact details from FooterSettings, falling back to DEFAULTS."""
    values = dict(DEFAULTS)
    copyright_line = _default_copyright(values["brand"])

    try:
        from home.models import FooterSettings

        settings = FooterSettings.objects.first()
    except Exception:  # noqa: BLE001 — DB down, app not migrated, table missing
        # Deliberately broad: nothing about a signature justifies failing the
        # send that carries it. Logged so a persistently empty footer is
        # visible in the logs rather than silently shipping defaults forever.
        logger.warning("Could not load FooterSettings for the mail signature", exc_info=True)
        settings = None

    if settings is not None:
        values.update(
            {
                key: value
                for key, value in (
                    ("brand", (settings.brand or "").strip()),
                    ("tagline", (settings.tagline or "").strip()),
                    ("email", (settings.contact_email or "").strip()),
                    ("phone", (settings.contact_phone or "").strip()),
                    ("phone_href", (settings.contact_phone_href or "").strip()),
                    ("address", (settings.contact_address or "").strip()),
                )
                if value
            }
        )
        try:
            copyright_line = settings.copyright_line
        except Exception:  # noqa: BLE001
            copyright_line = _default_copyright(values["brand"])

    return FooterContact(copyright_line=copyright_line, **values)


def signature_text(contact: Optional[FooterContact] = None) -> str:
    """The plain-text half of the signature, for the text/plain alternative."""
    c = contact or footer_contact()
    lines = [
        "--",
        NO_REPLY_NOTICE,
        "",
        c.brand,
    ]
    if c.tagline:
        lines.append(c.tagline)
    lines.append("")
    if c.email:
        lines.append(f"Email: {c.email}")
    if c.phone:
        lines.append(f"Phone: {c.phone}")
    if c.address:
        lines.append(f"Address: {c.address}")
    if c.website:
        lines.append(f"Web: {c.website}")
    lines.extend(["", c.copyright_line])
    return "\n".join(lines)


def signature_html(contact: Optional[FooterContact] = None) -> str:
    """
    The HTML half of the signature.

    Styles are inline and the layout is a single stacked block on purpose:
    Gmail strips <style> blocks, and Outlook's Word renderer ignores flexbox
    and grid, so anything cleverer than inline styles on block elements
    renders differently for a meaningful share of recipients.
    """
    c = contact or footer_contact()
    muted = "color:#64748b;font-size:12px;line-height:1.6;"
    link = "color:#0ea5e9;text-decoration:none;"

    rows = []
    if c.email:
        rows.append(
            f'<div>Email: <a href="mailto:{escape(c.email)}" style="{link}">'
            f"{escape(c.email)}</a></div>"
        )
    if c.phone:
        href = escape(c.phone_href or f"tel:{c.phone}")
        rows.append(
            f'<div>Phone: <a href="{href}" style="{link}">{escape(c.phone)}</a></div>'
        )
    if c.address:
        rows.append(f"<div>{escape(c.address)}</div>")
    if c.website:
        rows.append(
            f'<div><a href="{escape(c.website)}" style="{link}">'
            f"{escape(c.website)}</a></div>"
        )

    tagline = (
        f'<div style="{muted}margin-bottom:8px;">{escape(c.tagline)}</div>'
        if c.tagline
        else ""
    )

    return (
        '<div style="margin-top:28px;padding-top:16px;'
        'border-top:1px solid #e2e8f0;font-family:Arial,Helvetica,sans-serif;">'
        f'<div style="{muted}font-style:italic;margin-bottom:12px;">'
        f"{escape(NO_REPLY_NOTICE)}</div>"
        '<div style="font-size:14px;font-weight:700;color:#0f172a;margin-bottom:2px;">'
        f"{escape(c.brand)}</div>"
        f"{tagline}"
        f'<div style="{muted}">{"".join(rows)}</div>'
        f'<div style="{muted}margin-top:10px;">{escape(c.copyright_line)}</div>'
        "</div>"
    )
