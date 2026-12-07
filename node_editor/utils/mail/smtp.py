"""
Gmail transport for the Send Mail node — SMTP with an app password.

Why SMTP rather than the Gmail REST API: the API needs an OAuth client, a
consent screen that must be *published* (test-mode refresh tokens die after 7
days), a registered redirect URI, and a refresh token minted by hand and
re-minted whenever it is revoked. This app sends as exactly one fixed account,
which is the case an app password covers with none of that ceremony. The
credential is scoped to SMTP send on that account and is revocable on its own
at myaccount.google.com/apppasswords.

Configuration lives in Django settings, filled from .env (see
ruzivoflow/settings/base.py):

    EMAIL_HOST / EMAIL_PORT      smtp.gmail.com:587
    EMAIL_USE_TLS                STARTTLS on 587 (EMAIL_USE_SSL for 465)
    EMAIL_HOST_USER              the Google account that authenticates
    EMAIL_HOST_PASSWORD          its 16-character app password
    DEFAULT_FROM_EMAIL           fallback From address
    MAIL_FROM_ADDRESS            what recipients see (defaults to the above)
    MAIL_FROM_NAME               display name on that address

THE SENDER IDENTITY, AND ITS ONE PREREQUISITE
---------------------------------------------
This module writes the From header, but Gmail has the final say: **it rewrites
From to the authenticated account unless that address is a verified "Send mail
as" alias on it** (Gmail settings → Accounts and Import → Send mail as, then
confirm the emailed link, with the domain's SPF/DKIM covering it). So
MAIL_FROM_ADDRESS defaults to the account itself — an address Gmail would
silently replace is worse than no masking at all. ``verify_sender_alias()``
reports the mismatch when the two differ, so it surfaces in the node panel as
a plain sentence instead of as a recipient seeing an unexpected address.

Sending goes through Django's configured EMAIL_BACKEND rather than raw
smtplib, so a dev checkout with the console backend prints messages, tests can
use locmem, and production SMTP settings are honoured without this module
knowing which is in play.
"""
from __future__ import annotations

import copy
import logging
import mimetypes
import smtplib
from email.message import EmailMessage
from email.utils import formataddr, getaddresses, make_msgid, parseaddr
from typing import Any, Dict, Iterable, List, Optional, Sequence

from django.conf import settings
from django.core.mail import get_connection

logger = logging.getLogger(__name__)

DEFAULT_SENDER = "ringazm@gmail.com"
DEFAULT_FROM_ADDRESS = "noreply@ruzivoflow.com"
DEFAULT_FROM_NAME = "Ruzivoflow"

#: Gmail's own hard limit on a message including its base64-encoded
#: attachments. Checked before the send so an oversized export fails with a
#: sentence the user can act on rather than a rejection from the server.
MAX_MESSAGE_BYTES = 25 * 1024 * 1024

#: Backends that deliver nowhere and therefore need no credentials — a dev
#: checkout and the test suite must not be told to go set an app password.
_CREDENTIAL_FREE_BACKENDS = ("console", "locmem", "filebased", "dummy")


class MailError(RuntimeError):
    """
    A send failed — connection, authentication, refusal or size.

    One exception for all of them because the caller does the same thing with
    every case: show the sentence on the node and let the user fix it.
    """


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

def _setting(name: str, default: str = "") -> str:
    return str(getattr(settings, name, default) or default).strip()


def sender_account() -> str:
    """The authenticated Google account. Never shown to recipients."""
    return _setting("EMAIL_HOST_USER", DEFAULT_SENDER)


def from_address() -> str:
    """The address recipients see."""
    return _setting("MAIL_FROM_ADDRESS") or _setting(
        "DEFAULT_FROM_EMAIL", DEFAULT_FROM_ADDRESS
    )


def from_name() -> str:
    return _setting("MAIL_FROM_NAME", DEFAULT_FROM_NAME)


def from_header() -> str:
    return formataddr((from_name(), from_address()))


def _needs_credentials() -> bool:
    backend = _setting("EMAIL_BACKEND")
    return not any(marker in backend for marker in _CREDENTIAL_FREE_BACKENDS)


def is_configured() -> bool:
    if not _needs_credentials():
        return True
    return bool(
        _setting("EMAIL_HOST")
        and _setting("EMAIL_HOST_USER")
        and _setting("EMAIL_HOST_PASSWORD")
    )


def _require_config() -> None:
    if not _needs_credentials():
        return
    missing = [
        name
        for name in ("EMAIL_HOST", "EMAIL_HOST_USER", "EMAIL_HOST_PASSWORD")
        if not _setting(name)
    ]
    if missing:
        raise MailError(
            "Email sending is not configured on this server "
            f'({", ".join(missing)} not set). Add them to .env — '
            "EMAIL_HOST_PASSWORD is a Google app password from "
            "myaccount.google.com/apppasswords, not the account password."
        )


# --------------------------------------------------------------------------
# Recipients
# --------------------------------------------------------------------------

def parse_recipients(raw: Any) -> List[str]:
    """
    Normalize a comma/semicolon/newline separated address list.

    Accepts either a list or one free-text field, because the panel offers a
    single To box and the AI assistant tends to produce a list. Display names
    are dropped: the node sends to addresses, and keeping "Name <a@b.c>" here
    would make deduplication and validation both wrong.
    """
    if raw is None:
        return []
    if isinstance(raw, str):
        candidates = raw.replace(";", ",").replace("\n", ",")
    elif isinstance(raw, Iterable):
        candidates = ",".join(str(item) for item in raw if item)
    else:
        candidates = str(raw)

    seen: Dict[str, None] = {}
    for _, address in getaddresses([candidates]):
        address = address.strip()
        if address and address.lower() not in {k.lower() for k in seen}:
            seen[address] = None
    return list(seen)


def validate_recipients(addresses: Sequence[str], *, field: str = "To") -> None:
    invalid = [a for a in addresses if not _looks_like_address(a)]
    if invalid:
        raise ValueError(
            f'{field} contains an address that is not valid: {", ".join(invalid)}'
        )


def _looks_like_address(address: str) -> bool:
    _, parsed = parseaddr(address)
    if parsed != address or "@" not in parsed:
        return False
    local, _, domain = parsed.rpartition("@")
    return bool(local) and "." in domain and not domain.startswith(".") and not domain.endswith(".")


# --------------------------------------------------------------------------
# Message construction
# --------------------------------------------------------------------------

class MailMessage(EmailMessage):
    """
    An EmailMessage that also answers Django's ``as_bytes(linesep=...)`` call.

    Django's SMTP backend serializes with ``as_bytes(linesep="\\r\\n")``,
    because SMTP requires CRLF line endings. That keyword exists only on
    Django's own SafeMIMEText, not on the standard library's EmailMessage — so
    handing the backend a plain EmailMessage raises TypeError at the moment of
    sending, well past anything a mocked connection would catch. Translating
    the keyword into a cloned policy keeps the message a real EmailMessage
    (multipart/alternative and attachments assembled by the stdlib, not
    rebuilt by Django) while satisfying the backend's calling convention.
    """

    def as_bytes(self, unixfrom=False, linesep=None, policy=None):
        if linesep is not None:
            policy = (policy or self.policy).clone(linesep=linesep)
        return super().as_bytes(unixfrom=unixfrom, policy=policy)


def build_message(
    *,
    to: Sequence[str],
    subject: str,
    body_text: str,
    body_html: Optional[str] = None,
    cc: Sequence[str] = (),
    bcc: Sequence[str] = (),
    attachments: Sequence[Dict[str, Any]] = (),
    reply_to: Optional[str] = None,
) -> MailMessage:
    """
    A multipart/alternative message (plus attachments), addressed from the
    configured sending identity.

    ``attachments`` entries are ``{"filename", "content" (bytes), "mime_type"}``.
    """
    message = MailMessage()
    message["From"] = from_header()
    message["To"] = ", ".join(to)
    if cc:
        message["Cc"] = ", ".join(cc)
    if bcc:
        # Kept as a header only long enough to build the envelope: send_message
        # strips it from the transmitted copy so blind recipients stay blind.
        message["Bcc"] = ", ".join(bcc)
    message["Subject"] = subject

    # Both headers point at the no-reply address rather than the Gmail account:
    # Reply-To wins in every mail client's Reply button, so a recipient who
    # replies anyway bounces off the unmonitored mailbox instead of landing in
    # a personal inbox. Auto-Submitted + Precedence keep vacation responders
    # and other auto-replies from answering us at all (RFC 3834).
    message["Reply-To"] = reply_to or from_header()
    message["Auto-Submitted"] = "auto-generated"
    message["Precedence"] = "bulk"
    message["X-Auto-Response-Suppress"] = "All"

    message.set_content(body_text)
    if body_html:
        message.add_alternative(body_html, subtype="html")

    for attachment in attachments or ():
        content = attachment.get("content")
        if not content:
            continue
        filename = str(attachment.get("filename") or "attachment")
        mime_type = str(attachment.get("mime_type") or "") or (
            mimetypes.guess_type(filename)[0] or "application/octet-stream"
        )
        maintype, _, subtype = mime_type.partition("/")
        message.add_attachment(
            content,
            maintype=maintype or "application",
            subtype=subtype or "octet-stream",
            filename=filename,
        )

    return message


def message_size(message: EmailMessage) -> int:
    return len(message.as_bytes())


def envelope_recipients(message: EmailMessage) -> List[str]:
    """Every address the server must deliver to, Bcc included."""
    fields = [message[h] for h in ("To", "Cc", "Bcc") if message[h]]
    seen: Dict[str, None] = {}
    for _, address in getaddresses(fields):
        address = address.strip()
        if address:
            seen.setdefault(address, None)
    return list(seen)


# --------------------------------------------------------------------------
# Sending
# --------------------------------------------------------------------------

class _BackendMessage:
    """
    Adapts a stdlib EmailMessage to what Django's mail backends consume.

    Django's backends only ever ask an outgoing message for ``from_email``,
    ``recipients()``, ``message()`` and ``encoding``. Satisfying that little
    protocol lets the carefully assembled multipart/alternative message go out
    byte-for-byte, instead of being rebuilt (and subtly changed) by
    django.core.mail.EmailMultiAlternatives.
    """

    encoding = None

    def __init__(self, message: EmailMessage, from_email: str, recipients: Sequence[str]):
        self._message = message
        self.from_email = from_email
        self._recipients = list(recipients)

    def message(self) -> EmailMessage:
        return self._message

    def recipients(self) -> List[str]:
        return list(self._recipients)


def send_message(message: EmailMessage) -> Dict[str, Any]:
    """
    Send a prepared message and return ``{message_id, size_bytes}``.

    Raises MailError on any failure, including a message over Gmail's 25 MB
    limit (checked here so the caller gets a sentence about the attachment
    rather than a rejection mid-transfer).
    """
    _require_config()

    recipients = envelope_recipients(message)
    if not recipients:
        raise MailError("The message has no recipients.")

    if not message["Message-ID"]:
        message["Message-ID"] = make_msgid(domain=_message_id_domain())

    # Django's backends transmit message().as_bytes() verbatim, and unlike
    # smtplib.send_message they do not strip Bcc. Sending the original would
    # print every blind recipient in the delivered headers, so the transmitted
    # copy loses the header while the envelope above keeps the addresses.
    outgoing = copy.copy(message)
    del outgoing["Bcc"]
    del outgoing["Resent-Bcc"]

    raw_size = len(outgoing.as_bytes())
    if raw_size > MAX_MESSAGE_BYTES:
        raise MailError(
            f"The message is {raw_size / 1024 / 1024:.1f} MB, over Gmail's "
            f"{MAX_MESSAGE_BYTES // 1024 // 1024} MB limit. Attach fewer rows, or "
            "use CSV instead of Excel."
        )

    # The envelope sender must be the authenticated account: Gmail rejects a
    # MAIL FROM it has not verified, whatever the From header says.
    payload = _BackendMessage(outgoing, sender_account() or from_address(), recipients)

    try:
        connection = get_connection(fail_silently=False)
        sent = connection.send_messages([payload])
    except smtplib.SMTPAuthenticationError as exc:
        raise MailError(
            "Gmail rejected the mail credentials. EMAIL_HOST_PASSWORD must be a "
            "16-character app password generated at myaccount.google.com/apppasswords "
            "(2-Step Verification has to be on), not the account password. "
            f"Server said: {exc.smtp_error!r}"
        ) from exc
    except smtplib.SMTPRecipientsRefused as exc:
        refused = ", ".join(sorted(exc.recipients)) or "the recipients"
        raise MailError(f"The mail server refused {refused}.") from exc
    except smtplib.SMTPSenderRefused as exc:
        raise MailError(
            f"The mail server refused the sender address {exc.sender}. It must be "
            "the authenticated account or one of its verified send-as aliases."
        ) from exc
    except smtplib.SMTPException as exc:
        raise MailError(f"The mail server rejected the message: {exc}") from exc
    except OSError as exc:
        raise MailError(
            f"Could not reach the mail server at {_setting('EMAIL_HOST')}: {exc}"
        ) from exc

    if not sent:
        raise MailError("The mail server accepted no recipients for this message.")

    return {
        "message_id": str(message["Message-ID"] or ""),
        "thread_id": "",
        "size_bytes": raw_size,
    }


def _message_id_domain() -> str:
    """The From address's domain, so Message-ID matches who the mail claims to be."""
    _, address = parseaddr(from_address())
    _, _, domain = address.rpartition("@")
    return domain or "ruzivoflow.com"


def verify_sender_alias() -> Dict[str, Any]:
    """
    Check that MAIL_FROM_ADDRESS can actually be used as the From address.

    Returns ``{"ok", "from_address", "account", "detail"}``. ok=False means
    Gmail will rewrite the From header to the authenticated account, so
    recipients would see that address instead — the node surfaces it as a
    warning rather than an error, because the mail itself still goes out.

    Over SMTP there is no way to read the account's alias list (that was a
    Gmail API call), so this compares the two addresses and reports what needs
    to be true. Both always have a value — the module constants backstop an
    empty setting — so there is no "could not check" case any more, though
    callers still treat ok=None as "no warning" for safety.
    """
    configured = from_address()
    account = sender_account()
    result: Dict[str, Any] = {"from_address": configured, "account": account}

    if configured.lower() == account.lower():
        result.update(ok=True, detail="Sending as the authenticated account itself.")
        return result

    result.update(
        ok=False,
        detail=(
            f"{configured} is only used if it is a verified send-as alias on "
            f"{account}; otherwise Gmail will rewrite the From header and "
            f"recipients will see {account}. Add it under Gmail settings → "
            "Accounts and Import → Send mail as, and confirm the verification email."
        ),
    )
    return result
