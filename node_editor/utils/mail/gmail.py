"""
Gmail API transport — send mail as noreply@ruzivoflow.com over OAuth 2.0.

Why the Gmail REST API rather than Django's SMTP backend: the account this
sends from is a Google account (ringazm@gmail.com) whose app password / SMTP
access is exactly the kind of long-lived shared secret we don't want sitting in
.env. OAuth gives a refresh token scoped to a single capability —
``https://www.googleapis.com/auth/gmail.send``, which can send and nothing
else: it cannot read the mailbox, list threads, or touch drafts.

Why plain ``requests`` rather than google-api-python-client: the whole surface
used here is two POSTs (refresh a token, send a message). google-auth +
google-api-python-client pull in ~15 transitive packages and a discovery-document
fetch at import time to wrap those same two calls, so they are not worth the
weight in an image that already ships requests.

THE SENDER IDENTITY, AND ITS ONE PREREQUISITE
---------------------------------------------
Recipients must see noreply@ruzivoflow.com and never the underlying Gmail
account. This module writes that From header, but Gmail has the final say:
**it rewrites From to the authenticated account unless that address is a
verified "Send mail as" alias on it** (Gmail settings → Accounts and Import →
Send mail as → Add another email address, then confirm the emailed link, with
ruzivoflow.com's SPF/DKIM covering it). Until that alias is verified, mail
still sends — it just goes out as the raw Gmail address, which is the exact
leak the alias exists to prevent. ``verify_sender_alias()`` checks it against
the live account so a misconfiguration surfaces in the node panel as a plain
sentence instead of as a recipient seeing the wrong address.

Configuration (environment, same convention as reporting/narrative.py's
GEMINI_API_KEY):

    GMAIL_CLIENT_ID       OAuth 2.0 client id for the web application
    GMAIL_CLIENT_SECRET   its client secret
    GMAIL_REFRESH_TOKEN   long-lived token minted once by `manage.py gmail_authorize`
    GMAIL_SENDER          the authenticated Google account (default ringazm@gmail.com)
    MAIL_FROM_ADDRESS     what recipients see (default noreply@ruzivoflow.com)
    MAIL_FROM_NAME        display name on that address (default Ruzivoflow)
"""
from __future__ import annotations

import base64
import logging
import mimetypes
import os
import threading
import time
from email.message import EmailMessage
from email.utils import formataddr, getaddresses, parseaddr
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import requests

logger = logging.getLogger(__name__)

TOKEN_URL = "https://oauth2.googleapis.com/token"
SEND_URL = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"
PROFILE_URL = "https://gmail.googleapis.com/gmail/v1/users/me/profile"
SEND_AS_URL = "https://gmail.googleapis.com/gmail/v1/users/me/settings/sendAs"
GMAIL_SEND_SCOPE = "https://www.googleapis.com/auth/gmail.send"
#: Needed only to read back the "Send mail as" alias list (verify_sender_alias).
#: Read-only and settings-scoped; it grants no ability to read mail.
GMAIL_SETTINGS_SCOPE = "https://www.googleapis.com/auth/gmail.settings.basic"

REQUEST_TIMEOUT = 30

DEFAULT_SENDER = "ringazm@gmail.com"
DEFAULT_FROM_ADDRESS = "noreply@ruzivoflow.com"
DEFAULT_FROM_NAME = "Ruzivoflow"

#: Gmail's own hard limit on a message including its base64-encoded attachments.
#: Checked before the request so an oversized export fails with a sentence the
#: user can act on rather than a 413 from Google.
MAX_MESSAGE_BYTES = 25 * 1024 * 1024


class GmailError(RuntimeError):
    """A send (or the token refresh behind it) failed."""


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def sender_account() -> str:
    """The authenticated Google account. Never shown to recipients."""
    return _env("GMAIL_SENDER", DEFAULT_SENDER)


def from_address() -> str:
    """The address recipients see."""
    return _env("MAIL_FROM_ADDRESS", DEFAULT_FROM_ADDRESS)


def from_name() -> str:
    return _env("MAIL_FROM_NAME", DEFAULT_FROM_NAME)


def from_header() -> str:
    return formataddr((from_name(), from_address()))


def is_configured() -> bool:
    return all(
        _env(name)
        for name in ("GMAIL_CLIENT_ID", "GMAIL_CLIENT_SECRET", "GMAIL_REFRESH_TOKEN")
    )


def _require_config() -> Tuple[str, str, str]:
    client_id = _env("GMAIL_CLIENT_ID")
    client_secret = _env("GMAIL_CLIENT_SECRET")
    refresh_token = _env("GMAIL_REFRESH_TOKEN")
    missing = [
        name
        for name, value in (
            ("GMAIL_CLIENT_ID", client_id),
            ("GMAIL_CLIENT_SECRET", client_secret),
            ("GMAIL_REFRESH_TOKEN", refresh_token),
        )
        if not value
    ]
    if missing:
        raise GmailError(
            "Email sending is not configured on this server "
            f'({", ".join(missing)} not set). Run "manage.py gmail_authorize" '
            "to mint a refresh token, then add these to the environment."
        )
    return client_id, client_secret, refresh_token


# --------------------------------------------------------------------------
# Access tokens
# --------------------------------------------------------------------------

#: Access tokens last an hour, so refreshing per send would double the request
#: count for no benefit. Cached process-wide behind a lock because Celery
#: workers run node handlers on threads, and two concurrent sends racing the
#: refresh would otherwise each mint (and discard) their own token.
_token_lock = threading.Lock()
_cached_token: Optional[str] = None
_cached_expiry: float = 0.0

#: Refresh this long before the token actually expires, so a send that starts
#: just under the wire doesn't fail on a token that dies mid-request.
_EXPIRY_SKEW = 60.0


def _fetch_access_token() -> Tuple[str, float]:
    client_id, client_secret, refresh_token = _require_config()
    try:
        response = requests.post(
            TOKEN_URL,
            data={
                "client_id": client_id,
                "client_secret": client_secret,
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            },
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        raise GmailError(f"Could not reach Google to refresh the mail token: {exc}") from exc

    if response.status_code >= 400:
        detail = _error_detail(response)
        # invalid_grant is the one worth naming: it means the refresh token was
        # revoked, the Google password changed, or the OAuth client is still in
        # "Testing" (where refresh tokens expire after 7 days). All of them need
        # a human to re-run gmail_authorize, which no retry will fix.
        if "invalid_grant" in detail:
            raise GmailError(
                "The stored Gmail refresh token is no longer valid (invalid_grant). "
                'Re-run "manage.py gmail_authorize" and update GMAIL_REFRESH_TOKEN. '
                "If the OAuth consent screen is still in Testing mode, publish it — "
                "test-mode refresh tokens expire after 7 days."
            )
        raise GmailError(f"Gmail token refresh failed ({response.status_code}): {detail}")

    payload = response.json()
    token = payload.get("access_token")
    if not token:
        raise GmailError("Gmail token refresh returned no access_token.")
    expires_in = float(payload.get("expires_in") or 3600)
    return token, time.monotonic() + expires_in - _EXPIRY_SKEW


def access_token(*, force_refresh: bool = False) -> str:
    global _cached_token, _cached_expiry
    with _token_lock:
        if not force_refresh and _cached_token and time.monotonic() < _cached_expiry:
            return _cached_token
        _cached_token, _cached_expiry = _fetch_access_token()
        return _cached_token


def reset_token_cache() -> None:
    """Drop the cached access token (used by tests and by gmail_authorize)."""
    global _cached_token, _cached_expiry
    with _token_lock:
        _cached_token = None
        _cached_expiry = 0.0


def _error_detail(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text[:500]
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error)
        if error:
            description = payload.get("error_description")
            return f"{error}: {description}" if description else str(error)
    return str(payload)[:500]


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
) -> EmailMessage:
    """
    A multipart/alternative message (plus attachments), addressed from the
    no-reply identity.

    ``attachments`` entries are ``{"filename", "content" (bytes), "mime_type"}``.
    """
    message = EmailMessage()
    message["From"] = from_header()
    message["To"] = ", ".join(to)
    if cc:
        message["Cc"] = ", ".join(cc)
    if bcc:
        # Gmail strips Bcc from the delivered copy but still uses it for
        # routing, which is exactly the behaviour we want — setting it here
        # keeps blind recipients blind without a second API call per address.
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


# --------------------------------------------------------------------------
# Sending
# --------------------------------------------------------------------------

def send_message(message: EmailMessage) -> Dict[str, Any]:
    """
    Send a prepared message and return Gmail's ``{id, threadId, labelIds}``.

    Raises GmailError on any failure, including a message over Gmail's 25 MB
    limit (checked here so the caller gets a sentence about the attachment
    rather than a 413 from Google).
    """
    raw_bytes = message.as_bytes()
    if len(raw_bytes) > MAX_MESSAGE_BYTES:
        raise GmailError(
            f"The message is {len(raw_bytes) / 1024 / 1024:.1f} MB, over Gmail's "
            f"{MAX_MESSAGE_BYTES // 1024 // 1024} MB limit. Attach fewer rows, or "
            "use CSV instead of Excel."
        )

    body = {"raw": base64.urlsafe_b64encode(raw_bytes).decode("ascii")}
    response = _authorized_post(SEND_URL, json=body)
    result = response.json() if response.content else {}
    return {
        "message_id": result.get("id", ""),
        "thread_id": result.get("threadId", ""),
        "size_bytes": len(raw_bytes),
    }


def _authorized_request(method: str, url: str, **kwargs) -> requests.Response:
    """
    Issue a Gmail API call, refreshing the access token once on a 401.

    The retry matters because the token is process-cached: a worker that has
    been idle past the token's life, or one whose token was revoked out from
    under it, would otherwise fail every send until the process restarted.
    """
    for attempt in (0, 1):
        token = access_token(force_refresh=attempt == 1)
        try:
            response = requests.request(
                method,
                url,
                headers={"Authorization": f"Bearer {token}"},
                timeout=REQUEST_TIMEOUT,
                **kwargs,
            )
        except requests.RequestException as exc:
            raise GmailError(f"Could not reach the Gmail API: {exc}") from exc

        if response.status_code == 401 and attempt == 0:
            continue
        if response.status_code >= 400:
            raise GmailError(
                f"Gmail API call failed ({response.status_code}): {_error_detail(response)}"
            )
        return response

    raise GmailError("Gmail rejected the access token twice; check GMAIL_REFRESH_TOKEN.")


def _authorized_post(url: str, **kwargs) -> requests.Response:
    return _authorized_request("POST", url, **kwargs)


def verify_sender_alias() -> Dict[str, Any]:
    """
    Check that MAIL_FROM_ADDRESS is a verified "Send mail as" alias.

    Returns ``{"ok", "from_address", "account", "detail"}``. ok=False means
    Gmail will rewrite the From header to the authenticated account, so
    recipients would see the real Gmail address — the node surfaces that as a
    warning rather than failing, because the mail itself still goes out.

    A missing gmail.settings.basic scope is reported as "unknown" (ok=None)
    rather than a failure: the refresh token may predate that scope, and being
    unable to *check* the alias is not evidence that it is wrong.
    """
    configured = from_address()
    account = sender_account()
    result: Dict[str, Any] = {"from_address": configured, "account": account}

    if configured.lower() == account.lower():
        result.update(ok=True, detail="Sending as the authenticated account itself.")
        return result

    try:
        response = _authorized_request("GET", SEND_AS_URL)
    except GmailError as exc:
        result.update(
            ok=None,
            detail=f"Could not read the account's send-as aliases: {exc}",
        )
        return result

    entries = (response.json() or {}).get("sendAs") or []
    for entry in entries:
        if str(entry.get("sendAsEmail", "")).lower() != configured.lower():
            continue
        verified = entry.get("isPrimary") or entry.get("verificationStatus") == "accepted"
        if verified:
            result.update(ok=True, detail=f"{configured} is a verified send-as alias.")
        else:
            result.update(
                ok=False,
                detail=(
                    f"{configured} is registered on {account} but not verified yet — "
                    "confirm the verification link Google emailed to it."
                ),
            )
        return result

    result.update(
        ok=False,
        detail=(
            f"{configured} is not a send-as alias on {account}, so Gmail will "
            f"rewrite the From header and recipients will see {account}. Add it "
            "under Gmail settings → Accounts and Import → Send mail as, and "
            "confirm the verification email."
        ),
    )
    return result
