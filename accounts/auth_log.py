"""Structured audit log for everything that authenticates (or fails to
authenticate) a user.

Every event goes to one logger, "accounts.auth", and always carries an
`event` field. The JSON formatter in ruzivoflow/log_formatters.py promotes
anything passed through `extra=` to a top-level key, so in production these
leave the container as one object per line:

    {"ts": "...", "level": "WARNING", "logger": "accounts.auth",
     "event": "login_failed", "outcome": "failure", "auth_method": "password",
     "username": "someone", "ip": "203.0.113.4", "reason": "invalid_credentials"}

which is what makes them queryable from Grafana as
`{container="ruzivoflow_web"} | json | logger="accounts.auth"` (see the
"Accounts / Auth" dashboard in the ruzivoflow-monitoring repo).

Event catalogue - keep these names stable, the dashboard and the Loki alert
rules match on them literally:

    login_success           password or session login completed
    login_failed            credentials rejected, or a malformed login request
    logout                  session logout (Django admin / allauth)
    token_refresh_failed    a refresh token was rejected (expired, revoked, forged)
    signup_success          a new account was created
    signup_failed           registration rejected by validation
    social_login_completed  Google sign-in finished and JWTs were issued
    social_login_failed     Google sign-in landed on the bridge unauthenticated
    social_login_blocked    Google identity refused for an existing password account
    social_account_linked   a Google identity was attached to an account
    social_account_unlinked a Google identity was detached from an account
    password_change_success / password_change_failed
    password_reset_requested / password_reset_completed / password_reset_failed

Successes log at INFO and failures at WARNING, so `| json | level="WARNING"`
is a usable first cut at "suspicious auth activity" on its own.

What is deliberately never written here: passwords (Django scrubs them out of
the user_login_failed signal before we see them), JWTs, reset tokens, session
keys. Usernames, the submitted email on a reset request, and client IPs *are*
logged - they are the whole point of an auth audit trail, and Loki's retention
(168h, see loki-config.yml) bounds how long they stick around.
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("accounts.auth")

# Longest User-Agent kept. Long enough to tell a browser from a script, short
# enough that a junk header can't bloat a log line (and a Loki chunk with it).
_USER_AGENT_MAX_CHARS = 200

SUCCESS = "success"
FAILURE = "failure"


def client_ip(request: Any) -> str | None:
    """The caller's IP, honouring the proxy header Traefik sets.

    In production Traefik terminates TLS and forwards to this container, so
    REMOTE_ADDR is always the proxy's address; the left-most X-Forwarded-For
    entry is the original client. That header is client-controlled and can be
    spoofed, so it is fine as a dashboard signal but must never be used as an
    authorisation input.
    """
    if request is None:
        return None

    meta = getattr(request, "META", None) or {}
    forwarded = meta.get("HTTP_X_FORWARDED_FOR", "")
    if forwarded:
        first_hop = forwarded.split(",")[0].strip()
        if first_hop:
            return first_hop
    return meta.get("REMOTE_ADDR") or None


def _user_agent(request: Any) -> str | None:
    if request is None:
        return None
    meta = getattr(request, "META", None) or {}
    agent = meta.get("HTTP_USER_AGENT")
    return agent[:_USER_AGENT_MAX_CHARS] if agent else None


def log_auth_event(
    event: str,
    *,
    request: Any = None,
    user: Any = None,
    username: str | None = None,
    outcome: str = SUCCESS,
    auth_method: str | None = None,
    reason: str | None = None,
    **extra: Any,
) -> None:
    """Write one auth audit line.

    `user` may be a User instance or None; `username` is for the paths where
    there is no user to point at (a failed login naming an account that does
    not exist, say). Anything extra becomes another top-level JSON field -
    keep those keys stable if a dashboard panel is going to read them.
    """
    resolved_username = username
    user_id = None
    if user is not None and getattr(user, "is_authenticated", False):
        user_id = user.pk
        resolved_username = resolved_username or user.get_username()

    payload: dict[str, Any] = {
        "event": event,
        "outcome": outcome,
        "username": resolved_username,
        "user_id": user_id,
        "ip": client_ip(request),
        "user_agent": _user_agent(request),
        "path": getattr(request, "path", None),
    }
    if auth_method is not None:
        payload["auth_method"] = auth_method
    if reason is not None:
        payload["reason"] = reason
    payload.update(extra)

    level = logging.WARNING if outcome == FAILURE else logging.INFO
    # The message is what the human-readable dev formatter shows; the fields
    # above are what production (JSON) and Grafana actually query on.
    logger.log(
        level,
        "%s user=%s ip=%s%s",
        event,
        resolved_username or "-",
        payload["ip"] or "-",
        f" reason={reason}" if reason else "",
        extra=payload,
    )
