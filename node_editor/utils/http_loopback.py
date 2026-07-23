"""
Rewrite loopback request URLs for server-side Get API / Rest API in Docker.

Only loopback hosts are changed. Public URLs are left alone, e.g.:

  https://ruzivoflow.com/accounts/     → unchanged (production / staging)
  http://127.0.0.1:8000/accounts/    → http://web:8000/accounts/ (local Docker)
  http://localhost:8000/accounts/      → http://web:8000/accounts/ (local Docker)

Frontend axios (src/boot/axios.js) may use either baseURL:
  production: https://ruzivoflow.com/
  local:      http://127.0.0.1:8000/

Get API node request URLs follow the same rule: use the public host in prod;
loopback is rewritten only when Celery executes inside the compose network.
"""
from __future__ import annotations

import os
from urllib.parse import urlparse, urlunparse

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})


def loopback_rewrite_host() -> str:
    """
    Replacement host for loopback-only URLs inside Docker Compose.

    Default ``web`` = this stack's API service (same network as Celery).
    For a process on the host machine instead, set
    HTTP_LOOPBACK_REWRITE_HOST=host.docker.internal.
    Never applies to https://ruzivoflow.com/ or other public hostnames.
    """
    return (os.getenv("HTTP_LOOPBACK_REWRITE_HOST") or "web").strip()


def rewrite_loopback_host(host: str) -> str:
    """
    Rewrite a bare hostname if it's loopback-only, else return it unchanged.

    Same replacement rule as rewrite_loopback_url, for callers that hold a
    host (e.g. a database connection) rather than a full URL.
    """
    if not host or not isinstance(host, str):
        return host

    normalized = host.strip()
    if normalized.lower() not in _LOOPBACK_HOSTS:
        return normalized

    replacement = loopback_rewrite_host()
    if not replacement or replacement.lower() == normalized.lower():
        return normalized

    return replacement


def rewrite_loopback_url(url: str) -> str:
    """
    Rewrite localhost / 127.0.0.1 so container outbound calls reach the API.

    Public hosts (e.g. ruzivoflow.com) pass through unchanged.
    """
    if not url or not isinstance(url, str):
        return url

    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if host not in _LOOPBACK_HOSTS:
        return url

    replacement = loopback_rewrite_host()
    if not replacement or replacement.lower() == host:
        return url

    port = parsed.port
    userinfo = ""
    if parsed.username:
        userinfo = parsed.username
        if parsed.password:
            userinfo += f":{parsed.password}"
        userinfo += "@"

    netloc = f"{userinfo}{replacement}:{port}" if port else f"{userinfo}{replacement}"
    return urlunparse(
        (parsed.scheme, netloc, parsed.path, parsed.params, parsed.query, parsed.fragment)
    )
