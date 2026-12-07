"""Shared formData helpers for Save Code (and reusable elsewhere)."""
from __future__ import annotations

from typing import Any


def pick(d: dict | None, *keys: str, default: Any = None) -> Any:
    """Return the first non-None value among keys in d."""
    if not isinstance(d, dict):
        return default
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def truthy(value: Any, *, default: bool = False) -> bool:
    """Coerce JSON / form toggles to bool (None → default)."""
    if value is None:
        return default
    if value is True:
        return True
    if value is False:
        return False
    if isinstance(value, (int, float)):
        return value == 1
    return str(value).strip().lower() in {"1", "true", "yes", "on"}
