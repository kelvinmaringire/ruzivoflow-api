"""Log formatters wired up in ruzivoflow/settings/base.py LOGGING.

Stdlib only - deliberately no python-json-logger dependency, since all this
needs to do is emit one JSON object per line for the container log collector.
"""
from __future__ import annotations

import datetime as dt
import json
import logging

# Attributes logging.LogRecord always sets. Anything on the record that is not
# in here came from a `logger.info(..., extra={...})` call, so it gets merged
# into the JSON output rather than dropped.
_RESERVED = frozenset(
    logging.LogRecord("", 0, "", 0, "", None, None).__dict__
) | {"asctime", "message", "taskName"}


class JsonFormatter(logging.Formatter):
    """One JSON object per line, for production/container logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": dt.datetime.fromtimestamp(
                record.created, tz=dt.timezone.utc
            ).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "func": record.funcName,
            "line": record.lineno,
        }

        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)

        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value

        # default=str so a stray UUID/Decimal/model instance in `extra` can
        # never take down the handler that is supposed to be reporting errors.
        return json.dumps(payload, default=str, ensure_ascii=False)
