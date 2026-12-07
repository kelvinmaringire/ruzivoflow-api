"""
Optional lifecycle hooks for NodeItemUpdateFormData reader execution.

Visualization nodes register hooks here so views.py stays generic as more
chart types are added.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional, Protocol

logger = logging.getLogger(__name__)


class FormDataUpdateContext(Protocol):
    def reader_failed(self) -> None: ...

    def reader_success(self, response_data: dict) -> None: ...

    def instance_saved(self) -> None: ...

    def response_ready(self, serializer_data: dict) -> None: ...


class _NoOpContext:
    def reader_failed(self) -> None:
        pass

    def reader_success(self, response_data: dict) -> None:
        pass

    def instance_saved(self) -> None:
        pass

    def response_ready(self, serializer_data: dict) -> None:
        pass


_NO_OP = _NoOpContext()

ContextFactory = Callable[..., FormDataUpdateContext]

_REGISTRY: dict[str, ContextFactory] = {}


def register_form_data_hooks(original_id: str, factory: ContextFactory) -> None:
    _REGISTRY[original_id] = factory


def form_data_update_context(original_id: str, **kwargs: Any) -> FormDataUpdateContext:
    factory: Optional[ContextFactory] = _REGISTRY.get(original_id)
    if factory is None:
        return _NO_OP
    return factory(**kwargs)


class PlotlyFormDataUpdateContext:
    """PUT form_data lifecycle logging for Plotly visualization nodes."""

    def __init__(self, *, tag: str, pk, log_start: Callable[[], None]):
        self.tag = tag
        self.pk = pk
        self.t0 = time.monotonic()
        log_start()

    def _elapsed_ms(self) -> int:
        return int((time.monotonic() - self.t0) * 1000)

    def reader_failed(self) -> None:
        logger.exception(
            "[%s] reader raised | pk=%s elapsed_ms=%s",
            self.tag,
            self.pk,
            self._elapsed_ms(),
        )

    def reader_success(self, response_data: dict) -> None:
        fig = (response_data or {}).get("plotly_figure")
        trace_count = len(fig.get("data", [])) if isinstance(fig, dict) else 0
        logger.info(
            "[%s] reader returned | pk=%s elapsed_ms=%s "
            "has_figure=%s traces=%s message=%s",
            self.tag,
            self.pk,
            self._elapsed_ms(),
            trace_count > 0,
            trace_count,
            (response_data or {}).get("message")
            or (response_data or {}).get("error"),
        )

    def instance_saved(self) -> None:
        logger.info(
            "[%s] instance saved | pk=%s elapsed_ms=%s",
            self.tag,
            self.pk,
            self._elapsed_ms(),
        )

    def response_ready(self, serializer_data: dict) -> None:
        rd = serializer_data.get("response_data") or {}
        fig = rd.get("plotly_figure")
        trace_count = len(fig.get("data", [])) if isinstance(fig, dict) else 0
        logger.info(
            "[%s] HTTP response ready | pk=%s elapsed_ms=%s "
            "has_figure=%s traces=%s",
            self.tag,
            self.pk,
            self._elapsed_ms(),
            trace_count > 0,
            trace_count,
        )
