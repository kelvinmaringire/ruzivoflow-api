"""Token and cost accounting for one assistant request.

    with track_usage() as tracker:
        ...any number of LangChain chat model calls...
    usage = tracker.result()
    usage.input_tokens, usage.output_tokens, usage.cost_usd, usage.by_model

Tokens come from each reply's ``usage_metadata``, so every chat model call in
the block is counted, however deeply it is nested in chains or graphs.

Prices are USD per million tokens. A model missing from the table is still
counted in tokens; its cost is ``None`` rather than a guess. Check the
provider's price page when adding a model, and override without a deploy with
``AI_MODEL_PRICES='{"model": [input, output]}'`` in ``.env``.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.tracers.context import register_configure_hook

from ..config import get_settings

# (input, output) USD per 1M tokens. Gemini 2.5 Flash paid tier, text.
PRICES: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.30, 2.50),
}

# Registered once: langchain_core's get_usage_metadata_callback() registers a new
# hook on every call and never removes it, which leaks in a long-lived server.
_handler_var: ContextVar[UsageMetadataCallbackHandler | None] = ContextVar(
    "ai_assistant_usage", default=None
)
register_configure_hook(_handler_var, inheritable=True)


@dataclass
class Usage:
    by_model: dict[str, dict] = field(default_factory=dict)

    @property
    def input_tokens(self) -> int:
        return sum(m["input_tokens"] for m in self.by_model.values())

    @property
    def output_tokens(self) -> int:
        return sum(m["output_tokens"] for m in self.by_model.values())

    @property
    def cost_usd(self) -> Decimal | None:
        """Total cost, or None when any model used has no known price."""
        costs = [m["cost_usd"] for m in self.by_model.values()]
        if not costs or any(c is None for c in costs):
            return None
        return sum(costs, Decimal(0))


def price_for(model: str) -> tuple[float, float] | None:
    prices = {**PRICES, **get_settings().ai_model_prices}
    if model in prices:
        return prices[model]
    # "models/gemini-2.5-flash" or a dated variant "gemini-2.5-flash-001"
    for name, price in prices.items():
        if model.endswith(name) or model.startswith(name + "-0"):
            return price
    return None


def cost_of(model: str, input_tokens: int, output_tokens: int) -> Decimal | None:
    price = price_for(model)
    if price is None:
        return None
    per_token = Decimal(1_000_000)
    return (Decimal(str(price[0])) * input_tokens + Decimal(str(price[1])) * output_tokens) / per_token


def summarize(usage_metadata: dict) -> Usage:
    """``UsageMetadataCallbackHandler.usage_metadata`` -> ``Usage`` with costs."""
    by_model = {}
    for model, meta in usage_metadata.items():
        input_tokens = int(meta.get("input_tokens") or 0)
        output_tokens = int(meta.get("output_tokens") or 0)
        by_model[model] = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost_of(model, input_tokens, output_tokens),
        }
    return Usage(by_model)


class _Tracker:
    def __init__(self, handler: UsageMetadataCallbackHandler):
        self._handler = handler

    def result(self) -> Usage:
        return summarize(self._handler.usage_metadata)


@contextmanager
def track_usage():
    """Count tokens of every chat model call in the block; ``.result()`` -> ``Usage``."""
    handler = UsageMetadataCallbackHandler()
    token = _handler_var.set(handler)
    try:
        yield _Tracker(handler)
    finally:
        _handler_var.reset(token)
