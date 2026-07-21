"""Gateway registry — the single place new gateways get wired in or removed.

To add PayFast/Stripe later: write pricing/gateways/payfast.py (subclass
PaymentGateway), then add one line here. To remove Paystack: delete
paystack.py, remove its line here, and turn it off in PaymentSettings —
nothing else in the codebase imports PaystackGateway directly.
"""
from __future__ import annotations

from typing import Dict, List, Type

from .base import PaymentGateway
from .manual import BankTransferGateway, CashGateway
from .paystack import PaystackGateway

_REGISTRY: Dict[str, Type[PaymentGateway]] = {
    "paystack": PaystackGateway,
    "bank_transfer": BankTransferGateway,
    "cash": CashGateway,
}


def all_gateway_slugs() -> List[str]:
    return list(_REGISTRY.keys())


def get_gateway(slug: str) -> PaymentGateway:
    try:
        gateway_cls = _REGISTRY[slug]
    except KeyError:
        raise ValueError(f"Unknown payment gateway: {slug!r}") from None
    return gateway_cls()
