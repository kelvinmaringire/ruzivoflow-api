"""Payment gateway interface.

Add a new gateway (PayFast, Stripe, ...) by subclassing PaymentGateway and
registering it in registry.py. Nothing outside this package should import a
concrete gateway class directly — always go through registry.get_gateway().
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class InitializeResult:
    reference: str
    redirect_url: Optional[str]
    requires_manual_action: bool
    raw: dict = field(default_factory=dict)


@dataclass
class VerifyResult:
    success: bool
    status: str
    amount_cents: Optional[int] = None
    currency: Optional[str] = None
    authorization_code: Optional[str] = None
    customer_code: Optional[str] = None
    raw: dict = field(default_factory=dict)


class PaymentGatewayError(Exception):
    """Raised when a gateway call fails (network error, non-2xx response, bad signature)."""


class PaymentGateway:
    slug: str = ""
    display_name: str = ""
    is_automatic: bool = True

    def initialize(self, *, transaction, callback_url: str) -> InitializeResult:
        raise NotImplementedError

    def verify(self, *, reference: str) -> VerifyResult:
        raise NotImplementedError

    def charge_authorization(self, *, subscription, transaction) -> VerifyResult:
        """Charge a previously stored authorization/token for auto-renewal.

        Only meaningful for automatic gateways that support token reuse.
        """
        raise NotImplementedError(f"{self.slug or type(self).__name__} does not support charge-by-authorization.")
