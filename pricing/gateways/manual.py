"""Manually-verified payment methods (bank transfer, cash).

initialize() never calls out anywhere — it just marks the transaction as
awaiting manual verification. verify()/charge_authorization() are
intentionally unsupported: a human admin verifies these via the
"Verify & activate" Django admin action (see pricing/admin.py), never an
automatic poll.
"""
from __future__ import annotations

from .base import InitializeResult, PaymentGateway, VerifyResult


class ManualGateway(PaymentGateway):
    is_automatic = False

    def initialize(self, *, transaction, callback_url: str) -> InitializeResult:
        return InitializeResult(
            reference=transaction.reference,
            redirect_url=None,
            requires_manual_action=True,
            raw={},
        )

    def verify(self, *, reference: str) -> VerifyResult:
        raise NotImplementedError(f"{self.slug} payments are verified manually by an admin.")


class BankTransferGateway(ManualGateway):
    slug = "bank_transfer"
    display_name = "Bank Transfer"


class CashGateway(ManualGateway):
    slug = "cash"
    display_name = "Cash"
