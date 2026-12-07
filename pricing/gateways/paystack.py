"""Paystack REST integration — https://paystack.com/docs/api/.

Uses `requests` directly (already a project dependency) rather than a third
party SDK: the whole integration is 3 endpoints (initialize, verify,
charge_authorization) plus one HMAC signature check for the webhook.
"""
from __future__ import annotations

import logging

import requests
from django.conf import settings

from .base import InitializeResult, PaymentGateway, PaymentGatewayError, VerifyResult

logger = logging.getLogger(__name__)

PAYSTACK_BASE_URL = "https://api.paystack.co"


class PaystackGateway(PaymentGateway):
    slug = "paystack"
    display_name = "Paystack"
    is_automatic = True

    def _headers(self) -> dict:
        secret_key = settings.PAYSTACK_SECRET_KEY
        if not secret_key:
            raise PaymentGatewayError("PAYSTACK_SECRET_KEY is not configured on the server.")
        return {"Authorization": f"Bearer {secret_key}", "Content-Type": "application/json"}

    def _request(self, method: str, path: str, **kwargs) -> dict:
        url = f"{PAYSTACK_BASE_URL}{path}"
        try:
            response = requests.request(method, url, headers=self._headers(), timeout=15, **kwargs)
        except requests.RequestException as exc:
            logger.exception("Paystack request failed: %s %s", method, path)
            raise PaymentGatewayError(f"Paystack request failed: {exc}") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise PaymentGatewayError("Paystack returned a non-JSON response.") from exc

        if not response.ok or not payload.get("status", False):
            message = payload.get("message", "Unknown Paystack error")
            raise PaymentGatewayError(f"Paystack error: {message}")
        return payload

    def initialize(self, *, transaction, callback_url: str) -> InitializeResult:
        payload = self._request(
            "POST",
            "/transaction/initialize",
            json={
                "email": transaction.user.email,
                "amount": transaction.amount_cents,
                "currency": transaction.currency,
                "reference": transaction.reference,
                "callback_url": callback_url,
                "metadata": {
                    "plan_slug": transaction.plan.slug,
                    "billing_cycle": transaction.billing_cycle,
                    "user_id": transaction.user_id,
                    "auto_renew_opt_in": transaction.auto_renew_opt_in,
                },
            },
        )
        data = payload.get("data") or {}
        return InitializeResult(
            reference=data.get("reference", transaction.reference),
            redirect_url=data.get("authorization_url"),
            requires_manual_action=False,
            raw=payload,
        )

    def verify(self, *, reference: str) -> VerifyResult:
        payload = self._request("GET", f"/transaction/verify/{reference}")
        return self._verify_result_from_payload(payload)

    def charge_authorization(self, *, subscription, transaction) -> VerifyResult:
        payload = self._request(
            "POST",
            "/transaction/charge_authorization",
            json={
                "authorization_code": subscription.gateway_authorization_code,
                "email": subscription.user.email,
                "amount": transaction.amount_cents,
                "currency": transaction.currency,
                "reference": transaction.reference,
            },
        )
        return self._verify_result_from_payload(payload)

    @staticmethod
    def _verify_result_from_payload(payload: dict) -> VerifyResult:
        data = payload.get("data") or {}
        gateway_status = data.get("status")
        authorization = data.get("authorization") or {}
        return VerifyResult(
            success=gateway_status == "success",
            status=gateway_status or "unknown",
            amount_cents=data.get("amount"),
            currency=data.get("currency"),
            authorization_code=(
                authorization.get("authorization_code") if authorization.get("reusable") else None
            ),
            customer_code=(data.get("customer") or {}).get("customer_code"),
            raw=payload,
        )
