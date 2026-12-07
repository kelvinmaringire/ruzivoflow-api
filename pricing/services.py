"""Payment orchestration — the only place that activates/reverts subscriptions.

Every entry point (checkout, Paystack webhook, frontend post-redirect verify,
manual admin verification, the renewal/expiry Celery tasks) funnels through
process_reference() / activate_subscription() / mark_manual_transaction_verified()
so a payment is never activated in more than one place.
"""
from __future__ import annotations

import logging
import secrets
from datetime import timedelta

from dateutil.relativedelta import relativedelta
from django.db import transaction as db_transaction
from django.utils import timezone

from .entitlements import get_default_plan
from .gateways import PaymentGatewayError, get_gateway
from .models import PaymentSettings, PaymentTransaction, Plan, Subscription

logger = logging.getLogger(__name__)


class CheckoutError(Exception):
    """Raised for any user-facing checkout validation failure (maps to 4xx)."""


def generate_reference(prefix: str = "rzf") -> str:
    return f"{prefix}_{secrets.token_hex(12)}"


def _enabled_gateway_slugs() -> set:
    row = PaymentSettings.load()
    enabled = set()
    if row.paystack_enabled:
        enabled.add("paystack")
    if row.bank_transfer_enabled:
        enabled.add("bank_transfer")
    if row.cash_enabled:
        enabled.add("cash")
    return enabled


def payment_methods_payload() -> dict:
    """Public payload for GET /api/pricing/payment-methods/ — enabled methods only."""
    row = PaymentSettings.load()
    methods = []
    if row.paystack_enabled:
        methods.append({"slug": "paystack", "display_name": "Paystack", "is_automatic": True})
    if row.bank_transfer_enabled:
        methods.append({
            "slug": "bank_transfer",
            "display_name": "Bank Transfer",
            "is_automatic": False,
            "bank_details": {
                "bank_name": row.bank_name,
                "branch_code": row.bank_branch_code,
                "account_number": row.bank_account_number,
                "reference_note": row.bank_account_reference_note,
            },
        })
    if row.cash_enabled:
        methods.append({
            "slug": "cash",
            "display_name": "Cash",
            "is_automatic": False,
            "instructions": row.cash_instructions,
        })
    return {"methods": methods}


def start_checkout(
    *,
    user,
    plan_slug: str,
    billing_cycle: str,
    gateway_slug: str,
    callback_url: str,
    auto_renew_opt_in: bool = False,
):
    """Creates a pending PaymentTransaction and calls the gateway's initialize().

    Returns (transaction, InitializeResult).
    """
    if billing_cycle not in Subscription.Cycle.values:
        raise CheckoutError(f"Invalid billing cycle: {billing_cycle!r}")

    if gateway_slug not in _enabled_gateway_slugs():
        raise CheckoutError(f"Payment method {gateway_slug!r} is not currently available.")

    try:
        plan = Plan.objects.get(slug=plan_slug)
    except Plan.DoesNotExist:
        raise CheckoutError(f"Unknown plan: {plan_slug!r}") from None

    amount_cents = plan.price_cents_for_cycle(billing_cycle)
    if amount_cents <= 0:
        raise CheckoutError("This plan does not require payment.")

    gateway = get_gateway(gateway_slug)
    # Auto-renew only ever makes sense for an automatic gateway with a reusable
    # authorization to charge later — manual methods can never auto-renew.
    auto_renew_opt_in = bool(auto_renew_opt_in) and gateway.is_automatic

    txn = PaymentTransaction.objects.create(
        user=user,
        plan=plan,
        billing_cycle=billing_cycle,
        gateway=gateway_slug,
        reference=generate_reference(),
        amount_cents=amount_cents,
        currency=plan.currency,
        auto_renew_opt_in=auto_renew_opt_in,
    )

    try:
        result = gateway.initialize(transaction=txn, callback_url=callback_url)
    except PaymentGatewayError:
        txn.status = PaymentTransaction.Status.FAILED
        txn.save(update_fields=["status", "updated_at"])
        raise

    if result.requires_manual_action:
        txn.status = PaymentTransaction.Status.AWAITING_VERIFICATION
        txn.save(update_fields=["status", "updated_at"])

    return txn, result


def _billing_period(billing_cycle: str, *, start=None):
    start = start or timezone.now()
    if billing_cycle == Subscription.Cycle.YEARLY:
        end = start + relativedelta(years=1)
    else:
        end = start + relativedelta(months=1)
    return start, end


@db_transaction.atomic
def activate_subscription(
    txn: PaymentTransaction, *, authorization_code: str = "", customer_code: str = ""
) -> Subscription:
    """The single place that actually grants a plan.

    Callers (process_reference / mark_manual_transaction_verified / the
    renewal task) only invoke this once a transaction is confirmed SUCCESS.
    """
    period_start, period_end = _billing_period(txn.billing_cycle)

    subscription, _created = Subscription.objects.select_for_update().get_or_create(
        user=txn.user,
        defaults={"plan": txn.plan},
    )
    subscription.plan = txn.plan
    subscription.status = Subscription.Status.ACTIVE
    subscription.billing_cycle = txn.billing_cycle
    subscription.gateway = txn.gateway
    subscription.current_period_start = period_start
    subscription.current_period_end = period_end
    subscription.auto_renew = bool(txn.auto_renew_opt_in and txn.gateway == "paystack")
    if customer_code:
        subscription.gateway_customer_code = customer_code
    if authorization_code:
        subscription.gateway_authorization_code = authorization_code
    subscription.save()

    profile = getattr(txn.user, "profile", None)
    if profile is not None:
        profile.plan = txn.plan
        profile.save(update_fields=["plan"])

    return subscription


def process_reference(reference: str) -> PaymentTransaction:
    """Automatic-gateway confirmation path (webhook or frontend post-redirect verify).

    Idempotent: a transaction already SUCCESS is returned as-is. Always
    re-verifies amount/status with the gateway itself rather than trusting
    the caller's payload (the webhook body or a query param).
    """
    try:
        txn = PaymentTransaction.objects.select_related("user", "plan").get(reference=reference)
    except PaymentTransaction.DoesNotExist:
        raise CheckoutError(f"Unknown transaction reference: {reference!r}") from None

    if txn.status == PaymentTransaction.Status.SUCCESS:
        return txn

    gateway = get_gateway(txn.gateway)
    if not gateway.is_automatic:
        raise CheckoutError(f"{txn.gateway} transactions cannot be verified automatically.")

    result = gateway.verify(reference=reference)
    txn.raw_gateway_payload = result.raw

    if not result.success:
        txn.status = PaymentTransaction.Status.FAILED
        txn.save(update_fields=["status", "raw_gateway_payload", "updated_at"])
        return txn

    if result.amount_cents is not None and result.amount_cents != txn.amount_cents:
        logger.error(
            "Gateway verify amount mismatch for reference=%s: expected %s got %s",
            reference, txn.amount_cents, result.amount_cents,
        )
        txn.status = PaymentTransaction.Status.FAILED
        txn.save(update_fields=["status", "raw_gateway_payload", "updated_at"])
        return txn

    txn.status = PaymentTransaction.Status.SUCCESS
    txn.save(update_fields=["status", "raw_gateway_payload", "updated_at"])

    activate_subscription(
        txn,
        authorization_code=result.authorization_code or "",
        customer_code=result.customer_code or "",
    )
    return txn


@db_transaction.atomic
def mark_manual_transaction_verified(txn: PaymentTransaction, *, verified_by) -> PaymentTransaction:
    """Called from the Django-admin 'Verify & activate' action for bank/cash transactions."""
    if txn.status == PaymentTransaction.Status.SUCCESS:
        return txn
    txn.status = PaymentTransaction.Status.SUCCESS
    txn.verified_by = verified_by
    txn.verified_at = timezone.now()
    txn.save(update_fields=["status", "verified_by", "verified_at", "updated_at"])
    activate_subscription(txn)
    return txn


def revert_expired_subscriptions() -> int:
    """Celery beat body — downgrades lapsed subscriptions back to the default
    plan. Skips subscriptions currently eligible for an auto-renew attempt so
    attempt_auto_renewals() (which runs earlier in the hour) gets first shot.
    Returns the number of subscriptions downgraded.
    """
    default_plan = get_default_plan()
    now = timezone.now()
    qs = Subscription.objects.select_related("user", "plan").filter(
        status__in=[Subscription.Status.ACTIVE, Subscription.Status.PAST_DUE],
        current_period_end__isnull=False,
        current_period_end__lt=now,
    ).exclude(plan=default_plan)
    qs = qs.exclude(auto_renew=True, gateway="paystack", status=Subscription.Status.ACTIVE)

    count = 0
    for subscription in qs:
        subscription.plan = default_plan
        subscription.status = Subscription.Status.EXPIRED
        subscription.gateway = ""
        subscription.auto_renew = False
        subscription.current_period_start = None
        subscription.current_period_end = None
        subscription.save()

        profile = getattr(subscription.user, "profile", None)
        if profile is not None:
            profile.plan = default_plan
            profile.save(update_fields=["plan"])
        count += 1

    return count


def attempt_auto_renewals() -> int:
    """Celery beat body — one charge_authorization retry per subscription
    expiring within 24h that opted into Paystack auto-renew at checkout.
    Returns the number of subscriptions successfully renewed.
    """
    now = timezone.now()
    window_end = now + timedelta(hours=24)
    gateway = get_gateway("paystack")

    qs = Subscription.objects.select_related("user", "plan").filter(
        status=Subscription.Status.ACTIVE,
        gateway="paystack",
        auto_renew=True,
        current_period_end__isnull=False,
        current_period_end__lte=window_end,
        current_period_end__gt=now,
    )

    renewed = 0
    for subscription in qs:
        amount_cents = subscription.plan.price_cents_for_cycle(subscription.billing_cycle)
        txn = PaymentTransaction.objects.create(
            user=subscription.user,
            plan=subscription.plan,
            billing_cycle=subscription.billing_cycle,
            gateway="paystack",
            reference=generate_reference(prefix="renew"),
            amount_cents=amount_cents,
            currency=subscription.plan.currency,
            auto_renew_opt_in=True,
        )
        try:
            result = gateway.charge_authorization(subscription=subscription, transaction=txn)
        except PaymentGatewayError:
            logger.exception("Paystack auto-renewal charge failed for user_id=%s", subscription.user_id)
            result = None

        if result and result.success:
            txn.status = PaymentTransaction.Status.SUCCESS
            txn.raw_gateway_payload = result.raw
            txn.save(update_fields=["status", "raw_gateway_payload", "updated_at"])
            activate_subscription(
                txn,
                authorization_code=result.authorization_code or subscription.gateway_authorization_code,
                customer_code=result.customer_code or subscription.gateway_customer_code,
            )
            renewed += 1
        else:
            txn.status = PaymentTransaction.Status.FAILED
            if result:
                txn.raw_gateway_payload = result.raw
                txn.save(update_fields=["status", "raw_gateway_payload", "updated_at"])
            else:
                txn.save(update_fields=["status", "updated_at"])
            subscription.status = Subscription.Status.PAST_DUE
            subscription.auto_renew = False
            subscription.save(update_fields=["status", "auto_renew", "updated_at"])

    return renewed
