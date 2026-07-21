from rest_framework import serializers

from .models import PaymentTransaction, Plan, Subscription
from .stream_serializers import FaqsField, PlanCardsField  # noqa: F401 — re-export

__all__ = [
    "FaqsField",
    "PlanCardsField",
    "PlanSerializer",
    "PlanSummarySerializer",
    "SubscriptionSerializer",
    "PaymentTransactionSerializer",
]


class PlanSerializer(serializers.ModelSerializer):
    class Meta:
        model = Plan
        fields = [
            "id",
            "slug",
            "name",
            "is_default",
            "max_workflows",
            "ai_assistant_enabled",
            "disabled_node_html_ids",
            "currency",
            "price_monthly_cents",
            "price_yearly_cents",
        ]


class SubscriptionSerializer(serializers.ModelSerializer):
    plan = PlanSerializer(read_only=True)

    class Meta:
        model = Subscription
        fields = [
            "plan",
            "status",
            "billing_cycle",
            "gateway",
            "current_period_start",
            "current_period_end",
            "auto_renew",
        ]


class PaymentTransactionSerializer(serializers.ModelSerializer):
    plan = PlanSerializer(read_only=True)

    class Meta:
        model = PaymentTransaction
        fields = [
            "id",
            "plan",
            "billing_cycle",
            "gateway",
            "reference",
            "amount_cents",
            "currency",
            "status",
            "auto_renew_opt_in",
            "proof_of_payment",
            "verified_at",
            "created_at",
        ]
        read_only_fields = fields


class PlanSummarySerializer(serializers.ModelSerializer):
    """Compact plan payload nested on user profile /pricing/me/."""

    class Meta:
        model = Plan
        fields = [
            "slug",
            "name",
            "max_workflows",
            "ai_assistant_enabled",
            "disabled_node_html_ids",
        ]
