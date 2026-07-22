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
    "PlanGateStatusSerializer",
    "PricingMeSerializer",
    "PaymentMethodSerializer",
    "PaymentMethodListResponseSerializer",
    "CheckoutInitializeRequestSerializer",
    "CheckoutInitializeResponseSerializer",
    "ManualPaymentProofRequestSerializer",
    "UsageTokensSerializer",
    "UsageDailyTokensSerializer",
    "UsageSummarySerializer",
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


# --- Response/request-only serializers below: the views they document build
# plain dict payloads by hand (not via a ModelSerializer instance), so these
# exist purely to give drf-spectacular an accurate schema. ---


class PlanGateStatusSerializer(serializers.Serializer):
    """Per-feature Pro-gate flag nested in PricingMeSerializer."""

    disabled = serializers.BooleanField()


class PricingMeSerializer(serializers.Serializer):
    """Response shape for GET /api/pricing/me/."""

    plan = PlanSummarySerializer()
    workflowAiPrompt = PlanGateStatusSerializer()
    workflowSaveCode = PlanGateStatusSerializer()
    workflowScheduler = PlanGateStatusSerializer()
    max_workflows = serializers.IntegerField()
    disabled_node_html_ids = serializers.ListField(child=serializers.CharField())


class PaymentMethodSerializer(serializers.Serializer):
    """One entry in PaymentMethodListResponseSerializer.methods."""

    slug = serializers.CharField()
    display_name = serializers.CharField()
    is_automatic = serializers.BooleanField()
    bank_details = serializers.DictField(required=False)
    instructions = serializers.CharField(required=False)


class PaymentMethodListResponseSerializer(serializers.Serializer):
    methods = PaymentMethodSerializer(many=True)


class CheckoutInitializeRequestSerializer(serializers.Serializer):
    plan_slug = serializers.CharField()
    billing_cycle = serializers.ChoiceField(choices=["monthly", "yearly"], default="monthly")
    gateway = serializers.CharField()
    auto_renew_opt_in = serializers.BooleanField(required=False, default=False)


class CheckoutInitializeResponseSerializer(serializers.Serializer):
    reference = serializers.CharField()
    requires_manual_action = serializers.BooleanField()
    redirect_url = serializers.CharField(required=False)
    bank_details = serializers.DictField(required=False)
    instructions = serializers.CharField(required=False)


class ManualPaymentProofRequestSerializer(serializers.Serializer):
    proof_of_payment = serializers.FileField(required=False)
    notes = serializers.CharField(required=False)


class UsageTokensSerializer(serializers.Serializer):
    prompt = serializers.IntegerField()
    completion = serializers.IntegerField()
    total = serializers.IntegerField()


class UsageDailyTokensSerializer(serializers.Serializer):
    date = serializers.DateField()
    total_tokens = serializers.IntegerField()


class UsageSummarySerializer(serializers.Serializer):
    period_start = serializers.DateTimeField()
    tokens = UsageTokensSerializer()
    daily = UsageDailyTokensSerializer(many=True)
    workflows_count = serializers.IntegerField()
    workflow_runs_count = serializers.IntegerField()
