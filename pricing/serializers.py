from rest_framework import serializers

from .models import Plan
from .stream_serializers import FaqsField, PlanCardsField  # noqa: F401 — re-export

__all__ = [
    "FaqsField",
    "PlanCardsField",
    "PlanSerializer",
    "PlanSummarySerializer",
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
        ]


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
