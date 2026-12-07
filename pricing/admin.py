from django.contrib import admin, messages

from . import services
from .models import PaymentTransaction, Subscription


@admin.register(Subscription)
class SubscriptionAdmin(admin.ModelAdmin):
    list_display = (
        "user", "plan", "status", "billing_cycle", "gateway", "auto_renew", "current_period_end",
    )
    list_filter = ("status", "billing_cycle", "gateway", "auto_renew")
    search_fields = ("user__username", "user__email")
    autocomplete_fields = ("user",)
    readonly_fields = ("created_at", "updated_at")


@admin.register(PaymentTransaction)
class PaymentTransactionAdmin(admin.ModelAdmin):
    list_display = (
        "reference", "user", "plan", "gateway", "amount_cents", "currency",
        "status", "created_at", "verified_by",
    )
    list_filter = ("gateway", "status", "billing_cycle")
    search_fields = ("reference", "user__username", "user__email")
    autocomplete_fields = ("user", "verified_by")
    readonly_fields = ("raw_gateway_payload", "created_at", "updated_at", "verified_at")
    actions = ["verify_and_activate"]

    @admin.action(description="Verify & activate selected transactions (bank transfer / cash)")
    def verify_and_activate(self, request, queryset):
        eligible = queryset.filter(
            gateway__in=["bank_transfer", "cash"],
            status=PaymentTransaction.Status.AWAITING_VERIFICATION,
        )
        activated = 0
        for txn in eligible:
            services.mark_manual_transaction_verified(txn, verified_by=request.user)
            activated += 1

        skipped = queryset.count() - activated
        if activated:
            self.message_user(request, f"Activated {activated} transaction(s).", level=messages.SUCCESS)
        if skipped:
            self.message_user(
                request,
                f"Skipped {skipped} transaction(s) — only awaiting_verification bank/cash "
                "transactions can be verified here.",
                level=messages.WARNING,
            )
