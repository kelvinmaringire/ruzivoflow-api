from django.urls import path

from .views import (
    CheckoutInitializeView,
    InvoiceListView,
    ManualPaymentSubmitView,
    PaymentMethodListView,
    PaystackVerifyView,
    PaystackWebhookView,
    PlanListView,
    PricingMeView,
    SubscriptionStatusView,
    UsageSummaryView,
)

urlpatterns = [
    path("plans/", PlanListView.as_view(), name="pricing-plans"),
    path("me/", PricingMeView.as_view(), name="pricing-me"),
    path("payment-methods/", PaymentMethodListView.as_view(), name="pricing-payment-methods"),
    path("checkout/initialize/", CheckoutInitializeView.as_view(), name="pricing-checkout-initialize"),
    path(
        "checkout/paystack/verify/<str:reference>/",
        PaystackVerifyView.as_view(),
        name="pricing-paystack-verify",
    ),
    path("webhooks/paystack/", PaystackWebhookView.as_view(), name="pricing-paystack-webhook"),
    path(
        "checkout/manual/<str:reference>/proof/",
        ManualPaymentSubmitView.as_view(),
        name="pricing-manual-proof",
    ),
    path("subscription/", SubscriptionStatusView.as_view(), name="pricing-subscription"),
    path("invoices/", InvoiceListView.as_view(), name="pricing-invoices"),
    path("usage/", UsageSummaryView.as_view(), name="pricing-usage"),
]
