import hashlib
import hmac
import json
import logging

from django.conf import settings
from drf_spectacular.utils import extend_schema
from rest_framework import generics, status
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from . import services
from .entitlements import get_default_plan, me_payload
from .gateways import PaymentGatewayError
from .models import PaymentTransaction, Plan, Subscription
from .serializers import (
    CheckoutInitializeRequestSerializer,
    CheckoutInitializeResponseSerializer,
    ManualPaymentProofRequestSerializer,
    PaymentMethodListResponseSerializer,
    PaymentTransactionSerializer,
    PlanSerializer,
    PricingMeSerializer,
    SubscriptionSerializer,
    UsageSummarySerializer,
)
from .usage import usage_summary_payload

logger = logging.getLogger(__name__)


class PlanListView(generics.ListAPIView):
    """GET /pricing/plans/ — assignable app plans + entitlements."""

    queryset = Plan.objects.all()
    serializer_class = PlanSerializer
    permission_classes = [AllowAny]


class PricingMeView(APIView):
    """GET /pricing/me/ — current user's plan gates for the editor."""

    permission_classes = [IsAuthenticated]

    @extend_schema(responses=PricingMeSerializer)
    def get(self, request):
        return Response(me_payload(request.user))


class PaymentMethodListView(APIView):
    """GET /pricing/payment-methods/ — enabled methods + bank/cash details."""

    permission_classes = [AllowAny]

    @extend_schema(responses=PaymentMethodListResponseSerializer)
    def get(self, request):
        return Response(services.payment_methods_payload())


class CheckoutInitializeView(APIView):
    """POST /pricing/checkout/initialize/ — start a payment for a plan upgrade."""

    permission_classes = [IsAuthenticated]

    @extend_schema(
        request=CheckoutInitializeRequestSerializer,
        responses={201: CheckoutInitializeResponseSerializer},
    )
    def post(self, request):
        plan_slug = request.data.get("plan_slug")
        billing_cycle = request.data.get("billing_cycle", "monthly")
        gateway_slug = request.data.get("gateway")
        auto_renew_opt_in = bool(request.data.get("auto_renew_opt_in", False))

        if not plan_slug or not gateway_slug:
            return Response(
                {"detail": "plan_slug and gateway are required."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        callback_url = f"{settings.FRONTEND_URL}/dashboard/billing"

        try:
            txn, result = services.start_checkout(
                user=request.user,
                plan_slug=plan_slug,
                billing_cycle=billing_cycle,
                gateway_slug=gateway_slug,
                callback_url=callback_url,
                auto_renew_opt_in=auto_renew_opt_in,
            )
        except services.CheckoutError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        except PaymentGatewayError as exc:
            logger.exception("Checkout initialize failed for plan=%s gateway=%s", plan_slug, gateway_slug)
            return Response({"detail": str(exc)}, status=status.HTTP_502_BAD_GATEWAY)

        payload = {
            "reference": txn.reference,
            "requires_manual_action": result.requires_manual_action,
        }
        if result.redirect_url:
            payload["redirect_url"] = result.redirect_url
        if result.requires_manual_action:
            methods = services.payment_methods_payload()["methods"]
            method_entry = next((m for m in methods if m["slug"] == gateway_slug), None)
            if method_entry:
                for key in ("bank_details", "instructions"):
                    if key in method_entry:
                        payload[key] = method_entry[key]

        return Response(payload, status=status.HTTP_201_CREATED)


class PaystackVerifyView(APIView):
    """GET /pricing/checkout/paystack/verify/<reference>/ — post-redirect confirmation.

    The Paystack webhook is the authoritative activation path; this endpoint
    just lets the frontend get a fast, synchronous answer after redirect.
    """

    permission_classes = [IsAuthenticated]

    @extend_schema(responses=PaymentTransactionSerializer)
    def get(self, request, reference):
        owned = PaymentTransaction.objects.filter(reference=reference, user=request.user).exists()
        if not owned:
            return Response({"detail": "Not found."}, status=status.HTTP_404_NOT_FOUND)

        try:
            txn = services.process_reference(reference)
        except services.CheckoutError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_404_NOT_FOUND)
        except PaymentGatewayError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_502_BAD_GATEWAY)

        return Response(PaymentTransactionSerializer(txn).data)


class PaystackWebhookView(APIView):
    """POST /pricing/webhooks/paystack/ — server-to-server, signature-verified.

    This is the authoritative source of truth for activating a Paystack
    payment: it does not trust the frontend's post-redirect verify call.
    """

    permission_classes = [AllowAny]
    authentication_classes = []

    @extend_schema(request=None, responses={200: None})
    def post(self, request):
        secret = settings.PAYSTACK_SECRET_KEY
        signature = request.headers.get("x-paystack-signature", "")
        raw_body = request.body

        if not secret or not signature:
            return Response(status=status.HTTP_400_BAD_REQUEST)

        computed = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha512).hexdigest()
        if not hmac.compare_digest(computed, signature):
            logger.warning("Paystack webhook signature mismatch")
            return Response(status=status.HTTP_400_BAD_REQUEST)

        try:
            event = json.loads(raw_body)
        except ValueError:
            return Response(status=status.HTTP_400_BAD_REQUEST)

        if event.get("event") == "charge.success":
            reference = (event.get("data") or {}).get("reference")
            if reference:
                try:
                    services.process_reference(reference)
                except (services.CheckoutError, PaymentGatewayError):
                    logger.exception("Paystack webhook processing failed for reference=%s", reference)

        return Response(status=status.HTTP_200_OK)


class ManualPaymentSubmitView(APIView):
    """POST /pricing/checkout/manual/<reference>/proof/ — upload bank/cash proof."""

    permission_classes = [IsAuthenticated]
    parser_classes = [MultiPartParser, FormParser]

    @extend_schema(
        request=ManualPaymentProofRequestSerializer,
        responses=PaymentTransactionSerializer,
    )
    def post(self, request, reference):
        try:
            txn = PaymentTransaction.objects.get(reference=reference, user=request.user)
        except PaymentTransaction.DoesNotExist:
            return Response({"detail": "Not found."}, status=status.HTTP_404_NOT_FOUND)

        if txn.gateway not in ("bank_transfer", "cash"):
            return Response(
                {"detail": "This transaction does not accept manual proof."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if txn.status == PaymentTransaction.Status.SUCCESS:
            return Response(PaymentTransactionSerializer(txn).data)

        proof = request.FILES.get("proof_of_payment")
        notes = request.data.get("notes", "")
        update_fields = ["updated_at", "status"]
        if proof:
            txn.proof_of_payment = proof
            update_fields.append("proof_of_payment")
        if notes:
            txn.notes = notes
            update_fields.append("notes")
        txn.status = PaymentTransaction.Status.AWAITING_VERIFICATION
        txn.save(update_fields=update_fields)
        return Response(PaymentTransactionSerializer(txn).data)


class SubscriptionStatusView(APIView):
    """GET /pricing/subscription/ — current user's subscription state."""

    permission_classes = [IsAuthenticated]

    @extend_schema(responses=SubscriptionSerializer)
    def get(self, request):
        subscription, _created = Subscription.objects.select_related("plan").get_or_create(
            user=request.user,
            defaults={"plan": get_default_plan()},
        )
        return Response(SubscriptionSerializer(subscription).data)


class InvoiceListView(generics.ListAPIView):
    """GET /pricing/invoices/ — the caller's payment/invoice history."""

    serializer_class = PaymentTransactionSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return PaymentTransaction.objects.filter(user=self.request.user).select_related("plan")


class UsageSummaryView(APIView):
    """GET /pricing/usage/ — LLM token usage + general app usage for the Usage page."""

    permission_classes = [IsAuthenticated]

    @extend_schema(responses=UsageSummarySerializer)
    def get(self, request):
        return Response(usage_summary_payload(request.user))
