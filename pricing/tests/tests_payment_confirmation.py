"""
Tests for confirming a payment — the paths that actually grant a paid plan.

services.process_reference() is the only automatic route to a granted plan,
and it deliberately re-verifies with the gateway instead of trusting whoever
called it. The two things that must never work are a webhook whose signature
does not check out, and a payment whose amount does not match what the
transaction says it should be.
"""
import hashlib
import hmac
import json
import tempfile
from unittest import mock

from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from rest_framework import status
from rest_framework.test import APITestCase

from pricing import services
from pricing.gateways import PaymentGatewayError, VerifyResult
from pricing.models import PaymentTransaction, Plan, Subscription


SECRET = "sk_test_secret"
MEDIA_ROOT = tempfile.mkdtemp()


class FakeAutomaticGateway:
    is_automatic = True

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.verify_calls = []

    def verify(self, *, reference):
        self.verify_calls.append(reference)
        if self.error:
            raise self.error
        return self.result


class FakeManualGateway:
    is_automatic = False


def success_result(amount_cents):
    return VerifyResult(
        success=True,
        status="success",
        amount_cents=amount_cents,
        currency="ZAR",
        authorization_code="AUTH_abc",
        customer_code="CUS_abc",
        raw={"status": "success"},
    )


class ConfirmationTestCase(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="payer", password="pass12345")
        self.pro = Plan.objects.get(slug="pro")
        self.starter = Plan.objects.get(slug="starter")
        self.txn = self.make_transaction()

    def make_transaction(self, **overrides):
        fields = {
            "user": self.user,
            "plan": self.pro,
            "billing_cycle": "monthly",
            "gateway": "paystack",
            "reference": services.generate_reference(),
            "amount_cents": self.pro.price_monthly_cents,
            "currency": "ZAR",
        }
        fields.update(overrides)
        return PaymentTransaction.objects.create(**fields)

    def process(self, gateway, reference=None):
        with mock.patch("pricing.services.get_gateway", return_value=gateway):
            return services.process_reference(reference or self.txn.reference)

    def assertNoPlanGranted(self):
        self.assertFalse(Subscription.objects.filter(user=self.user).exists())
        self.user.profile.refresh_from_db()
        self.assertEqual(self.user.profile.plan, self.starter)


class ProcessReferenceTests(ConfirmationTestCase):
    def test_a_confirmed_payment_grants_the_plan(self):
        gateway = FakeAutomaticGateway(success_result(self.txn.amount_cents))

        txn = self.process(gateway)

        self.assertEqual(txn.status, PaymentTransaction.Status.SUCCESS)
        subscription = Subscription.objects.get(user=self.user)
        self.assertEqual(subscription.plan, self.pro)
        self.assertEqual(subscription.status, Subscription.Status.ACTIVE)

    def test_the_profile_plan_is_synced_so_the_editor_gates_open(self):
        self.process(FakeAutomaticGateway(success_result(self.txn.amount_cents)))

        self.user.profile.refresh_from_db()
        self.assertEqual(self.user.profile.plan, self.pro)

    def test_the_gateway_is_asked_rather_than_the_caller_trusted(self):
        gateway = FakeAutomaticGateway(success_result(self.txn.amount_cents))

        self.process(gateway)

        self.assertEqual(gateway.verify_calls, [self.txn.reference])

    def test_an_amount_that_does_not_match_is_refused(self):
        """The defence against paying R1 and claiming the Pro plan."""
        gateway = FakeAutomaticGateway(success_result(100))

        txn = self.process(gateway)

        self.assertEqual(txn.status, PaymentTransaction.Status.FAILED)
        self.assertNoPlanGranted()

    def test_an_overpayment_is_also_refused(self):
        txn = self.process(FakeAutomaticGateway(success_result(self.txn.amount_cents + 1)))

        self.assertEqual(txn.status, PaymentTransaction.Status.FAILED)
        self.assertNoPlanGranted()

    def test_a_gateway_that_reports_failure_grants_nothing(self):
        gateway = FakeAutomaticGateway(
            VerifyResult(success=False, status="failed", raw={"status": "failed"}),
        )

        txn = self.process(gateway)

        self.assertEqual(txn.status, PaymentTransaction.Status.FAILED)
        self.assertNoPlanGranted()

    def test_a_gateway_that_omits_the_amount_is_taken_at_its_word(self):
        """Documents the current rule: only a *mismatching* amount is refused."""
        gateway = FakeAutomaticGateway(
            VerifyResult(success=True, status="success", amount_cents=None),
        )

        txn = self.process(gateway)

        self.assertEqual(txn.status, PaymentTransaction.Status.SUCCESS)

    def test_the_gateway_reply_is_kept_for_auditing(self):
        self.process(FakeAutomaticGateway(success_result(self.txn.amount_cents)))

        self.txn.refresh_from_db()
        self.assertEqual(self.txn.raw_gateway_payload, {"status": "success"})

    def test_an_unknown_reference_is_refused(self):
        with self.assertRaises(services.CheckoutError):
            self.process(FakeAutomaticGateway(success_result(1)), reference="rzf_nope")

    def test_processing_the_same_reference_twice_changes_nothing(self):
        """Paystack retries its webhook, and the SPA verifies after redirect —
        the same payment routinely arrives twice."""
        first_gateway = FakeAutomaticGateway(success_result(self.txn.amount_cents))
        self.process(first_gateway)
        period_end = Subscription.objects.get(user=self.user).current_period_end

        second_gateway = FakeAutomaticGateway(success_result(self.txn.amount_cents))
        self.process(second_gateway)

        # The second pass short-circuits before re-verifying or re-granting.
        self.assertEqual(second_gateway.verify_calls, [])
        self.assertEqual(Subscription.objects.get(user=self.user).current_period_end, period_end)
        self.assertEqual(PaymentTransaction.objects.filter(user=self.user).count(), 1)

    def test_a_manual_transaction_cannot_be_auto_verified(self):
        """Bank and cash payments are confirmed by a human in the admin."""
        manual = self.make_transaction(
            gateway="bank_transfer", reference=services.generate_reference(),
        )

        with self.assertRaises(services.CheckoutError):
            self.process(FakeManualGateway(), reference=manual.reference)

        self.assertNoPlanGranted()

    def test_a_gateway_outage_propagates_rather_than_failing_the_payment(self):
        """A network blip must not mark a possibly-good payment as failed."""
        gateway = FakeAutomaticGateway(error=PaymentGatewayError("timeout"))

        with self.assertRaises(PaymentGatewayError):
            self.process(gateway)

        self.txn.refresh_from_db()
        self.assertEqual(self.txn.status, PaymentTransaction.Status.PENDING)


@override_settings(PAYSTACK_SECRET_KEY=SECRET)
class PaystackWebhookTests(APITestCase):
    """The authoritative activation path — and an endpoint anyone on the
    internet can POST to, so the signature check is the whole security model."""

    def setUp(self):
        self.user = User.objects.create_user(username="payer", password="pass12345")
        self.pro = Plan.objects.get(slug="pro")
        self.txn = PaymentTransaction.objects.create(
            user=self.user,
            plan=self.pro,
            billing_cycle="monthly",
            gateway="paystack",
            reference=services.generate_reference(),
            amount_cents=self.pro.price_monthly_cents,
        )
        self.url = reverse("pricing-paystack-webhook")

    @staticmethod
    def sign(body, secret=SECRET):
        return hmac.new(secret.encode("utf-8"), body, hashlib.sha512).hexdigest()

    def body(self, reference=None, event="charge.success"):
        return json.dumps({
            "event": event,
            "data": {"reference": reference or self.txn.reference},
        }).encode("utf-8")

    def post(self, body, signature=None, gateway=None):
        headers = {}
        if signature is not None:
            headers["HTTP_X_PAYSTACK_SIGNATURE"] = signature
        with mock.patch(
            "pricing.services.get_gateway",
            return_value=gateway or FakeAutomaticGateway(success_result(self.txn.amount_cents)),
        ):
            return self.client.post(
                self.url, body, content_type="application/json", **headers,
            )

    def assertNotActivated(self):
        self.txn.refresh_from_db()
        self.assertNotEqual(self.txn.status, PaymentTransaction.Status.SUCCESS)
        self.assertFalse(Subscription.objects.filter(user=self.user).exists())

    def test_a_correctly_signed_charge_success_activates_the_plan(self):
        body = self.body()

        response = self.post(body, self.sign(body))

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.txn.refresh_from_db()
        self.assertEqual(self.txn.status, PaymentTransaction.Status.SUCCESS)
        self.assertEqual(Subscription.objects.get(user=self.user).plan, self.pro)

    def test_a_forged_request_activates_nothing(self):
        body = self.body()

        response = self.post(body, "deadbeef")

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertNotActivated()

    def test_a_request_with_no_signature_activates_nothing(self):
        response = self.post(self.body(), signature=None)

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertNotActivated()

    def test_a_signature_computed_with_the_wrong_secret_is_rejected(self):
        body = self.body()

        response = self.post(body, self.sign(body, secret="sk_test_attacker"))

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertNotActivated()

    def test_a_body_altered_after_signing_is_rejected(self):
        """The signature covers the raw body, so swapping the reference in
        breaks it."""
        signature = self.sign(self.body())
        tampered = self.body(reference="rzf_someone_elses")

        response = self.post(tampered, signature)

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertNotActivated()

    @override_settings(PAYSTACK_SECRET_KEY="")
    def test_an_unconfigured_secret_refuses_every_webhook(self):
        body = self.body()

        response = self.post(body, self.sign(body))

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertNotActivated()

    def test_a_malformed_body_is_rejected(self):
        body = b"not json"

        response = self.post(body, self.sign(body))

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_an_unrelated_event_is_acknowledged_without_granting_anything(self):
        body = self.body(event="charge.failed")

        response = self.post(body, self.sign(body))

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertNotActivated()

    def test_an_event_with_no_reference_is_acknowledged(self):
        body = json.dumps({"event": "charge.success", "data": {}}).encode("utf-8")

        response = self.post(body, self.sign(body))

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertNotActivated()

    def test_an_unknown_reference_is_acknowledged_rather_than_retried_forever(self):
        body = self.body(reference="rzf_unknown")

        response = self.post(body, self.sign(body))

        self.assertEqual(response.status_code, status.HTTP_200_OK)

    def test_a_gateway_outage_still_acknowledges_the_webhook(self):
        body = self.body()

        response = self.post(
            body, self.sign(body), gateway=FakeAutomaticGateway(error=PaymentGatewayError("down")),
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertNotActivated()

    def test_the_webhook_needs_no_login(self):
        """Paystack cannot authenticate as a user; the signature is the proof."""
        body = self.body()

        response = self.post(body, self.sign(body))

        self.assertEqual(response.status_code, status.HTTP_200_OK)


class PaystackVerifyViewTests(APITestCase):
    """The SPA's post-redirect check — convenience only, and scoped to the caller."""

    def setUp(self):
        self.user = User.objects.create_user(username="payer", password="pass12345")
        self.other = User.objects.create_user(username="stranger", password="pass12345")
        self.pro = Plan.objects.get(slug="pro")
        self.txn = PaymentTransaction.objects.create(
            user=self.user,
            plan=self.pro,
            billing_cycle="monthly",
            gateway="paystack",
            reference=services.generate_reference(),
            amount_cents=self.pro.price_monthly_cents,
        )
        self.client.force_authenticate(user=self.user)

    def url(self, reference):
        return reverse("pricing-paystack-verify", args=[reference])

    def get(self, reference, gateway=None):
        with mock.patch(
            "pricing.services.get_gateway",
            return_value=gateway or FakeAutomaticGateway(success_result(self.txn.amount_cents)),
        ):
            return self.client.get(self.url(reference))

    def test_verifying_your_own_reference_confirms_the_payment(self):
        response = self.get(self.txn.reference)

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["status"], PaymentTransaction.Status.SUCCESS)

    def test_you_cannot_verify_someone_elses_reference(self):
        """Ownership is checked before the gateway is ever contacted."""
        self.client.force_authenticate(user=self.other)

        response = self.get(self.txn.reference)

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
        self.txn.refresh_from_db()
        self.assertEqual(self.txn.status, PaymentTransaction.Status.PENDING)
        self.assertFalse(Subscription.objects.filter(user=self.user).exists())

    def test_an_unknown_reference_is_a_404(self):
        response = self.get("rzf_unknown")

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

    def test_verifying_requires_authentication(self):
        self.client.force_authenticate(user=None)

        response = self.get(self.txn.reference)

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_a_gateway_outage_is_reported_as_a_bad_gateway(self):
        response = self.get(
            self.txn.reference, gateway=FakeAutomaticGateway(error=PaymentGatewayError("down")),
        )

        self.assertEqual(response.status_code, status.HTTP_502_BAD_GATEWAY)


@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class ManualPaymentProofTests(APITestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="payer", password="pass12345")
        self.other = User.objects.create_user(username="stranger", password="pass12345")
        self.pro = Plan.objects.get(slug="pro")
        self.txn = self.make_transaction("bank_transfer")
        self.client.force_authenticate(user=self.user)

    def make_transaction(self, gateway, **overrides):
        fields = {
            "user": self.user,
            "plan": self.pro,
            "billing_cycle": "monthly",
            "gateway": gateway,
            "reference": services.generate_reference(),
            "amount_cents": self.pro.price_monthly_cents,
            "status": PaymentTransaction.Status.AWAITING_VERIFICATION,
        }
        fields.update(overrides)
        return PaymentTransaction.objects.create(**fields)

    def url(self, reference):
        return reverse("pricing-manual-proof", args=[reference])

    @staticmethod
    def proof():
        return SimpleUploadedFile("proof.png", b"image-bytes", content_type="image/png")

    def test_uploading_proof_parks_the_payment_for_an_admin(self):
        response = self.client.post(
            self.url(self.txn.reference),
            {"proof_of_payment": self.proof(), "notes": "Paid on Tuesday"},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.txn.refresh_from_db()
        self.assertEqual(self.txn.status, PaymentTransaction.Status.AWAITING_VERIFICATION)
        self.assertTrue(self.txn.proof_of_payment)
        self.assertEqual(self.txn.notes, "Paid on Tuesday")

    def test_uploading_proof_does_not_grant_the_plan(self):
        """Only an admin's verification does — a screenshot is not a payment."""
        self.client.post(
            self.url(self.txn.reference),
            {"proof_of_payment": self.proof()},
            format="multipart",
        )

        self.assertFalse(Subscription.objects.filter(user=self.user).exists())
        self.user.profile.refresh_from_db()
        self.assertEqual(self.user.profile.plan.slug, "starter")

    def test_you_cannot_upload_proof_against_someone_elses_payment(self):
        self.client.force_authenticate(user=self.other)

        response = self.client.post(
            self.url(self.txn.reference),
            {"proof_of_payment": self.proof()},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
        self.txn.refresh_from_db()
        self.assertFalse(self.txn.proof_of_payment)

    def test_a_card_payment_does_not_accept_proof(self):
        paystack_txn = self.make_transaction("paystack")

        response = self.client.post(
            self.url(paystack_txn.reference),
            {"proof_of_payment": self.proof()},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_an_already_verified_payment_is_left_alone(self):
        verified = self.make_transaction(
            "bank_transfer", status=PaymentTransaction.Status.SUCCESS, notes="verified",
        )

        response = self.client.post(
            self.url(verified.reference),
            {"proof_of_payment": self.proof(), "notes": "sneaky edit"},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        verified.refresh_from_db()
        self.assertEqual(verified.status, PaymentTransaction.Status.SUCCESS)
        self.assertEqual(verified.notes, "verified")

    def test_uploading_requires_authentication(self):
        self.client.force_authenticate(user=None)

        response = self.client.post(
            self.url(self.txn.reference),
            {"proof_of_payment": self.proof()},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_an_unknown_reference_is_a_404(self):
        response = self.client.post(
            self.url("rzf_unknown"), {"proof_of_payment": self.proof()}, format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
