"""
Tests for starting a payment: services.start_checkout and the view in front of it.

This is where a user's intent to upgrade turns into a PaymentTransaction row,
so the validation matters: an amount is derived from the plan here and never
taken from the request, a disabled payment method must not be usable, and a
gateway that fails must leave the transaction marked FAILED rather than
pending forever.
"""
from unittest import mock

from django.contrib.auth.models import User
from django.test import TestCase

from rest_framework import status
from rest_framework.test import APITestCase

from pricing import services
from pricing.gateways import InitializeResult, PaymentGatewayError
from pricing.models import PaymentSettings, PaymentTransaction, Plan, Subscription


CHECKOUT_URL = "/api/pricing/checkout/initialize/"
METHODS_URL = "/api/pricing/payment-methods/"


class FakeGateway:
    """Stands in for a real gateway so nothing reaches the network."""

    def __init__(self, *, is_automatic=True, redirect_url="https://pay.test/rzf", error=None):
        self.is_automatic = is_automatic
        self.redirect_url = redirect_url
        self.error = error
        self.initialize_calls = []

    def initialize(self, *, transaction, callback_url):
        self.initialize_calls.append((transaction, callback_url))
        if self.error:
            raise self.error
        return InitializeResult(
            reference=transaction.reference,
            redirect_url=self.redirect_url,
            requires_manual_action=not self.is_automatic,
        )


class CheckoutTestCase(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="payer", password="pass12345")
        self.pro = Plan.objects.get(slug="pro")
        self.starter = Plan.objects.get(slug="starter")

        settings_row = PaymentSettings.load()
        settings_row.paystack_enabled = True
        settings_row.bank_transfer_enabled = True
        settings_row.cash_enabled = False
        settings_row.save()

    def start(self, gateway=None, **overrides):
        gateway = gateway or FakeGateway()
        kwargs = {
            "user": self.user,
            "plan_slug": "pro",
            "billing_cycle": "monthly",
            "gateway_slug": "paystack",
            "callback_url": "https://app.test/dashboard/billing",
        }
        kwargs.update(overrides)
        with mock.patch("pricing.services.get_gateway", return_value=gateway):
            return services.start_checkout(**kwargs)


class StartCheckoutValidationTests(CheckoutTestCase):
    def test_an_unknown_billing_cycle_is_refused(self):
        with self.assertRaises(services.CheckoutError):
            self.start(billing_cycle="weekly")

        self.assertEqual(PaymentTransaction.objects.count(), 0)

    def test_an_unknown_plan_is_refused(self):
        with self.assertRaises(services.CheckoutError):
            self.start(plan_slug="enterprise")

        self.assertEqual(PaymentTransaction.objects.count(), 0)

    def test_a_payment_method_the_admin_switched_off_is_refused(self):
        row = PaymentSettings.load()
        row.paystack_enabled = False
        row.save()

        with self.assertRaises(services.CheckoutError):
            self.start(gateway_slug="paystack")

        self.assertEqual(PaymentTransaction.objects.count(), 0)

    def test_a_method_that_was_never_enabled_is_refused(self):
        with self.assertRaises(services.CheckoutError):
            self.start(gateway_slug="cash")

    def test_a_free_plan_cannot_be_checked_out(self):
        """Starter costs nothing, so there is no payment to start."""
        with self.assertRaises(services.CheckoutError):
            self.start(plan_slug="starter")

        self.assertEqual(PaymentTransaction.objects.count(), 0)


class StartCheckoutTests(CheckoutTestCase):
    def test_the_transaction_records_the_plans_own_price(self):
        """The amount is derived here, never taken from the request."""
        txn, _result = self.start()

        self.assertEqual(txn.amount_cents, self.pro.price_monthly_cents)
        self.assertEqual(txn.currency, self.pro.currency)
        self.assertEqual(txn.status, PaymentTransaction.Status.PENDING)

    def test_a_yearly_checkout_charges_the_yearly_price(self):
        txn, _result = self.start(billing_cycle="yearly")

        self.assertEqual(txn.amount_cents, self.pro.price_yearly_cents)
        self.assertEqual(txn.billing_cycle, "yearly")

    def test_each_checkout_gets_its_own_reference(self):
        first, _ = self.start()
        second, _ = self.start()

        self.assertNotEqual(first.reference, second.reference)
        self.assertTrue(first.reference.startswith("rzf_"))

    def test_the_gateway_is_told_where_to_send_the_user_back(self):
        gateway = FakeGateway()

        self.start(gateway=gateway)

        _txn, callback_url = gateway.initialize_calls[0]
        self.assertEqual(callback_url, "https://app.test/dashboard/billing")

    def test_a_manual_method_parks_the_transaction_for_verification(self):
        txn, result = self.start(
            gateway_slug="bank_transfer", gateway=FakeGateway(is_automatic=False),
        )

        self.assertTrue(result.requires_manual_action)
        self.assertEqual(txn.status, PaymentTransaction.Status.AWAITING_VERIFICATION)

    def test_a_gateway_failure_marks_the_transaction_failed_rather_than_leaving_it_pending(self):
        gateway = FakeGateway(error=PaymentGatewayError("Paystack is down"))

        with self.assertRaises(PaymentGatewayError):
            self.start(gateway=gateway)

        txn = PaymentTransaction.objects.get()
        self.assertEqual(txn.status, PaymentTransaction.Status.FAILED)

    def test_no_plan_is_granted_just_by_starting_a_checkout(self):
        self.start()

        self.assertFalse(Subscription.objects.filter(user=self.user).exists())
        self.user.profile.refresh_from_db()
        self.assertEqual(self.user.profile.plan, self.starter)


class AutoRenewOptInTests(CheckoutTestCase):
    def test_opting_in_is_recorded_for_an_automatic_gateway(self):
        txn, _result = self.start(auto_renew_opt_in=True)

        self.assertTrue(txn.auto_renew_opt_in)

    def test_a_manual_method_can_never_auto_renew(self):
        """There is no stored authorization to charge again later."""
        txn, _result = self.start(
            gateway_slug="bank_transfer",
            auto_renew_opt_in=True,
            gateway=FakeGateway(is_automatic=False),
        )

        self.assertFalse(txn.auto_renew_opt_in)

    def test_not_opting_in_stays_off(self):
        txn, _result = self.start()

        self.assertFalse(txn.auto_renew_opt_in)


class PaymentMethodsPayloadTests(CheckoutTestCase):
    def test_only_enabled_methods_are_advertised(self):
        response = self.client.get(METHODS_URL)

        slugs = [method["slug"] for method in response.json()["methods"]]
        self.assertEqual(slugs, ["paystack", "bank_transfer"])

    def test_the_list_is_public_so_the_pricing_page_can_read_it(self):
        response = self.client.get(METHODS_URL)

        self.assertEqual(response.status_code, status.HTTP_200_OK)

    def test_bank_transfer_carries_the_details_a_payer_needs(self):
        row = PaymentSettings.load()
        row.bank_name = "Bank Zero"
        row.bank_account_number = "70052879388"
        row.save()

        methods = self.client.get(METHODS_URL).json()["methods"]
        bank = next(m for m in methods if m["slug"] == "bank_transfer")

        self.assertEqual(bank["bank_details"]["bank_name"], "Bank Zero")
        self.assertEqual(bank["bank_details"]["account_number"], "70052879388")
        self.assertFalse(bank["is_automatic"])

    def test_cash_appears_only_once_an_admin_turns_it_on(self):
        row = PaymentSettings.load()
        row.cash_enabled = True
        row.cash_instructions = "Ask at the desk."
        row.save()

        methods = self.client.get(METHODS_URL).json()["methods"]
        cash = next(m for m in methods if m["slug"] == "cash")

        self.assertEqual(cash["instructions"], "Ask at the desk.")


class CheckoutInitializeViewTests(APITestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="payer", password="pass12345")
        row = PaymentSettings.load()
        row.paystack_enabled = True
        row.bank_transfer_enabled = True
        row.save()
        self.client.force_authenticate(user=self.user)

    def post(self, fake_gateway=None, **body):
        """`fake_gateway` is the stand-in object; `gateway` in **body is the
        slug the request asks for."""
        payload = {"plan_slug": "pro", "gateway": "paystack", "billing_cycle": "monthly"}
        payload.update(body)
        with mock.patch(
            "pricing.services.get_gateway", return_value=fake_gateway or FakeGateway(),
        ):
            return self.client.post(CHECKOUT_URL, payload, format="json")

    def test_checkout_requires_authentication(self):
        self.client.force_authenticate(user=None)

        response = self.post()

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)
        self.assertEqual(PaymentTransaction.objects.count(), 0)

    def test_a_successful_start_returns_the_reference_and_redirect(self):
        response = self.post()

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(response.data["redirect_url"], "https://pay.test/rzf")
        self.assertTrue(response.data["reference"])
        self.assertFalse(response.data["requires_manual_action"])

    def test_the_transaction_belongs_to_the_caller_not_a_supplied_user(self):
        other = User.objects.create_user(username="victim", password="pass12345")

        self.post(user=other.id)

        self.assertEqual(PaymentTransaction.objects.get().user, self.user)

    def test_a_missing_plan_is_a_400(self):
        response = self.post(plan_slug="")

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("required", response.data["detail"])

    def test_a_missing_gateway_is_a_400(self):
        response = self.post(gateway="")

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_a_rejected_checkout_is_a_400_with_the_reason(self):
        response = self.post(plan_slug="starter")

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("does not require payment", response.data["detail"])

    def test_a_gateway_outage_is_reported_as_a_bad_gateway(self):
        """502 rather than 400 — the request was fine, the provider was not."""
        response = self.post(FakeGateway(error=PaymentGatewayError("Paystack is down")))

        self.assertEqual(response.status_code, status.HTTP_502_BAD_GATEWAY)

    def test_a_manual_checkout_returns_the_bank_details_to_pay_into(self):
        response = self.post_bank_transfer()

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertTrue(response.data["requires_manual_action"])
        self.assertEqual(
            response.data["bank_details"]["bank_name"], PaymentSettings.load().bank_name,
        )

    def test_an_automatic_checkout_carries_no_bank_details(self):
        response = self.post()

        self.assertNotIn("bank_details", response.data)

    def post_bank_transfer(self):
        with mock.patch(
            "pricing.services.get_gateway", return_value=FakeGateway(is_automatic=False),
        ):
            return self.client.post(
                CHECKOUT_URL,
                {"plan_slug": "pro", "gateway": "bank_transfer", "billing_cycle": "monthly"},
                format="json",
            )
