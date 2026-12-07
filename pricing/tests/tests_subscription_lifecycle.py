"""
Tests for the subscription lifecycle: granting a plan, letting it lapse, and
renewing it — plus the read endpoints the billing and usage pages call.

activate_subscription() is the only place a plan is ever granted, and the two
Celery bodies are the only places one is taken away or extended without a user
present, so between them they decide what every account is entitled to.
"""
from datetime import timedelta
from unittest import mock

from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from rest_framework import status
from rest_framework.test import APITestCase

from pricing import services
from pricing.gateways import PaymentGatewayError, VerifyResult
from pricing.models import PaymentTransaction, Plan, Subscription, UsageRecord


class LifecycleTestCase(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="payer", password="pass12345")
        self.pro = Plan.objects.get(slug="pro")
        self.starter = Plan.objects.get(slug="starter")

    def make_transaction(self, **overrides):
        fields = {
            "user": self.user,
            "plan": self.pro,
            "billing_cycle": "monthly",
            "gateway": "paystack",
            "reference": services.generate_reference(),
            "amount_cents": self.pro.price_monthly_cents,
            "status": PaymentTransaction.Status.SUCCESS,
        }
        fields.update(overrides)
        return PaymentTransaction.objects.create(**fields)


class ActivateSubscriptionTests(LifecycleTestCase):
    def test_activating_grants_the_plan_and_opens_a_billing_period(self):
        before = timezone.now()

        subscription = services.activate_subscription(self.make_transaction())

        self.assertEqual(subscription.plan, self.pro)
        self.assertEqual(subscription.status, Subscription.Status.ACTIVE)
        self.assertGreaterEqual(subscription.current_period_start, before)
        self.assertGreater(subscription.current_period_end, subscription.current_period_start)

    def test_a_monthly_purchase_runs_for_a_month(self):
        subscription = services.activate_subscription(self.make_transaction())

        span = subscription.current_period_end - subscription.current_period_start
        self.assertGreaterEqual(span.days, 28)
        self.assertLessEqual(span.days, 31)

    def test_a_yearly_purchase_runs_for_a_year(self):
        subscription = services.activate_subscription(
            self.make_transaction(billing_cycle="yearly", amount_cents=self.pro.price_yearly_cents),
        )

        span = subscription.current_period_end - subscription.current_period_start
        self.assertGreaterEqual(span.days, 365)

    def test_the_profile_plan_is_synced_so_the_editor_gates_open(self):
        services.activate_subscription(self.make_transaction())

        self.user.profile.refresh_from_db()
        self.assertEqual(self.user.profile.plan, self.pro)

    def test_activating_again_extends_rather_than_duplicating(self):
        services.activate_subscription(self.make_transaction())
        services.activate_subscription(self.make_transaction())

        self.assertEqual(Subscription.objects.filter(user=self.user).count(), 1)

    def test_a_renewal_reactivates_a_lapsed_subscription(self):
        Subscription.objects.create(
            user=self.user, plan=self.starter, status=Subscription.Status.EXPIRED,
        )

        subscription = services.activate_subscription(self.make_transaction())

        self.assertEqual(subscription.status, Subscription.Status.ACTIVE)
        self.assertEqual(subscription.plan, self.pro)

    def test_the_stored_card_details_are_kept_for_renewals(self):
        subscription = services.activate_subscription(
            self.make_transaction(auto_renew_opt_in=True),
            authorization_code="AUTH_abc",
            customer_code="CUS_abc",
        )

        self.assertEqual(subscription.gateway_authorization_code, "AUTH_abc")
        self.assertEqual(subscription.gateway_customer_code, "CUS_abc")

    def test_auto_renew_is_on_only_when_the_user_opted_in(self):
        opted_in = services.activate_subscription(self.make_transaction(auto_renew_opt_in=True))
        self.assertTrue(opted_in.auto_renew)

        opted_out = services.activate_subscription(self.make_transaction(auto_renew_opt_in=False))
        self.assertFalse(opted_out.auto_renew)

    def test_a_manual_payment_never_leaves_auto_renew_on(self):
        """There is no stored authorization behind a bank transfer."""
        subscription = services.activate_subscription(
            self.make_transaction(gateway="bank_transfer", auto_renew_opt_in=True),
        )

        self.assertFalse(subscription.auto_renew)


class RevertExpiredSubscriptionsTests(LifecycleTestCase):
    def make_subscription(self, **overrides):
        fields = {
            "user": self.user,
            "plan": self.pro,
            "status": Subscription.Status.ACTIVE,
            "gateway": "paystack",
            "current_period_start": timezone.now() - timedelta(days=31),
            "current_period_end": timezone.now() - timedelta(days=1),
        }
        fields.update(overrides)
        subscription = Subscription.objects.create(**fields)
        self.user.profile.plan = subscription.plan
        self.user.profile.save(update_fields=["plan"])
        return subscription

    def test_a_lapsed_subscription_drops_back_to_the_free_plan(self):
        subscription = self.make_subscription(auto_renew=False)

        count = services.revert_expired_subscriptions()

        subscription.refresh_from_db()
        self.assertEqual(count, 1)
        self.assertEqual(subscription.plan, self.starter)
        self.assertEqual(subscription.status, Subscription.Status.EXPIRED)

    def test_the_profile_is_downgraded_too_so_the_gates_close(self):
        self.make_subscription(auto_renew=False)

        services.revert_expired_subscriptions()

        self.user.profile.refresh_from_db()
        self.assertEqual(self.user.profile.plan, self.starter)

    def test_the_billing_period_is_cleared_on_the_way_down(self):
        subscription = self.make_subscription(auto_renew=False)

        services.revert_expired_subscriptions()

        subscription.refresh_from_db()
        self.assertIsNone(subscription.current_period_start)
        self.assertIsNone(subscription.current_period_end)
        self.assertEqual(subscription.gateway, "")
        self.assertFalse(subscription.auto_renew)

    def test_a_subscription_that_has_not_run_out_is_left_alone(self):
        subscription = self.make_subscription(
            auto_renew=False, current_period_end=timezone.now() + timedelta(days=5),
        )

        count = services.revert_expired_subscriptions()

        subscription.refresh_from_db()
        self.assertEqual(count, 0)
        self.assertEqual(subscription.plan, self.pro)

    def test_an_open_ended_subscription_is_left_alone(self):
        subscription = self.make_subscription(auto_renew=False, current_period_end=None)

        services.revert_expired_subscriptions()

        subscription.refresh_from_db()
        self.assertEqual(subscription.plan, self.pro)

    def test_someone_already_on_the_free_plan_is_not_touched(self):
        subscription = self.make_subscription(plan=self.starter, auto_renew=False)

        count = services.revert_expired_subscriptions()

        subscription.refresh_from_db()
        self.assertEqual(count, 0)
        self.assertEqual(subscription.status, Subscription.Status.ACTIVE)

    def test_an_auto_renewing_subscription_is_left_for_the_renewal_task(self):
        """attempt_auto_renewals runs earlier in the hour and gets first shot."""
        subscription = self.make_subscription(auto_renew=True, gateway="paystack")

        count = services.revert_expired_subscriptions()

        subscription.refresh_from_db()
        self.assertEqual(count, 0)
        self.assertEqual(subscription.plan, self.pro)

    def test_a_past_due_subscription_is_downgraded_even_with_auto_renew_set(self):
        """Its renewal already failed, so there is nothing left to wait for."""
        subscription = self.make_subscription(
            auto_renew=True, status=Subscription.Status.PAST_DUE,
        )

        count = services.revert_expired_subscriptions()

        subscription.refresh_from_db()
        self.assertEqual(count, 1)
        self.assertEqual(subscription.plan, self.starter)


class FakeRenewalGateway:
    is_automatic = True

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.charges = []

    def charge_authorization(self, *, subscription, transaction):
        self.charges.append((subscription, transaction))
        if self.error:
            raise self.error
        return self.result


class AttemptAutoRenewalsTests(LifecycleTestCase):
    def setUp(self):
        super().setUp()
        self.subscription = Subscription.objects.create(
            user=self.user,
            plan=self.pro,
            status=Subscription.Status.ACTIVE,
            billing_cycle="monthly",
            gateway="paystack",
            auto_renew=True,
            gateway_authorization_code="AUTH_abc",
            current_period_start=timezone.now() - timedelta(days=30),
            current_period_end=timezone.now() + timedelta(hours=6),
        )

    def run_renewals(self, gateway):
        with mock.patch("pricing.services.get_gateway", return_value=gateway):
            return services.attempt_auto_renewals()

    @staticmethod
    def charged():
        return VerifyResult(
            success=True, status="success", authorization_code="AUTH_abc", raw={"status": "success"},
        )

    def test_a_subscription_about_to_run_out_is_charged_and_extended(self):
        gateway = FakeRenewalGateway(self.charged())
        old_end = self.subscription.current_period_end

        renewed = self.run_renewals(gateway)

        self.subscription.refresh_from_db()
        self.assertEqual(renewed, 1)
        self.assertEqual(self.subscription.status, Subscription.Status.ACTIVE)
        self.assertGreater(self.subscription.current_period_end, old_end)

    def test_the_renewal_charge_is_recorded_in_the_ledger(self):
        self.run_renewals(FakeRenewalGateway(self.charged()))

        txn = PaymentTransaction.objects.get(user=self.user)
        self.assertEqual(txn.status, PaymentTransaction.Status.SUCCESS)
        self.assertEqual(txn.amount_cents, self.pro.price_monthly_cents)
        self.assertTrue(txn.reference.startswith("renew_"))

    def test_a_declined_card_marks_the_subscription_past_due(self):
        gateway = FakeRenewalGateway(VerifyResult(success=False, status="failed", raw={}))

        renewed = self.run_renewals(gateway)

        self.subscription.refresh_from_db()
        self.assertEqual(renewed, 0)
        self.assertEqual(self.subscription.status, Subscription.Status.PAST_DUE)
        self.assertFalse(self.subscription.auto_renew)
        self.assertEqual(PaymentTransaction.objects.get().status, PaymentTransaction.Status.FAILED)

    def test_a_declined_card_does_not_take_the_plan_away_immediately(self):
        """The user keeps Pro until the period actually ends."""
        self.run_renewals(FakeRenewalGateway(VerifyResult(success=False, status="failed", raw={})))

        self.subscription.refresh_from_db()
        self.assertEqual(self.subscription.plan, self.pro)

    def test_a_gateway_outage_is_treated_as_a_failed_attempt(self):
        gateway = FakeRenewalGateway(error=PaymentGatewayError("timeout"))

        renewed = self.run_renewals(gateway)

        self.subscription.refresh_from_db()
        self.assertEqual(renewed, 0)
        self.assertEqual(self.subscription.status, Subscription.Status.PAST_DUE)

    def test_a_subscription_with_time_left_is_not_charged_early(self):
        Subscription.objects.filter(pk=self.subscription.pk).update(
            current_period_end=timezone.now() + timedelta(days=10),
        )
        gateway = FakeRenewalGateway(self.charged())

        renewed = self.run_renewals(gateway)

        self.assertEqual(renewed, 0)
        self.assertEqual(gateway.charges, [])

    def test_a_subscription_that_already_lapsed_is_left_to_the_expiry_task(self):
        Subscription.objects.filter(pk=self.subscription.pk).update(
            current_period_end=timezone.now() - timedelta(hours=1),
        )
        gateway = FakeRenewalGateway(self.charged())

        self.assertEqual(self.run_renewals(gateway), 0)
        self.assertEqual(gateway.charges, [])

    def test_a_subscription_that_never_opted_in_is_not_charged(self):
        Subscription.objects.filter(pk=self.subscription.pk).update(auto_renew=False)
        gateway = FakeRenewalGateway(self.charged())

        self.assertEqual(self.run_renewals(gateway), 0)
        self.assertEqual(gateway.charges, [])

    def test_a_manually_paid_subscription_is_not_charged(self):
        Subscription.objects.filter(pk=self.subscription.pk).update(gateway="bank_transfer")
        gateway = FakeRenewalGateway(self.charged())

        self.assertEqual(self.run_renewals(gateway), 0)
        self.assertEqual(gateway.charges, [])


class SubscriptionStatusViewTests(APITestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="payer", password="pass12345")
        self.url = reverse("pricing-subscription")
        self.client.force_authenticate(user=self.user)

    def test_a_user_who_never_paid_gets_a_default_subscription(self):
        response = self.client.get(self.url)

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["plan"]["slug"], "starter")
        self.assertTrue(Subscription.objects.filter(user=self.user).exists())

    def test_asking_twice_does_not_create_a_second_subscription(self):
        self.client.get(self.url)
        self.client.get(self.url)

        self.assertEqual(Subscription.objects.filter(user=self.user).count(), 1)

    def test_it_reports_the_plan_actually_held(self):
        Subscription.objects.create(
            user=self.user, plan=Plan.objects.get(slug="pro"), status=Subscription.Status.ACTIVE,
        )

        response = self.client.get(self.url)

        self.assertEqual(response.data["plan"]["slug"], "pro")

    def test_it_requires_authentication(self):
        self.client.force_authenticate(user=None)

        self.assertEqual(self.client.get(self.url).status_code, status.HTTP_401_UNAUTHORIZED)


class InvoiceListViewTests(APITestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="payer", password="pass12345")
        self.other = User.objects.create_user(username="stranger", password="pass12345")
        self.pro = Plan.objects.get(slug="pro")
        self.client.force_authenticate(user=self.user)
        self.url = reverse("pricing-invoices")

    def make_transaction(self, user, **overrides):
        fields = {
            "user": user,
            "plan": self.pro,
            "billing_cycle": "monthly",
            "gateway": "paystack",
            "reference": services.generate_reference(),
            "amount_cents": self.pro.price_monthly_cents,
        }
        fields.update(overrides)
        return PaymentTransaction.objects.create(**fields)

    def test_the_history_shows_your_own_payments(self):
        mine = self.make_transaction(self.user)

        response = self.client.get(self.url)

        self.assertEqual([row["reference"] for row in response.data], [mine.reference])

    def test_another_users_payments_are_never_listed(self):
        self.make_transaction(self.other)

        response = self.client.get(self.url)

        self.assertEqual(response.data, [])

    def test_the_newest_payment_leads(self):
        older = self.make_transaction(self.user)
        newer = self.make_transaction(self.user)

        response = self.client.get(self.url)

        self.assertEqual(
            [row["reference"] for row in response.data], [newer.reference, older.reference],
        )

    def test_it_requires_authentication(self):
        self.client.force_authenticate(user=None)

        self.assertEqual(self.client.get(self.url).status_code, status.HTTP_401_UNAUTHORIZED)


class UsageSummaryViewTests(APITestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="payer", password="pass12345")
        self.other = User.objects.create_user(username="stranger", password="pass12345")
        self.client.force_authenticate(user=self.user)
        self.url = reverse("pricing-usage")

    def record(self, user, prompt=10, completion=5, **overrides):
        return UsageRecord.objects.create(
            user=user,
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            **overrides,
        )

    def test_an_account_with_no_history_reports_zeroes(self):
        response = self.client.get(self.url)

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["tokens"], {"prompt": 0, "completion": 0, "total": 0})
        self.assertEqual(response.data["daily"], [])

    def test_token_use_is_totalled(self):
        self.record(self.user, prompt=10, completion=5)
        self.record(self.user, prompt=20, completion=7)

        response = self.client.get(self.url)

        self.assertEqual(response.data["tokens"]["prompt"], 30)
        self.assertEqual(response.data["tokens"]["completion"], 12)
        self.assertEqual(response.data["tokens"]["total"], 42)

    def test_another_users_tokens_are_never_counted(self):
        self.record(self.other, prompt=999, completion=999)

        response = self.client.get(self.url)

        self.assertEqual(response.data["tokens"]["total"], 0)

    def test_usage_is_bucketed_by_day_for_the_chart(self):
        self.record(self.user, prompt=10, completion=5)
        self.record(self.user, prompt=10, completion=5)

        response = self.client.get(self.url)

        self.assertEqual(len(response.data["daily"]), 1)
        self.assertEqual(response.data["daily"][0]["total_tokens"], 30)

    def test_the_period_starts_with_the_current_billing_cycle(self):
        period_start = timezone.now() - timedelta(days=3)
        Subscription.objects.create(
            user=self.user,
            plan=Plan.objects.get(slug="pro"),
            status=Subscription.Status.ACTIVE,
            current_period_start=period_start,
            current_period_end=timezone.now() + timedelta(days=27),
        )

        response = self.client.get(self.url)

        self.assertEqual(response.data["period_start"], period_start)

    def test_usage_from_before_the_period_is_excluded(self):
        old = self.record(self.user, prompt=100, completion=100)
        UsageRecord.objects.filter(pk=old.pk).update(
            created_at=timezone.now() - timedelta(days=2),
        )
        self.record(self.user, prompt=1, completion=1)
        Subscription.objects.create(
            user=self.user,
            plan=Plan.objects.get(slug="pro"),
            status=Subscription.Status.ACTIVE,
            current_period_start=timezone.now() - timedelta(days=1),
            current_period_end=timezone.now() + timedelta(days=29),
        )

        response = self.client.get(self.url)

        self.assertEqual(response.data["tokens"]["total"], 2)

    def test_it_requires_authentication(self):
        self.client.force_authenticate(user=None)

        self.assertEqual(self.client.get(self.url).status_code, status.HTTP_401_UNAUTHORIZED)
