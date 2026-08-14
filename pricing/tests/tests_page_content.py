"""
Tests for the CMS-driven chrome of the pricing page.

Everything the page renders — headings, the billing toggle, price period labels,
icons, and the closing buttons — comes from Wagtail, so these cover the API shape
the frontend store reads.
"""
from django.test import TestCase

from pricing.models import PricingPage
from pricing.stream_serializers import CtaButtonsField, FaqsField, PlanCardsField


def _serialize(field, stream):
    field._context = {"request": None}
    return field.to_representation(stream)


class PricingPageContentTests(TestCase):
    def setUp(self):
        self.page = PricingPage.objects.get(slug="pricing")

    def test_chrome_defaults_are_seeded(self):
        self.assertEqual(self.page.heroEyebrow, "Plans")
        self.assertEqual(self.page.billingMonthlyLabel, "Monthly")
        self.assertEqual(self.page.billingYearlyLabel, "Yearly")
        self.assertEqual(self.page.billingSaveLabel, "Save {percent}%")
        self.assertEqual(self.page.monthlyPeriodLabel, "month")
        self.assertEqual(self.page.yearlyPeriodLabel, "mo, billed yearly")
        self.assertEqual(self.page.freePriceLabel, "Free")
        self.assertEqual(self.page.contactPriceLabel, "Contact us")
        self.assertEqual(self.page.featureIncludedIcon, "check_circle")
        self.assertEqual(self.page.featureExcludedIcon, "remove_circle_outline")

    def test_bottom_cta_buttons_are_seeded_with_their_audiences(self):
        buttons = _serialize(CtaButtonsField(), self.page.bottomCtaButtons)

        self.assertEqual(
            [(b["label"], b["href"], b["audience"], b["icon"]) for b in buttons],
            [
                ("Open my dashboard", "/dashboard", "authenticated", "dashboard"),
                ("Start free", "/auth/register", "anonymous", "rocket_launch"),
                ("See how it works", "/documentation", "all", "school"),
            ],
        )

    def test_editors_can_change_the_closing_buttons(self):
        self.page.bottomCtaButtons = [
            ("button", {
                "label": "Book a demo",
                "icon": "event",
                "href": "https://calendly.test/demo",
                "kind": "primary",
                "audience": "all",
            }),
        ]
        self.page.save()

        buttons = _serialize(CtaButtonsField(), PricingPage.objects.get(pk=self.page.pk).bottomCtaButtons)

        self.assertEqual(len(buttons), 1)
        self.assertEqual(buttons[0]["label"], "Book a demo")
        self.assertEqual(buttons[0]["href"], "https://calendly.test/demo")

    def test_plan_and_feature_icons_are_exposed(self):
        cards = _serialize(PlanCardsField(), self.page.plans)

        self.assertTrue(all("icon" in card for card in cards))
        self.assertTrue(all("icon" in feature for card in cards for feature in card["features"]))

    def test_a_plan_icon_survives_the_round_trip(self):
        plans = [
            ("plan", {**item.value, "icon": "rocket_launch"}) if item.value.get("id") == "pro"
            else ("plan", dict(item.value))
            for item in self.page.plans
        ]
        self.page.plans = plans
        self.page.save()

        cards = _serialize(PlanCardsField(), PricingPage.objects.get(pk=self.page.pk).plans)
        pro = next(card for card in cards if card["id"] == "pro")

        self.assertEqual(pro["icon"], "rocket_launch")

    def test_faq_icons_are_exposed(self):
        faqs = _serialize(FaqsField(), self.page.faqs)

        self.assertTrue(all("icon" in faq for faq in faqs))
