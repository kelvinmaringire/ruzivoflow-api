from django.contrib.auth.models import User
from django.test import TestCase
from rest_framework.test import APIRequestFactory

from pricing.models import Plan, PricingPage
from pricing.views import PlanListView


class PlanSeedTests(TestCase):
    def test_starter_and_pro_seeded(self):
        starter = Plan.objects.get(slug="starter")
        pro = Plan.objects.get(slug="pro")
        self.assertTrue(starter.is_default)
        self.assertEqual(starter.max_workflows, 5)
        self.assertFalse(starter.ai_assistant_enabled)
        self.assertIn("python_code", starter.disabled_node_html_ids)
        self.assertIn("rest_api", starter.disabled_node_html_ids)
        self.assertIn("scheduler", starter.disabled_node_html_ids)
        self.assertIsNone(pro.max_workflows)
        self.assertTrue(pro.ai_assistant_enabled)
        self.assertEqual(pro.disabled_node_html_ids, [])

    def test_new_user_gets_default_plan(self):
        user = User.objects.create_user(username="planuser", password="pass")
        self.assertIsNotNone(user.profile.plan)
        self.assertEqual(user.profile.plan.slug, "starter")

    def test_pricing_page_created(self):
        page = PricingPage.objects.filter(slug="pricing").first()
        self.assertIsNotNone(page)
        self.assertEqual(page.pageTitle, "Pricing")
        self.assertGreaterEqual(len(page.plans), 3)
        self.assertGreaterEqual(len(page.faqs), 1)
        self.assertEqual(page.faqsTitle, "Questions businesses ask us")
        self.assertEqual(page.bottomCtaTitle, "Automate your first report this week")

    def test_yearly_discount_percent_is_derived_from_highlighted_plan(self):
        page = PricingPage.objects.filter(slug="pricing").first()
        pro_plan = next(
            item.value for item in page.plans if item.value.get("id") == "pro"
        )
        expected = round(
            (1 - pro_plan["price"]["yearly"] / pro_plan["price"]["monthly"]) * 100
        )
        self.assertEqual(page.yearlyDiscountPercent, expected)

        # Manually setting it should be overwritten by the next save().
        page.yearlyDiscountPercent = 999
        page.save()
        page.refresh_from_db()
        self.assertEqual(page.yearlyDiscountPercent, expected)


class PlanApiTests(TestCase):
    def setUp(self):
        self.factory = APIRequestFactory()

    def test_plans_list_public(self):
        request = self.factory.get("/pricing/plans/")
        response = PlanListView.as_view()(request)
        self.assertEqual(response.status_code, 200)
        slugs = {row["slug"] for row in response.data}
        self.assertEqual(slugs, {"starter", "pro"})
