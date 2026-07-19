from django.contrib.auth.models import User
from django.test import TestCase
from rest_framework.exceptions import PermissionDenied
from rest_framework.test import APIRequestFactory, force_authenticate
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file

from node_editor.models import Node, NodeCategory, Workflow
from node_editor.serializers import NodeItemSerializer, NodeSerializer, WorkflowSerializer
from pricing.entitlements import (
    ai_assistant_disabled_for_user,
    assert_ai_assistant_allowed,
    assert_can_create_workflow,
    assert_node_allowed,
    can_create_workflow,
    me_payload,
    node_disabled_for_user,
)
from pricing.models import Plan, PricingPage
from pricing.views import PlanListView, PricingMeView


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
        self.assertEqual(page.faqsTitle, "Frequently asked questions")
        self.assertEqual(page.bottomCtaTitle, "Ready to build a workflow?")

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


class EntitlementTests(TestCase):
    def setUp(self):
        self.starter = Plan.objects.get(slug="starter")
        self.pro = Plan.objects.get(slug="pro")
        self.user = User.objects.create_user(username="starter", password="pass")
        self.pro_user = User.objects.create_user(username="prouser", password="pass")
        self.pro_user.profile.plan = self.pro
        self.pro_user.profile.save(update_fields=["plan"])

    def test_node_disabled_for_starter(self):
        self.assertTrue(node_disabled_for_user(self.user, "python_code"))
        self.assertTrue(node_disabled_for_user(self.user, "saveCode"))
        self.assertTrue(node_disabled_for_user(self.user, "scheduler"))
        self.assertFalse(node_disabled_for_user(self.user, "read_csv"))
        self.assertFalse(node_disabled_for_user(self.pro_user, "python_code"))
        self.assertFalse(node_disabled_for_user(self.pro_user, "scheduler"))

    def test_ai_assistant_gate(self):
        self.assertTrue(ai_assistant_disabled_for_user(self.user))
        self.assertFalse(ai_assistant_disabled_for_user(self.pro_user))
        with self.assertRaises(PermissionDenied):
            assert_ai_assistant_allowed(self.user)
        assert_ai_assistant_allowed(self.pro_user)

    def test_workflow_limit(self):
        for i in range(5):
            Workflow.objects.create(user=self.user, name=f"wf{i}"[:18])
        self.assertFalse(can_create_workflow(self.user))
        with self.assertRaises(PermissionDenied):
            assert_can_create_workflow(self.user)
        assert_can_create_workflow(self.pro_user)

    def test_me_payload(self):
        payload = me_payload(self.user)
        self.assertEqual(payload["plan"]["slug"], "starter")
        self.assertTrue(payload["workflowAiPrompt"]["disabled"])
        self.assertTrue(payload["workflowSaveCode"]["disabled"])
        self.assertIn("python_code", payload["disabled_node_html_ids"])
        self.assertIn("save_code", payload["disabled_node_html_ids"])
        self.assertIn("scheduler", payload["disabled_node_html_ids"])
        self.assertTrue(payload["workflowScheduler"]["disabled"])

        pro_payload = me_payload(self.pro_user)
        self.assertFalse(pro_payload["workflowSaveCode"]["disabled"])
        self.assertFalse(pro_payload["workflowScheduler"]["disabled"])


class PricingAPITests(TestCase):
    def setUp(self):
        self.factory = APIRequestFactory()
        self.user = User.objects.create_user(username="apiuser", password="pass")

    def test_plans_list_public(self):
        request = self.factory.get("/pricing/plans/")
        response = PlanListView.as_view()(request)
        self.assertEqual(response.status_code, 200)
        slugs = {row["slug"] for row in response.data}
        self.assertEqual(slugs, {"starter", "pro"})

    def test_me_requires_auth(self):
        request = self.factory.get("/pricing/me/")
        response = PricingMeView.as_view()(request)
        self.assertEqual(response.status_code, 401)

    def test_me_authenticated(self):
        request = self.factory.get("/pricing/me/")
        force_authenticate(request, user=self.user)
        response = PricingMeView.as_view()(request)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["plan"]["slug"], "starter")
        self.assertTrue(response.data["workflowAiPrompt"]["disabled"])


class NodeDisabledSerializerTests(TestCase):
    def setUp(self):
        self.factory = APIRequestFactory()
        self.starter = Plan.objects.get(slug="starter")
        self.pro = Plan.objects.get(slug="pro")
        self.user = User.objects.create_user(username="nodeser", password="pass")
        self.pro_user = User.objects.create_user(username="nodepro", password="pass")
        self.pro_user.profile.plan = self.pro
        self.pro_user.profile.save(update_fields=["plan"])
        image = Image.objects.create(title="i", file=get_test_image_file())
        cat = NodeCategory.objects.create(name="Misc", icon="fa", header_class="bg")
        self.node = Node.objects.create(
            name="Python",
            category=cat,
            html_id="python_code",
            type="targetAnchor",
            icon=image,
            order=1,
            show=True,
        )

    def test_serializer_disabled_by_plan(self):
        request = self.factory.get("/node_editor/node/")
        request.user = self.user
        data = NodeSerializer(self.node, context={"request": request}).data
        self.assertTrue(data["disabled"])

        pro_request = self.factory.get("/node_editor/node/")
        pro_request.user = self.pro_user
        data = NodeSerializer(self.node, context={"request": pro_request}).data
        self.assertFalse(data["disabled"])


class GateEnforcementTests(TestCase):
    def setUp(self):
        self.factory = APIRequestFactory()
        self.pro = Plan.objects.get(slug="pro")
        self.user = User.objects.create_user(username="gate", password="pass")
        self.pro_user = User.objects.create_user(username="gatepro", password="pass")
        self.pro_user.profile.plan = self.pro
        self.pro_user.profile.save(update_fields=["plan"])
        image = Image.objects.create(title="i", file=get_test_image_file())
        cat = NodeCategory.objects.create(name="Misc", icon="fa", header_class="bg")
        self.python_node = Node.objects.create(
            name="Python",
            category=cat,
            html_id="python_code",
            type="targetAnchor",
            icon=image,
            order=1,
        )
        self.csv_node = Node.objects.create(
            name="CSV",
            category=cat,
            html_id="read_csv",
            type="sourceAnchor",
            icon=image,
            order=2,
        )

    def test_node_item_create_blocked_for_starter(self):
        workflow = Workflow.objects.create(user=self.user, name="w1")
        request = self.factory.post("/node_editor/node_item/")
        request.user = self.user
        serializer = NodeItemSerializer(
            data={
                "workflow": workflow.id,
                "node": self.python_node.id,
                "original_name": "Python",
                "original_id": "python_code",
                "name": "Python",
                "html_id": "python_code1",
                "type": "targetAnchor",
            },
            context={"request": request},
        )
        self.assertTrue(serializer.is_valid(), serializer.errors)
        with self.assertRaises(PermissionDenied):
            serializer.save()

    def test_node_item_create_allowed_for_pro(self):
        workflow = Workflow.objects.create(user=self.pro_user, name="w1")
        request = self.factory.post("/node_editor/node_item/")
        request.user = self.pro_user
        serializer = NodeItemSerializer(
            data={
                "workflow": workflow.id,
                "node": self.python_node.id,
                "original_name": "Python",
                "original_id": "python_code",
                "name": "Python",
                "html_id": "python_code2",
                "type": "targetAnchor",
            },
            context={"request": request},
        )
        self.assertTrue(serializer.is_valid(), serializer.errors)
        item = serializer.save()
        self.assertEqual(item.original_id, "python_code")

    def test_workflow_create_limit(self):
        for i in range(5):
            Workflow.objects.create(user=self.user, name=f"lim{i}"[:18])
        request = self.factory.post("/node_editor/workflow/")
        request.user = self.user
        serializer = WorkflowSerializer(
            data={"user": self.user.id, "name": "overflow"},
            context={"request": request},
        )
        self.assertTrue(serializer.is_valid(), serializer.errors)
        with self.assertRaises(PermissionDenied):
            serializer.save()

    def test_assert_node_allowed_alias(self):
        with self.assertRaises(PermissionDenied):
            assert_node_allowed(self.user, "saveCode")
        assert_node_allowed(self.pro_user, "saveCode")
        assert_node_allowed(self.user, "read_csv")
