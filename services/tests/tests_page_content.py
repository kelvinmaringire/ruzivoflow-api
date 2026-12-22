"""The Services page is CMS-driven — the SPA ships no copy of its own.

These tests pin the content migration 0002 seeds, and the exact JSON shape the
frontend consumes, so a change to either surfaces here rather than as a blank
section in production.
"""
from django.test import TestCase

from services.serializers import (
    HostingCtaButtonsField,
    HostingFeaturesField,
    PageImageField,
    ServiceCardsField,
)
from services.models import ServicesPage


def _serialize(field, stream):
    """Run a stream serializer field outside a request, like Wagtail's API would."""
    field._context = {"request": None}
    return field.to_representation(stream)


class ServicesPageContentTests(TestCase):
    def setUp(self):
        self.page = ServicesPage.objects.get(slug="services")

    def test_page_defaults_are_seeded(self):
        self.assertEqual(self.page.pageTitle, "Services")
        self.assertEqual(self.page.heroEyebrow, "What we do")
        self.assertEqual(self.page.servicesTitle, "What we build")
        self.assertEqual(self.page.hostingTitle, "Docker-Based Application Hosting")
        self.assertEqual(self.page.hostingTagline, "Deploy Anything. Run Anywhere.")
        self.assertEqual(self.page.hostingFeatureIcon, "check_circle")
        self.assertEqual(
            self.page.hostingClosingLine,
            "Bring your application. We'll handle the infrastructure.",
        )
        self.assertTrue(self.page.pageSubtitle)
        self.assertTrue(self.page.hostingBody)

    def test_six_service_cards_are_seeded_in_order(self):
        cards = _serialize(ServiceCardsField(), self.page.services)
        self.assertEqual(
            [card["title"] for card in cards],
            [
                "Web Development",
                "Mobile App Development",
                "Desktop Application Development",
                "Data Analytics",
                "Machine Learning & AI",
                "DevOps & Cloud Infrastructure",
            ],
        )
        for card in cards:
            self.assertTrue(card["id"], card["title"])
            self.assertTrue(card["icon"], card["title"])
            self.assertTrue(card["description"], card["title"])
            self.assertGreaterEqual(len(card["bullets"]), 6, card["title"])

    def test_bullet_headings_split_between_build_and_include(self):
        cards = _serialize(ServiceCardsField(), self.page.services)
        self.assertEqual(
            [card["bulletsTitle"] for card in cards],
            ["What we build"] * 3 + ["Services include"] * 3,
        )

    def test_first_card_bullets_match_the_spec(self):
        cards = _serialize(ServiceCardsField(), self.page.services)
        self.assertEqual(
            cards[0]["bullets"],
            [
                "Business websites",
                "Web applications",
                "SaaS platforms",
                "E-commerce platforms",
                "Custom dashboards",
                "APIs and backend systems",
            ],
        )

    def test_hosting_features_are_seeded(self):
        features = _serialize(HostingFeaturesField(), self.page.hostingFeatures)
        self.assertEqual(
            [feature["text"] for feature in features],
            [
                "Docker container deployment",
                "Isolated application environments",
                "Custom domain support",
                "SSL certificates",
                "Reverse proxy configuration",
                "Environment variable management",
                "Database deployment",
                "Automated deployments",
                "Application monitoring",
                "Backup solutions",
                "Scalable infrastructure",
            ],
        )
        # Left blank on purpose so the page-level hostingFeatureIcon applies.
        self.assertEqual({feature["icon"] for feature in features}, {""})

    def test_hosting_cta_seeds_a_chat_button(self):
        buttons = _serialize(HostingCtaButtonsField(), self.page.hostingCtaButtons)
        self.assertEqual(len(buttons), 1)
        button = buttons[0]
        self.assertEqual(button["action"], "tawk")
        self.assertEqual(button["audience"], "all")
        self.assertEqual(button["kind"], "primary")
        self.assertTrue(button["label"])
        self.assertTrue(button["message"])

    def test_ai_engineering_section_is_seeded(self):
        self.assertEqual(self.page.aiTitle, "AI Engineering & Agentic Systems Development")
        self.assertEqual(
            [pillar.value["title"] for pillar in self.page.aiPillars],
            ["AI that knows", "AI that acts", "AI you can trust"],
        )
        services = [s for pillar in self.page.aiPillars for s in pillar.value["services"]]
        self.assertEqual(len(services), 6)
        for service in services:
            self.assertTrue(service["description"] and service["example"], service["title"])
        self.assertEqual(len(self.page.aiSteps), 6)
        # The editor loads the revision, so it must carry the seeded copy too.
        draft = self.page.get_latest_revision_as_object()
        self.assertEqual(draft.aiTitle, self.page.aiTitle)
        self.assertEqual(len(draft.aiPillars), 3)

    def test_ai_section_renders_before_the_service_cards(self):
        html = self.client.get("/services").content.decode()
        self.assertLess(html.index("services-title"), html.index("services-ai-title"))
        self.assertLess(html.index("services-ai-title"), html.index("Web Development"))

    def test_images_start_unset(self):
        # Nothing is bundled in the SPA, and an Image FK can't be seeded from a
        # migration — the page renders without artwork until an editor uploads.
        self.assertIsNone(self.page.heroImage)
        self.assertIsNone(self.page.aiImage)
        self.assertIsNone(self.page.aiStepsImage)
        self.assertIsNone(self.page.servicesImage)
        self.assertIsNone(self.page.hostingImage)
        self.assertIsNone(_serialize(PageImageField(), None))


class ServicesSerializerTests(TestCase):
    """Missing values must serialize as "" — the SPA renders these straight out."""

    def test_service_cards_normalise_missing_values(self):
        page = ServicesPage.objects.get(slug="services")
        page.services = [
            ("service", {"title": "Bare", "bullets": []}),
        ]
        cards = _serialize(ServiceCardsField(), page.services)
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["icon"], "")
        self.assertEqual(cards[0]["description"], "")
        self.assertEqual(cards[0]["bullets"], [])

    def test_empty_streams_serialize_to_empty_lists(self):
        self.assertEqual(_serialize(ServiceCardsField(), None), [])
        self.assertEqual(_serialize(HostingFeaturesField(), None), [])
        self.assertEqual(_serialize(HostingCtaButtonsField(), None), [])
