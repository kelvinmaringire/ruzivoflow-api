"""
Serializer tests for the Home app

The landing page is fully CMS-driven, so these cover the API shape the frontend
reads: every section exposes its own heading, artwork, icons, and items.
"""
from django.test import TestCase

from wagtail.blocks.stream_block import StreamValue
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file

from home.models import HomePage
from home.serializers import (
    AiField,
    AudiencesField,
    HeroBlockField,
    PainPointsField,
    PopularNodesField,
    ShowcaseField,
)


class SectionSerializerTestCase(TestCase):
    def setUp(self):
        self.page = HomePage(title="Home", slug="home-serializers")
        self.image = Image.objects.create(title="Art", file=get_test_image_file(filename="art.png"))

    def _serialize(self, field, field_name, block_type, value):
        stream_block = getattr(self.page, field_name).stream_block
        field._context = {"request": None}
        return field.to_representation(
            StreamValue(stream_block, [{"type": block_type, "value": value}], True)
        )

    def test_audiences_section_exposes_heading_artwork_and_items(self):
        data = self._serialize(AudiencesField(), "audiences", "section", {
            "eyebrow": "Who it's for",
            "title": "Who uses RuzivoFlow?",
            "subtitle": "From first-time analysts to seasoned engineers.",
            "image": self.image.id,
            "items": [
                {"icon": "code", "title": "Developers", "description": "Build faster."},
                {"icon": "school", "title": "Students", "description": "Learn hands-on."},
            ],
        })

        self.assertEqual(data["eyebrow"], "Who it's for")
        self.assertEqual(data["title"], "Who uses RuzivoFlow?")
        self.assertEqual(data["subtitle"], "From first-time analysts to seasoned engineers.")
        self.assertTrue(data["image"]["name"].startswith("art"))
        self.assertEqual(data["items"], [
            {"icon": "code", "title": "Developers", "description": "Build faster."},
            {"icon": "school", "title": "Students", "description": "Learn hands-on."},
        ])

    def test_section_without_artwork_reports_no_image(self):
        data = self._serialize(AudiencesField(), "audiences", "section", {
            "title": "Who uses RuzivoFlow?",
            "items": [],
        })

        self.assertIsNone(data["image"])
        # Children the editor never filled in fall back to the block defaults.
        self.assertEqual(data["eyebrow"], "Who it's for")
        self.assertEqual(data["items"], [])

    def test_pain_points_section_carries_its_closing_note(self):
        data = self._serialize(PainPointsField(), "painPoints", "section", {
            "title": "Does your business do this every week?",
            "note": "Ruzivoflow turns each of these into a process you build once.",
            "items": [
                {
                    "icon": "content_copy",
                    "title": "Copy data between spreadsheets",
                    "description": "The same export, pasted into the same master file.",
                },
            ],
        })

        self.assertEqual(data["note"], "Ruzivoflow turns each of these into a process you build once.")
        self.assertEqual(data["items"], [{
            "icon": "content_copy",
            "title": "Copy data between spreadsheets",
            "description": "The same export, pasted into the same master file.",
        }])

    def test_pain_points_note_is_blank_when_the_editor_clears_it(self):
        data = self._serialize(PainPointsField(), "painPoints", "section", {
            "title": "Does your business do this every week?",
            "note": "",
            "items": [],
        })

        self.assertEqual(data["note"], "")

    def test_popular_nodes_items_carry_their_category(self):
        data = self._serialize(PopularNodesField(), "popularNodes", "section", {
            "title": "Popular nodes",
            "items": [{"icon": "description", "title": "Read CSV", "category": "Data Manipulation"}],
        })

        self.assertEqual(data["items"], [
            {"icon": "description", "title": "Read CSV", "category": "Data Manipulation"},
        ])

    def test_showcase_exposes_bullet_icon_badge_and_alt_text(self):
        data = self._serialize(ShowcaseField(), "showcase", "showcase", {
            "title": "Build pipelines visually",
            "description": "Drag nodes onto the canvas.",
            "image": self.image.id,
            "imageAlt": "The node editor canvas",
            "bullets": ["Live connections"],
            "bulletIcon": "check_circle",
            "badgeLabel": "Live canvas",
        })

        self.assertEqual(data["bulletIcon"], "check_circle")
        self.assertEqual(data["badgeLabel"], "Live canvas")
        self.assertEqual(data["imageAlt"], "The node editor canvas")
        self.assertEqual(data["bullets"], ["Live connections"])
        self.assertTrue(data["image"]["name"].startswith("art"))

    def test_ai_section_exposes_its_features_and_documentation_links(self):
        data = self._serialize(AiField(), "ai", "section", {
            "title": "Describe it. Ruzivoflow builds it.",
            "items": [
                {
                    "icon": "smart_toy",
                    "title": "Build with AI",
                    "description": "The assistant lays out the canvas for you.",
                    "linkLabel": "See how it works",
                    "linkHref": "/documentation#ai-assistant/build-with-ai",
                },
                {
                    "icon": "code",
                    "title": "Python Code with AI",
                    "description": "Draft pandas code from a short description.",
                    "linkLabel": "See how it works",
                    "linkHref": "/documentation#ai-assistant/python-with-ai",
                },
            ],
        })

        self.assertEqual(
            [item["linkHref"] for item in data["items"]],
            [
                "/documentation#ai-assistant/build-with-ai",
                "/documentation#ai-assistant/python-with-ai",
            ],
        )
        self.assertEqual(data["items"][0]["icon"], "smart_toy")
        self.assertEqual(data["items"][1]["linkLabel"], "See how it works")

    def test_hero_exposes_button_icons_and_auth_destination(self):
        data = self._serialize(HeroBlockField(), "hero", "hero", {
            "heroTitle": "Build Data Workflows Visually.",
            "heroTagline": "Connect. Transform. Analyze.",
            "heroSubtitle": "<p>Subtitle</p>",
            "heroImage": self.image.id,
            "heroOutlineButtonTitle": "Try Ruzivoflow",
            "heroOutlineButtonHref": "/auth/login",
            "heroOutlineButtonAuthenticatedHref": "/dashboard/editor",
            "heroOutlineButtonIcon": "",
            "heroFlatButtonTitle": "Read the Docs",
            "heroFlatButtonHref": "/documentation#getting-started/introduction",
            "heroFlatButtonIcon": "arrow_forward",
        })

        self.assertEqual(data[0]["heroOutlineButtonAuthenticatedHref"], "/dashboard/editor")
        self.assertEqual(data[0]["heroOutlineButtonIcon"], "")
        self.assertEqual(data[0]["heroFlatButtonIcon"], "arrow_forward")
        self.assertTrue(data[0]["heroImage"]["name"].startswith("art"))
