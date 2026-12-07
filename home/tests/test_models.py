"""
Model Tests for Home App

Crucial tests for HomePage Wagtail model:
- HomePage creation as Wagtail Page
- HomePage retrieval
- API fields exposure via Wagtail API
"""
from django.test import TestCase
from django.contrib.contenttypes.models import ContentType

from wagtail.models import Page
from wagtail.images.tests.utils import get_test_image_file
from wagtail.images.models import Image
from wagtail.blocks.stream_block import StreamValue

from home.models import HomePage


class HomePageModelTestCase(TestCase):
    """Test HomePage model creation and basic functionality"""

    def setUp(self):
        root_page_content_type = ContentType.objects.get_for_model(Page)
        self.root_page = Page.objects.filter(depth=1).first()

        if not self.root_page:
            self.root_page = Page.objects.create(
                title="Root",
                slug="root",
                content_type=root_page_content_type,
                path="0001",
                depth=1,
                numchild=0,
                url_path="/",
            )

        self.hero_image = Image.objects.create(
            title="Test Hero Image",
            file=get_test_image_file(),
        )

    def _make_homepage(self, **overrides):
        data = {
            "title": "Test Home",
            "slug": "test-home",
        }
        data.update(overrides)
        return HomePage(**data)

    def _set_hero(self, homepage):
        homepage.hero = StreamValue(
            homepage.hero.stream_block,
            [{
                "type": "hero",
                "value": {
                    "heroTitle": "Welcome",
                    "heroTagline": "Tagline",
                    "heroSubtitle": "<p>Test subtitle</p>",
                    "heroImage": self.hero_image.id,
                    "heroOutlineButtonTitle": "Outline Button",
                    "heroOutlineButtonHref": "/outline",
                    "heroOutlineButtonAuthenticatedHref": "/outline-authenticated",
                    "heroFlatButtonTitle": "Flat Button",
                    "heroFlatButtonHref": "/flat",
                },
            }],
            True,
        )

    def _set_legal(self, homepage):
        homepage.legal = StreamValue(
            homepage.legal.stream_block,
            [{
                "type": "legal",
                "value": {
                    "privacy_policy": "<p>Privacy</p>",
                    "terms_of_service": "<p>Terms</p>",
                },
            }],
            True,
        )

    def test_homepage_creation(self):
        homepage = self._make_homepage()
        self.root_page.add_child(instance=homepage)
        self._set_hero(homepage)
        self._set_legal(homepage)
        homepage.save()

        self.assertIsNotNone(homepage.id)
        self.assertEqual(homepage.title, "Test Home")
        self.assertEqual(homepage.hero[0].value["heroTitle"], "Welcome")
        self.assertEqual(str(homepage.legal[0].value["privacy_policy"]), "<p>Privacy</p>")
        self.assertEqual(homepage.depth, 2)
        self.assertTrue(homepage.path.startswith(self.root_page.path))

    def test_homepage_inherits_from_page(self):
        homepage = self._make_homepage(slug="test-home-inherit")
        self.root_page.add_child(instance=homepage)

        self.assertIsInstance(homepage, Page)
        self.assertIsInstance(homepage, HomePage)
        self.assertTrue(hasattr(homepage, "get_url"))
        self.assertIsNotNone(homepage.url_path)
        self.assertTrue(homepage.url_path.startswith("/"))

    def test_homepage_api_fields_exist(self):
        homepage = self._make_homepage(slug="test-home-api")
        self.root_page.add_child(instance=homepage)

        self.assertTrue(hasattr(homepage, "api_fields"))
        self.assertIsNotNone(homepage.api_fields)
        self.assertGreater(len(homepage.api_fields), 0)

        api_field_names = {field.name for field in homepage.api_fields}
        self.assertIn("hero", api_field_names)
        self.assertIn("legal", api_field_names)
        self.assertNotIn("privacy_policy", api_field_names)
        self.assertNotIn("terms_of_service", api_field_names)
