from django.test import TestCase
from wagtail.models import Page
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file
from wagtail.blocks.stream_block import StreamValue

from home.models import HomePage


class HomePageTestCase(TestCase):
    def setUp(self):
        self.root_page = Page.objects.get(depth=1)

        image_file = get_test_image_file(filename="hero.jpg")
        self.hero_image = Image.objects.create(title="Hero Image", file=image_file)

        self.homepage = HomePage(title="Home")
        self.root_page.add_child(instance=self.homepage)

        self.homepage.hero = StreamValue(
            self.homepage.hero.stream_block,
            [{
                "type": "hero",
                "value": {
                    "heroTitle": "Welcome Hero",
                    "heroTagline": "Tagline",
                    "heroSubtitle": "<p>Hello World</p>",
                    "heroImage": self.hero_image.id,
                    "heroOutlineButtonTitle": "Try Ruzivoflow",
                    "heroOutlineButtonHref": "/auth/login",
                    "heroOutlineButtonAuthenticatedHref": "/dashboard/editor",
                    "heroFlatButtonTitle": "Read the Docs",
                    "heroFlatButtonHref": "/documentation#getting-started/introduction",
                },
            }],
            True,
        )
        self.homepage.legal = StreamValue(
            self.homepage.legal.stream_block,
            [{
                "type": "legal",
                "value": {
                    "privacy_policy": "<p>Privacy</p>",
                    "terms_of_service": "<p>Terms</p>",
                },
            }],
            True,
        )
        self.homepage.save()

    def test_homepage_creation(self):
        page = HomePage.objects.get(pk=self.homepage.pk)
        self.assertEqual(len(page.hero), 1)
        self.assertEqual(page.hero[0].value["heroTitle"], "Welcome Hero")
        self.assertEqual(page.hero[0].value["heroTagline"], "Tagline")
        self.assertEqual(len(page.legal), 1)
        self.assertEqual(str(page.legal[0].value["privacy_policy"]), "<p>Privacy</p>")
        self.assertEqual(str(page.legal[0].value["terms_of_service"]), "<p>Terms</p>")
