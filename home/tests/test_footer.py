"""
Tests for the site footer, which lives in Wagtail settings and is served to the
SPA by /api/home/footer/.
"""
from django.test import TestCase
from django.urls import reverse

from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file

from home.models import FooterSettings


class FooterEndpointTestCase(TestCase):
    def setUp(self):
        self.footer = FooterSettings.load()

    def test_endpoint_is_public_and_returns_seeded_content(self):
        response = self.client.get(reverse("home-footer"))

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["brand"], "Ruzivoflow")
        self.assertEqual(data["headings"], {"site": "Site", "contact": "Contact", "ecosystem": "Also from us"})
        self.assertEqual(data["contact"]["email"], "ruzivoflow@gmail.com")
        self.assertEqual(
            [link["href"] for link in data["siteLinks"]],
            ["/", "/pricing", "/documentation", "/blog", "/privacy-policy", "/terms-of-service"],
        )
        # X, Instagram and TikTok were appended by migrations 0024 and 0025.
        self.assertEqual(
            [social["icon"] for social in data["socialLinks"]],
            ["linkedin", "youtube", "facebook", "x", "instagram", "tiktok"],
        )

    def test_copyright_line_follows_the_brand_and_falls_back_to_this_year(self):
        from datetime import date

        self.footer.brand = "Acme"
        self.footer.copyright_year = None
        self.footer.copyright_suffix = "All rights reserved."
        self.footer.save()

        response = self.client.get(reverse("home-footer"))

        self.assertEqual(
            response.json()["copyrightLine"],
            f"© {date.today().year} Acme. All rights reserved.",
        )

    def test_pinned_copyright_year_is_used_when_set(self):
        self.footer.copyright_year = 2019
        self.footer.save()

        self.assertEqual(self.footer.copyright_line, "© 2019 Ruzivoflow. All rights reserved.")

    def test_editor_edits_reach_the_payload(self):
        self.footer.brand = "Ruzivoflow Labs"
        self.footer.contact_heading = "Talk to us"
        self.footer.contact_phone = ""
        self.footer.save()

        data = self.client.get(reverse("home-footer")).json()

        self.assertEqual(data["brand"], "Ruzivoflow Labs")
        self.assertEqual(data["headings"]["contact"], "Talk to us")
        # An emptied field stays empty so the frontend can drop that row.
        self.assertEqual(data["contact"]["phone"], "")

    def test_ecosystem_app_exposes_its_uploaded_logo(self):
        logo = Image.objects.create(title="Logo", file=get_test_image_file(filename="logo.png"))
        self.footer.ecosystem_apps = [
            ("app", {
                "name": "Ita Plan",
                "logo": logo,
                "platformLabel": "Android · Free on Google Play",
                "tagline": "Offline-first productivity",
                "description": "Notes, checklists, contacts, and quotations.",
                "websiteUrl": "https://itaplan.ruzivoflow.com/",
                "websiteLabel": "Visit site",
                "playStoreUrl": "https://play.google.com/store/apps/details?id=com.itaplan.app",
                "playStoreLabel": "Google Play",
            }),
        ]
        self.footer.save()

        apps = self.client.get(reverse("home-footer")).json()["ecosystemApps"]

        self.assertEqual(len(apps), 1)
        self.assertEqual(apps[0]["name"], "Ita Plan")
        self.assertTrue(apps[0]["logo"]["name"].startswith("logo"))
        self.assertEqual(apps[0]["playStoreLabel"], "Google Play")

    def test_ita_plan_ships_seeded_with_its_logo(self):
        apps = self.client.get(reverse("home-footer")).json()["ecosystemApps"]

        self.assertEqual(len(apps), 1)
        self.assertEqual(apps[0]["name"], "Ita Plan")
        self.assertEqual(apps[0]["playStoreUrl"], "https://play.google.com/store/apps/details?id=com.itaplan.app")
        self.assertIn("itaplan_logo", apps[0]["logo"]["image"])

    def test_an_empty_strip_is_reported_as_such(self):
        # The frontend falls back to its built-in card when the list is empty.
        self.footer.ecosystem_apps = []
        self.footer.save()

        self.assertEqual(self.client.get(reverse("home-footer")).json()["ecosystemApps"], [])
