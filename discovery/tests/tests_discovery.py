from datetime import datetime, timedelta, timezone
from xml.etree import ElementTree

from django.conf import settings
from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase, override_settings

from blog.models import Category, Post, Tag
from pricing.models import Plan

NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
BASE = "http://testserver"


def make_post(author, title, status, category=None, tags=()):
    post = Post.objects.create(
        title=title, author=author, status=status, category=category,
        content=f"<p>{title} body</p><p>Second &amp; last paragraph</p>",
    )
    post.tags.set(tags)
    return post


def locs(response, tag="url"):
    root = ElementTree.fromstring(response.content)
    return [el.text for el in root.findall(f"sm:{tag}/sm:loc", NS)]


@override_settings(PUBLIC_SITE_URL="")
class DiscoveryFilesTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        user = get_user_model().objects.create_user(username="writer", password="pass12345")
        cls.category = Category.objects.create(name="Guides")
        cls.empty_category = Category.objects.create(name="Empty")
        cls.tag = Tag.objects.create(name="Automation")
        cls.draft_tag = Tag.objects.create(name="Unreleased")
        cls.published = make_post(user, "Published Post", "published", cls.category, [cls.tag])
        make_post(user, "Draft Post", "draft", cls.empty_category, [cls.draft_tag])
        make_post(user, "Archived Post", "archived")
        Plan.objects.create(
            slug="discovery-test", name="Discovery Test Plan", price_monthly_cents=12345,
            price_yearly_cents=0, max_workflows=5, ai_assistant_enabled=True,
        )

    def get(self, path, status=200):
        response = self.client.get(path)
        self.assertEqual(response.status_code, status, path)
        return response

    def test_every_file_is_served_as_itself_not_html(self):
        for path, ctype in [
            ("/robots.txt", "text/plain"),
            ("/sitemap.xml", "application/xml"),
            ("/sitemap-pages.xml", "application/xml"),
            ("/sitemap-blog.xml", "application/xml"),
            ("/llms.txt", "text/plain"),
            ("/llms-full.txt", "text/plain"),
            ("/humans.txt", "text/plain"),
            ("/.well-known/security.txt", "text/plain"),
        ]:
            response = self.get(path)
            self.assertTrue(response["Content-Type"].startswith(ctype), path)
            self.assertIn("public", response["Cache-Control"], path)
            self.assertNotIn(b"<html", response.content.lower(), path)

    def test_post_is_rejected(self):
        self.assertEqual(self.client.post("/robots.txt").status_code, 405)

    def test_ads_files_are_not_served(self):
        self.get("/ads.txt", 404)
        self.get("/app-ads.txt", 404)

    def test_robots(self):
        body = self.get("/robots.txt").content.decode()
        self.assertIn("User-agent: *\nAllow: /\n", body)
        for path in ("/admin/", "/django-admin/", "/api/", "/dashboard", "/auth/"):
            self.assertIn(f"Disallow: {path}\n", body)
        self.assertIn(f"Sitemap: {BASE}/sitemap.xml", body)
        self.assertNotIn("Disallow: /\n", body)

    def test_sitemap_index_lists_every_child_sitemap(self):
        children = locs(self.get("/sitemap.xml"), tag="sitemap")
        self.assertEqual(children, [
            f"{BASE}/sitemap-pages.xml",
            f"{BASE}/sitemap-blog.xml",
            f"{BASE}/documentation/sitemap.xml",
        ])
        for child in children:
            self.get(child.removeprefix(BASE))

    def test_pages_sitemap_urls_all_resolve(self):
        urls = locs(self.get("/sitemap-pages.xml"))
        self.assertIn(f"{BASE}/pricing", urls)
        for url in urls:
            response = self.client.get(url.removeprefix(BASE))
            self.assertNotEqual(response.status_code, 404, url)

    def test_blog_sitemap_has_only_published_content(self):
        urls = locs(self.get("/sitemap-blog.xml"))
        self.assertEqual(sorted(urls), sorted([
            f"{BASE}/blog/post/{self.published.slug}",
            f"{BASE}/blog/category/{self.category.slug}",
            f"{BASE}/blog/tag/{self.tag.slug}",
        ]))

    def test_llms_txt(self):
        body = self.get("/llms.txt").content.decode()
        self.assertTrue(body.startswith("# Ruzivoflow\n\n> "))
        self.assertIn(f"({BASE}/documentation/llms.txt)", body)
        self.assertIn(f"[Published Post]({BASE}/blog/post/{self.published.slug})", body)
        self.assertNotIn("Draft Post", body)
        self.assertNotIn("Archived Post", body)

    def test_llms_full_txt(self):
        body = self.get("/llms-full.txt").content.decode()
        self.assertIn("## Blog: Published Post", body)
        self.assertIn("Second & last paragraph", body)
        self.assertNotIn("<p>", body)
        self.assertNotIn("Draft Post", body)
        self.assertIn("- Discovery Test Plan: ZAR 123.45 per month; Free per year; up to 5 workflows; AI assistant included", body)

    def test_security_txt(self):
        body = self.get("/.well-known/security.txt").content.decode()
        self.assertIn(f"Contact: {settings.SECURITY_TXT_CONTACT}\n", body)
        self.assertIn(f"Expires: {settings.SECURITY_TXT_EXPIRES}\n", body)
        self.assertIn(f"Canonical: {BASE}/.well-known/security.txt\n", body)

    def test_legacy_security_txt_redirects(self):
        response = self.get("/security.txt", 301)
        self.assertEqual(response["Location"], "/.well-known/security.txt")

    @override_settings(PUBLIC_SITE_URL="https://ruzivoflow.com")
    def test_public_site_url_beats_a_forged_host_header(self):
        body = self.client.get("/robots.txt", HTTP_HOST="evil.example").content.decode()
        self.assertIn("Sitemap: https://ruzivoflow.com/sitemap.xml", body)
        self.assertNotIn("evil.example", body)
        self.assertNotIn("evil.example", self.client.get("/llms.txt", HTTP_HOST="evil.example").content.decode())


class SecurityTxtExpiryTests(SimpleTestCase):
    def test_expires_is_valid_and_not_about_to_lapse(self):
        """RFC 9116: Expires must be set and under a year out. Renew SECURITY_TXT_EXPIRES when this fails."""
        expires = datetime.fromisoformat(settings.SECURITY_TXT_EXPIRES.replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        self.assertGreater(expires, now + timedelta(days=30), "security.txt expires within 30 days: renew it")
        self.assertLess(expires, now + timedelta(days=366), "security.txt Expires should be under a year out")
