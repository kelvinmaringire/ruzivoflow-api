"""The public legal pages: /terms-of-service and /privacy-policy.

Two things are worth pinning here. The pages are linked from the site footer on
every page, so a broken route is a dead link everywhere; and the copy has to
cover the whole business - the node editor platform *and* the project work and
hosting sold on the Services page - because that is what visitors are agreeing
to.
"""
from django.test import TestCase
from django.urls import reverse

from home.models import HomePage
from home.views import heading_anchors


class HeadingAnchorTests(TestCase):
    """Anchors are derived from the copy, so editors never hand-write ids."""

    def test_headings_get_ids_and_are_listed(self):
        html, sections = heading_anchors("<h2>Your account</h2><p>Body</p><h2>Our fees</h2>")

        self.assertIn('<h2 id="your-account">Your account</h2>', html)
        self.assertIn('<h2 id="our-fees">Our fees</h2>', html)
        self.assertEqual(
            sections,
            [
                {"id": "your-account", "title": "Your account"},
                {"id": "our-fees", "title": "Our fees"},
            ],
        )

    def test_leading_section_numbers_are_dropped_from_the_anchor(self):
        """Numbers shift when a section is inserted; the words do not."""
        html, sections = heading_anchors("<h2>7. Running workflows</h2>")

        self.assertIn('id="running-workflows"', html)
        self.assertEqual(sections[0]["title"], "7. Running workflows")

    def test_inline_markup_is_stripped_from_the_contents_entry(self):
        html, sections = heading_anchors("<h2>Part A - <b>everyone</b></h2>")

        self.assertEqual(sections[0]["title"], "Part A - everyone")
        self.assertIn('id="part-a-everyone"', html)
        self.assertIn("<b>everyone</b>", html)

    def test_repeated_headings_get_distinct_ids(self):
        _html, sections = heading_anchors("<h2>Contact us</h2><h2>Contact us</h2>")

        self.assertEqual([section["id"] for section in sections], ["contact-us", "contact-us-2"])

    def test_a_heading_an_editor_gave_attributes_is_left_alone(self):
        html, sections = heading_anchors('<h2 id="mine">Mine</h2>')

        self.assertEqual(html, '<h2 id="mine">Mine</h2>')
        self.assertEqual(sections, [])

    def test_prose_without_headings_yields_no_contents(self):
        html, sections = heading_anchors("<p>Short and sweet.</p>")

        self.assertEqual(html, "<p>Short and sweet.</p>")
        self.assertEqual(sections, [])


class LegalPageViewTests(TestCase):
    """Both documents render from the home page's Legal panel."""

    def setUp(self):
        self.page = HomePage.objects.live().first()

    def test_terms_of_service_renders(self):
        response = self.client.get("/terms-of-service")

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "home/legal_page.html")
        self.assertContains(response, "Terms of Service")
        self.assertContains(response, "Last updated")

    def test_privacy_policy_renders(self):
        response = self.client.get("/privacy-policy")

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Privacy Policy")
        self.assertContains(response, "Last updated")

    def test_the_two_pages_render_different_documents(self):
        terms = self.client.get("/terms-of-service").content.decode()
        privacy = self.client.get("/privacy-policy").content.decode()

        self.assertIn("Limitation of liability", terms)
        self.assertNotIn("Limitation of liability", privacy)
        self.assertIn("Cookies and similar technologies", privacy)
        self.assertNotIn("Cookies and similar technologies", terms)

    def test_each_page_links_to_the_other(self):
        for url in ("/terms-of-service", "/privacy-policy"):
            with self.subTest(url=url):
                body = self.client.get(url).content.decode()
                self.assertIn('href="/terms-of-service"', body)
                self.assertIn('href="/privacy-policy"', body)

    def test_the_trailing_slash_form_works_too(self):
        """The footer links without one, but a pasted URL often has it."""
        for url in ("/terms-of-service/", "/privacy-policy/"):
            with self.subTest(url=url):
                self.assertEqual(self.client.get(url).status_code, 200)

    def test_the_routes_are_named(self):
        self.assertEqual(reverse("terms-of-service"), "/terms-of-service")
        self.assertEqual(reverse("privacy-policy"), "/privacy-policy")

    def test_sections_are_linkable_from_the_contents_list(self):
        response = self.client.get("/terms-of-service")

        self.assertContains(response, "On this page")
        sections = response.context["sections"]
        self.assertGreater(len(sections), 10)
        for section in sections:
            self.assertIn(f'id="{section["id"]}"', response.context["body"])

    def test_an_unpublished_document_shows_a_notice_instead_of_a_blank_page(self):
        self.page.legal = []
        self.page.save(update_fields=["legal"])

        response = self.client.get("/privacy-policy")

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "is being updated")
        self.assertNotContains(response, "On this page")


class LegalCopyTests(TestCase):
    """The copy itself: it has to describe the whole business, accurately."""

    @classmethod
    def setUpTestData(cls):
        page = HomePage.objects.live().first()
        block = page.legal[0].value
        cls.privacy = str(block["privacy_policy"])
        cls.terms = str(block["terms_of_service"])

    def test_the_documents_are_seeded(self):
        self.assertGreater(len(self.privacy), 5000)
        self.assertGreater(len(self.terms), 5000)

    def test_no_duplicate_document_title_heading(self):
        """The page renders its own <h1>; the copy must not repeat it."""
        self.assertNotIn("<h2>Privacy Policy</h2>", self.privacy)
        self.assertNotIn("<h2>Terms of Service</h2>", self.terms)

    def test_the_terms_cover_the_platform(self):
        for phrase in [
            "node editor",
            "desktop app",
            "Paystack",
            "South African Rand",
            "Scheduled runs",
            "AI assistant",
            "Custom Python",
        ]:
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, self.terms)

    def test_the_terms_cover_professional_services_and_hosting(self):
        for phrase in [
            "Professional Services",
            "statement of work",
            "change request",
            "Invoices are payable",
            "assign those rights to you",
            "Docker",
            "Confidentiality",
        ]:
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, self.terms)

    def test_the_privacy_policy_names_its_processors(self):
        for phrase in ["Google Gemini", "Paystack", "Tawk.to", "POPIA"]:
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, self.privacy)

    def test_the_privacy_policy_separates_controller_and_operator_roles(self):
        self.assertIn("responsible party", self.privacy)
        self.assertIn("operator", self.privacy)
        self.assertIn("Client data: when we act as an operator", self.privacy)

    def test_contact_details_match_the_footer(self):
        for document in (self.privacy, self.terms):
            with self.subTest(document=document[:40]):
                self.assertIn("ruzivoflow@gmail.com", document)
                self.assertIn("065 826 1000", document)
                self.assertIn("Hermanus", document)

    def test_the_copy_is_plain_ascii(self):
        """Smart quotes have been corrupted into mojibake here before."""
        for document in (self.privacy, self.terms):
            with self.subTest(document=document[:40]):
                document.encode("ascii")
