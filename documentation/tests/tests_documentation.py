"""The public /documentation pages and their machine-readable copies.

The Markdown in documentation/content is the single source; these tests pin
that every page renders, every page has a Markdown twin for RAG loaders, and
every link and screenshot the Markdown names actually exists.
"""
import json
import re
import tempfile
from pathlib import Path

from django.conf import settings
from django.test import SimpleTestCase, TestCase, override_settings

from documentation.repository import NODE_SECTION, OVERVIEW_SLUG, get_repository, plain_text

STATIC_ROOT_DIR = Path(settings.BASE_DIR) / "ruzivoflow" / "static"
LINK = re.compile(r"\]\((/(?:documentation|static)/[^)\s]*)\)")


class DocumentationContentTests(SimpleTestCase):
    def setUp(self):
        self.repo = get_repository()

    def test_all_pages_are_loaded(self):
        guides = [p for p in self.repo.all_pages() if not p.is_node and p.slug != OVERVIEW_SLUG]
        self.assertEqual(len(guides), 13)
        self.assertEqual(len(self.repo.nodes), 48)
        self.assertIsNotNone(self.repo.get(NODE_SECTION, OVERVIEW_SLUG))

    def test_every_page_has_front_matter_and_one_h1(self):
        for page in self.repo.all_pages():
            with self.subTest(page=page.key):
                self.assertTrue(page.title)
                self.assertTrue(page.description)
                self.assertEqual(len(re.findall(r"^# ", page.body, flags=re.M)), 1)

    def test_every_node_has_a_category(self):
        for page in self.repo.nodes:
            with self.subTest(page=page.key):
                self.assertTrue(page.category)

    def test_every_linked_page_and_image_exists(self):
        urls = {p.url for p in self.repo.all_pages()}
        for page in self.repo.all_pages():
            for target in LINK.findall(page.body):
                with self.subTest(page=page.key, target=target):
                    if target.startswith("/static/"):
                        self.assertTrue((STATIC_ROOT_DIR / target[len("/static/"):]).is_file())
                    else:
                        self.assertIn(target.split("#")[0], urls)

    def test_plain_text_strips_markdown(self):
        self.assertEqual(plain_text("**Run** the `node` via [link](/x/)"), "Run the node via link")


class DocumentationViewTests(TestCase):  # the site footer reads Wagtail settings from the DB
    def setUp(self):
        self.repo = get_repository()

    def test_documentation_root_renders_introduction(self):
        for url in ("/documentation", "/documentation/"):
            with self.subTest(url=url):
                response = self.client.get(url)
                self.assertEqual(response.status_code, 200)
                self.assertContains(response, "What is Ruzivoflow?")
                self.assertContains(response, 'type="text/markdown"')

    def test_every_page_renders_with_markdown_twin(self):
        for page in self.repo.all_pages():
            with self.subTest(page=page.key):
                html = self.client.get(page.url)
                self.assertEqual(html.status_code, 200)
                self.assertContains(html, page.md_url)
                md = self.client.get(page.md_url)
                self.assertEqual(md.status_code, 200)
                self.assertTrue(md["Content-Type"].startswith("text/markdown"))
                self.assertTrue(md.content.decode().startswith("---\n"))

    def test_no_template_comments_leak_into_pages(self):
        # Django's {# #} is single-line only; a multi-line one renders as text.
        for url in ("/documentation/", "/documentation/node-reference/", "/documentation/node-reference/filter/"):
            with self.subTest(url=url):
                body = self.client.get(url).content.decode()
                self.assertNotIn("{#", body)
                self.assertNotIn("{% comment", body)

    def test_markdown_links_are_absolute(self):
        md = self.client.get("/documentation/getting-started/quick-start.md").content.decode()
        self.assertIn("(http://testserver/documentation/user-guide/workflows/)", md)
        self.assertNotIn("](/documentation/", md)

    def test_section_url_redirects_to_first_page(self):
        response = self.client.get("/documentation/tutorials/")
        self.assertRedirects(response, "/documentation/tutorials/first-pipeline/", fetch_redirect_response=False)

    def test_overview_alias_redirects(self):
        response = self.client.get("/documentation/node-reference/overview/")
        self.assertRedirects(response, "/documentation/node-reference/", fetch_redirect_response=False)

    def test_node_overview_lists_every_node(self):
        response = self.client.get("/documentation/node-reference/")
        for node in self.repo.nodes:
            self.assertContains(response, node.url)

    def test_unknown_pages_404(self):
        for url in (
            "/documentation/tutorials/nope/",
            "/documentation/tutorials/nope.md",
            "/documentation/nope/",
            "/documentation/node-reference/nope/",
        ):
            with self.subTest(url=url):
                self.assertEqual(self.client.get(url).status_code, 404)

    def test_llms_txt_lists_every_page(self):
        response = self.client.get("/documentation/llms.txt")
        self.assertEqual(response.status_code, 200)
        body = response.content.decode()
        self.assertTrue(body.startswith("# Ruzivoflow Documentation\n\n> "))
        for page in self.repo.all_pages():
            self.assertIn(f"http://testserver{page.md_url}", body)

    def test_llms_full_txt_contains_every_page(self):
        body = self.client.get("/documentation/llms-full.txt").content.decode()
        for page in self.repo.all_pages():
            self.assertIn(f"# {page.title}\n", body)

    def test_index_json(self):
        data = json.loads(self.client.get("/documentation/index.json").content)
        self.assertEqual(data["count"], len(self.repo.all_pages()))
        self.assertEqual(sum(p["doc_type"] == "node" for p in data["pages"]), 48)
        read_csv = next(p for p in data["pages"] if p["title"] == "Read CSV")
        self.assertEqual(read_csv["category"], "Data")
        self.assertEqual(read_csv["markdown_url"], "http://testserver/documentation/node-reference/read-csv.md")
        self.assertIn("Settings", read_csv["headings"])
        self.assertTrue(read_csv["images"][0].startswith("http://testserver/static/"))

    def test_sitemap(self):
        response = self.client.get("/documentation/sitemap.xml")
        self.assertEqual(response.status_code, 200)
        for page in self.repo.all_pages():
            self.assertContains(response, f"<loc>http://testserver{page.url}</loc>")

    def test_head_requests_are_allowed(self):
        # Crawlers and some loaders probe with HEAD before GET.
        for url in ("/documentation/", "/documentation/llms.txt", "/documentation/node-reference/read-csv.md"):
            with self.subTest(url=url):
                self.assertEqual(self.client.head(url).status_code, 200)


@override_settings(MEDIA_ROOT=tempfile.mkdtemp(prefix="docs-test-media-"))
class NodeIconTests(TestCase):
    """Node cards on the overview show the editor's node icon (Node.icon)."""

    def test_cards_use_node_icon_or_category_fallback(self):
        from wagtail.images.models import Image
        from wagtail.images.tests.utils import get_test_image_file

        from node_editor.models import Node, NodeCategory

        data = NodeCategory.objects.create(name="Data", icon="insights", order=10)
        NodeCategory.objects.create(name="Text AI", icon="text_format", order=40)
        image = Image.objects.create(title="csv", file=get_test_image_file(filename="csv.png"))
        Node.objects.create(name="Read CSV", html_id="read_csv", type="sourceAnchor", category=data, icon=image, order=4)

        response = self.client.get("/documentation/node-reference/")
        self.assertEqual(response.status_code, 200)
        groups = {g["title"]: g for g in response.context["node_groups"]}
        read_csv = next(i for i in groups["Data"]["items"] if i["page"].title == "Read CSV")
        self.assertEqual(read_csv["icon_url"], image.file.url)
        self.assertContains(response, f'src="{image.file.url}"')
        # Not in the Node table: falls back to its category's Material icon.
        tokenizer = next(i for i in groups["Text AI"]["items"] if i["page"].title == "Tokenizer")
        self.assertIsNone(tokenizer["icon_url"])
        self.assertEqual(tokenizer["fallback_icon"], "text_format")

    def test_node_page_shows_icon_beside_single_title(self):
        from wagtail.images.models import Image
        from wagtail.images.tests.utils import get_test_image_file

        from node_editor.models import Node, NodeCategory

        data = NodeCategory.objects.create(name="Data", icon="insights", order=10)
        NodeCategory.objects.create(name="Text AI", icon="text_format", order=40)
        image = Image.objects.create(title="csv", file=get_test_image_file(filename="csv.png"))
        Node.objects.create(name="Read CSV", html_id="read_csv", type="sourceAnchor", category=data, icon=image, order=4)

        response = self.client.get("/documentation/node-reference/read-csv/")
        self.assertContains(response, f'src="{image.file.url}"')
        self.assertEqual(response.content.decode().count("<h1"), 1)

        fallback = self.client.get("/documentation/node-reference/tokenizer/")
        self.assertContains(fallback, '<span class="material-icons">text_format</span>', html=True)
        self.assertEqual(fallback.content.decode().count("<h1"), 1)

    def test_guide_pages_have_no_node_icon(self):
        response = self.client.get("/documentation/getting-started/quick-start/")
        self.assertNotContains(response, "doc-nodehead")
        self.assertEqual(response.content.decode().count("<h1"), 1)
