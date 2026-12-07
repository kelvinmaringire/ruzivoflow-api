"""
The Text Loader test-data fixtures shipped with the frontend.

ruzivoflow-web/src/test-data/text-ai/text_loader holds three copies of one sample handbook
(.pdf, .docx, .txt) and a set of .form.json files that publish exact row,
character and word counts for each split mode. Those numbers are what someone
checks their screen against while testing the node or taking documentation
screenshots, so a change to extraction that quietly moves them turns the whole
fixture set into a liar.

This runs the real node over the real files and compares. It skips rather than
fails when the frontend checkout is not present, same as the connection-rules
sync test — the two apps are deployed independently.
"""
import json
import os
import tempfile
from pathlib import Path

from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.test import TestCase, override_settings
from wagtail.documents.models import Document

import node_editor
from node_editor.models import Node, NodeCategory, NodeItem, Workflow
from node_editor.utils.text_ai.text_loader import text_loader

_API_ROOT = Path(node_editor.__file__).resolve().parent.parent
FIXTURE_DIR = (
    _API_ROOT.parent / "ruzivoflow-web" / "src" / "test-data" / "text-ai"
    / "text_loader"
)

MEDIA_ROOT = tempfile.mkdtemp()


@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class TextLoaderFixtureTestCase(TestCase):
    def setUp(self):
        if not FIXTURE_DIR.exists():
            self.skipTest(
                "ruzivoflow-web checkout not present alongside ruzivoflow-api; "
                "skipping test-data fixture check."
            )
        self.user = User.objects.create_user(username="fixtures", password="pass12345")
        self.category = NodeCategory.objects.create(
            name="Text AI", icon="text_format", header_class="bg-blue-grey-9",
        )
        self.node_type = Node.objects.create(
            name="Text Loader", category=self.category, html_id="text_loader",
            type="sourceAnchor", order=1,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")
        self.node_item = NodeItem.objects.create(
            workflow=self.workflow, node=self.node_type,
            original_name="Text Loader", original_id="text_loader",
            name="Text Loader", html_id="fixtureloader1", type="sourceAnchor",
        )

    def load(self, filename, **form_data):
        """Run the node over one of the shipped fixture documents."""
        path = FIXTURE_DIR / filename
        document = Document.objects.create(
            title=filename, file=ContentFile(path.read_bytes(), name=filename),
        )
        return text_loader({
            "file_id": document.id,
            "node_item_id": self.node_item.id,
            **form_data,
        })

    def form_fixture(self, filename):
        with open(FIXTURE_DIR / filename, encoding="utf-8") as f:
            return json.load(f)

    def assertMatchesFixture(self, result, fixture_name):
        """Compare a run against the counts that fixture publishes."""
        fixture = self.form_fixture(fixture_name)
        expected = fixture["expected"]

        for key in ("file_type", "split_mode"):
            if key in expected:
                self.assertEqual(result[key], expected[key], f"{fixture_name}: {key}")
        if "stats" in expected:
            self.assertEqual(
                result["stats"]["rows"], expected["stats"]["rows"],
                f"{fixture_name}: row count",
            )
            self.assertEqual(
                result["stats"]["columns"], expected["stats"]["columns"],
                f"{fixture_name}: column count",
            )
        for key, value in (expected.get("text_stats") or {}).items():
            self.assertEqual(result["text_stats"][key], value, f"{fixture_name}: {key}")


class FixtureDocumentsTests(TextLoaderFixtureTestCase):
    def test_the_three_documents_are_all_present(self):
        for name in ("service_handbook.pdf", "service_handbook.docx", "service_handbook.txt"):
            self.assertTrue((FIXTURE_DIR / name).exists(), f"missing fixture {name}")

    def test_every_form_fixture_is_valid_json_naming_a_real_split_mode(self):
        # Scoped to this node's own fixtures: the folder is shared with the
        # other Text AI nodes, whose form files have a different shape.
        forms = sorted(FIXTURE_DIR.glob("text_loader_test_*.form.json"))
        self.assertTrue(forms, "no .form.json fixtures found")
        for path in forms:
            with open(path, encoding="utf-8") as f:
                fixture = json.load(f)
            self.assertIn("description", fixture, path.name)
            self.assertIn("node_item_id", fixture, path.name)
            self.assertIn("file_id", fixture, path.name)
            if "split_mode" in fixture:
                self.assertIn(
                    fixture["split_mode"],
                    ("document", "page", "paragraph", "chunk"),
                    path.name,
                )

    def test_the_full_pipeline_file_lists_every_form_fixture(self):
        """A form file nobody references is a form file nobody runs."""
        pipeline = self.form_fixture("text_loader_test_00_full_pipeline.json")
        listed = set(pipeline["form_files"].values())
        on_disk = {p.name for p in FIXTURE_DIR.glob("text_loader_test_*.form.json")}

        self.assertEqual(listed, on_disk)


class PdfFixtureTests(TextLoaderFixtureTestCase):
    FILE = "service_handbook.pdf"

    def test_whole_document_matches_fixture_01(self):
        result = self.load(self.FILE, split_mode="document")
        self.assertMatchesFixture(result, "text_loader_test_01_whole_document.form.json")

    def test_by_page_matches_fixture_02(self):
        result = self.load(self.FILE, split_mode="page")
        self.assertMatchesFixture(result, "text_loader_test_02_by_page.form.json")

    def test_by_paragraph_matches_fixture_03(self):
        result = self.load(self.FILE, split_mode="paragraph")
        self.assertMatchesFixture(result, "text_loader_test_03_by_paragraph.form.json")

    def test_chunked_matches_fixture_04(self):
        result = self.load(
            self.FILE, split_mode="chunk", chunk_size=1000, chunk_overlap=100,
        )
        self.assertMatchesFixture(result, "text_loader_test_04_chunked.form.json")

    def test_the_smaller_chunk_size_fixture_04_also_quotes(self):
        expected = self.form_fixture(
            "text_loader_test_04_chunked.form.json"
        )["expected"]["at_chunk_size_400_overlap_40"]

        result = self.load(self.FILE, split_mode="chunk", chunk_size=400, chunk_overlap=40)

        self.assertEqual(result["stats"]["rows"], expected["rows"])
        self.assertEqual(result["text_stats"]["longest_segment"], expected["longest_segment"])

    def test_the_diagram_page_is_dropped_and_kept_as_fixture_07_says(self):
        fixture = self.form_fixture("text_loader_test_07_keep_blank_segments.form.json")
        expected = fixture["expected"]

        kept = self.load(self.FILE, split_mode="page", drop_empty_segments=False)

        self.assertEqual(kept["stats"]["rows"], expected["stats"]["rows"])
        self.assertEqual(
            kept["text_stats"]["characters"], expected["characters"],
            "an empty page must not change the character total",
        )

    def test_the_first_paragraphs_are_the_ones_fixture_03_quotes(self):
        import io

        import pandas as pd

        expected = self.form_fixture(
            "text_loader_test_03_by_paragraph.form.json"
        )["expected"]["first_segments"]

        result = self.load(self.FILE, split_mode="paragraph")

        parquet = Document.objects.get(id=result["parquet_file_id"])
        with parquet.file.open("rb") as handle:
            frame = pd.read_parquet(io.BytesIO(handle.read()))
        self.assertEqual(list(frame["text"][: len(expected)]), expected)


class DocxFixtureTests(TextLoaderFixtureTestCase):
    def test_by_paragraph_matches_fixture_05(self):
        result = self.load("service_handbook.docx", split_mode="paragraph")
        self.assertMatchesFixture(result, "text_loader_test_05_word_with_table.form.json")

    def test_the_table_lands_where_fixture_05_says_it_does(self):
        import io

        import pandas as pd

        expected = self.form_fixture("text_loader_test_05_word_with_table.form.json")["expected"]

        result = self.load("service_handbook.docx", split_mode="paragraph")

        parquet = Document.objects.get(id=result["parquet_file_id"])
        with parquet.file.open("rb") as handle:
            frame = pd.read_parquet(io.BytesIO(handle.read()))
        self.assertEqual(
            frame["text"].iloc[expected["table_segment_index"]],
            expected["table_segment_text"],
        )


class TxtFixtureTests(TextLoaderFixtureTestCase):
    def test_by_paragraph_matches_fixture_06(self):
        result = self.load("service_handbook.txt", split_mode="paragraph")
        self.assertMatchesFixture(result, "text_loader_test_06_plain_text.form.json")

    def test_the_pdf_and_the_plain_text_copy_agree(self):
        """They are the same document. If extraction drifts, they stop matching
        before any single fixture's numbers look obviously wrong."""
        from_pdf = self.load("service_handbook.pdf", split_mode="paragraph")
        self.node_item.refresh_from_db()
        from_txt = self.load("service_handbook.txt", split_mode="paragraph")

        for key in ("segments", "characters", "words", "longest_segment"):
            self.assertEqual(
                from_pdf["text_stats"][key], from_txt["text_stats"][key],
                f"the PDF and .txt copies disagree on {key}",
            )


class UnsupportedFixtureTests(TextLoaderFixtureTestCase):
    def test_the_refusal_reads_the_way_fixture_08_quotes_it(self):
        from node_editor.utils.text_ai.text_loader import TextLoaderError

        expected = self.form_fixture(
            "text_loader_test_08_unsupported_format.form.json"
        )["expected"]["error"]

        document = Document.objects.create(
            title="orders.csv", file=ContentFile(b"a,b\n1,2\n", name="orders.csv"),
        )
        with self.assertRaises(TextLoaderError) as ctx:
            text_loader({"file_id": document.id, "node_item_id": self.node_item.id})

        self.assertEqual(str(ctx.exception), expected)
