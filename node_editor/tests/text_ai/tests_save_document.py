"""
Save Document node.

The thing worth testing hardest is the round trip. This node is the mirror of
Text Loader, and the claim it makes — that what you save can be loaded back —
is only worth anything if it is checked in all three formats rather than
asserted in a docstring. A .pdf that opens but whose text cannot be extracted
would pass every other test in this file.

After that, two behaviours that are easy to get quietly wrong:

Headings are written when the heading column *changes*. Text Loader hands over
one row per paragraph, each carrying the file it came from; a heading per row
would put the filename above every paragraph, and no assertion about the file's
size or page count would notice.

Every string reaching ReportLab is escaped. Its Paragraph parses a small HTML
dialect, so "Marks & Spencer" or "if a < b" either renders wrong or raises from
inside the parser — and text arriving here has been through a cleaner, a
classifier or a person, any of whom can produce an angle bracket.
"""
import io
import tempfile
from unittest.mock import patch

import pandas as pd
from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.test import SimpleTestCase, TestCase, override_settings
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.dispatcher import get_reader_function
from node_editor.models import Connection, Node, NodeCategory, NodeItem, Workflow
from node_editor.utils.parquet_io import (
    dataframe_to_parquet_buffer,
    get_parquet_collection,
)
from node_editor.utils.text_ai.save_document import (
    BLOCK_BODY,
    BLOCK_HEADING,
    BLOCK_PAGE_BREAK,
    BLOCK_TITLE,
    EXTENSIONS,
    FORMATS,
    SaveDocumentError,
    build_document,
    document_blocks,
    render_docx,
    render_pdf,
    render_txt,
    resolve_file_stem,
    resolve_format,
    resolve_heading_column,
    resolve_text_column,
    save_document,
    split_paragraphs,
    text_like_columns,
)
from node_editor.utils.text_ai.text_loader import extract_docx, extract_pdf, extract_txt

MEDIA_ROOT = tempfile.mkdtemp()

FIRST = "Welcome to the service."
SECOND = "Refunds are handled within 30 days."
THIRD = "Contact support on any weekday."


def documents():
    """Two files' worth of segments, the shape Text Loader hands over."""
    return pd.DataFrame({
        "source": ["handbook.txt", "handbook.txt", "faq.txt"],
        "segment_index": [0, 1, 0],
        "text": [FIRST, SECOND, THIRD],
    })


def kinds(blocks):
    return [block["kind"] for block in blocks]


def texts(blocks, kind):
    return [block["text"] for block in blocks if block["kind"] == kind]


class ResolveTests(SimpleTestCase):
    def test_the_format_defaults_to_plain_text(self):
        self.assertEqual(resolve_format({}), "txt")

    def test_every_named_format_is_one_the_node_writes(self):
        for fmt in FORMATS:
            self.assertEqual(resolve_format({"format": fmt}), fmt)

    def test_an_unknown_format_is_named_not_ignored(self):
        with self.assertRaises(SaveDocumentError) as caught:
            resolve_format({"format": "odt"})
        self.assertIn('"odt"', str(caught.exception))
        self.assertIn("txt, pdf, docx", str(caught.exception))

    def test_the_file_name_falls_back_when_nothing_was_typed(self):
        self.assertEqual(resolve_file_stem({}, "node1"), "node1")
        self.assertEqual(resolve_file_stem({"file_name": "   "}, "node1"), "node1")

    def test_a_typed_extension_is_replaced_not_appended(self):
        """Choosing PDF after typing "contract.docx" must not produce
        contract.docx.pdf."""
        self.assertEqual(resolve_file_stem({"file_name": "contract.docx"}), "contract")
        self.assertEqual(resolve_file_stem({"file_name": "contract.PDF"}), "contract")

    def test_unsafe_characters_are_removed(self):
        self.assertEqual(
            resolve_file_stem({"file_name": "quarter/report:2024?"}), "quarterreport2024",
        )

    def test_a_name_of_nothing_but_unsafe_characters_falls_back(self):
        self.assertEqual(resolve_file_stem({"file_name": "///"}, "node1"), "node1")

    def test_the_legacy_filename_key_is_accepted(self):
        self.assertEqual(resolve_file_stem({"filename": "notes"}), "notes")

    def test_the_text_column_prefers_one_called_text(self):
        df = pd.DataFrame({"body": ["a"], "text": ["b"]})

        self.assertEqual(resolve_text_column(df, {}), "text")

    def test_a_named_text_column_has_to_exist(self):
        with self.assertRaises(SaveDocumentError) as caught:
            resolve_text_column(documents(), {"text_column": "body"})
        self.assertIn('"body"', str(caught.exception))

    def test_a_table_with_no_text_at_all_says_so(self):
        with self.assertRaises(SaveDocumentError) as caught:
            resolve_text_column(pd.DataFrame({"n": [1, 2]}), {})
        self.assertIn("no text column", str(caught.exception))

    def test_the_heading_column_is_optional(self):
        self.assertIsNone(resolve_heading_column(documents(), {}))

    def test_a_named_heading_column_has_to_exist(self):
        with self.assertRaises(SaveDocumentError) as caught:
            resolve_heading_column(documents(), {"heading_column": "chapter"})
        self.assertIn('"chapter"', str(caught.exception))

    def test_text_like_columns_finds_the_prose(self):
        self.assertEqual(text_like_columns(documents()), ["source", "text"])


class SplitParagraphsTests(SimpleTestCase):
    def test_a_blank_line_starts_a_new_paragraph(self):
        self.assertEqual(split_paragraphs("one\n\ntwo"), ["one", "two"])

    def test_a_single_newline_stays_inside_the_paragraph(self):
        """In "Dear Sir,\\nI write to..." the break is part of the sentence, and
        promoting it to a paragraph would double-space a letter."""
        self.assertEqual(split_paragraphs("Dear Sir,\nI write"), ["Dear Sir,\nI write"])

    def test_runs_of_blank_lines_do_not_produce_empty_paragraphs(self):
        self.assertEqual(split_paragraphs("one\n\n\n\ntwo"), ["one", "two"])

    def test_whitespace_only_text_produces_nothing(self):
        self.assertEqual(split_paragraphs("   \n\n  "), [])


class DocumentBlockTests(SimpleTestCase):
    def test_rows_become_body_blocks_in_order(self):
        blocks, _ = document_blocks(documents(), {})

        self.assertEqual(texts(blocks, BLOCK_BODY), [FIRST, SECOND, THIRD])

    def test_a_title_is_written_once_at_the_top(self):
        blocks, _ = document_blocks(documents(), {"title": "Handbook"})

        self.assertEqual(blocks[0]["kind"], BLOCK_TITLE)
        self.assertEqual(kinds(blocks).count(BLOCK_TITLE), 1)

    def test_a_heading_is_written_when_the_column_changes_not_per_row(self):
        """Two files, three rows: two headings. This is the behaviour that
        makes a Text Loader pipeline readable instead of repeating a filename
        above every paragraph."""
        blocks, stats = document_blocks(documents(), {"heading_column": "source"})

        self.assertEqual(texts(blocks, BLOCK_HEADING), ["handbook.txt", "faq.txt"])
        self.assertEqual(stats["sections"], 2)

    def test_a_heading_repeating_later_starts_a_new_section(self):
        """Changing back is still a change — interleaved rows are the user's
        ordering, and silently merging them would reorder their document."""
        df = pd.DataFrame({
            "source": ["a.txt", "b.txt", "a.txt"],
            "text": [FIRST, SECOND, THIRD],
        })
        blocks, stats = document_blocks(df, {"heading_column": "source"})

        self.assertEqual(texts(blocks, BLOCK_HEADING), ["a.txt", "b.txt", "a.txt"])
        self.assertEqual(stats["sections"], 3)

    def test_page_breaks_go_between_sections_not_before_the_first(self):
        blocks, _ = document_blocks(
            documents(),
            {"heading_column": "source", "page_break_between_sections": True},
        )

        self.assertEqual(kinds(blocks).count(BLOCK_PAGE_BREAK), 1)
        self.assertNotEqual(blocks[0]["kind"], BLOCK_PAGE_BREAK)

    def test_page_breaks_are_off_without_a_heading_column(self):
        blocks, _ = document_blocks(
            documents(), {"page_break_between_sections": True},
        )

        self.assertNotIn(BLOCK_PAGE_BREAK, kinds(blocks))

    def test_a_blank_line_in_a_cell_becomes_two_paragraphs(self):
        df = pd.DataFrame({"text": [f"{FIRST}\n\n{SECOND}"]})
        blocks, stats = document_blocks(df, {})

        self.assertEqual(texts(blocks, BLOCK_BODY), [FIRST, SECOND])
        self.assertEqual(stats["rows_written"], 1)
        self.assertEqual(stats["paragraphs"], 2)

    def test_empty_rows_are_skipped_and_counted(self):
        df = pd.DataFrame({"text": [FIRST, "", "   ", SECOND]})
        blocks, stats = document_blocks(df, {})

        self.assertEqual(texts(blocks, BLOCK_BODY), [FIRST, SECOND])
        self.assertEqual(stats["rows_written"], 2)
        self.assertEqual(stats["rows_skipped"], 2)

    def test_a_missing_value_is_treated_as_an_empty_row(self):
        df = pd.DataFrame({"text": [FIRST, None]})
        _, stats = document_blocks(df, {})

        self.assertEqual(stats["rows_skipped"], 1)

    def test_a_table_of_nothing_but_blanks_says_so(self):
        """Rather than writing a document containing nothing, which looks like
        it worked."""
        with self.assertRaises(SaveDocumentError) as caught:
            document_blocks(pd.DataFrame({"text": ["", "  "]}), {})
        self.assertIn("nothing to write", str(caught.exception))

    def test_a_blank_heading_does_not_start_a_section(self):
        df = pd.DataFrame({"source": ["", ""], "text": [FIRST, SECOND]})
        blocks, stats = document_blocks(df, {"heading_column": "source"})

        self.assertEqual(texts(blocks, BLOCK_HEADING), [])
        self.assertEqual(stats["sections"], 0)

    def test_it_reports_what_the_document_is_made_of(self):
        _, stats = document_blocks(
            documents(), {"title": "Handbook", "heading_column": "source"},
        )

        self.assertEqual(stats["rows"], 3)
        self.assertEqual(stats["rows_written"], 3)
        self.assertEqual(stats["paragraphs"], 3)
        self.assertEqual(stats["sections"], 2)
        self.assertEqual(stats["title"], "Handbook")
        self.assertEqual(stats["text_column"], "text")
        self.assertEqual(stats["heading_column"], "source")
        self.assertEqual(stats["characters"], len(FIRST) + len(SECOND) + len(THIRD))


class RenderTxtTests(SimpleTestCase):
    def rendered(self, form=None):
        blocks, _ = document_blocks(documents(), form or {})
        return render_txt(blocks).decode("utf-8")

    def test_it_writes_the_paragraphs_separated_by_blank_lines(self):
        self.assertEqual(self.rendered(), f"{FIRST}\n\n{SECOND}\n\n{THIRD}\n")

    def test_a_title_is_underlined_to_its_own_length(self):
        text = self.rendered({"title": "Handbook"})

        self.assertTrue(text.startswith("Handbook\n========\n"))

    def test_a_heading_is_underlined_with_dashes(self):
        text = self.rendered({"heading_column": "source"})

        self.assertIn("handbook.txt\n------------", text)

    def test_page_breaks_are_dropped_because_text_has_no_pages(self):
        text = self.rendered(
            {"heading_column": "source", "page_break_between_sections": True},
        )

        self.assertNotIn("\f", text)
        self.assertIn(THIRD, text)

    def test_it_is_utf8(self):
        blocks, _ = document_blocks(pd.DataFrame({"text": ["Zimbabwe — Harare"]}), {})

        self.assertIn("—", render_txt(blocks).decode("utf-8"))


class RenderPdfTests(SimpleTestCase):
    def test_it_produces_a_pdf(self):
        blocks, _ = document_blocks(documents(), {})
        content, pages = render_pdf(blocks)

        self.assertTrue(content.startswith(b"%PDF"))
        self.assertEqual(pages, 1)

    def test_a_page_break_produces_a_second_page(self):
        blocks, _ = document_blocks(
            documents(),
            {"heading_column": "source", "page_break_between_sections": True},
        )
        _, pages = render_pdf(blocks)

        self.assertEqual(pages, 2)

    def test_markup_characters_in_the_text_do_not_break_the_renderer(self):
        """ReportLab's Paragraph parses a small HTML dialect. Unescaped, this
        raises from inside the parser rather than producing a document."""
        blocks, _ = document_blocks(
            pd.DataFrame({"text": ["Marks & Spencer said if a < b then <b>stop</b>."]}),
            {},
        )
        content, _ = render_pdf(blocks)

        self.assertTrue(content.startswith(b"%PDF"))

    def test_escaped_text_still_reads_correctly_once_extracted(self):
        """The escaping has to be invisible in the output — & must come back as
        &, not &amp;."""
        original = "Marks & Spencer said if a < b then stop."
        blocks, _ = document_blocks(pd.DataFrame({"text": [original]}), {})
        content, _ = render_pdf(blocks)
        extracted = "\n".join(text for _, text in extract_pdf(io.BytesIO(content)))

        self.assertIn("Marks & Spencer", extracted)
        self.assertIn("a < b", extracted)
        self.assertNotIn("&amp;", extracted)


class RenderDocxTests(SimpleTestCase):
    def test_it_produces_a_docx(self):
        blocks, _ = document_blocks(documents(), {})
        content = render_docx(blocks)

        # A .docx is a zip; the magic bytes are what a reader checks first.
        self.assertTrue(content.startswith(b"PK"))

    def test_headings_use_real_word_styles(self):
        """Bold text would look the same and would not appear in the navigation
        pane or a generated table of contents, which is most of the reason to
        choose .docx at all."""
        from docx import Document as DocxDocument

        blocks, _ = document_blocks(
            documents(), {"title": "Handbook", "heading_column": "source"},
        )
        document = DocxDocument(io.BytesIO(render_docx(blocks)))
        styles = [paragraph.style.name for paragraph in document.paragraphs]

        self.assertIn("Title", styles)
        self.assertIn("Heading 1", styles)


class BuildDocumentTests(SimpleTestCase):
    def test_an_empty_table_says_it_is_empty(self):
        """Checked before the column is resolved: an empty frame's columns come
        back as float64 whatever they held, so resolving first would report "no
        text column" for a table whose real problem is that it is empty."""
        with self.assertRaises(SaveDocumentError) as caught:
            build_document(pd.DataFrame({"text": []}), {})
        self.assertIn("empty", str(caught.exception))

    def test_every_format_produces_bytes_and_names_its_extension(self):
        for fmt in FORMATS:
            content, stats = build_document(documents(), {"format": fmt})

            self.assertTrue(content, fmt)
            self.assertEqual(stats["format"], fmt)
            self.assertEqual(stats["extension"], EXTENSIONS[fmt])
            self.assertEqual(stats["bytes"], len(content))

    def test_only_the_pdf_reports_a_page_count(self):
        """The other two have no pages to count, and reporting 1 would be a
        number that means nothing."""
        self.assertIn("pages", build_document(documents(), {"format": "pdf"})[1])
        self.assertNotIn("pages", build_document(documents(), {"format": "txt"})[1])
        self.assertNotIn("pages", build_document(documents(), {"format": "docx"})[1])

    def test_all_three_formats_say_the_same_thing(self):
        """They share document_blocks, and this is what that is for."""
        stats = [
            build_document(documents(), {"format": fmt, "heading_column": "source"})[1]
            for fmt in FORMATS
        ]

        for key in ("rows_written", "paragraphs", "sections", "characters"):
            self.assertEqual(len({entry[key] for entry in stats}), 1, key)

    def test_an_unknown_format_is_refused_before_anything_is_rendered(self):
        with self.assertRaises(SaveDocumentError):
            build_document(documents(), {"format": "odt"})


class RoundTripTests(SimpleTestCase):
    """What this node writes, Text Loader can read. The claim the node is
    built on, checked in all three formats."""

    def loaded(self, fmt):
        content, _ = build_document(
            documents(), {"format": fmt, "title": "Handbook"},
        )
        extractor = {"txt": extract_txt, "pdf": extract_pdf, "docx": extract_docx}[fmt]
        # Text Loader's pages are (page_number, text) pairs.
        return "\n".join(text for _, text in extractor(io.BytesIO(content)))

    def test_plain_text_comes_back(self):
        text = self.loaded("txt")

        for paragraph in (FIRST, SECOND, THIRD):
            self.assertIn(paragraph, text)

    def test_the_pdf_comes_back(self):
        text = self.loaded("pdf")

        for paragraph in (FIRST, SECOND, THIRD):
            self.assertIn(paragraph, text)

    def test_the_word_document_comes_back(self):
        text = self.loaded("docx")

        for paragraph in (FIRST, SECOND, THIRD):
            self.assertIn(paragraph, text)

    def test_the_title_survives_every_format(self):
        for fmt in FORMATS:
            self.assertIn("Handbook", self.loaded(fmt), fmt)


@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class SaveDocumentNodeTestCase(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="writer", password="pass12345")
        self.category = NodeCategory.objects.create(
            name="Text AI", icon="text_format", header_class="bg-blue-grey-9",
        )
        self.source_node = Node.objects.create(
            name="Text Loader", category=self.category, html_id="text_loader",
            type="sourceAnchor", order=1,
        )
        self.save_node = Node.objects.create(
            name="Save Document", category=self.category, html_id="save_document",
            type="targetAnchor", order=9,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")
        self.parent = NodeItem.objects.create(
            workflow=self.workflow, node=self.source_node,
            original_name="Text Loader", original_id="text_loader",
            name="Text Loader", html_id="loader1", type="sourceAnchor",
        )
        self.node_item = NodeItem.objects.create(
            workflow=self.workflow, node=self.save_node,
            original_name="Save Document", original_id="save_document",
            name="Save Document", html_id="save1", type="targetAnchor",
        )
        # A real Wagtail collection created the supported (treebeard) way rather
        # than assuming a pk exists. The app hardcodes
        # DATA_DOCUMENTS_COLLECTION_ID=4 in production; the tests point the
        # constant at this one instead.
        self.collection = Collection.get_first_root_node().add_child(
            name="Test Documents",
        )
        patcher = patch(
            "node_editor.utils.text_ai.save_document.DATA_DOCUMENTS_COLLECTION_ID",
            self.collection.id,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def give_parent_data(self, df=None):
        buffer = dataframe_to_parquet_buffer(documents() if df is None else df)
        doc = Document.objects.create(
            title=self.parent.html_id,
            file=ContentFile(buffer.read(), name=f"{self.parent.html_id}.parquet"),
            collection=get_parquet_collection(),
        )
        self.parent.response_data = {"parquet_file_id": doc.id}
        self.parent.save(update_fields=["response_data"])
        return doc

    def connect(self):
        Connection.objects.create(
            workflow=self.workflow, sourceId=self.parent.html_id,
            targetId=self.node_item.html_id,
        )
        self.node_item.refresh_from_db()

    def saved_bytes(self, result):
        doc = Document.objects.get(id=result["file_id"])
        with doc.file.open("rb") as handle:
            return handle.read()


class NodeExecutionTests(SaveDocumentNodeTestCase):
    def setUp(self):
        super().setUp()
        self.give_parent_data()
        self.connect()

    def form_data(self, **extra):
        return {"node_item_id": self.node_item.id, "format": "txt", **extra}

    def test_it_writes_a_document_from_its_parents_text(self):
        result = save_document(self.form_data())

        self.assertIn(FIRST, self.saved_bytes(result).decode("utf-8"))

    def test_it_names_the_file_after_the_chosen_format(self):
        result = save_document(self.form_data(format="pdf", file_name="handbook"))

        self.assertEqual(result["file_name"], "handbook.pdf")
        self.assertTrue(self.saved_bytes(result).startswith(b"%PDF"))

    def test_a_typed_extension_is_replaced_rather_than_appended(self):
        result = save_document(self.form_data(format="pdf", file_name="handbook.docx"))

        self.assertEqual(result["file_name"], "handbook.pdf")

    def test_it_reports_its_stats_for_the_panel(self):
        result = save_document(self.form_data(heading_column="source"))
        stats = result["document_stats"]

        self.assertEqual(stats["rows_written"], 3)
        self.assertEqual(stats["sections"], 2)
        self.assertEqual(stats["file_name"], "save1")

    def test_it_reports_the_content_type_for_the_download(self):
        result = save_document(self.form_data(format="docx"))

        self.assertIn("wordprocessingml", result["content_type"])

    def apply_and_persist(self, **extra):
        """Run the node the way its callers do.

        The handler returns response_data; the view and the runner are what
        write it back. Reuse of the previous export is keyed on the file_id
        stored there, so a test that skipped this step would be exercising a
        node that never happens.
        """
        result = save_document(self.form_data(**extra))
        self.node_item.response_data = result
        self.node_item.save(update_fields=["response_data"])
        return result

    def test_running_it_again_replaces_the_same_document(self):
        """Rather than piling up copies, and so the download link the user
        already has stays good."""
        first = self.apply_and_persist(file_name="handbook")
        second = self.apply_and_persist(file_name="handbook", title="Handbook")

        self.assertEqual(first["file_id"], second["file_id"])
        self.assertIn("Handbook", self.saved_bytes(second).decode("utf-8"))

    def test_changing_the_format_still_replaces_the_same_document(self):
        first = self.apply_and_persist(format="txt", file_name="handbook")
        second = self.apply_and_persist(format="pdf", file_name="handbook")

        self.assertEqual(first["file_id"], second["file_id"])
        self.assertEqual(second["file_name"], "handbook.pdf")
        self.assertTrue(self.saved_bytes(second).startswith(b"%PDF"))

    def test_the_node_falls_back_to_its_own_id_for_a_name(self):
        result = save_document(self.form_data())

        self.assertEqual(result["file_name"], "save1.txt")

    def test_a_bad_configuration_reaches_the_user_by_name(self):
        with self.assertRaises(SaveDocumentError) as caught:
            save_document(self.form_data(format="odt"))
        self.assertIn("odt", str(caught.exception))

    def test_a_missing_text_column_reaches_the_user_by_name(self):
        with self.assertRaises(SaveDocumentError) as caught:
            save_document(self.form_data(text_column="body"))
        self.assertIn('"body"', str(caught.exception))


class NodeWiringTests(SaveDocumentNodeTestCase):
    def test_the_dispatcher_knows_every_alias(self):
        for alias in ("save_document", "saveDocument", "write_document"):
            self.assertIs(get_reader_function(alias), save_document)

    def test_connecting_a_parent_copies_its_columns_through(self):
        """So the panel can offer real column names before anything is
        written."""
        self.give_parent_data()
        self.connect()

        self.assertEqual(
            self.node_item.response_data["text_columns_available"], ["source", "text"],
        )
        self.assertEqual(self.node_item.response_data["stats"]["rows"], 3)
        self.assertIsNone(self.node_item.response_data["file_id"])

    def test_a_node_with_no_parent_says_so_rather_than_failing(self):
        with self.assertRaises(SaveDocumentError) as caught:
            save_document({"node_item_id": self.node_item.id, "format": "txt"})
        self.assertIn("Connect this node", str(caught.exception))

    def test_a_parent_that_has_not_run_says_so(self):
        self.connect()

        with self.assertRaises(SaveDocumentError) as caught:
            save_document({"node_item_id": self.node_item.id, "format": "txt"})
        self.assertIn("Run the parent node first", str(caught.exception))

    def test_an_unknown_node_item_is_named(self):
        with self.assertRaises(SaveDocumentError) as caught:
            save_document({"node_item_id": 999999, "format": "txt"})
        self.assertIn("999999", str(caught.exception))

    def test_the_runner_executes_it_against_its_parents_output(self):
        """Run Workflow, not just the panel. Nothing opts this node in — it
        writes to Documents, not to anyone's inbox or database."""
        from node_editor.run_workflow.runner import run_workflow as run

        self.give_parent_data()
        self.connect()
        self.node_item.formData = {"format": "pdf", "file_name": "handbook"}
        self.node_item.save(update_fields=["formData"])

        workflow_run = run(self.workflow.id, start_node_html_id=self.node_item.html_id)

        self.assertEqual(workflow_run.status, "success")
        self.node_item.refresh_from_db()
        self.assertEqual(self.node_item.response_data["file_name"], "handbook.pdf")
        self.assertTrue(
            self.saved_bytes(self.node_item.response_data).startswith(b"%PDF"),
        )
