"""
Text Loader node.

The node's job is to turn a document that is not a table into one, so the tests
concentrate on the two halves of that: what comes out of each file format
(a Word table's cells must survive, a PDF's pages must stay numbered) and how
the resulting text is cut into rows. The parquet artifact is checked the same
way the other source nodes' is — it must be one document per node, replaced on
re-run, and it must hold the full text rather than the shortened preview.
"""
import io
import tempfile

import pandas as pd
from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.test import SimpleTestCase, TestCase, override_settings
from wagtail.documents.models import Document
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file

from node_editor.dispatcher import get_reader_function
from node_editor.models import Node, NodeCategory, NodeItem, Workflow
from node_editor.utils.text_ai.text_loader import (
    DEFAULT_CHUNK_SIZE,
    MAX_CHUNK_SIZE,
    MIN_CHUNK_SIZE,
    OUTPUT_COLUMNS,
    PREVIEW_EXCERPT_CHARS,
    TextLoaderError,
    chunk_text,
    count_words,
    normalize_text,
    resolve_chunk_settings,
    resolve_split_mode,
    text_loader,
)

MEDIA_ROOT = tempfile.mkdtemp()


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

def build_pdf(pages):
    """A real PDF whose pages hold the given lines of text."""
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    for lines in pages:
        y = 800
        for line in lines:
            pdf.drawString(72, y, line)
            y -= 20
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def build_docx(blocks):
    """A real .docx built from ``blocks`` in order.

    A string becomes a paragraph; a list of rows becomes a table. Order matters
    to these tests — python-docx appends in call order, so a table added after
    both paragraphs really does land last in the body.
    """
    from docx import Document as DocxDocument

    document = DocxDocument()
    for block in blocks:
        if isinstance(block, str):
            document.add_paragraph(block)
            continue
        table = document.add_table(rows=len(block), cols=len(block[0]))
        for row_index, row in enumerate(block):
            for col_index, value in enumerate(row):
                table.cell(row_index, col_index).text = value
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# Pure helpers — no database needed
# --------------------------------------------------------------------------- #

class NormalizeTextTests(SimpleTestCase):
    def test_windows_and_classic_mac_line_endings_become_newlines(self):
        self.assertEqual(normalize_text("a\r\nb\rc"), "a\nb\nc")

    def test_a_form_feed_becomes_a_line_break(self):
        """PDF extraction marks a page join with one; it must not reach the text."""
        self.assertEqual(normalize_text("page one\x0cpage two"), "page one\npage two")

    def test_a_non_breaking_space_becomes_an_ordinary_space(self):
        self.assertEqual(normalize_text("10\xa0kg"), "10 kg")

    def test_control_characters_are_dropped_but_tabs_survive(self):
        self.assertEqual(normalize_text("a\x00b\tc"), "ab\tc")


class CountWordsTests(SimpleTestCase):
    def test_words_are_counted_across_any_whitespace(self):
        self.assertEqual(count_words("one two\tthree\nfour"), 4)

    def test_empty_text_has_no_words(self):
        self.assertEqual(count_words("   \n  "), 0)


class ChunkTextTests(SimpleTestCase):
    def test_chunks_advance_by_size_minus_overlap(self):
        chunks = chunk_text("abcdefghij", size=4, overlap=1)

        self.assertEqual(chunks, ["abcd", "defg", "ghij"])

    def test_each_chunk_repeats_the_overlap_from_the_one_before(self):
        chunks = chunk_text("abcdefghij", size=5, overlap=2)

        self.assertTrue(chunks[1].startswith(chunks[0][-2:]))

    def test_no_overlap_splits_cleanly(self):
        self.assertEqual(chunk_text("abcdef", size=2, overlap=0), ["ab", "cd", "ef"])

    def test_text_shorter_than_one_chunk_is_a_single_chunk(self):
        self.assertEqual(chunk_text("abc", size=100, overlap=10), ["abc"])

    def test_empty_text_produces_nothing(self):
        self.assertEqual(chunk_text("", size=10, overlap=1), [])


class ResolveSettingsTests(SimpleTestCase):
    def test_an_unknown_split_mode_falls_back_to_document(self):
        self.assertEqual(resolve_split_mode({"split_mode": "sentences"}), "document")
        self.assertEqual(resolve_split_mode({}), "document")

    def test_split_mode_is_case_insensitive(self):
        self.assertEqual(resolve_split_mode({"split_mode": "Paragraph"}), "paragraph")

    def test_chunk_size_is_clamped_into_the_supported_range(self):
        self.assertEqual(resolve_chunk_settings({"chunk_size": 1})[0], MIN_CHUNK_SIZE)
        self.assertEqual(resolve_chunk_settings({"chunk_size": 10 ** 9})[0], MAX_CHUNK_SIZE)

    def test_a_non_numeric_chunk_size_falls_back_to_the_default(self):
        self.assertEqual(resolve_chunk_settings({"chunk_size": "lots"})[0], DEFAULT_CHUNK_SIZE)

    def test_an_overlap_at_or_above_the_size_is_clamped_below_it(self):
        """Otherwise every window would start where the last one did, forever."""
        size, overlap = resolve_chunk_settings({"chunk_size": 100, "chunk_overlap": 500})

        self.assertEqual((size, overlap), (100, 99))
        self.assertEqual(chunk_text("x" * 250, size, overlap)[-1], "x" * 100)

    def test_a_negative_overlap_becomes_zero(self):
        self.assertEqual(resolve_chunk_settings({"chunk_overlap": -5})[1], 0)


# --------------------------------------------------------------------------- #
# The node itself
# --------------------------------------------------------------------------- #

@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class TextLoaderTestCase(TestCase):
    """Scaffolding shared by the node tests."""

    def setUp(self):
        self.user = User.objects.create_user(username="reader", password="pass12345")
        self.icon = Image.objects.create(
            title="Icon", file=get_test_image_file(filename="icon.jpg"),
        )
        self.category = NodeCategory.objects.create(
            name="Text AI", icon="text_format", header_class="bg-blue-grey-9",
        )
        # Node.type is the jsPlumb anchor kind the canvas wires the node up
        # with, not a category — "sourceAnchor" is what every node with no
        # inputs and one output carries (Read CSV, Read Excel, Get API).
        # Anything else falls through the canvas's switch and the node is
        # rejected on drop with "Something is wrong with this node."
        self.node_type = Node.objects.create(
            name="Text Loader", category=self.category, html_id="text_loader",
            type="sourceAnchor", icon=self.icon, order=1,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")
        self.node_item = NodeItem.objects.create(
            workflow=self.workflow,
            node=self.node_type,
            original_name="Text Loader",
            original_id="text_loader",
            name="Text Loader",
            html_id="textloader1",
            type="sourceAnchor",
            icon=self.icon,
        )

    def upload(self, name, payload):
        return Document.objects.create(title=name, file=ContentFile(payload, name=name))

    def form_data(self, document, **extra):
        return {"file_id": document.id, "node_item_id": self.node_item.id, **extra}

    def parquet_frame(self, result):
        parquet = Document.objects.get(id=result["parquet_file_id"])
        with parquet.file.open("rb") as handle:
            return pd.read_parquet(io.BytesIO(handle.read()))


class PlainTextTests(TextLoaderTestCase):
    def setUp(self):
        super().setUp()
        self.document = self.upload(
            "notes.txt", b"First paragraph.\n\nSecond paragraph.\n\nThird paragraph.\n",
        )

    def test_the_whole_document_is_one_row_by_default(self):
        result = text_loader(self.form_data(self.document))

        self.assertEqual(result["stats"]["rows"], 1)
        self.assertEqual(result["split_mode"], "document")
        self.assertEqual(result["file_type"], "txt")

    def test_the_output_columns_are_the_documented_ones(self):
        result = text_loader(self.form_data(self.document))

        self.assertEqual(result["stats"]["column_names"], list(OUTPUT_COLUMNS))

    def test_paragraph_mode_gives_one_row_per_block(self):
        result = text_loader(self.form_data(self.document, split_mode="paragraph"))

        frame = self.parquet_frame(result)
        self.assertEqual(list(frame["text"]), [
            "First paragraph.", "Second paragraph.", "Third paragraph.",
        ])

    def test_page_mode_on_a_pageless_format_behaves_like_document_mode(self):
        result = text_loader(self.form_data(self.document, split_mode="page"))

        self.assertEqual(result["stats"]["rows"], 1)
        self.assertTrue(self.parquet_frame(result)["page"].isna().all())

    def test_chunk_mode_cuts_the_text_into_overlapping_windows(self):
        result = text_loader(self.form_data(
            self.document, split_mode="chunk", chunk_size=50, chunk_overlap=10,
        ))

        frame = self.parquet_frame(result)
        self.assertGreater(len(frame), 1)
        self.assertTrue(all(length <= 50 for length in frame["characters"]))

    def test_a_utf8_bom_is_not_read_as_text(self):
        """Windows editors write one; left in, it becomes a stray glyph in row 0."""
        document = self.upload("bom.txt", b"\xef\xbb\xbfHello")

        result = text_loader(self.form_data(document))

        self.assertEqual(self.parquet_frame(result)["text"].iloc[0], "Hello")

    def test_a_file_that_is_not_valid_utf8_still_loads(self):
        document = self.upload("latin.txt", b"caf\xe9 au lait")

        result = text_loader(self.form_data(document))

        self.assertIn("au lait", self.parquet_frame(result)["text"].iloc[0])

    def test_the_word_and_character_counts_describe_the_text(self):
        document = self.upload("short.txt", b"one two three")

        result = text_loader(self.form_data(document))

        self.assertEqual(result["text_stats"]["words"], 3)
        self.assertEqual(result["text_stats"]["characters"], len("one two three"))

    def test_blank_segments_are_dropped_by_default(self):
        """A leading blank line would otherwise open the table with an empty row."""
        document = self.upload("gaps.txt", b"\n\none\n\ntwo\n")

        result = text_loader(self.form_data(document, split_mode="paragraph"))

        self.assertEqual(list(self.parquet_frame(result)["text"]), ["one", "two"])

    def test_blank_segments_can_be_kept(self):
        document = self.upload("gaps2.txt", b"\n\none\n\ntwo\n")

        result = text_loader(self.form_data(
            document, split_mode="paragraph", drop_empty_segments=False,
        ))

        self.assertEqual(list(self.parquet_frame(result)["text"]), ["", "one", "two"])

    def test_whitespace_is_trimmed_from_each_segment(self):
        document = self.upload("padded.txt", b"   padded   ")

        result = text_loader(self.form_data(document))

        self.assertEqual(self.parquet_frame(result)["text"].iloc[0], "padded")

    def test_trimming_can_be_turned_off(self):
        document = self.upload("padded2.txt", b"   padded   ")

        result = text_loader(self.form_data(document, strip_whitespace=False))

        self.assertEqual(self.parquet_frame(result)["text"].iloc[0], "   padded   ")


class PdfTests(TextLoaderTestCase):
    def setUp(self):
        super().setUp()
        self.document = self.upload("report.pdf", build_pdf([
            ["Quarterly revenue summary"],
            ["Regional breakdown follows"],
        ]))

    def test_page_mode_gives_one_row_per_page_with_its_number(self):
        result = text_loader(self.form_data(self.document, split_mode="page"))

        frame = self.parquet_frame(result)
        self.assertEqual(list(frame["page"]), [1, 2])
        self.assertIn("Quarterly", frame["text"].iloc[0])
        self.assertIn("Regional", frame["text"].iloc[1])

    def test_document_mode_joins_the_pages_into_one_row(self):
        result = text_loader(self.form_data(self.document))

        frame = self.parquet_frame(result)
        self.assertEqual(len(frame), 1)
        self.assertIn("Quarterly", frame["text"].iloc[0])
        self.assertIn("Regional", frame["text"].iloc[0])

    def test_paragraph_mode_splits_a_page_into_its_paragraphs(self):
        """A PDF carries no blank lines of its own — the paragraph breaks are
        vertical gaps on the page, and only layout-mode extraction recovers
        them. Without it this silently returned one page-sized row per page."""
        document = self.upload("multi.pdf", build_pdf([[
            "First paragraph of the page.",
            "",
            "",
            "Second paragraph of the page.",
        ]]))

        result = text_loader(self.form_data(document, split_mode="paragraph"))

        frame = self.parquet_frame(result)
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame["text"].iloc[0], "First paragraph of the page.")
        self.assertEqual(frame["text"].iloc[1], "Second paragraph of the page.")
        self.assertEqual(list(frame["page"]), [1, 1])

    def test_the_horizontal_padding_of_layout_extraction_is_removed(self):
        """Layout mode positions each line with leading/inner spaces; left in,
        every downstream prompt carries runs of meaningless whitespace."""
        document = self.upload("indented.pdf", build_pdf([["Indented line of text."]]))

        result = text_loader(self.form_data(document))

        text = self.parquet_frame(result)["text"].iloc[0]
        self.assertNotIn("  ", text)

    def test_the_page_count_is_reported(self):
        result = text_loader(self.form_data(self.document))

        self.assertEqual(result["text_stats"]["pages"], 2)
        self.assertEqual(result["file_type"], "pdf")

    def test_a_pdf_with_no_text_layer_is_an_explicit_error(self):
        """A scan extracts to nothing; an empty table would look like a bug later."""
        blank = self.upload("scan.pdf", build_pdf([[]]))

        with self.assertRaises(TextLoaderError) as ctx:
            text_loader(self.form_data(blank))

        self.assertIn("OCR", str(ctx.exception))

    def test_a_file_that_is_not_really_a_pdf_says_so(self):
        broken = self.upload("broken.pdf", b"this is not a pdf at all")

        with self.assertRaises(TextLoaderError) as ctx:
            text_loader(self.form_data(broken))

        self.assertIn("could not be read", str(ctx.exception))


class DocxTests(TextLoaderTestCase):
    def test_paragraphs_are_read(self):
        document = self.upload("memo.docx", build_docx(
            ["Opening remarks", "Closing remarks"],
        ))

        result = text_loader(self.form_data(document, split_mode="paragraph"))

        self.assertEqual(
            list(self.parquet_frame(result)["text"]),
            ["Opening remarks", "Closing remarks"],
        )

    def test_table_cells_are_read_in_document_order(self):
        """doc.paragraphs alone would drop the table entirely."""
        document = self.upload("with_table.docx", build_docx([
            "Before the table",
            [["Region", "Revenue"], ["EU", "120"]],
            "After the table",
        ]))

        result = text_loader(self.form_data(document, split_mode="paragraph"))

        texts = list(self.parquet_frame(result)["text"])
        self.assertEqual(texts[0], "Before the table")
        self.assertIn("Region\tRevenue", texts[1])
        self.assertIn("EU\t120", texts[1])
        self.assertEqual(texts[2], "After the table")

    def test_the_file_type_is_reported_as_docx(self):
        document = self.upload("plain.docx", build_docx(["Hello"]))

        self.assertEqual(text_loader(self.form_data(document))["file_type"], "docx")

    def test_a_legacy_doc_file_is_rejected_with_advice(self):
        document = self.upload("legacy.docx", b"\xd0\xcf\x11\xe0 old binary word format")

        with self.assertRaises(TextLoaderError) as ctx:
            text_loader(self.form_data(document))

        self.assertIn(".docx", str(ctx.exception))


class RejectedInputTests(TextLoaderTestCase):
    def test_an_unsupported_extension_names_what_is_supported(self):
        document = self.upload("data.csv", b"a,b\n1,2\n")

        with self.assertRaises(TextLoaderError) as ctx:
            text_loader(self.form_data(document))

        self.assertIn(".pdf", str(ctx.exception))

    def test_a_document_with_only_whitespace_is_an_error(self):
        document = self.upload("blank.txt", b"   \n\n  \n")

        with self.assertRaises(TextLoaderError):
            text_loader(self.form_data(document))

    def test_no_file_selected_is_an_error(self):
        with self.assertRaises(TextLoaderError):
            text_loader({"node_item_id": self.node_item.id})

    def test_a_missing_document_is_an_error(self):
        with self.assertRaises(TextLoaderError):
            text_loader({"file_id": 999999, "node_item_id": self.node_item.id})

    def test_a_missing_node_item_is_an_error(self):
        document = self.upload("notes.txt", b"hello")

        with self.assertRaises(TextLoaderError):
            text_loader({"file_id": document.id, "node_item_id": 999999})


class ParquetArtifactTests(TextLoaderTestCase):
    def setUp(self):
        super().setUp()
        self.document = self.upload("notes.txt", b"alpha\n\nbeta\n")

    def test_a_parquet_document_is_written_for_downstream_nodes(self):
        result = text_loader(self.form_data(self.document))

        parquet = Document.objects.get(id=result["parquet_file_id"])
        self.assertEqual(parquet.title, self.node_item.html_id)
        self.assertEqual(parquet.collection.name, "Parquet")

    def test_re_running_the_node_reuses_its_document(self):
        first = text_loader(self.form_data(self.document))
        second = text_loader(self.form_data(self.document))

        self.assertEqual(first["parquet_file_id"], second["parquet_file_id"])
        self.assertEqual(Document.objects.filter(title=self.node_item.html_id).count(), 1)

    def test_the_parquet_holds_the_full_text_not_the_shortened_preview(self):
        long_text = ("word " * 400).strip()
        document = self.upload("long.txt", long_text.encode("utf-8"))

        result = text_loader(self.form_data(document))

        self.assertEqual(self.parquet_frame(result)["text"].iloc[0], long_text)

    def test_the_page_column_survives_the_round_trip_as_a_number(self):
        """A mixed object column would be rewritten to text, breaking a page filter."""
        document = self.upload("paged.pdf", build_pdf([["one"], ["two"]]))

        result = text_loader(self.form_data(document, split_mode="page"))

        frame = self.parquet_frame(result)
        self.assertTrue(pd.api.types.is_integer_dtype(frame["page"].dtype))

    def test_the_document_is_returned_as_readable_text(self):
        """The table preview shortens every cell, so it cannot double as a way
        to read what was actually loaded — the panel needs the prose too."""
        document = self.upload("notes2.txt", b"alpha\n\nbeta\n")

        result = text_loader(self.form_data(document))

        self.assertEqual(result["text_preview"]["text"], "alpha\n\nbeta")
        self.assertFalse(result["text_preview"]["truncated"])
        self.assertEqual(result["text_preview"]["characters"], len("alpha\n\nbeta"))

    def test_the_readable_text_is_capped(self):
        document = self.upload("huge.txt", ("y" * 9000).encode("utf-8"))

        result = text_loader(self.form_data(document))

        preview = result["text_preview"]
        self.assertEqual(len(preview["text"]), PREVIEW_EXCERPT_CHARS)
        self.assertTrue(preview["truncated"])
        self.assertEqual(preview["characters"], 9000)

    def test_the_readable_text_reads_the_same_whatever_the_split_mode(self):
        """Chunking repeats its overlap and paragraph mode drops the blank lines
        between blocks; neither is what the document says."""
        document = self.upload("modes.txt", b"alpha\n\nbeta\n\ngamma\n")

        excerpts = {
            mode: text_loader(
                self.form_data(document, split_mode=mode, chunk_size=50, chunk_overlap=25)
            )["text_preview"]["text"]
            for mode in ("document", "page", "paragraph", "chunk")
        }

        self.assertEqual(set(excerpts.values()), {"alpha\n\nbeta\n\ngamma"})

    def test_the_preview_figure_shortens_long_segments(self):
        document = self.upload("long2.txt", ("x" * 5000).encode("utf-8"))

        result = text_loader(self.form_data(document))

        cells = result["plotly_figure"]["data"][0]["cells"]["values"]
        text_column = cells[list(OUTPUT_COLUMNS).index("text")]
        self.assertLess(len(text_column[0]), 5000)


class DispatcherTests(TextLoaderTestCase):
    def test_the_node_is_registered_under_its_html_id(self):
        self.assertIs(get_reader_function("text_loader"), text_loader)

    def test_the_runner_executes_the_node_as_part_of_a_workflow(self):
        """Nothing node-specific is needed for a run — but a missing dispatcher
        entry would silently downgrade the node to 'skipped' instead of failing."""
        from node_editor.run_workflow.runner import run_workflow as run

        document = self.upload("run.txt", b"alpha\n\nbeta\n")
        self.node_item.formData = {"file_id": document.id, "split_mode": "paragraph"}
        self.node_item.save(update_fields=["formData"])

        workflow_run = run(self.workflow.id)

        self.assertEqual(workflow_run.status, "success")
        self.assertEqual([log["status"] for log in workflow_run.node_logs], ["success"])
        self.node_item.refresh_from_db()
        self.assertEqual(self.node_item.response_data["stats"]["rows"], 2)
