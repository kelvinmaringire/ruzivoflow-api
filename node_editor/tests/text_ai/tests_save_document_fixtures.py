"""
The Save Document test-data fixtures shipped with the frontend.

ruzivoflow-web/src/test-data/text-ai/save_document holds policy_sections.json and a set of
.form.json files, and those files publish numbers: 10 of 12 rows written, 12
paragraphs, 1518 bytes of plain text, four sections that become two once the
table is sorted, 13 segments when the result is loaded back.

Two of those are the fixtures' actual arguments and are worth protecting most.

The 4-versus-2 section count is what tells a reader that row order decides the
document's structure — if headings ever started grouping instead of following
the rows, that lesson would become nonsense while every other number stayed
right.

The 13 segments are the round trip: what this node writes, Text Loader reads.
A PDF that opens but whose text cannot be extracted would pass every other
check in the folder.

Byte counts are published only where they are stable. Plain text is a pure
function of the text; a PDF embeds a creation date and a .docx moves with the
python-docx version, so those are checked as bands rather than as equalities —
a tripwire that fires on a library upgrade teaches people to ignore tripwires.
"""
import io
import json
from pathlib import Path

import pandas as pd
from django.test import SimpleTestCase

import node_editor
from node_editor.utils.text_ai.save_document import (
    FORMATS,
    SaveDocumentError,
    build_document,
    document_blocks,
)
from node_editor.utils.text_ai.text_loader import (
    build_dataframe,
    extract_docx,
    extract_pdf,
    extract_txt,
    split_pages,
)

_API_ROOT = Path(node_editor.__file__).resolve().parent.parent
FIXTURE_DIR = (
    _API_ROOT.parent / "ruzivoflow-web" / "src" / "test-data" / "text-ai"
    / "save_document"
)

SOURCE_FILE = "policy_sections.json"
PIPELINE_FILE = "save_document_test_00_full_pipeline.json"

PLAIN = "save_document_test_01_plain_text.form.json"
PDF = "save_document_test_02_pdf.form.json"
WORD = "save_document_test_03_word.form.json"
HEADINGS = "save_document_test_04_headings.form.json"
SORTED_FIRST = "save_document_test_05_sorted_first.form.json"
PAGE_BREAKS = "save_document_test_06_page_breaks.form.json"
ROUND_TRIP = "save_document_test_07_round_trip.form.json"
WRONG_COLUMN = "save_document_test_08_wrong_column.form.json"

EXTRACTORS = {"txt": extract_txt, "pdf": extract_pdf, "docx": extract_docx}


class SaveDocumentFixtureTestCase(SimpleTestCase):
    def setUp(self):
        if not FIXTURE_DIR.exists():
            self.skipTest(
                "ruzivoflow-web checkout not present alongside ruzivoflow-api; "
                "skipping test-data fixture check."
            )

    def source_rows(self):
        with open(FIXTURE_DIR / SOURCE_FILE, encoding="utf-8") as f:
            return json.load(f)

    def source_frame(self):
        """Exactly what a Read JSON node would hand over."""
        return pd.DataFrame(self.source_rows())

    def fixture(self, name):
        with open(FIXTURE_DIR / name, encoding="utf-8") as f:
            return json.load(f)

    def form_data(self, name):
        """The fixture's settings, minus the keys that document it.

        ``upstream_sort``, ``upstream_filter`` and ``downstream_text_loader``
        all describe nodes around this one, so they are fixture metadata rather
        than fields on this form.
        """
        config = self.fixture(name)
        return {
            key: value for key, value in config.items()
            if key not in (
                "description", "expected", "node_item_id",
                "upstream_sort", "upstream_filter", "downstream_text_loader",
            )
        }

    def run_fixture(self, name, frame=None):
        frame = self.source_frame() if frame is None else frame
        return build_document(frame, self.form_data(name))

    def assertStats(self, name, stats=None):
        """Every key published under expected.document_stats, measured."""
        if stats is None:
            _, stats = self.run_fixture(name)
        published = self.fixture(name)["expected"].get("document_stats") or {}
        for key, value in published.items():
            self.assertEqual(stats[key], value, f"{name}: document_stats.{key}")
        return stats

    def assertRefused(self, name, frame=None):
        with self.assertRaises(SaveDocumentError) as caught:
            self.run_fixture(name, frame)
        self.assertEqual(str(caught.exception), self.fixture(name)["expected"]["error"])

    def sorted_frame(self):
        by = self.fixture(SORTED_FIRST)["upstream_sort"]["by"]
        return self.source_frame().sort_values(by, kind="mergesort")

    def reloaded(self, fmt, form):
        """Save it, then read it back the way fixture 07 describes."""
        content, _ = build_document(self.source_frame(), {**form, "format": fmt})
        pages = EXTRACTORS[fmt](io.BytesIO(content))
        split = self.fixture(ROUND_TRIP)["downstream_text_loader"]["split_mode"]
        return build_dataframe(
            split_pages(pages, {"split_mode": split}), f"policies.{fmt}", {},
        )


class SourceDataTests(SaveDocumentFixtureTestCase):
    def test_the_source_file_is_present_and_shaped_as_documented(self):
        df = self.source_frame()

        self.assertEqual(len(df), 12)
        self.assertEqual(
            list(df.columns), ["section_id", "document", "feature", "text"],
        )

    def test_the_section_ids_are_the_ones_the_fixtures_cite(self):
        self.assertEqual(
            [row["section_id"] for row in self.source_rows()], list(range(1, 13)),
        )

    def test_the_prose_is_the_documented_size(self):
        """1495 characters in the cells, 1491 in the document.

        The four missing ones are the blank lines inside sections 2 and 10:
        they separate paragraphs rather than being part of one, so they are
        structure in the source and nothing at all in the output.
        """
        in_cells = sum(len(row["text"].strip()) for row in self.source_rows())
        _, stats = build_document(self.source_frame(), {"format": "txt"})

        self.assertEqual(in_cells, 1495)
        self.assertEqual(stats["characters"], 1491)
        self.assertEqual(in_cells - stats["characters"], 4)

    def test_the_two_documents_are_interleaved_not_grouped(self):
        """Fixtures 04 and 05 are the whole reason this corpus is ordered the
        way it is. Sorting the source file would quietly make both pointless."""
        order = list(dict.fromkeys(row["document"] for row in self.source_rows()))
        changes = sum(
            1 for previous, current in zip(self.source_rows(), self.source_rows()[1:])
            if previous["document"] != current["document"]
        )

        self.assertEqual(order, ["Staff Handbook", "Client Terms"])
        self.assertEqual(changes, 3)

    def test_the_paragraph_rule_is_exercised_in_both_directions(self):
        rows = {row["section_id"]: row["text"] for row in self.source_rows()}

        self.assertIn("\n\n", rows[2])
        self.assertIn("\n\n", rows[10])
        self.assertIn("\n", rows[3])
        self.assertNotIn("\n\n", rows[3])

    def test_the_blank_rows_are_still_blank(self):
        rows = {row["section_id"]: row["text"] for row in self.source_rows()}

        self.assertEqual(rows[6], "")
        self.assertFalse(rows[7].strip())

    def test_the_renderer_traps_are_still_in_the_data(self):
        """Section 4 carries the markup characters and section 5 the em dash.
        A well-meaning tidy-up of the source would disarm both."""
        rows = {row["section_id"]: row["text"] for row in self.source_rows()}

        self.assertIn(">", rows[4])
        self.assertIn("&", rows[4])
        self.assertIn("—", rows[5])


class PlainTextFixtureTests(SaveDocumentFixtureTestCase):
    def test_01_the_defaults_produce_the_published_stats(self):
        self.assertStats(PLAIN)

    def test_01_the_byte_count_is_exact_and_stays_exact(self):
        """Plain text is a pure function of the text and the separators, which
        is why this one number is published as an equality."""
        first, _ = self.run_fixture(PLAIN)
        second, _ = self.run_fixture(PLAIN)

        self.assertEqual(first, second)
        self.assertEqual(
            len(first), self.fixture(PLAIN)["expected"]["document_stats"]["bytes"],
        )

    def test_01_the_two_paragraph_rows_really_produce_two_each(self):
        """10 rows written, 12 paragraphs — the fixture explains the gap, so
        the gap has to keep being where it says."""
        blocks, stats = document_blocks(self.source_frame(), {})
        bodies = [block["text"] for block in blocks if block["kind"] == "body"]

        self.assertEqual(stats["rows_written"], 10)
        self.assertEqual(len(bodies), 12)

    def test_01_the_address_stays_one_paragraph(self):
        text, _ = self.run_fixture(PLAIN)

        self.assertIn(
            "Our registered address is:\nRuzivo Technologies", text.decode("utf-8"),
        )

    def test_01_the_blank_rows_are_the_two_that_are_skipped(self):
        _, stats = self.run_fixture(PLAIN)

        self.assertEqual(stats["rows_skipped"], 2)
        self.assertEqual(stats["rows"] - stats["rows_written"], 2)


class PdfFixtureTests(SaveDocumentFixtureTestCase):
    def test_02_the_pdf_produces_the_published_stats(self):
        self.assertStats(PDF)

    def test_02_it_really_is_a_pdf_of_about_the_published_size(self):
        content, _ = self.run_fixture(PDF)

        self.assertTrue(content.startswith(b"%PDF"))
        self.assertAlmostEqual(len(content), 2554, delta=300)

    def test_02_two_runs_are_the_same_length_and_not_the_same_bytes(self):
        """Exactly what the fixture says, and the reason its byte count is
        published as an approximation."""
        first, _ = self.run_fixture(PDF)
        second, _ = self.run_fixture(PDF)

        self.assertEqual(len(first), len(second))
        self.assertNotEqual(first, second)

    def test_02_the_markup_characters_survive_the_round_trip(self):
        published = self.fixture(PDF)["expected"]["the_escaping_case"]
        content, _ = self.run_fixture(PDF)
        extracted = "\n".join(text for _, text in extract_pdf(io.BytesIO(content)))

        self.assertIn(published["text_contains"], extracted)
        self.assertNotIn("&amp;", extracted)
        self.assertNotIn("&gt;", extracted)

    def test_02_only_the_pdf_reports_pages(self):
        self.assertIn("pages", self.run_fixture(PDF)[1])
        self.assertNotIn("pages", self.run_fixture(PLAIN)[1])
        self.assertNotIn("pages", self.run_fixture(WORD)[1])


class WordFixtureTests(SaveDocumentFixtureTestCase):
    def test_03_the_word_document_produces_the_published_stats(self):
        self.assertStats(WORD)

    def test_03_it_really_is_a_docx_of_about_the_published_size(self):
        content, _ = self.run_fixture(WORD)

        self.assertTrue(content.startswith(b"PK"))
        self.assertAlmostEqual(len(content), 37471, delta=4000)

    def test_03_the_published_styles_are_the_ones_actually_used(self):
        from docx import Document as DocxDocument

        content, _ = self.run_fixture(WORD)
        document = DocxDocument(io.BytesIO(content))
        used = {paragraph.style.name for paragraph in document.paragraphs}

        for style in self.fixture(WORD)["expected"]["styles_used"]:
            self.assertIn(style, used, style)

    def test_03_the_file_name_takes_the_chosen_extension(self):
        published = self.fixture(WORD)["expected"]["file_name"]
        stem = self.fixture(WORD)["file_name"]
        _, stats = self.run_fixture(WORD)

        self.assertEqual(f"{stem}{stats['extension']}", published)


class HeadingFixtureTests(SaveDocumentFixtureTestCase):
    def test_04_the_interleaved_table_produces_the_published_four_sections(self):
        self.assertStats(HEADINGS)

    def test_04_the_headings_really_are_the_documents_repeating(self):
        blocks, _ = document_blocks(self.source_frame(), self.form_data(HEADINGS))
        headings = [block["text"] for block in blocks if block["kind"] == "heading"]

        self.assertEqual(
            headings,
            ["Staff Handbook", "Client Terms", "Staff Handbook", "Client Terms"],
        )

    def test_05_sorting_first_produces_the_published_two_sections(self):
        _, stats = self.run_fixture(SORTED_FIRST, self.sorted_frame())

        self.assertStats(SORTED_FIRST, stats)

    def test_05_the_section_order_is_the_published_one(self):
        blocks, _ = document_blocks(self.sorted_frame(), self.form_data(SORTED_FIRST))
        headings = [block["text"] for block in blocks if block["kind"] == "heading"]

        self.assertEqual(headings, self.fixture(SORTED_FIRST)["expected"]["section_order"])

    def test_05_sorting_costs_the_published_58_bytes(self):
        """Same words, two fewer headings. The fixture publishes the difference
        as its evidence that nothing but the structure changed."""
        unsorted = self.fixture(HEADINGS)["expected"]["document_stats"]["bytes"]
        sorted_bytes = self.fixture(SORTED_FIRST)["expected"]["document_stats"]["bytes"]
        measured_unsorted, _ = self.run_fixture(HEADINGS)
        measured_sorted, _ = self.run_fixture(SORTED_FIRST, self.sorted_frame())

        self.assertEqual(unsorted - sorted_bytes, 58)
        self.assertEqual(len(measured_unsorted) - len(measured_sorted), 58)

    def test_05_the_characters_are_identical_either_way(self):
        """Sorting changes the document's structure and not one word of it."""
        _, unsorted = self.run_fixture(HEADINGS)
        _, sorted_stats = self.run_fixture(SORTED_FIRST, self.sorted_frame())

        self.assertEqual(unsorted["characters"], sorted_stats["characters"])
        self.assertEqual(unsorted["paragraphs"], sorted_stats["paragraphs"])


class PageBreakFixtureTests(SaveDocumentFixtureTestCase):
    def test_06_four_sections_produce_the_published_four_pages(self):
        self.assertStats(PAGE_BREAKS)

    def test_06_sorting_first_halves_the_page_count(self):
        """The fixture's own claim about why the page count is a consequence of
        the sort rather than a setting."""
        _, stats = self.run_fixture(PAGE_BREAKS, self.sorted_frame())

        self.assertEqual(stats["pages"], 2)

    def test_06_the_same_setting_changes_nothing_in_plain_text(self):
        with_breaks, _ = build_document(
            self.source_frame(), {**self.form_data(PAGE_BREAKS), "format": "txt"},
        )
        without, _ = build_document(
            self.source_frame(),
            {
                **{
                    key: value for key, value in self.form_data(PAGE_BREAKS).items()
                    if key != "page_break_between_sections"
                },
                "format": "txt",
            },
        )

        self.assertEqual(with_breaks, without)

    def test_06_a_page_break_needs_a_heading_column(self):
        blocks, _ = document_blocks(
            self.source_frame(),
            {"title": "Company Policies", "page_break_between_sections": True},
        )

        self.assertNotIn("page_break", [block["kind"] for block in blocks])


class RoundTripFixtureTests(SaveDocumentFixtureTestCase):
    """Fixture 07 — what this node writes, Text Loader reads."""

    def setUp(self):
        super().setUp()
        self.form = self.form_data(ROUND_TRIP)
        self.published = self.fixture(ROUND_TRIP)["expected"]

    def test_07_every_format_reloads_into_the_published_segment_count(self):
        for fmt in FORMATS:
            out = self.reloaded(fmt, self.form)

            self.assertEqual(
                len(out), self.published["segments_after_reloading"][fmt], fmt,
            )

    def test_07_every_format_reloads_the_published_number_of_characters(self):
        for fmt in FORMATS:
            out = self.reloaded(fmt, self.form)

            self.assertEqual(
                int(out["characters"].sum()),
                self.published["characters_after_reloading"][fmt],
                fmt,
            )

    def test_07_the_plain_text_is_longer_by_exactly_its_underline(self):
        """The fixture explains the 17 characters. If the underline changed
        length, that explanation would be the thing that is now wrong."""
        published = self.published["characters_after_reloading"]
        title = self.form["title"]

        self.assertEqual(published["txt"] - published["pdf"], len(title) + 1)

    def test_07_the_awkward_characters_survive_every_format(self):
        for fmt in FORMATS:
            text = "\n".join(self.reloaded(fmt, self.form)["text"])

            self.assertIn("Marks & Spencer", text, fmt)
            self.assertIn("cost > budget", text, fmt)
            self.assertIn("—", text, fmt)
            self.assertIn("Samora Machel", text, fmt)


class WrongColumnFixtureTests(SaveDocumentFixtureTestCase):
    def test_08_the_wrong_column_produces_a_document_and_no_error(self):
        self.assertStats(WRONG_COLUMN)

    def test_08_the_numbers_are_what_gives_it_away(self):
        """The fixture tells the reader to compare them, so both have to keep
        being what it says."""
        _, wrong = self.run_fixture(WRONG_COLUMN)
        _, right = self.run_fixture(PLAIN)

        self.assertLess(wrong["bytes"], right["bytes"] / 5)
        self.assertEqual(wrong["rows_skipped"], 0)
        self.assertEqual(right["rows_skipped"], 2)


class RefusalFixtureTests(SaveDocumentFixtureTestCase):
    def test_09_an_unknown_format_is_refused_in_the_published_words(self):
        self.assertRefused("save_document_test_09_unknown_format.form.json")

    def test_10_a_missing_column_is_refused_in_the_published_words(self):
        self.assertRefused("save_document_test_10_missing_column.form.json")

    def test_11_a_table_of_blank_rows_is_refused_in_the_published_words(self):
        name = "save_document_test_11_nothing_to_write.form.json"
        blank = self.source_frame()
        blank = blank[blank["section_id"].isin([6, 7])]

        self.assertRefused(name, blank)

    def test_11_the_empty_table_message_it_quotes_is_the_real_one(self):
        published = self.fixture(
            "save_document_test_11_nothing_to_write.form.json",
        )["expected"]["note"]

        with self.assertRaises(SaveDocumentError) as caught:
            build_document(self.source_frame().iloc[0:0], {"format": "txt"})
        self.assertIn(str(caught.exception), published)


class FormFixtureTests(SaveDocumentFixtureTestCase):
    def test_every_form_fixture_is_valid_and_names_real_settings(self):
        forms = sorted(FIXTURE_DIR.glob("save_document_test_*.form.json"))
        self.assertTrue(forms, "no Save Document form fixtures found")

        for path in forms:
            config = self.fixture(path.name)
            self.assertIn("description", config, path.name)
            self.assertIn("node_item_id", config, path.name)
            self.assertIn("expected", config, path.name)
            # The one deliberate exception is the fixture whose point is a
            # format the node does not write.
            if "unknown_format" not in path.name:
                self.assertIn(config["format"], FORMATS, path.name)

    def test_every_fixture_either_publishes_stats_or_an_error(self):
        for path in sorted(FIXTURE_DIR.glob("save_document_test_*.form.json")):
            expected = self.fixture(path.name)["expected"]
            self.assertTrue(
                ("document_stats" in expected)
                != ("error" in expected or "segments_after_reloading" in expected),
                f"{path.name}: publishes both a result and an error, or neither",
            )

    def test_the_full_pipeline_file_lists_every_form_fixture(self):
        listed = set(self.fixture(PIPELINE_FILE)["form_files"].values())
        on_disk = {
            path.name for path in FIXTURE_DIR.glob("save_document_test_*.form.json")
        }

        self.assertEqual(listed, on_disk)

    def test_the_full_pipeline_file_points_at_the_real_source(self):
        pipeline = self.fixture(PIPELINE_FILE)

        self.assertEqual(pipeline["source_file"], SOURCE_FILE)
        self.assertTrue((FIXTURE_DIR / pipeline["source_file"]).exists())

    def test_the_fixtures_that_need_a_neighbouring_node_say_so(self):
        """Three of these are unrunnable as written — the change they measure
        happens in a node around this one, and a reader has to know that."""
        self.assertIn("upstream_sort", self.fixture(SORTED_FIRST))
        self.assertIn("downstream_text_loader", self.fixture(ROUND_TRIP))
        self.assertIn(
            "upstream_filter",
            self.fixture("save_document_test_11_nothing_to_write.form.json"),
        )
