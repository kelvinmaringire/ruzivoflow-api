"""
Coverage for laying a ReportModel out as a PDF and as a Word document.

Both renderers are checked against the same models so the two formats cannot
drift: a section present in one has to be present in the other. The PDF is
verified by extracting its text (ReportLab writes text operators verbatim, so
the strings really are on the page); the DOCX by reading back the XML parts,
which is also how Word will read it.
"""
import io
import re
import zipfile
from datetime import datetime, timezone
from html import unescape

from django.test import SimpleTestCase

from node_editor.utils.reporting.collect import (
    ReportChart,
    ReportMetrics,
    ReportModel,
    ReportSource,
    ReportStep,
    ReportTable,
)
from node_editor.utils.reporting import branding, theme
from node_editor.utils.reporting.narrative import Narrative
from node_editor.utils.reporting.render_docx import render_docx
from node_editor.utils.reporting.render_pdf import render_pdf
from node_editor.utils.reporting.sections import DEFAULT_SECTIONS, resolve_sections

BAR_FIGURE = {
    "data": [{"type": "bar", "x": ["North", "South"], "y": [1200.0, 980.0]}],
    "layout": {"xaxis": {"title": {"text": "region"}}, "yaxis": {"title": {"text": "revenue"}}},
}


def sample_model(**overrides) -> ReportModel:
    model = ReportModel(
        title="Q1 Revenue Report",
        subtitle="Regional performance",
        author="Analytics Team",
        workflow_name="Sales pipeline",
        generated_at=datetime(2026, 8, 13, 9, 30, tzinfo=timezone.utc),
    )
    model.sources = [ReportSource("Orders", "read_csv", "Read Csv", "Read a CSV file", 13, 9)]
    model.steps = [ReportStep(1, "Orders", "read_csv", "Read a CSV file", 13, 9)]
    model.charts = [
        ReportChart("Revenue by region", "bar_chart", "Revenue by region", BAR_FIGURE, "Bar chart")
    ]
    model.tables = [
        ReportTable("By Region", "By Region", ["region", "revenue"], [["North", "1,200"]], 4, 2)
    ]
    model.metrics = [ReportMetrics("Evaluation", "Evaluation heading", [("Accuracy", "0.9120")])]
    model.node_count = 4
    for key, value in overrides.items():
        setattr(model, key, value)
    return model


def sample_narrative() -> Narrative:
    return Narrative(
        executive_summary="East leads revenue for the quarter.",
        findings=["East contributes the largest share", "West trails the group"],
        conclusion="Focus the next quarter on West.",
        generated_by="gemini",
    )


def pdf_text(content: bytes) -> str:
    """
    Text drawn on the page, pulled out of ReportLab's own output.

    Requires page compression to be off (see PdfRenderTestCase.setUpClass) —
    ReportLab flate-compresses page streams by default, and reading a
    compressed stream as text yields binary noise that every substring
    assertion then fails against for the wrong reason.

    Strings are joined with no separator because a wrapped table cell is
    emitted as one show-text operator per line, so a sentence that wrapped is
    only findable by its fragments either way.
    """
    chunks = re.findall(rb"\(([^)]*)\)", content)
    return "".join(chunk.decode("latin-1", errors="ignore") for chunk in chunks)


def docx_text(content: bytes) -> str:
    """
    Visible text from the document body.

    Entities are unescaped because that is what Word shows: a heading stored
    as ``Conclusion &amp; Recommendations`` reads as ``Conclusion &
    Recommendations`` on the page, and asserting against the raw XML would
    test the serializer rather than the document.
    """
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    runs = re.findall(r"<w:t[^>]*>([^<]*)</w:t>", xml)
    return " ".join(unescape(run) for run in runs)


class PdfRenderTestCase(SimpleTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Turn off ReportLab's page-stream compression for the duration of this
        # class so pdf_text() can read the drawn strings. It is a global in
        # rl_config, so it is restored again in tearDownClass.
        from reportlab import rl_config

        cls._page_compression = rl_config.pageCompression
        rl_config.pageCompression = 0

    @classmethod
    def tearDownClass(cls):
        from reportlab import rl_config

        rl_config.pageCompression = cls._page_compression
        super().tearDownClass()

    def setUp(self):
        self.content = render_pdf(sample_model(), sample_narrative())
        self.text = pdf_text(self.content)

    def test_produces_a_real_pdf(self):
        self.assertTrue(self.content.startswith(b"%PDF-"))
        self.assertGreater(len(self.content), 5000)

    def test_cover_carries_the_title_author_and_workflow(self):
        for expected in ("Q1 Revenue Report", "Analytics Team", "Sales pipeline"):
            with self.subTest(text=expected):
                self.assertIn(expected, self.text)

    def test_every_enabled_section_heading_is_present(self):
        for heading in (
            "Executive Summary", "Introduction", "Data Sources", "Methodology",
            "Analysis", "Results", "Model Performance", "Key Findings",
            "Conclusion", "Appendix",
        ):
            with self.subTest(section=heading):
                self.assertIn(heading, self.text)

    def test_narrative_prose_reaches_the_page(self):
        self.assertIn("East leads revenue", self.text)
        self.assertIn("Focus the next quarter", self.text)
        self.assertIn("largest share", self.text)

    def test_step_descriptions_and_table_data_reach_the_page(self):
        self.assertIn("Read a CSV file", self.text)
        self.assertIn("region", self.text)

    def test_result_table_states_what_was_clipped(self):
        model = sample_model()
        model.tables = [
            ReportTable(
                "Wide", "Wide", ["a"], [["1"]], total_rows=500, total_columns=40,
                truncated_rows=True, truncated_columns=True,
            )
        ]
        text = pdf_text(render_pdf(model, sample_narrative()))
        self.assertIn("500", text)
        self.assertIn("showing the first", text)

    def test_the_chart_is_embedded_as_an_image(self):
        """A drawable figure must become a picture, not a table of numbers."""
        self.assertIn(b"/Image", self.content)

    def test_an_undrawable_figure_degrades_to_its_numbers(self):
        model = sample_model()
        model.charts = [
            ReportChart(
                "Odd", "bar_chart", "Odd chart",
                {"data": [{"type": "sankey"}], "layout": {}}, "Sankey",
            )
        ]
        text = pdf_text(render_pdf(model, sample_narrative()))
        self.assertIn("Odd", text)

    def test_disabled_sections_are_omitted(self):
        sections = dict(DEFAULT_SECTIONS)
        sections.update({"charts": False, "findings": False, "appendix": False})
        text = pdf_text(render_pdf(sample_model(), sample_narrative(), sections=sections))

        self.assertNotIn("Key Findings", text)
        self.assertNotIn("Appendix", text)
        self.assertIn("Executive Summary", text)

    def test_warnings_are_printed_when_present(self):
        model = sample_model(warnings=["Filter: column not found"])
        text = pdf_text(render_pdf(model, sample_narrative()))
        self.assertIn("Warnings", text)
        self.assertIn("column not found", text)

    def test_special_characters_do_not_corrupt_the_markup(self):
        """
        Platypus parses its own mini-markup, so raw <, > and & must be escaped
        going in — and must NOT arrive on the page as visible entities. A
        filter description like `qty > 5 & price < 10` is the everyday case.
        """
        model = sample_model()
        model.steps = [ReportStep(1, "Filter", "filter", "Kept rows where qty > 5 & price < 10", 3)]
        content = render_pdf(model, sample_narrative())
        text = pdf_text(content)

        self.assertTrue(content.startswith(b"%PDF-"))
        self.assertIn("qty", text)
        for entity in ("&amp;", "&lt;", "&gt;"):
            with self.subTest(entity=entity):
                self.assertNotIn(entity, text)

    def test_an_empty_model_still_renders(self):
        bare = ReportModel(
            title="Nothing", subtitle="", author="", workflow_name="Empty",
            generated_at=datetime.now(timezone.utc),
        )
        content = render_pdf(bare, Narrative(executive_summary="No data.", conclusion="None."))
        self.assertTrue(content.startswith(b"%PDF-"))

    def test_the_appendix_says_who_wrote_the_prose(self):
        gemini = pdf_text(render_pdf(sample_model(), sample_narrative()))
        self.assertIn("Gemini", gemini)

        rules = pdf_text(
            render_pdf(sample_model(), Narrative(conclusion="x", generated_by="rules"))
        )
        self.assertIn("Ruzivoflow", rules)


class DocxRenderTestCase(SimpleTestCase):
    def setUp(self):
        self.content = render_docx(sample_model(), sample_narrative())
        self.text = docx_text(self.content)

    def test_produces_a_real_docx(self):
        self.assertTrue(self.content.startswith(b"PK\x03\x04"))
        with zipfile.ZipFile(io.BytesIO(self.content)) as archive:
            self.assertIn("word/document.xml", archive.namelist())

    def test_carries_the_same_sections_as_the_pdf(self):
        for heading in (
            "Executive Summary", "Introduction", "Data Sources", "Methodology",
            "Analysis", "Results", "Model Performance", "Key Findings",
            "Conclusion & Recommendations", "Appendix",
        ):
            with self.subTest(section=heading):
                self.assertIn(heading, self.text)

    def test_uses_real_word_heading_styles(self):
        """
        The reason a .docx exists rather than a converted PDF: Word's
        navigation pane and Insert > Table of Contents both key off these.
        """
        with zipfile.ZipFile(io.BytesIO(self.content)) as archive:
            xml = archive.read("word/document.xml").decode("utf-8")
        self.assertIn('w:val="Heading1"', xml)

    def test_the_chart_is_embedded_as_a_picture(self):
        with zipfile.ZipFile(io.BytesIO(self.content)) as archive:
            media = [n for n in archive.namelist() if n.startswith("word/media/")]
        self.assertTrue(media, "expected an embedded chart image")

    def test_document_properties_carry_the_title_and_author(self):
        with zipfile.ZipFile(io.BytesIO(self.content)) as archive:
            core = archive.read("docProps/core.xml").decode("utf-8")
        self.assertIn("Q1 Revenue Report", core)
        self.assertIn("Analytics Team", core)

    def test_narrative_and_table_content_reach_the_document(self):
        self.assertIn("East leads revenue for the quarter.", self.text)
        self.assertIn("largest share", self.text)
        self.assertIn("Read a CSV file", self.text)

    def test_disabled_sections_are_omitted(self):
        sections = dict(DEFAULT_SECTIONS)
        sections["metrics"] = False
        text = docx_text(render_docx(sample_model(), sample_narrative(), sections=sections))
        self.assertNotIn("Model Performance", text)

    def test_an_empty_model_still_renders(self):
        bare = ReportModel(
            title="Nothing", subtitle="", author="", workflow_name="Empty",
            generated_at=datetime.now(timezone.utc),
        )
        content = render_docx(bare, Narrative(executive_summary="No data."))
        self.assertTrue(content.startswith(b"PK\x03\x04"))


class LetterheadTestCase(SimpleTestCase):
    """
    The logo and contact block at the top of every generated report.

    No database here, so footer_contact() falls back to its defaults — which
    is the point: these assert the letterhead is laid out and populated, and
    the defaults mirror the site footer's own, so they are the same strings a
    reader would see either way.
    """

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from reportlab import rl_config

        cls._page_compression = rl_config.pageCompression
        rl_config.pageCompression = 0

    @classmethod
    def tearDownClass(cls):
        from reportlab import rl_config

        rl_config.pageCompression = cls._page_compression
        super().tearDownClass()

    # -- the shipped asset -------------------------------------------------

    def test_the_logo_ships_with_the_package(self):
        """
        Guards the asset itself. The web app's copy is not on the API
        container's filesystem, so a report can only draw the mark that is
        checked in beside this code.
        """
        self.assertIsNotNone(branding.logo_path())
        self.assertTrue(branding.LOGO_FILE.is_file())

    def test_the_logo_keeps_its_aspect_ratio_when_scaled(self):
        self.assertAlmostEqual(branding.logo_height_for(802), 166, places=4)

    def test_the_website_is_shown_without_its_scheme(self):
        lines = branding.contact_lines()
        self.assertIn("ruzivoflow.com", lines)
        self.assertNotIn("https://ruzivoflow.com", lines)

    def test_contact_details_come_from_the_footer_record(self):
        """The same source as the site footer and the mail signature."""
        lines = branding.contact_lines()
        for expected in ("ruzivoflow@gmail.com", "065 826 1000"):
            with self.subTest(detail=expected):
                self.assertIn(expected, lines)

    # -- PDF ---------------------------------------------------------------

    def test_the_pdf_prints_the_contact_block(self):
        text = pdf_text(render_pdf(sample_model(), sample_narrative()))
        for expected in ("ruzivoflow@gmail.com", "065 826 1000", "Beach Club"):
            with self.subTest(detail=expected):
                self.assertIn(expected, text)

    def test_the_pdf_embeds_the_logo_even_with_no_charts(self):
        """
        Charts are the report's other source of images, so they are switched
        off here — any image left on the page is the mark.
        """
        model = sample_model()
        model.charts = []
        content = render_pdf(model, sample_narrative(), sections={**DEFAULT_SECTIONS, "charts": False})
        self.assertIn(b"/Image", content)

    def test_the_pdf_letterhead_survives_the_cover_being_switched_off(self):
        """
        The letterhead is not part of the cover. A report that opens straight
        into its executive summary still has to say who produced it.
        """
        sections = {**DEFAULT_SECTIONS, "cover": False}
        text = pdf_text(render_pdf(sample_model(), sample_narrative(), sections=sections))
        self.assertIn("ruzivoflow@gmail.com", text)

    # -- DOCX --------------------------------------------------------------

    def test_the_docx_prints_the_contact_block(self):
        text = docx_text(render_docx(sample_model(), sample_narrative()))
        for expected in ("ruzivoflow@gmail.com", "065 826 1000", "Beach Club"):
            with self.subTest(detail=expected):
                self.assertIn(expected, text)

    def test_the_docx_letterhead_survives_the_cover_being_switched_off(self):
        sections = {**DEFAULT_SECTIONS, "cover": False}
        text = docx_text(render_docx(sample_model(), sample_narrative(), sections=sections))
        self.assertIn("ruzivoflow@gmail.com", text)

    def test_the_docx_repeats_the_mark_in_a_real_word_header(self):
        """
        Word's own header, not body content faking one: it is what repeats on
        every page and what survives the reader adding pages of their own.
        """
        content = render_docx(sample_model(), sample_narrative())
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            names = archive.namelist()
            headers = [n for n in names if re.fullmatch(r"word/header\d+\.xml", n)]
            self.assertTrue(headers, "expected a Word header part")
            xml = archive.read(headers[0]).decode("utf-8")

        self.assertIn("<w:drawing>", xml)
        self.assertIn("Ruzivoflow", xml)

    def test_the_docx_draws_the_brand_rule_under_the_letterhead(self):
        content = render_docx(sample_model(), sample_narrative())
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            xml = archive.read("word/document.xml").decode("utf-8")
        self.assertIn(theme.BRAND.lstrip("#").upper(), xml)


class SectionResolutionTestCase(SimpleTestCase):
    def test_everything_is_on_by_default(self):
        self.assertTrue(all(resolve_sections({}).values()))

    def test_only_the_named_sections_are_changed(self):
        sections = resolve_sections({"sections": {"appendix": False}})
        self.assertFalse(sections["appendix"])
        self.assertTrue(sections["executive_summary"])

    def test_a_section_missing_from_saved_form_data_stays_on(self):
        """
        A node saved before a section existed must not silently lose it.
        """
        sections = resolve_sections({"sections": {"cover": True}})
        self.assertTrue(sections["conclusion"])

    def test_junk_configuration_is_ignored(self):
        self.assertTrue(all(resolve_sections({"sections": "nope"}).values()))
