"""
Coverage for the report node handler end to end: a real canvas, real parquet,
a real document saved to the Documents collection.

The engine's pieces are unit-tested under tests/reporting; what is pinned here
is the node's contract with the rest of the app — the execute_report guard,
the saved Document, replacing rather than duplicating on re-run, and the
ordering rule that makes a Report see finished work instead of last run's.
"""
import io
import shutil
import tempfile
import zipfile
from unittest.mock import patch

import pandas as pd
from django.conf import settings
from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.test import SimpleTestCase, TestCase, override_settings
from wagtail.documents.models import Document
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file
from wagtail.models import Collection

from node_editor.models import Connection, Node, NodeCategory, NodeItem, Workflow
from node_editor.utils.data.save_file import DATA_DOCUMENTS_COLLECTION_ID
from node_editor.utils.miscellaneous.report import (
    normalize_format,
    report,
    resolve_file_stem,
)
from node_editor.utils.parquet_io import get_parquet_collection

BAR_FIGURE = {
    "data": [{"type": "bar", "x": ["North", "South"], "y": [1200.0, 980.0]}],
    "layout": {"xaxis": {"title": {"text": "region"}}, "yaxis": {"title": {"text": "revenue"}}},
}


class ReportFormValidationTestCase(SimpleTestCase):
    def test_format_defaults_to_pdf(self):
        self.assertEqual(normalize_format(None), "pdf")
        self.assertEqual(normalize_format(""), "pdf")

    def test_word_aliases_map_to_docx(self):
        self.assertEqual(normalize_format("Word"), "docx")
        self.assertEqual(normalize_format("DOC"), "docx")

    def test_unknown_format_raises(self):
        with self.assertRaises(ValueError):
            normalize_format("pptx")

    def test_node_item_id_is_required(self):
        with self.assertRaises(ValueError):
            report({"execute_report": True})

    def test_without_execute_report_nothing_is_rendered(self):
        """
        Every panel save runs this handler. Without the flag it must not
        render (or call Gemini) — it just keeps the document already produced.
        """
        self.assertEqual(
            report({"node_item_id": 1, "format": "pdf"}),
            {"preserve_previous_output": True},
        )


class ReportFileNameTestCase(SimpleTestCase):
    class _Node:
        html_id = "report1"

    def test_file_name_wins_over_title(self):
        stem = resolve_file_stem({"file_name": "q1-review", "title": "Q1 Review"}, self._Node())
        self.assertEqual(stem, "q1-review")

    def test_title_is_used_when_no_file_name_is_set(self):
        self.assertEqual(
            resolve_file_stem({"title": "Q1 Revenue Report"}, self._Node()),
            "Q1_Revenue_Report",
        )

    def test_a_known_extension_is_not_doubled_up(self):
        self.assertEqual(resolve_file_stem({"file_name": "summary.pdf"}, self._Node()), "summary")
        self.assertEqual(resolve_file_stem({"file_name": "summary.docx"}, self._Node()), "summary")

    def test_path_traversal_cannot_survive_into_a_filename(self):
        """The stem is joined onto a storage path, so separators must not pass."""
        stem = resolve_file_stem({"file_name": "../../etc/passwd.pdf"}, self._Node())
        self.assertEqual(stem, "etcpasswd")
        for unsafe in ("/", "\\", ".."):
            with self.subTest(fragment=unsafe):
                self.assertNotIn(unsafe, stem)

    def test_a_very_long_name_is_capped(self):
        self.assertEqual(len(resolve_file_stem({"file_name": "x" * 500}, self._Node())), 80)

    def test_falls_back_to_the_node_id(self):
        self.assertEqual(resolve_file_stem({}, self._Node()), "report1")


@override_settings(MEDIA_ROOT=tempfile.mkdtemp(prefix="report-tests-"))
class ReportNodeTestCase(TestCase):
    """
    Canvas under test:

        Orders (read_csv) -> By Region (aggregation) -> Revenue (bar_chart)
                                                     -> Report

    MEDIA_ROOT is redirected to a temp directory: the test database is thrown
    away at the end of the run, but Wagtail Documents write through to the
    real filesystem, so without this every run would leave generated PDFs and
    parquet files behind in the developer's media folder.
    """

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(settings.MEDIA_ROOT, ignore_errors=True)
        super().tearDownClass()

    def setUp(self):
        self.user = User.objects.create_user(username="reporter", password="pass")
        self.icon = Image.objects.create(title="Icon", file=get_test_image_file(filename="i.jpg"))
        self.category = NodeCategory.objects.create(
            name="Miscellaneous", icon="fa", header_class="bg"
        )
        self.workflow = Workflow.objects.create(user=self.user, name="Sales pipeline")
        Collection.objects.filter(id=DATA_DOCUMENTS_COLLECTION_ID).first() or self._make_collection()

        self.orders = self._node("orders1", "read_csv", "Orders", form_data={"file_id": 1})
        self.regions = self._node(
            "agg1", "aggregation", "By Region",
            form_data={
                "aggregation_rules": [{"column": "revenue", "operation": "sum"}],
                "group_by": ["region"],
            },
            parent=self.orders,
        )
        self.chart = self._node(
            "chart1", "bar_chart", "Revenue",
            form_data={"x_column": "region", "y_column": "revenue"},
            parent=self.regions,
        )
        self.report_node = self._node("report1", "report", "Report", parent=self.regions)

        for source, target in (
            (self.orders, self.regions),
            (self.regions, self.chart),
            (self.regions, self.report_node),
        ):
            Connection.objects.create(
                workflow=self.workflow, sourceId=source.html_id, targetId=target.html_id
            )

        # response_data is assigned after wiring: creating a Connection fires
        # the init-from-parent signals, and a chart's clears plotly_figure.
        frame = pd.DataFrame({"region": ["North", "South"], "revenue": [1200.0, 980.0]})
        parquet_id = self._persist_parquet(self.regions, frame)
        self._set_response(
            self.orders, {"stats": {"rows": 13, "columns": 9, "column_names": ["region"]}}
        )
        self._set_response(
            self.regions,
            {
                "stats": {"rows": 2, "columns": 2, "column_names": ["region", "revenue"]},
                "parquet_file_id": parquet_id,
            },
        )
        self._set_response(self.chart, {"plotly_figure": BAR_FIGURE})
        self.report_node.refresh_from_db()

    def _make_collection(self):
        root = Collection.get_first_root_node()
        collection = root.add_child(name="Data documents")
        Collection.objects.filter(pk=collection.pk).update(id=DATA_DOCUMENTS_COLLECTION_ID)
        return Collection.objects.get(id=DATA_DOCUMENTS_COLLECTION_ID)

    def _node(self, html_id, original_id, name, *, form_data=None, parent=None):
        node_type = Node.objects.create(
            name=name[:20], category=self.category, html_id=original_id[:20],
            type="misc", icon=self.icon, order=1,
        )
        return NodeItem.objects.create(
            workflow=self.workflow, node=node_type, parent=parent,
            original_name=name[:20], original_id=original_id, name=name[:20],
            html_id=html_id, type="misc", icon=self.icon,
            formData=form_data or {}, response_data={},
        )

    @staticmethod
    def _set_response(node_item, response):
        node_item.response_data = response
        node_item.save(update_fields=["response_data"])

    @staticmethod
    def _persist_parquet(node_item, frame):
        buffer = io.BytesIO()
        frame.to_parquet(buffer, index=False, engine="pyarrow")
        buffer.seek(0)
        document = Document.objects.create(
            title=f"{node_item.html_id}.parquet",
            file=ContentFile(buffer.read(), name=f"{node_item.html_id}.parquet"),
            collection=get_parquet_collection(),
        )
        return document.id

    def _form_data(self, **overrides):
        form_data = {
            "node_item_id": self.report_node.id,
            "execute_report": True,
            "format": "pdf",
            "title": "Q1 Revenue Report",
            "author": "Analytics",
            "use_ai": False,
        }
        form_data.update(overrides)
        return form_data

    def test_generates_a_pdf_and_saves_it_as_a_document(self):
        result = report(self._form_data())

        document = Document.objects.get(id=result["file_id"])
        self.assertEqual(result["format"], "pdf")
        self.assertEqual(result["mime_type"], "application/pdf")
        self.assertTrue(document.file.name.endswith(".pdf"))
        with document.file.open("rb") as handle:
            self.assertTrue(handle.read(5).startswith(b"%PDF-"))

    def test_generates_a_word_document_when_asked(self):
        result = report(self._form_data(format="docx"))

        document = Document.objects.get(id=result["file_id"])
        self.assertEqual(result["format"], "docx")
        with document.file.open("rb") as handle:
            content = handle.read()
        self.assertTrue(content.startswith(b"PK\x03\x04"))
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            self.assertIn("word/document.xml", archive.namelist())

    def test_summary_counts_what_went_into_the_report(self):
        summary = report(self._form_data())["report"]

        self.assertEqual(summary["source_count"], 1)
        self.assertEqual(summary["chart_count"], 1)
        self.assertEqual(summary["step_count"], 3)
        self.assertEqual(summary["narrative_by"], "rules")

    def test_the_summary_carries_the_cover_facts_the_panel_previews(self):
        """
        The panel draws a miniature of the document's letterhead from these.
        They are echoed back from the rendered model rather than read off the
        node's form data so that editing the subtitle without regenerating
        cannot make the preview disagree with the file on disk.
        """
        summary = report(self._form_data(subtitle="Regional split", author="Ops"))["report"]

        self.assertEqual(summary["subtitle"], "Regional split")
        self.assertEqual(summary["author"], "Ops")
        self.assertTrue(summary["title"])
        self.assertTrue(summary["workflow_name"])
        self.assertTrue(summary["generated_at"])

    def test_narrative_sections_are_returned_for_the_panel(self):
        result = report(self._form_data())

        self.assertTrue(result["executive_summary"])
        self.assertTrue(result["findings"])
        self.assertTrue(result["conclusion"])

    def test_regenerating_replaces_the_same_document(self):
        """Re-running a monthly report must not litter Documents with copies."""
        first = report(self._form_data())
        self.report_node.response_data = first
        self.report_node.save(update_fields=["response_data"])

        second = report(self._form_data(title="Q2 Revenue Report"))

        self.assertEqual(first["file_id"], second["file_id"])
        self.assertEqual(
            Document.objects.filter(collection_id=DATA_DOCUMENTS_COLLECTION_ID).count(), 1
        )

    def test_switching_format_reuses_the_same_document_row(self):
        first = report(self._form_data())
        self.report_node.response_data = first
        self.report_node.save(update_fields=["response_data"])

        second = report(self._form_data(format="docx"))

        self.assertEqual(first["file_id"], second["file_id"])
        self.assertTrue(Document.objects.get(id=second["file_id"]).file.name.endswith(".docx"))

    def test_disabled_sections_are_honoured(self):
        result = report(
            self._form_data(sections={"charts": False, "findings": False})
        )
        self.assertNotIn("charts", result["report"]["sections"])
        self.assertNotIn("findings", result["report"]["sections"])
        self.assertIn("methodology", result["report"]["sections"])

    def test_upstream_scope_still_finds_the_chart(self):
        result = report(self._form_data(scope="upstream"))
        self.assertEqual(result["report"]["chart_count"], 1)

    def test_a_failed_upstream_node_is_reported_as_a_warning(self):
        broken = self._node("bad1", "filter", "Broken", parent=self.orders)
        Connection.objects.create(
            workflow=self.workflow, sourceId=self.orders.html_id, targetId=broken.html_id
        )
        self._set_response(
            broken, {"pipeline_status": "error", "error": "Column not found: nope"}
        )

        result = report(self._form_data())
        self.assertTrue(any("Column not found" in w for w in result["warnings"]))

    def test_an_empty_workflow_reports_inline_instead_of_raising(self):
        empty_workflow = Workflow.objects.create(user=self.user, name="Empty")
        lonely = NodeItem.objects.create(
            workflow=empty_workflow, node=self.report_node.node,
            original_name="Report", original_id="report", name="Report",
            html_id="lonely1", type="misc", icon=self.icon, formData={}, response_data={},
        )

        result = report({"node_item_id": lonely.id, "execute_report": True, "format": "pdf"})
        self.assertEqual(result["pipeline_status"], "error")
        self.assertIn("nothing to report on", result["message"])

    def test_gemini_usage_is_reported_for_metering(self):
        usage = {
            "prompt_tokens": 900, "completion_tokens": 120,
            "total_tokens": 1020, "model_name": "gemini-2.5-flash",
        }
        payload = {
            "executive_summary": "East leads.",
            "findings": ["East is largest"],
            "conclusion": "Focus on West.",
        }
        with patch(
            "node_editor.utils.reporting.narrative._call_gemini", return_value=(payload, usage)
        ):
            result = report(self._form_data(use_ai=True))

        self.assertEqual(result["_usage"]["total_tokens"], 1020)
        self.assertEqual(result["report"]["narrative_by"], "gemini")

    def test_an_unavailable_model_still_produces_the_document(self):
        """The report must never fail because Gemini was down."""
        with patch(
            "node_editor.utils.reporting.narrative._call_gemini",
            side_effect=RuntimeError("quota exhausted"),
        ):
            result = report(self._form_data(use_ai=True))

        self.assertIn("file_id", result)
        self.assertEqual(result["report"]["narrative_by"], "rules")
        self.assertIn("quota exhausted", result["narrative_error"])

    def test_bad_format_raises_rather_than_writing_the_wrong_file(self):
        with self.assertRaises(ValueError):
            report(self._form_data(format="pptx"))
