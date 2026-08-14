"""
Coverage for turning a workflow into a ReportModel.

Two things are being pinned here. First, describe_node: the methodology
section is only worth printing if it says what each step actually did, so
these assert against real formData shapes rather than that a string came back.
Second, the scoping and table-selection rules, which are the judgement calls
that decide whether a report is readable or is a dump of every intermediate
frame in the pipeline.
"""
import shutil
import tempfile

from django.conf import settings
from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase, override_settings
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file

from node_editor.models import Connection, Node, NodeCategory, NodeItem, Workflow
from node_editor.utils.reporting import collect


class DescribeNodeTestCase(SimpleTestCase):
    def test_source_nodes_name_where_the_data_came_from(self):
        self.assertIn("CSV", collect.describe_node("read_csv", {}, {}))
        self.assertIn(
            "https://api.example.com/orders",
            collect.describe_node("get_api", {"url": "https://api.example.com/orders"}, {}),
        )

    def test_read_sql_distinguishes_a_table_from_a_query(self):
        table = collect.describe_node(
            "read_sql", {"table": "orders", "database": "warehouse", "db_type": "postgresql"}, {}
        )
        self.assertIn('table "orders"', table)
        self.assertIn("warehouse", table)

        query = collect.describe_node(
            "read_sql",
            {"query": "SELECT 1", "database": "warehouse", "db_type": "postgresql"},
            {},
        )
        self.assertIn("query", query)

    def test_filter_spells_out_its_conditions(self):
        description = collect.describe_node(
            "filter",
            {
                "filter_pipeline": [
                    {"column": "status", "operator": "equals", "value": "shipped"},
                ]
            },
            {},
        )
        self.assertIn("status", description)
        self.assertIn("shipped", description)

    def test_aggregation_names_its_measures_and_grouping(self):
        description = collect.describe_node(
            "aggregation",
            {
                "aggregation_rules": [{"column": "revenue", "operation": "sum"}],
                "group_by": ["region"],
            },
            {},
        )
        self.assertIn("sum of revenue", description)
        self.assertIn("region", description)

    def test_aggregation_in_pivot_mode_is_described_as_a_pivot(self):
        description = collect.describe_node(
            "aggregation",
            {"pivot_mode": True, "pivot_rows": ["region"], "pivot_values": ["revenue"]},
            {},
        )
        self.assertIn("Pivoted", description)

    def test_cleaning_lists_only_the_enabled_steps(self):
        description = collect.describe_node(
            "cleaning",
            {
                "cleaning_pipeline": [
                    {"step": "duplicates", "enabled": True},
                    {"step": "outliers", "enabled": False},
                ]
            },
            {},
        )
        self.assertIn("duplicates", description)
        self.assertNotIn("outliers", description)

    def test_a_pipeline_with_nothing_enabled_says_so(self):
        """A cleaning node that cleans nothing must not read as if it did."""
        description = collect.describe_node(
            "cleaning", {"cleaning_pipeline": [{"step": "duplicates", "enabled": False}]}, {}
        )
        self.assertIn("nothing enabled", description)

    def test_joins_report_their_keys_and_kind(self):
        merge = collect.describe_node(
            "merge", {"how": "left", "join_keys": {"left": ["id"], "right": ["id"]}}, {}
        )
        self.assertIn("left", merge)
        self.assertIn("id", merge)

        fuzzy = collect.describe_node(
            "fuzzy_join", {"match_keys": {"left": ["name"]}, "matching_threshold": 90}, {}
        )
        self.assertIn("90", fuzzy)

    def test_train_names_the_task_and_target(self):
        description = collect.describe_node(
            "train", {"task_type": "classification", "target_column": "churned"}, {}
        )
        self.assertIn("classification", description)
        self.assertIn("churned", description)

    def test_charts_describe_what_they_plot(self):
        self.assertIn(
            "revenue",
            collect.describe_node("bar_chart", {"x_column": "region", "y_column": "revenue"}, {}),
        )

    def test_write_sql_reports_its_destination_and_mode(self):
        description = collect.describe_node(
            "write_sql", {"table": "orders_daily", "if_exists": "append"}, {}
        )
        self.assertIn("orders_daily", description)
        self.assertIn("append", description)

    def test_an_unmodelled_node_still_gets_a_readable_label(self):
        self.assertEqual(collect.describe_node("some_new_node", {}, {}), "Some new node")

    def test_missing_form_data_never_raises(self):
        for node_type in ("filter", "aggregation", "merge", "train", "bar_chart", "read_sql"):
            with self.subTest(node=node_type):
                self.assertTrue(collect.describe_node(node_type, None, None))


@override_settings(MEDIA_ROOT=tempfile.mkdtemp(prefix="node-tests-"))
class CollectReportModelTestCase(TestCase):
    """
    A small but realistic canvas:

        Orders (read_csv) -> Regions (aggregation) -> Revenue (bar_chart)
                                                   -> Report

    which is also the shape that motivates the scoping rule: the chart is a
    leaf, so it is never an ancestor of the Report.

    MEDIA_ROOT points at a temp directory so the Wagtail images and documents
    these fixtures create do not accumulate in the developer's media folder —
    the test database is dropped at the end of a run, but file storage is not.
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
        self.nodes = {}

    def _node(self, html_id, original_id, name, *, form_data=None, response=None, parent=None):
        node_type = Node.objects.create(
            name=name[:20], category=self.category, html_id=original_id[:20],
            type="misc", icon=self.icon, order=1,
        )
        item = NodeItem.objects.create(
            workflow=self.workflow,
            node=node_type,
            parent=parent,
            original_name=name[:20],
            original_id=original_id,
            name=name[:20],
            html_id=html_id,
            type="misc",
            icon=self.icon,
            formData=form_data or {},
            response_data=response or {},
        )
        self.nodes[html_id] = item
        return item

    def _connect(self, source, target):
        Connection.objects.create(
            workflow=self.workflow, sourceId=source.html_id, targetId=target.html_id
        )

    @staticmethod
    def _set_response(node_item, response):
        """
        Assign response_data AFTER wiring.

        Creating a Connection fires the init-from-parent signals, and a chart's
        resets plotly_figure to None (the real behaviour: connecting a chart
        clears its figure until you generate it again). Staging the figure
        before the edge exists would therefore have it silently wiped, and the
        test would be asserting against a state the app never reaches anyway.
        """
        node_item.response_data = response
        node_item.save(update_fields=["response_data"])

    def _build_canvas(self):
        orders = self._node("orders1", "read_csv", "Orders", form_data={"file_id": 1})
        regions = self._node(
            "agg1", "aggregation", "By Region",
            form_data={
                "aggregation_rules": [{"column": "revenue", "operation": "sum"}],
                "group_by": ["region"],
            },
            parent=orders,
        )
        chart = self._node(
            "chart1", "bar_chart", "Revenue",
            form_data={"x_column": "region", "y_column": "revenue"},
            parent=regions,
        )
        report = self._node("report1", "report", "Report", parent=regions)

        self._connect(orders, regions)
        self._connect(regions, chart)
        self._connect(regions, report)

        self._set_response(
            orders, {"stats": {"rows": 13, "columns": 9, "column_names": ["region"]}}
        )
        self._set_response(
            regions, {"stats": {"rows": 4, "columns": 2, "column_names": ["region", "revenue"]}}
        )
        self._set_response(
            chart,
            {
                "plotly_figure": {
                    "data": [{"type": "bar", "x": ["North"], "y": [10]}],
                    "layout": {"title": {"text": "Revenue"}},
                }
            },
        )
        return orders, regions, chart, report

    def test_model_covers_sources_steps_and_charts(self):
        _orders, _regions, _chart, report = self._build_canvas()
        model = collect.collect_report_model(self.workflow, report, {})

        self.assertEqual([s.node_name for s in model.sources], ["Orders"])
        self.assertEqual([s.node_name for s in model.steps], ["Orders", "By Region", "Revenue"])
        self.assertEqual([c.node_name for c in model.charts], ["Revenue"])
        self.assertTrue(model.has_content)

    def test_the_report_node_never_reports_on_itself(self):
        _o, _r, _c, report = self._build_canvas()
        model = collect.collect_report_model(self.workflow, report, {})
        self.assertNotIn("Report", [s.node_name for s in model.steps])

    def test_steps_follow_execution_order(self):
        _o, _r, _c, report = self._build_canvas()
        model = collect.collect_report_model(self.workflow, report, {})
        self.assertEqual([s.index for s in model.steps], [1, 2, 3])
        self.assertEqual(model.steps[0].node_name, "Orders")

    def test_upstream_scope_still_includes_the_charts_hanging_off_it(self):
        """
        The whole point of the scope rule. Charts declare no outputs, so a
        plain ancestry walk from the Report would return the readers and the
        aggregation and no chart at all.
        """
        _o, _r, _c, report = self._build_canvas()
        model = collect.collect_report_model(self.workflow, report, {"scope": "upstream"})
        self.assertEqual([c.node_name for c in model.charts], ["Revenue"])

    def test_upstream_scope_excludes_an_unrelated_branch(self):
        _o, _r, _c, report = self._build_canvas()
        other = self._node(
            "other1", "read_json", "Other Source",
            response={"stats": {"rows": 2, "columns": 1, "column_names": ["x"]}},
        )
        self._connect(other, other)  # self-edge is ignored; node stays disconnected

        workflow_scope = collect.collect_report_model(self.workflow, report, {"scope": "workflow"})
        upstream_scope = collect.collect_report_model(self.workflow, report, {"scope": "upstream"})

        self.assertIn("Other Source", [s.node_name for s in workflow_scope.steps])
        self.assertNotIn("Other Source", [s.node_name for s in upstream_scope.steps])

    def test_failed_nodes_are_surfaced_as_warnings(self):
        _o, _r, _c, report = self._build_canvas()
        broken = self._node(
            "bad1", "filter", "Broken",
            response={"pipeline_status": "error", "error": "Column not found: nope"},
        )
        self._connect(broken, report)

        model = collect.collect_report_model(self.workflow, report, {})
        self.assertTrue(any("Column not found" in w for w in model.warnings))

    def test_model_metrics_are_collected(self):
        _o, _r, _c, report = self._build_canvas()
        self._node(
            "eval1", "evaluation", "Evaluation",
            response={"metrics": {"accuracy": 0.912, "f1": 0.88, "confusion": [[1, 2]]}},
        )
        model = collect.collect_report_model(self.workflow, report, {})
        self.assertEqual(len(model.metrics), 1)
        labels = dict(model.metrics[0].items)
        self.assertEqual(labels["Accuracy"], "0.9120")
        # Nested values have no place in a two-column metric table.
        self.assertNotIn("Confusion", labels)

    def test_evaluation_publishes_each_of_its_named_figures(self):
        _o, _r, _c, report = self._build_canvas()
        self._node(
            "eval1", "evaluation", "Evaluation",
            response={
                "plotly_figures": {
                    "confusion_matrix": {"data": [{"type": "heatmap", "z": [[1]]}], "layout": {}},
                    "roc_curve": {"data": [{"type": "scatter", "x": [0], "y": [1]}], "layout": {}},
                }
            },
        )
        model = collect.collect_report_model(self.workflow, report, {})
        titles = [c.title for c in model.charts]
        self.assertTrue(any("Confusion Matrix" in t for t in titles))
        self.assertTrue(any("Roc Curve" in t for t in titles))

    def test_table_row_limit_is_clamped_to_something_printable(self):
        self.assertEqual(collect._resolve_table_max_rows({"table_max_rows": 5000}), 100)
        self.assertEqual(collect._resolve_table_max_rows({"table_max_rows": 0}), 1)
        self.assertEqual(collect._resolve_table_max_rows({"table_max_rows": "junk"}), 15)

    def test_title_falls_back_to_the_workflow_name(self):
        _o, _r, _c, report = self._build_canvas()
        model = collect.collect_report_model(self.workflow, report, {})
        self.assertEqual(model.title, "Sales pipeline Report")

        titled = collect.collect_report_model(self.workflow, report, {"title": "Q1 Review"})
        self.assertEqual(titled.title, "Q1 Review")

    def test_an_empty_workflow_produces_a_model_with_no_content(self):
        report = self._node("lonely1", "report", "Report")
        model = collect.collect_report_model(self.workflow, report, {})
        self.assertFalse(model.has_content)


class ResultTableSelectionTestCase(SimpleTestCase):
    """
    Which tables get printed. A node whose only children are charts is still a
    result — the chart consumed it for display, not for further processing —
    so its table belongs in the document.
    """

    GRAPH = {
        "nodes": [
            {"id": "a", "type": "read_csv"},
            {"id": "b", "type": "filter"},
            {"id": "c", "type": "aggregation"},
            {"id": "d", "type": "bar_chart"},
        ],
        "edges": [
            {"source": "a", "target": "b"},
            {"source": "b", "target": "c"},
            {"source": "c", "target": "d"},
        ],
    }

    def test_intermediate_nodes_are_not_results(self):
        self.assertFalse(collect._is_result_node("a", "read_csv", self.GRAPH))
        self.assertFalse(collect._is_result_node("b", "filter", self.GRAPH))

    def test_a_node_feeding_only_charts_is_a_result(self):
        self.assertTrue(collect._is_result_node("c", "aggregation", self.GRAPH))

    def test_charts_are_never_result_tables(self):
        self.assertFalse(collect._is_result_node("d", "bar_chart", self.GRAPH))
