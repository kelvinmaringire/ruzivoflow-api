"""
Coverage for deferring Report nodes to the end of the execution order.

A Report summarizes finished work, and chart nodes are graph leaves — so a
plain topological sort places a Report alongside the charts that hang off the
same table, not after them. Running in that order, the Report reads each
chart's figure from the PREVIOUS run and silently produces a stale document.
These pin the deferral and the property that makes it safe: a Report is a
sink, so moving it cannot starve anything downstream.
"""
from django.test import SimpleTestCase

from node_editor.run_workflow.constants import RUN_LAST_IDS
from node_editor.run_workflow.graph import execution_order, topological_order


def graph(nodes, edges):
    return {
        "nodes": [{"id": nid, "type": ntype} for nid, ntype in nodes],
        "edges": [{"source": s, "target": t} for s, t in edges],
    }


class RunLastTestCase(SimpleTestCase):
    #  Orders -> Regions -> Revenue (chart)
    #                    -> Report
    CANVAS = graph(
        [
            ("orders", "read_csv"),
            ("regions", "aggregation"),
            ("revenue", "bar_chart"),
            ("report", "report"),
        ],
        [("orders", "regions"), ("regions", "revenue"), ("regions", "report")],
    )

    def test_report_runs_after_every_chart(self):
        order = execution_order(self.CANVAS)
        self.assertEqual(order[-1], "report")
        self.assertLess(order.index("revenue"), order.index("report"))

    #: The same canvas with the Report wired up BEFORE the chart — which is
    #: what happens when someone adds the report first and charts it later.
    CANVAS_REPORT_WIRED_FIRST = graph(
        [
            ("orders", "read_csv"),
            ("regions", "aggregation"),
            ("revenue", "bar_chart"),
            ("report", "report"),
        ],
        [("orders", "regions"), ("regions", "report"), ("regions", "revenue")],
    )

    def test_a_plain_topological_sort_would_not_have_guaranteed_that(self):
        """
        Why the deferral exists. Report and the chart are siblings — both hang
        off the aggregation — so nothing in the dependency graph orders them
        against each other, and Kahn's algorithm falls back to the order the
        edges were created. Wire the report first and the plain sort runs it
        before the chart, where it would embed the chart's PREVIOUS figure.
        """
        plain = topological_order(self.CANVAS_REPORT_WIRED_FIRST)
        self.assertLess(plain.index("report"), plain.index("revenue"))

        deferred = execution_order(self.CANVAS_REPORT_WIRED_FIRST)
        self.assertGreater(deferred.index("report"), deferred.index("revenue"))

    def test_dependencies_still_run_before_the_report(self):
        order = execution_order(self.CANVAS)
        for upstream in ("orders", "regions"):
            with self.subTest(node=upstream):
                self.assertLess(order.index(upstream), order.index("report"))

    def test_every_node_is_still_scheduled_exactly_once(self):
        order = execution_order(self.CANVAS)
        self.assertEqual(sorted(order), sorted(n["id"] for n in self.CANVAS["nodes"]))

    def test_a_node_fed_by_the_report_still_runs_after_it(self):
        """
        Report is not a leaf: it emits its generated document to a delivery
        node. Deferring the report alone would strand that node ahead of it,
        so it would try to send an attachment that had not been written yet.
        """
        canvas = graph(
            [
                ("orders", "read_csv"),
                ("regions", "aggregation"),
                ("revenue", "bar_chart"),
                ("report", "report"),
                ("mail", "send_mail"),
            ],
            [
                ("orders", "regions"),
                ("regions", "report"),
                ("regions", "revenue"),
                ("report", "mail"),
            ],
        )
        order = execution_order(canvas)

        self.assertLess(order.index("revenue"), order.index("report"))
        self.assertLess(order.index("report"), order.index("mail"))
        self.assertEqual(order[-1], "mail")

    def test_a_whole_chain_below_the_report_is_deferred_together(self):
        canvas = graph(
            [
                ("src", "read_csv"),
                ("chart", "bar_chart"),
                ("report", "report"),
                ("mail", "send_mail"),
                ("archive", "save_file"),
            ],
            [
                ("src", "report"),
                ("src", "chart"),
                ("report", "mail"),
                ("mail", "archive"),
            ],
        )
        order = execution_order(canvas)

        self.assertLess(order.index("chart"), order.index("report"))
        self.assertEqual(order[-3:], ["report", "mail", "archive"])

    def test_several_reports_keep_their_relative_order(self):
        canvas = graph(
            [("a", "read_csv"), ("r1", "report"), ("r2", "report"), ("c", "bar_chart")],
            [("a", "r1"), ("a", "r2"), ("a", "c")],
        )
        order = execution_order(canvas)
        self.assertEqual(order[-2:], ["r1", "r2"])

    def test_a_graph_without_a_report_is_untouched(self):
        canvas = graph(
            [("a", "read_csv"), ("b", "filter"), ("c", "bar_chart")],
            [("a", "b"), ("b", "c")],
        )
        self.assertEqual(execution_order(canvas), topological_order(canvas))

    def test_a_partial_run_from_a_start_node_still_defers_the_report(self):
        order = execution_order(self.CANVAS, start_html_id="regions")
        self.assertEqual(order[-1], "report")
        self.assertNotIn("orders", order)

    def test_report_is_the_declared_run_last_type(self):
        self.assertIn("report", RUN_LAST_IDS)
