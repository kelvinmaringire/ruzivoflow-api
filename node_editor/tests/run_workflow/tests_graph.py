"""
Workflow graph helpers.

Execution order is the contract the whole runner rests on: a node must never
run before the node feeding it. These tests pin the ordering itself, the
partial-run subgraph (Run-from-here), and the two places a malformed graph
could otherwise take the runner down — a cycle and an edge pointing at a node
that no longer exists.
"""
from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase

from node_editor.models import Connection, Node, NodeCategory, NodeItem, Workflow
from node_editor.run_workflow.graph import (
    GRAPH_DOCUMENT_SUFFIX,
    build_graph_payload,
    descendants_from,
    execution_order,
    graph_for_document,
    parse_coordinate,
    topological_order,
    workflow_graph_document_title,
)


def _graph(node_ids, edges):
    return {
        "nodes": [{"id": nid} for nid in node_ids],
        "edges": [{"source": s, "target": t} for s, t in edges],
    }


class WorkflowGraphDocumentTitleTestCase(SimpleTestCase):
    def _title(self, name):
        return workflow_graph_document_title(type("W", (), {"name": name})())

    def test_spaces_become_underscores_and_case_is_dropped(self):
        self.assertEqual(self._title("Sales Report"), f"sales_report{GRAPH_DOCUMENT_SUFFIX}")

    def test_runs_of_whitespace_collapse(self):
        self.assertEqual(self._title("  Sales   Report  "), f"sales_report{GRAPH_DOCUMENT_SUFFIX}")

    def test_punctuation_is_replaced(self):
        self.assertEqual(self._title("Q1/Q2 Final"), f"q1_q2_final{GRAPH_DOCUMENT_SUFFIX}")

    def test_adjacent_punctuation_does_not_collapse_into_one_underscore(self):
        """Each run of punctuation becomes its own underscore, so `_(` gives `__`."""
        self.assertEqual(self._title("Q1 (final)"), f"q1__final{GRAPH_DOCUMENT_SUFFIX}")

    def test_dots_and_dashes_survive(self):
        self.assertEqual(self._title("v1.2-beta"), f"v1.2-beta{GRAPH_DOCUMENT_SUFFIX}")

    def test_a_nameless_workflow_still_gets_a_usable_filename(self):
        self.assertEqual(self._title(""), f"workflow{GRAPH_DOCUMENT_SUFFIX}")
        self.assertEqual(self._title(None), f"workflow{GRAPH_DOCUMENT_SUFFIX}")
        self.assertEqual(self._title("***"), f"workflow{GRAPH_DOCUMENT_SUFFIX}")


class ParseCoordinateTestCase(SimpleTestCase):
    def test_numbers_pass_through(self):
        self.assertEqual(parse_coordinate(320), 320.0)
        self.assertEqual(parse_coordinate(-12.5), -12.5)

    def test_css_units_are_stripped(self):
        self.assertEqual(parse_coordinate("320px"), 320.0)
        self.assertEqual(parse_coordinate("1.5rem"), 1.5)
        self.assertEqual(parse_coordinate("50%"), 50.0)
        self.assertEqual(parse_coordinate("  240 px "), 240.0)

    def test_missing_and_unparseable_values_fall_back(self):
        self.assertEqual(parse_coordinate(None), 0.0)
        self.assertEqual(parse_coordinate(""), 0.0)
        self.assertEqual(parse_coordinate("auto"), 0.0)
        self.assertEqual(parse_coordinate("left", default=7.0), 7.0)


class GraphForDocumentTestCase(SimpleTestCase):
    def test_a_graph_without_meta_nodes_is_returned_untouched(self):
        graph = _graph(["read", "filter"], [("read", "filter")])
        self.assertIs(graph_for_document(graph), graph)

    def test_meta_nodes_and_their_edges_are_dropped(self):
        """save_code is a toolbar action, not a pipeline step worth snapshotting."""
        graph = {
            "nodes": [
                {"id": "read", "type": "read_csv"},
                {"id": "code1", "type": "save_code"},
                {"id": "filter", "type": "filter"},
            ],
            "edges": [
                {"source": "read", "target": "filter"},
                {"source": "read", "target": "code1"},
            ],
        }
        snapshot = graph_for_document(graph)
        self.assertEqual([n["id"] for n in snapshot["nodes"]], ["read", "filter"])
        self.assertEqual(snapshot["edges"], [{"source": "read", "target": "filter"}])

    def test_scheduler_nodes_are_dropped_too(self):
        graph = {
            "nodes": [{"id": "sch1", "type": "scheduler"}, {"id": "read", "type": "read_csv"}],
            "edges": [],
        }
        self.assertEqual([n["id"] for n in graph_for_document(graph)["nodes"]], ["read"])


class TopologicalOrderTestCase(SimpleTestCase):
    def test_a_linear_pipeline_runs_in_order(self):
        order = topological_order(_graph(
            ["read", "filter", "save"],
            [("read", "filter"), ("filter", "save")],
        ))
        self.assertEqual(order, ["read", "filter", "save"])

    def test_declaration_order_does_not_decide_execution_order(self):
        """Nodes arrive in canvas order; only the edges may decide precedence."""
        order = topological_order(_graph(
            ["save", "read", "filter"],
            [("read", "filter"), ("filter", "save")],
        ))
        self.assertLess(order.index("read"), order.index("filter"))
        self.assertLess(order.index("filter"), order.index("save"))

    def test_a_join_runs_after_both_of_its_inputs(self):
        order = topological_order(_graph(
            ["a", "b", "merge"],
            [("a", "merge"), ("b", "merge")],
        ))
        self.assertEqual(order[-1], "merge")

    def test_disconnected_nodes_are_still_included(self):
        order = topological_order(_graph(["a", "b", "lonely"], [("a", "b")]))
        self.assertCountEqual(order, ["a", "b", "lonely"])

    def test_edges_to_unknown_nodes_are_ignored(self):
        """A stale edge left by a deleted node must not drop a real node."""
        graph = {
            "nodes": [{"id": "a"}, {"id": "b"}],
            "edges": [{"source": "a", "target": "b"}, {"source": "a", "target": "deleted"}],
        }
        self.assertEqual(topological_order(graph), ["a", "b"])

    def test_a_cycle_falls_back_to_every_node_rather_than_dropping_some(self):
        """
        A cycle has no valid order. Returning the partial result would silently
        skip nodes, so the whole node list is returned instead.
        """
        order = topological_order(_graph(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")]))
        self.assertCountEqual(order, ["a", "b", "c"])

    def test_an_empty_graph_orders_nothing(self):
        self.assertEqual(topological_order({}), [])
        self.assertEqual(topological_order({"nodes": [], "edges": []}), [])


class DescendantsFromTestCase(SimpleTestCase):
    def test_the_start_node_is_included(self):
        self.assertEqual(descendants_from(_graph(["a"], []), "a"), {"a"})

    def test_every_reachable_node_is_collected(self):
        graph = _graph(
            ["a", "b", "c", "d"],
            [("a", "b"), ("b", "c"), ("a", "d")],
        )
        self.assertEqual(descendants_from(graph, "a"), {"a", "b", "c", "d"})

    def test_upstream_nodes_are_not_collected(self):
        graph = _graph(["a", "b", "c"], [("a", "b"), ("b", "c")])
        self.assertEqual(descendants_from(graph, "b"), {"b", "c"})

    def test_a_cycle_does_not_loop_forever(self):
        graph = _graph(["a", "b"], [("a", "b"), ("b", "a")])
        self.assertEqual(descendants_from(graph, "a"), {"a", "b"})

    def test_an_unknown_start_yields_only_itself(self):
        self.assertEqual(descendants_from(_graph(["a"], []), "ghost"), {"ghost"})


class ExecutionOrderTestCase(SimpleTestCase):
    def setUp(self):
        self.graph = _graph(
            ["read", "filter", "chart", "save"],
            [("read", "filter"), ("filter", "chart"), ("filter", "save")],
        )

    def test_without_a_start_node_the_whole_graph_runs(self):
        self.assertCountEqual(
            execution_order(self.graph),
            ["read", "filter", "chart", "save"],
        )

    def test_run_from_here_skips_everything_upstream(self):
        order = execution_order(self.graph, start_html_id="filter")
        self.assertNotIn("read", order)
        self.assertCountEqual(order, ["filter", "chart", "save"])

    def test_the_subgraph_keeps_topological_order(self):
        order = execution_order(self.graph, start_html_id="filter")
        self.assertEqual(order[0], "filter")

    def test_a_leaf_start_runs_only_itself(self):
        self.assertEqual(execution_order(self.graph, start_html_id="chart"), ["chart"])


class BuildGraphPayloadTestCase(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="grapher", password="pass")
        self.category = NodeCategory.objects.create(name="Data", icon="fa-table")
        self.node = Node.objects.create(
            name="Read CSV", category=self.category, html_id="read_csv",
            type="data", order=1,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="Graph WF")

    def _node_item(self, html_id, **kwargs):
        defaults = {
            "workflow": self.workflow,
            "node": self.node,
            "original_name": "Read CSV",
            "original_id": "read_csv",
            "name": html_id[:20],
            "html_id": html_id,
            "type": "data",
        }
        defaults.update(kwargs)
        return NodeItem.objects.create(**defaults)

    def test_nodes_carry_the_fields_the_runner_and_snapshot_need(self):
        item = self._node_item(
            "read1",
            style_object={"x": 120, "y": 40},
            formData={"delimiter": ","},
        )
        payload = build_graph_payload(self.workflow)

        self.assertEqual(len(payload["nodes"]), 1)
        node = payload["nodes"][0]
        self.assertEqual(node["id"], "read1")
        self.assertEqual(node["type"], "read_csv")
        self.assertEqual(node["node_id"], item.id)
        self.assertEqual(node["node_type"], "data")
        self.assertEqual(node["position"], {"x": 120.0, "y": 40.0})
        self.assertEqual(node["formData"], {"delimiter": ","})

    def test_css_left_top_is_used_when_there_is_no_x_y(self):
        self._node_item("read2", style_object={"left": "320px", "top": "80px"})
        node = build_graph_payload(self.workflow)["nodes"][0]
        self.assertEqual(node["position"], {"x": 320.0, "y": 80.0})

    def test_x_y_wins_over_left_top(self):
        self._node_item("read3", style_object={"x": 10, "y": 20, "left": "999px", "top": "999px"})
        node = build_graph_payload(self.workflow)["nodes"][0]
        self.assertEqual(node["position"], {"x": 10.0, "y": 20.0})

    def test_a_node_with_no_style_or_form_data_still_builds(self):
        self._node_item("read4", style_object=None, formData=None)
        node = build_graph_payload(self.workflow)["nodes"][0]
        self.assertEqual(node["position"], {"x": 0.0, "y": 0.0})
        self.assertEqual(node["formData"], {})

    def test_edges_come_from_connections(self):
        self._node_item("read5")
        self._node_item("filter5")
        Connection.objects.create(
            workflow=self.workflow, sourceId="read5", targetId="filter5",
        )
        payload = build_graph_payload(self.workflow)
        self.assertEqual(payload["edges"], [{"source": "read5", "target": "filter5"}])

    def test_another_workflow_graph_is_not_included(self):
        other = Workflow.objects.create(user=self.user, name="Other WF")
        self._node_item("mine")
        self._node_item("theirs", workflow=other)

        payload = build_graph_payload(self.workflow)
        self.assertEqual([n["id"] for n in payload["nodes"]], ["mine"])
