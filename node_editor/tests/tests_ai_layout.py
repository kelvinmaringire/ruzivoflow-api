"""Canvas positions for the nodes the assistant creates (ai_assistant/chains/layout.py). No API calls."""
from django.test import SimpleTestCase

from node_editor.ai_assistant.chains.layout import (
    COLUMN_GAP, MARGIN, MIN_DX, MIN_DY, ORIGIN, ROW_GAP, ZIGZAG, place_new_nodes,
)
from node_editor.ai_assistant.schemas import ProposedChange, WorkflowSnapshot


def create(ref, node_type="filter"):
    return {"action": "create_node", "ref": ref, "node_type": node_type}


def connect(source, target):
    return {"action": "connect_nodes", "source": source, "target": target}


def place(edits, nodes=(), edges=()):
    workflow = WorkflowSnapshot.model_validate({"nodes": list(nodes), "edges": list(edges)})
    change = ProposedChange.model_validate({"explanation": "x", "edits": edits})
    place_new_nodes(workflow, change)
    return {e.ref: (e.position.x, e.position.y) for e in change.edits if e.action == "create_node"}


def node(node_id, x, y, node_type="read_csv"):
    return {"id": node_id, "type": node_type, "name": node_id, "position": {"x": x, "y": y}}


class LayoutTests(SimpleTestCase):
    def test_a_chain_on_an_empty_canvas_zigzags_left_to_right(self):
        positions = place([
            create("new_1", "read_csv"), create("new_2"), create("new_3", "bar_chart"),
            connect("new_1", "new_2"), connect("new_2", "new_3"),
        ])
        x, y = ORIGIN.x, ORIGIN.y
        self.assertEqual(positions, {
            "new_1": (x, y), "new_2": (x + COLUMN_GAP, y + ZIGZAG), "new_3": (x + 2 * COLUMN_GAP, y),
        })

    def test_new_nodes_continue_from_the_existing_node_that_feeds_them(self):
        positions = place(
            [create("new_1"), connect("read_csv1", "new_1")],
            nodes=[node("read_csv1", 112, 174)],
        )
        self.assertEqual(positions, {"new_1": (112 + COLUMN_GAP, 174 + ZIGZAG)})

    def test_the_zigzag_continues_from_an_existing_chain(self):
        # b sits below a, so the next step goes back up.
        positions = place(
            [create("new_1"), connect("b", "new_1")],
            nodes=[node("a", 100, 100), node("b", 220, 172, "filter")],
            edges=[{"source": "a", "target": "b"}],
        )
        self.assertEqual(positions, {"new_1": (220 + COLUMN_GAP, 172 - ZIGZAG)})

    def test_a_taken_spot_moves_the_node_to_the_other_side(self):
        # read_csv1 already feeds pie_chart1 where new_1 would go.
        positions = place(
            [create("new_1"), connect("read_csv1", "new_1")],
            nodes=[node("read_csv1", 100, 200), node("pie_chart1", 100 + COLUMN_GAP, 200 + ZIGZAG, "pie_chart")],
            edges=[{"source": "read_csv1", "target": "pie_chart1"}],
        )
        self.assertEqual(positions, {"new_1": (100 + COLUMN_GAP, 200 - ZIGZAG)})

    def test_branches_fan_out_on_both_sides(self):
        positions = place(
            [create(f"new_{i}") for i in (1, 2, 3)] + [connect("a", f"new_{i}") for i in (1, 2, 3)],
            nodes=[node("a", 100, 300)],
        )
        x = 100 + COLUMN_GAP
        self.assertEqual(positions, {
            "new_1": (x, 300 + ZIGZAG), "new_2": (x, 300 - ZIGZAG), "new_3": (x, 300 + ZIGZAG + ROW_GAP),
        })

    def test_branches_never_go_above_the_margin(self):
        positions = place([
            create("new_1", "read_csv"), create("new_2"), create("new_3", "bar_chart"),
            connect("new_1", "new_2"), connect("new_1", "new_3"),
        ])
        self.assertEqual(positions["new_2"], (ORIGIN.x + COLUMN_GAP, ORIGIN.y + ZIGZAG))
        self.assertEqual(positions["new_3"], (ORIGIN.x + COLUMN_GAP, ORIGIN.y - ZIGZAG))
        self.assertTrue(all(y >= MARGIN for _, y in positions.values()))

    def test_a_node_fed_by_two_sits_between_them(self):
        positions = place(
            [create("new_1", "merge"), connect("a", "new_1"), connect("b", "new_1")],
            nodes=[node("a", 100, 300), node("b", 400, 100)],
        )
        self.assertEqual(positions, {"new_1": (400 + COLUMN_GAP, 200)})

    def test_a_new_input_that_joins_a_branch_sits_left_of_its_node(self):
        # The test data of predict: up and left of predict, away from evaluation below it.
        positions = place([
            create("new_1", "predict"), create("new_2", "read_csv"),
            connect("evaluation1", "new_1"), connect("new_2", "new_1"),
        ], nodes=[node("train1", 400, 100, "train"), node("evaluation1", 520, 172, "evaluation")],
            edges=[{"source": "train1", "target": "evaluation1"}])
        self.assertEqual(positions["new_1"], (520 + COLUMN_GAP, 172 - ZIGZAG))
        self.assertEqual(positions["new_2"], (520, 172 - 2 * ZIGZAG))

    def test_a_new_input_joining_from_the_left_edge_goes_below_the_canvas(self):
        positions = place(
            [create("new_1", "read_csv"), connect("new_1", "merge1")],
            nodes=[node("a", 20, 100), node("merge1", 40, 300, "merge")],
            edges=[{"source": "a", "target": "merge1"}],
        )
        self.assertEqual(positions, {"new_1": (20, 300 + ROW_GAP)})

    def test_two_new_inputs_of_one_merge_both_start_the_chain(self):
        positions = place([
            create("new_1", "read_csv"), create("new_2", "read_csv"), create("new_3", "merge"),
            connect("new_1", "new_3"), connect("new_2", "new_3"),
        ])
        self.assertEqual(positions["new_1"], (ORIGIN.x, ORIGIN.y))
        self.assertEqual(positions["new_2"], (ORIGIN.x, ORIGIN.y + ROW_GAP))
        self.assertEqual(positions["new_3"], (ORIGIN.x + COLUMN_GAP, ORIGIN.y + ROW_GAP / 2))

    def test_an_unconnected_new_node_goes_below_the_canvas(self):
        positions = place([create("new_1", "read_csv")], nodes=[node("a", 100, 300), node("b", 400, 100)])
        self.assertEqual(positions, {"new_1": (100, 300 + ROW_GAP)})

    def test_a_node_never_goes_left_of_what_feeds_it(self):
        positions = place([
            create("new_1", "read_csv"), create("new_2"), create("new_3"), create("new_4", "merge"),
            connect("new_1", "new_2"), connect("new_2", "new_3"), connect("new_3", "new_4"),
            connect("new_1", "new_4"),
        ])
        self.assertGreater(positions["new_4"][0], positions["new_3"][0])

    def test_order_of_edits_does_not_matter(self):
        positions = place([
            create("new_2"), create("new_1", "read_csv"), connect("new_1", "new_2"),
        ])
        self.assertEqual(positions["new_2"][0], positions["new_1"][0] + COLUMN_GAP)

    def test_no_new_node_overlaps_another(self):
        nodes = [node(f"n{i}", 100 + 40 * i, 100 + 30 * i) for i in range(5)]
        edits = [create(f"new_{i}") for i in range(1, 9)]
        edits += [connect("n2", f"new_{i}") for i in range(1, 9)]
        positions = list(place(edits, nodes=nodes).values())
        points = positions + [(n["position"]["x"], n["position"]["y"]) for n in nodes]
        for i, (x, y) in enumerate(positions):
            for j, (px, py) in enumerate(points):
                if i != j:
                    self.assertFalse(abs(x - px) < MIN_DX and abs(y - py) < MIN_DY, (x, y, px, py))

    def test_a_loop_of_new_nodes_is_still_placed(self):
        positions = place([create("new_1"), create("new_2"), connect("new_1", "new_2"), connect("new_2", "new_1")])
        self.assertEqual(set(positions), {"new_1", "new_2"})

    def test_positions_reach_the_graph_but_not_the_prompt(self):
        workflow = WorkflowSnapshot.model_validate({"nodes": [node("read_csv1", 112, 174)]})
        change = place_new_nodes(workflow, ProposedChange.model_validate({"explanation": "x", "edits": [
            create("new_1"), connect("read_csv1", "new_1"),
        ]}))
        graph = workflow.apply(change)
        self.assertEqual([(n.id, n.position.x) for n in graph.nodes], [("read_csv1", 112), ("new_1", 112 + COLUMN_GAP)])
        self.assertNotIn("position", workflow.model_dump_for_model())
