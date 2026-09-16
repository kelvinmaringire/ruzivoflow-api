from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase
from wagtail.images.models import Image
from wagtail.images.tests.utils import get_test_image_file

from node_editor.ai_assistant import (
    CANVAS_HEIGHT,
    CANVAS_PADDING,
    CANVAS_WIDTH,
    NODE_ESTIMATE_HEIGHT,
    NODE_ESTIMATE_WIDTH,
    _fit_positions_to_canvas,
    _parse_position_pixels,
    _position_style,
)
from node_editor.ai_assistant.assistant import materialize_graph, plan_to_spec
from node_editor.models import Node, NodeCategory, NodeItem, Workflow


class AssistantCanvasLayoutTestCase(SimpleTestCase):
    def test_parse_position_pixels_accepts_css_strings(self):
        self.assertEqual(_parse_position_pixels({"left": "120px", "top": "40px"}), (120, 40))

    def test_fit_positions_keeps_in_canvas_when_already_inside(self):
        positions = [(80, 120), (320, 120), (560, 120)]
        fitted = _fit_positions_to_canvas(positions)
        for left, top in fitted:
            self.assertGreaterEqual(left, CANVAS_PADDING)
            self.assertGreaterEqual(top, CANVAS_PADDING)
            self.assertLessEqual(left + NODE_ESTIMATE_WIDTH, CANVAS_WIDTH - CANVAS_PADDING)
            self.assertLessEqual(top + NODE_ESTIMATE_HEIGHT, CANVAS_HEIGHT - CANVAS_PADDING)

    def test_fit_positions_moves_off_canvas_batch_into_view(self):
        positions = [(5000, 5000), (5240, 5000)]
        fitted = _fit_positions_to_canvas(positions)
        for left, top in fitted:
            self.assertGreaterEqual(left, CANVAS_PADDING)
            self.assertLessEqual(left + NODE_ESTIMATE_WIDTH, CANVAS_WIDTH - CANVAS_PADDING)
            self.assertGreaterEqual(top, CANVAS_PADDING)
            self.assertLessEqual(top + NODE_ESTIMATE_HEIGHT, CANVAS_HEIGHT - CANVAS_PADDING)

    def test_fit_positions_scales_wide_layout_to_fit(self):
        positions = [(0, 0), (2000, 0), (4000, 0)]
        fitted = _fit_positions_to_canvas(positions)
        max_right = max(left + NODE_ESTIMATE_WIDTH for left, _ in fitted)
        self.assertLessEqual(max_right, CANVAS_WIDTH - CANVAS_PADDING)

    def test_position_style_uses_fitted_coordinates(self):
        style = _position_style({"left": 9000, "top": 9000}, fitted_xy=(100, 200))
        self.assertEqual(style, {"left": "100px", "top": "200px"})


class MaterializeGraphConditionRouterTestCase(TestCase):
    """
    Reported live: a router built by the AI assistant showed "n2"/"n3" (the
    Planner's own step refs) in its Yes/No dropdowns instead of the real node
    names, and failed at run time with "true_branch includes node(s) that are
    not direct downstream connections of this router: n2". The Planner's
    true_branch/false_branch always list step refs (prompt.txt rule 13), but
    materialize_graph stored them verbatim in the router's own form_data
    instead of resolving them to the html_id it generated for that ref.
    """

    def setUp(self):
        self.user = User.objects.create_user(username="wf-user", password="pass")
        icon_file = get_test_image_file(filename="icon.jpg")
        self.icon_image = Image.objects.create(title="Icon", file=icon_file)
        self.category = NodeCategory.objects.create(
            name="Data", icon="fa-file", header_class="bg-data",
        )
        for html_id, name in (
            ("read_csv", "Read CSV"),
            ("condition_router", "Condition Router"),
            ("save_file", "Save File"),
            ("rest_api", "REST API"),
        ):
            Node.objects.create(
                name=name, category=self.category, html_id=html_id,
                type="data", icon=self.icon_image, order=1,
            )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")

    def test_true_false_branch_refs_resolved_to_generated_html_ids(self):
        plan = {
            "steps": [
                {"ref": "n1", "node_html_id": "read_csv", "from": []},
                {
                    "ref": "n2",
                    "node_html_id": "condition_router",
                    "from": ["n1"],
                    "form_data": {
                        "column": "score",
                        "threshold": "0.9",
                        "true_branch": ["n3"],
                        "false_branch": ["n4"],
                    },
                },
                {"ref": "n3", "node_html_id": "save_file", "from": ["n2"]},
                {"ref": "n4", "node_html_id": "rest_api", "from": ["n2"]},
            ],
        }
        spec = plan_to_spec(plan)
        created_items, connections, rejected_edges, _incomplete, _edits = materialize_graph(
            self.workflow, spec,
        )

        self.assertEqual(rejected_edges, [])
        by_original_id = {item.original_id: item for item in created_items}
        router_item = by_original_id["condition_router"]
        save_item = by_original_id["save_file"]
        rest_item = by_original_id["rest_api"]

        self.assertEqual(router_item.formData["true_branch"], [save_item.html_id])
        self.assertEqual(router_item.formData["false_branch"], [rest_item.html_id])

        connected_targets = {
            conn.targetId for conn in connections if conn.sourceId == router_item.html_id
        }
        self.assertEqual(connected_targets, {save_item.html_id, rest_item.html_id})
