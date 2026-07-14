from django.test import SimpleTestCase

from node_editor.utils.miscellaneous.ai_assistant import (
    CANVAS_HEIGHT,
    CANVAS_PADDING,
    CANVAS_WIDTH,
    NODE_ESTIMATE_HEIGHT,
    NODE_ESTIMATE_WIDTH,
    _fit_positions_to_canvas,
    _parse_position_pixels,
    _position_style,
)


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
