"""
Coverage for turning a saved Plotly figure into a print-ready image.

The figures under test are built with the same Plotly calls the chart nodes
make and serialized with the same ``to_json_plotly`` the nodes store, rather
than hand-written dicts — that is what catches encoding changes in Plotly
itself, which is exactly how the binary-array bug got in: since Plotly 6,
numeric arrays serialize to base64 ``bdata`` instead of a JSON list, and a
renderer that reads them as lists draws axes with no data on them and reports
success.
"""
import io
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from django.test import SimpleTestCase
from plotly.io.json import to_json_plotly

from node_editor.utils.reporting import charts, theme

REGIONS = ["North", "South", "East", "West"]
REVENUE = [1200.5, 980.0, 1540.25, 760.75]


def stored(figure) -> dict:
    """Serialize the way a chart node persists its figure into response_data."""
    return json.loads(to_json_plotly(figure))


def frame() -> pd.DataFrame:
    return pd.DataFrame({"region": REGIONS, "revenue": REVENUE})


class PlotlyArrayDecodingTestCase(SimpleTestCase):
    def test_numeric_traces_really_are_binary_encoded(self):
        """The premise of the decoder — if this ever stops holding, simplify it."""
        trace = stored(px.bar(frame(), x="region", y="revenue"))["data"][0]
        self.assertIsInstance(trace["y"], dict)
        self.assertIn("bdata", trace["y"])

    def test_decode_returns_the_original_numbers(self):
        trace = stored(px.bar(frame(), x="region", y="revenue"))["data"][0]
        self.assertEqual(charts.decode_plotly_array(trace["y"]), REVENUE)

    def test_decode_handles_a_two_dimensional_array(self):
        matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
        trace = stored(go.Figure(go.Heatmap(z=matrix)))["data"][0]
        self.assertEqual(charts.decode_plotly_array(trace["z"]), [[1.0, 2.0], [3.0, 4.0]])

    def test_decode_passes_plain_values_through(self):
        self.assertEqual(charts.decode_plotly_array([1, 2, 3]), [1, 2, 3])
        self.assertEqual(charts.decode_plotly_array("North"), "North")
        self.assertIsNone(charts.decode_plotly_array(None))

    def test_corrupt_payload_degrades_to_empty_rather_than_raising(self):
        self.assertEqual(
            charts.decode_plotly_array({"dtype": "f8", "bdata": "not base64 at all!!"}), []
        )


class RenderFigureTestCase(SimpleTestCase):
    def _assert_png(self, figure):
        png = charts.render_figure_png(stored(figure))
        self.assertIsNotNone(png, "expected a rendered chart")
        self.assertTrue(png.startswith(b"\x89PNG"), "expected PNG magic bytes")
        return png

    def test_charts_are_rendered_by_plotly_not_the_fallback(self):
        """
        The report embeds the chart the user actually built, drawn by the same
        library that drew it on the canvas — the matplotlib path is only a
        safety net for a broken Kaleido.
        """
        with patch.object(charts, "_render_with_matplotlib") as fallback:
            png = charts.render_figure_png(stored(px.bar(frame(), x="region", y="revenue")))

        self.assertTrue(png.startswith(b"\x89PNG"))
        fallback.assert_not_called()

    def test_falls_back_to_matplotlib_when_plotly_export_is_unavailable(self):
        """A broken or upgraded Kaleido must cost chart fidelity, not the report."""
        with patch.object(charts, "_render_with_plotly", return_value=None):
            png = charts.render_figure_png(stored(px.bar(frame(), x="region", y="revenue")))

        self.assertIsNotNone(png)
        self.assertTrue(png.startswith(b"\x89PNG"))

    def test_the_canvas_theme_can_be_kept_verbatim(self):
        figure = px.bar(frame(), x="region", y="revenue")
        figure.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")

        printed = charts.render_figure_png(stored(figure))
        canvas = charts.render_figure_png(stored(figure), chart_theme="canvas")

        self.assertIsNotNone(printed)
        self.assertIsNotNone(canvas)
        # Re-themed for paper vs the editor's dark styling — different pixels.
        self.assertNotEqual(printed, canvas)

    def test_a_trace_type_the_fallback_cannot_draw_still_renders(self):
        """
        Plotly draws whatever Plotly supports, so the report is no longer
        limited to the trace types the matplotlib fallback happens to know.
        """
        funnel = go.Figure(go.Funnel(y=["visits", "signups"], x=[100, 40]))
        png = charts.render_figure_png(stored(funnel))
        self.assertIsNotNone(png)
        self.assertTrue(png.startswith(b"\x89PNG"))

    def test_renders_every_chart_type_the_app_produces(self):
        df = frame()
        groups = pd.DataFrame({"g": ["a", "a", "b", "b"], "v": [1.0, 2.0, 3.0, 9.0]})
        for label, figure in (
            ("bar", px.bar(df, x="region", y="revenue")),
            ("line", px.line(df, x="region", y="revenue")),
            ("scatter", px.scatter(df, x="revenue", y="revenue")),
            ("pie", px.pie(df, names="region", values="revenue")),
            ("box", px.box(groups, x="g", y="v")),
            ("heatmap", go.Figure(go.Heatmap(x=["a", "b"], y=["c", "d"], z=np.array([[1.0, 2.0], [3.0, 4.0]])))),
            (
                "treemap",
                go.Figure(go.Treemap(labels=REGIONS, parents=[""] * 4, values=np.array(REVENUE))),
            ),
        ):
            with self.subTest(chart=label):
                self._assert_png(figure)

    @staticmethod
    def _ink_pixel_count(png: bytes) -> int:
        """
        Pixels painted in a saturated colour — i.e. actual plotted marks.

        Saturation rather than a specific colour: the series colours belong to
        the user's chart, not to the report, so this must not assume one. Axis
        text and gridlines are greys (near-zero saturation) and don't count.
        """
        from PIL import Image

        if not png:
            return 0
        image = Image.open(io.BytesIO(png)).convert("RGB")
        return sum(
            count
            for count, (r, g, b) in image.getcolors(maxcolors=1_000_000)
            if max(r, g, b) - min(r, g, b) > 40
        )

    def test_the_rendered_image_actually_contains_the_data(self):
        """
        Guards the failure mode the binary-array bug produced: a chart of bare
        axes is still a valid PNG, so "did it return bytes" proves nothing —
        and file size proves nothing either now that Plotly paints a full
        canvas whether or not there are bars on it. Look for the bars.
        """
        with_data = self._assert_png(px.bar(frame(), x="region", y="revenue"))
        empty = charts.render_figure_png(
            {"data": [{"type": "bar", "x": [], "y": []}], "layout": {}}
        )

        self.assertGreater(self._ink_pixel_count(with_data), 10_000)
        self.assertLess(self._ink_pixel_count(empty), 100)

    def test_the_chart_keeps_its_own_series_colours(self):
        """
        The report renders the user's chart, so its colours travel with it —
        re-theming is limited to the chrome that would be invisible on white.
        """
        figure = px.bar(frame(), x="region", y="revenue")
        figure.update_traces(marker_color="#cc79a7")

        from PIL import Image

        image = Image.open(io.BytesIO(self._assert_png(figure))).convert("RGB")
        painted = {colour for _count, colour in image.getcolors(maxcolors=1_000_000)}
        self.assertIn((0xCC, 0x79, 0xA7), painted)

    def test_a_figure_with_nothing_drawable_returns_none(self):
        self.assertIsNone(charts.render_figure_png({"data": [], "layout": {}}))

    def test_table_traces_are_not_drawn_as_pictures(self):
        """A go.Table preview is data — the report prints it as a real table."""
        figure = go.Figure(go.Table(header=dict(values=["a"]), cells=dict(values=[[1]])))
        self.assertFalse(charts.can_render(stored(figure)))

    def test_missing_or_empty_figures_return_none(self):
        for value in (None, {}, {"data": []}, {"data": "nonsense"}):
            with self.subTest(figure=value):
                self.assertIsNone(charts.render_figure_png(value))


class FigureAsTableTestCase(SimpleTestCase):
    def test_bar_values_come_back_with_their_axis_names(self):
        table = charts.figure_as_table(stored(px.bar(frame(), x="region", y="revenue")))
        self.assertEqual(table["columns"], ["region", "revenue"])
        self.assertEqual([row[0] for row in table["rows"]], REGIONS)

    def test_numbers_keep_a_consistent_precision(self):
        """
        Two values in one column must round the same way or a reader cannot
        compare them — 1200.5 and 760.75 previously rendered as 1,201 and 760.8.
        """
        table = charts.figure_as_table(stored(px.bar(frame(), x="region", y="revenue")))
        values = [row[1] for row in table["rows"]]
        self.assertEqual(values, ["1,200.50", "980", "1,540.25", "760.75"])

    def test_pie_values_are_labelled_as_categories(self):
        table = charts.figure_as_table(stored(px.pie(frame(), names="region", values="revenue")))
        self.assertEqual(table["columns"], ["Category", "Value"])
        self.assertEqual(len(table["rows"]), 4)

    def test_long_series_is_truncated_and_says_so(self):
        wide = pd.DataFrame({"k": [f"k{i}" for i in range(40)], "v": list(range(40))})
        table = charts.figure_as_table(stored(px.bar(wide, x="k", y="v")), max_rows=5)
        self.assertEqual(len(table["rows"]), 5)
        self.assertTrue(table["truncated"])
        self.assertEqual(table["total_rows"], 40)

    def test_returns_none_when_there_is_nothing_behind_the_figure(self):
        self.assertIsNone(charts.figure_as_table({"data": [], "layout": {}}))


class TreemapLayoutTestCase(SimpleTestCase):
    """
    Plotly draws treemaps natively, so this only covers the matplotlib
    FALLBACK, which lays tiles out by hand because matplotlib has no treemap
    primitive. Still worth pinning: tile area must be proportional to value.
    Slicing each tile's share off a shrinking rectangle instead of off what is
    left to place inverted the ordering — the smallest value got the biggest
    tile — while still producing a plausible-looking picture.
    """

    def _tiles(self, labels, values):
        figure = stored(
            go.Figure(go.Treemap(labels=labels, parents=[""] * len(labels), values=np.array(values)))
        )
        captured = []

        def record(ax, rect, label, value, color):
            captured.append((label, rect[2] * rect[3]))

        # Force the fallback: the Plotly path would otherwise render the
        # treemap itself and this hand-rolled layout would never be reached.
        with patch.object(charts, "_render_with_plotly", return_value=None), \
                patch.object(charts, "_draw_treemap_tile", side_effect=record):
            charts.render_figure_png(figure)
        return dict(captured)

    def test_tile_area_is_proportional_to_value(self):
        values = [1200.5, 980.0, 1540.25, 760.75, 1105.0]
        labels = ["North", "South", "East", "West", "Central"]
        areas = self._tiles(labels, values)

        total = sum(values)
        for label, value in zip(labels, values):
            with self.subTest(tile=label):
                self.assertAlmostEqual(areas[label], value / total, places=6)

    def test_tiles_fill_the_whole_canvas(self):
        areas = self._tiles(["a", "b", "c"], [5.0, 3.0, 2.0])
        self.assertAlmostEqual(sum(areas.values()), 1.0, places=6)
