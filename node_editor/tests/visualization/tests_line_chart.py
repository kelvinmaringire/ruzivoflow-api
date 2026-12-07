"""
Coverage for the Line Chart node: the line-specific styling options
(mode, shape, dash, connect-gaps) and the Generate path.

Unlike the bar chart, this node deliberately keeps null Y values so Plotly can
draw a gap in the line, which makes its "nothing left to plot" rules different
from every other chart node.
"""
import pandas as pd
from django.test import SimpleTestCase

from node_editor.tests.visualization.helpers import (
    patch_input,
    title_text,
    trace_values,
    traces,
)
from node_editor.utils.visualization import line_chart as line_chart_module
from node_editor.utils.visualization.line_chart import (
    _resolve_connect_gaps,
    _resolve_line_dash,
    _resolve_line_shape,
    _resolve_mode,
    line_chart,
)

READINGS = pd.DataFrame({
    "day": [1, 2, 3],
    "temperature": [10.0, 12.5, 9.0],
    "humidity": [40.0, 45.0, 50.0],
})


def run_line_chart(payload, *, df=READINGS, err=None):
    with patch_input(line_chart_module, df, err):
        return line_chart(payload)


def form_data(**overrides):
    payload = {"node_item_id": 1, "x_column": "day", "y_column": "temperature"}
    payload.update(overrides)
    return payload


class ResolveModeTests(SimpleTestCase):
    def test_the_offered_modes_are_kept(self):
        for mode in ("lines", "markers", "lines+markers"):
            self.assertEqual(_resolve_mode({"mode": mode}), mode)

    def test_the_saved_and_camel_case_keys_are_accepted(self):
        self.assertEqual(_resolve_mode({"line_mode": "markers"}), "markers")
        self.assertEqual(_resolve_mode({"lineMode": "markers"}), "markers")

    def test_an_unknown_mode_falls_back_to_lines(self):
        self.assertEqual(_resolve_mode({"mode": "bars"}), "lines")

    def test_a_non_string_mode_falls_back(self):
        self.assertEqual(_resolve_mode({"mode": 3}), "lines")

    def test_nothing_saved_draws_lines(self):
        self.assertEqual(_resolve_mode({}), "lines")


class ResolveLineShapeTests(SimpleTestCase):
    def test_every_offered_shape_is_kept(self):
        for shape in ("linear", "spline", "vhv", "hvh", "vh", "hv"):
            self.assertEqual(_resolve_line_shape({"line_shape": shape}), shape)

    def test_the_camel_case_key_is_accepted(self):
        self.assertEqual(_resolve_line_shape({"lineShape": "spline"}), "spline")

    def test_an_unknown_shape_falls_back_to_linear(self):
        self.assertEqual(_resolve_line_shape({"line_shape": "wiggle"}), "linear")
        self.assertEqual(_resolve_line_shape({"line_shape": None}), "linear")
        self.assertEqual(_resolve_line_shape({}), "linear")


class ResolveLineDashTests(SimpleTestCase):
    def test_every_offered_dash_is_kept(self):
        for dash in ("solid", "dash", "dot", "dashdot"):
            self.assertEqual(_resolve_line_dash({"line_dash": dash}), dash)

    def test_the_camel_case_key_is_accepted(self):
        self.assertEqual(_resolve_line_dash({"lineDash": "dot"}), "dot")

    def test_an_unknown_dash_falls_back_to_solid(self):
        self.assertEqual(_resolve_line_dash({"line_dash": "morse"}), "solid")
        self.assertEqual(_resolve_line_dash({}), "solid")


class ResolveConnectGapsTests(SimpleTestCase):
    def test_a_real_boolean_is_used_as_is(self):
        self.assertTrue(_resolve_connect_gaps({"connect_gaps": True}))
        self.assertFalse(_resolve_connect_gaps({"connect_gaps": False}))

    def test_the_flags_a_form_can_send_as_text(self):
        for raw in ("1", "true", "TRUE", "yes", "on", " on "):
            self.assertTrue(_resolve_connect_gaps({"connect_gaps": raw}), raw)
        for raw in ("0", "false", "no", "off", ""):
            self.assertFalse(_resolve_connect_gaps({"connect_gaps": raw}), raw)

    def test_the_camel_case_key_is_accepted(self):
        self.assertTrue(_resolve_connect_gaps({"connectGaps": True}))

    def test_gaps_are_left_open_by_default(self):
        """Joining across a gap would imply data the upstream node did not have."""
        self.assertFalse(_resolve_connect_gaps({}))


class ColumnValidationTests(SimpleTestCase):
    def test_no_columns_chosen_asks_for_both(self):
        result = run_line_chart({"node_item_id": 1})

        self.assertEqual(result["message"], "x_column and y_column are required.")
        self.assertIsNone(result["plotly_figure"])

    def test_a_blank_column_counts_as_not_chosen(self):
        self.assertEqual(
            run_line_chart(form_data(y_column="  "))["message"],
            "x_column and y_column are required.",
        )

    def test_the_same_column_twice_is_refused(self):
        self.assertEqual(
            run_line_chart(form_data(y_column="day"))["message"],
            "X and Y columns must be different.",
        )

    def test_the_camel_case_column_keys_are_accepted(self):
        result = run_line_chart({"node_item_id": 1, "xColumn": "day", "yColumn": "temperature"})

        self.assertEqual(result["x_column"], "day")

    def test_a_column_missing_from_the_data_is_named(self):
        self.assertEqual(
            run_line_chart(form_data(y_column="pressure"))["message"],
            'Column not found in data: "pressure"',
        )

    def test_a_missing_node_id_is_a_hard_error(self):
        with self.assertRaisesRegex(ValueError, "node_item_id is required"):
            run_line_chart({"x_column": "day", "y_column": "temperature"})


class EmptyDataTests(SimpleTestCase):
    def test_null_x_values_leave_nothing_to_plot(self):
        df = pd.DataFrame({"day": [None, None], "temperature": [1.0, 2.0]})

        self.assertEqual(
            run_line_chart(form_data(), df=df)["message"],
            "No rows remain after removing null values in the X column.",
        )

    def test_a_y_column_that_is_entirely_null_is_reported_separately(self):
        df = pd.DataFrame({"day": [1, 2], "temperature": [None, None]})

        self.assertEqual(
            run_line_chart(form_data(), df=df)["message"],
            "No non-null Y values remain for the selected column.",
        )

    def test_some_null_y_values_are_kept_so_the_line_can_show_a_gap(self):
        """Dropping them would silently join across the gap."""
        df = pd.DataFrame({"day": [1, 2, 3], "temperature": [1.0, None, 3.0]})

        result = run_line_chart(form_data(), df=df)

        self.assertIsNotNone(result["plotly_figure"])
        self.assertEqual(len(trace_values(traces(result)[0], "x")), 3)


class FigureTests(SimpleTestCase):
    def test_a_scatter_trace_is_produced(self):
        """Plotly Express draws lines with the scatter trace type."""
        result = run_line_chart(form_data())

        self.assertEqual(len(traces(result)), 1)
        self.assertEqual(traces(result)[0]["type"], "scatter")

    def test_the_points_are_sorted_by_x_so_the_line_never_doubles_back(self):
        df = pd.DataFrame({"day": [3, 1, 2], "temperature": [9.0, 10.0, 12.5]})

        result = run_line_chart(form_data(), df=df)

        self.assertEqual(trace_values(traces(result)[0], "x"), [1, 2, 3])
        self.assertEqual(trace_values(traces(result)[0], "y"), [10.0, 12.5, 9.0])

    def test_the_chosen_mode_reaches_the_trace(self):
        result = run_line_chart(form_data(mode="lines+markers"))

        self.assertEqual(traces(result)[0]["mode"], "lines+markers")

    def test_the_chosen_dash_and_shape_reach_the_trace(self):
        result = run_line_chart(form_data(line_dash="dot", line_shape="spline"))

        trace = traces(result)[0]
        self.assertEqual(trace["line"]["dash"], "dot")
        self.assertEqual(trace["line"]["shape"], "spline")

    def test_the_connect_gaps_choice_reaches_the_trace(self):
        self.assertTrue(traces(run_line_chart(form_data(connect_gaps=True)))[0]["connectgaps"])
        self.assertFalse(traces(run_line_chart(form_data()))[0]["connectgaps"])

    def test_the_title_names_both_columns(self):
        self.assertEqual(title_text(run_line_chart(form_data())), "temperature × day")

    def test_the_backgrounds_are_transparent(self):
        layout = run_line_chart(form_data())["plotly_figure"]["layout"]

        self.assertEqual(layout["paper_bgcolor"], "rgba(0,0,0,0)")
        self.assertEqual(layout["plot_bgcolor"], "rgba(0,0,0,0)")


class ResultTests(SimpleTestCase):
    def test_the_result_describes_every_styling_choice(self):
        result = run_line_chart(form_data(
            theme="plotly", mode="markers", line_shape="hv", line_dash="dash", connect_gaps=True,
        ))

        self.assertEqual(result["theme"], "plotly")
        self.assertEqual(result["mode"], "markers")
        self.assertEqual(result["line_shape"], "hv")
        self.assertEqual(result["line_dash"], "dash")
        self.assertTrue(result["connect_gaps"])

    def test_the_figure_is_mirrored_under_both_keys(self):
        result = run_line_chart(form_data())

        self.assertEqual(result["figure"], result["plotly_figure"])

    def test_a_loader_error_reaches_the_panel(self):
        result = run_line_chart(form_data(), df=None, err={"message": "No parent data."})

        self.assertEqual(result["message"], "No parent data.")
        self.assertIsNone(result["plotly_figure"])

    def test_the_upstream_stats_are_kept_when_the_panel_sent_them(self):
        result = run_line_chart(form_data(input_data={"stats": {"rows": 3}}))

        self.assertEqual(result["upstream_stats"], {"rows": 3})
