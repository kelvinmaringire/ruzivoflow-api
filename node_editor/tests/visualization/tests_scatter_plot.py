"""
Coverage for the Scatter Plot node.

Scatter is the node with the most optional columns — colour, text and group —
and it refuses combinations that would encode the same column twice, so the
cross-column validation is the bulk of what is pinned here.
"""
import pandas as pd
from django.test import SimpleTestCase

from node_editor.tests.visualization.helpers import (
    patch_input,
    title_text,
    trace_values,
    traces,
)
from node_editor.utils.visualization import scatter_plot as scatter_plot_module
from node_editor.utils.visualization.scatter_plot import (
    MAX_MARKER_SIZE,
    MIN_MARKER_SIZE,
    _optional_column,
    _resolve_marker_size,
    _resolve_mode,
    _resolve_scatter_gap,
    _resolve_text_position,
    scatter_plot,
)

POINTS = pd.DataFrame({
    "height": [1.0, 2.0, 3.0, 4.0],
    "weight": [10.0, 20.0, 30.0, 40.0],
    "team": ["a", "b", "a", "b"],
    "label": ["p1", "p2", "p3", "p4"],
    "score": [5.0, 6.0, 7.0, 8.0],
})


def run_scatter_plot(payload, *, df=POINTS, err=None):
    with patch_input(scatter_plot_module, df, err):
        return scatter_plot(payload)


def form_data(**overrides):
    payload = {"node_item_id": 1, "x_column": "height", "y_column": "weight"}
    payload.update(overrides)
    return payload


class ResolveModeTests(SimpleTestCase):
    def test_every_offered_mode_is_kept(self):
        for mode in ("markers", "lines", "lines+markers", "markers+text"):
            self.assertEqual(_resolve_mode({"mode": mode}), mode)

    def test_the_saved_and_camel_case_keys_are_accepted(self):
        self.assertEqual(_resolve_mode({"scatter_mode": "lines"}), "lines")
        self.assertEqual(_resolve_mode({"scatterMode": "lines"}), "lines")

    def test_an_unknown_mode_falls_back_to_markers(self):
        self.assertEqual(_resolve_mode({"mode": "bars"}), "markers")
        self.assertEqual(_resolve_mode({}), "markers")


class ResolveMarkerSizeTests(SimpleTestCase):
    def test_a_chosen_size_is_used(self):
        self.assertEqual(_resolve_marker_size({"marker_size": 20}), 20.0)

    def test_a_numeric_string_from_the_form_is_accepted(self):
        self.assertEqual(_resolve_marker_size({"marker_size": "18"}), 18.0)

    def test_the_camel_case_key_is_accepted(self):
        self.assertEqual(_resolve_marker_size({"markerSize": 20}), 20.0)

    def test_a_size_below_the_floor_is_clamped(self):
        self.assertEqual(_resolve_marker_size({"marker_size": 0}), float(MIN_MARKER_SIZE))
        self.assertEqual(_resolve_marker_size({"marker_size": -5}), float(MIN_MARKER_SIZE))

    def test_a_size_above_the_ceiling_is_clamped(self):
        self.assertEqual(_resolve_marker_size({"marker_size": 999}), float(MAX_MARKER_SIZE))

    def test_an_unusable_size_falls_back_to_the_default(self):
        self.assertEqual(_resolve_marker_size({"marker_size": "big"}), 12.0)
        self.assertEqual(_resolve_marker_size({}), 12.0)


class ResolveTextPositionTests(SimpleTestCase):
    def test_an_offered_position_is_kept(self):
        self.assertEqual(_resolve_text_position({"text_position": "bottom left"}), "bottom left")

    def test_the_camel_case_key_is_accepted(self):
        self.assertEqual(_resolve_text_position({"textPosition": "top left"}), "top left")

    def test_an_unknown_position_falls_back(self):
        self.assertEqual(_resolve_text_position({"text_position": "sideways"}), "top center")
        self.assertEqual(_resolve_text_position({}), "top center")


class ResolveScatterGapTests(SimpleTestCase):
    def test_a_chosen_gap_is_used(self):
        self.assertEqual(_resolve_scatter_gap({"scatter_gap": 0.4}), 0.4)

    def test_the_camel_case_key_is_accepted(self):
        self.assertEqual(_resolve_scatter_gap({"scatterGap": "0.5"}), 0.5)

    def test_the_gap_is_clamped_to_what_plotly_accepts(self):
        self.assertEqual(_resolve_scatter_gap({"scatter_gap": -1}), 0.0)
        self.assertEqual(_resolve_scatter_gap({"scatter_gap": 9}), 2.0)

    def test_no_gap_chosen_means_plotly_decides(self):
        self.assertIsNone(_resolve_scatter_gap({}))
        self.assertIsNone(_resolve_scatter_gap({"scatter_gap": ""}))
        self.assertIsNone(_resolve_scatter_gap({"scatter_gap": "wide"}))


class OptionalColumnTests(SimpleTestCase):
    def test_a_chosen_column_is_trimmed(self):
        self.assertEqual(_optional_column({"color_column": " team "}, "color_column"), "team")

    def test_a_blank_choice_reads_as_none(self):
        self.assertIsNone(_optional_column({"color_column": "   "}, "color_column"))
        self.assertIsNone(_optional_column({}, "color_column"))


class ColumnValidationTests(SimpleTestCase):
    def test_no_columns_chosen_asks_for_both(self):
        self.assertEqual(
            run_scatter_plot({"node_item_id": 1})["message"],
            "x_column and y_column are required.",
        )

    def test_the_same_column_twice_is_refused(self):
        self.assertEqual(
            run_scatter_plot(form_data(y_column="height"))["message"],
            "X and Y columns must be different.",
        )

    def test_labelling_the_points_needs_a_text_column(self):
        self.assertEqual(
            run_scatter_plot(form_data(mode="markers+text"))["message"],
            "text_column is required when mode is markers+text.",
        )

    def test_an_optional_column_may_not_repeat_an_axis(self):
        result = run_scatter_plot(form_data(color_column="height"))

        self.assertEqual(result["message"], "Color column must differ from X and Y columns.")

    def test_each_optional_column_is_named_in_its_own_message(self):
        self.assertEqual(
            run_scatter_plot(form_data(group_column="weight"))["message"],
            "Group column must differ from X and Y columns.",
        )

    def test_two_optional_columns_may_not_be_the_same(self):
        result = run_scatter_plot(form_data(color_column="team", group_column="team"))

        self.assertEqual(result["message"], "Optional columns must be distinct from one another.")

    def test_a_missing_axis_column_is_named(self):
        self.assertEqual(
            run_scatter_plot(form_data(x_column="depth"))["message"],
            'Column not found in data: "depth"',
        )

    def test_a_missing_optional_column_is_named(self):
        self.assertEqual(
            run_scatter_plot(form_data(color_column="nope"))["message"],
            'Column not found in data: "nope"',
        )

    def test_a_missing_node_id_is_a_hard_error(self):
        with self.assertRaisesRegex(ValueError, "node_item_id is required"):
            run_scatter_plot({"x_column": "height", "y_column": "weight"})


class EmptyDataTests(SimpleTestCase):
    def test_rows_missing_either_axis_leave_nothing_to_plot(self):
        df = pd.DataFrame({"height": [None, 2.0], "weight": [1.0, None]})

        self.assertEqual(
            run_scatter_plot(form_data(), df=df)["message"],
            "No rows remain after removing null values in the X and Y columns.",
        )

    def test_a_loader_error_reaches_the_panel(self):
        result = run_scatter_plot(form_data(), df=None, err={"message": "No parent data."})

        self.assertEqual(result["message"], "No parent data.")


class FigureTests(SimpleTestCase):
    def test_a_single_scatter_trace_is_produced_by_default(self):
        result = run_scatter_plot(form_data())

        self.assertEqual(len(traces(result)), 1)
        self.assertEqual(traces(result)[0]["type"], "scatter")

    def test_a_group_column_splits_the_points_into_one_trace_per_group(self):
        result = run_scatter_plot(form_data(group_column="team"))

        self.assertEqual(len(traces(result)), 2)

    def test_the_marker_size_reaches_the_trace(self):
        result = run_scatter_plot(form_data(marker_size=20))

        self.assertEqual(traces(result)[0]["marker"]["size"], 20)

    def test_the_points_are_sorted_by_x_only_when_a_line_joins_them(self):
        df = pd.DataFrame({"height": [3.0, 1.0, 2.0], "weight": [30.0, 10.0, 20.0]})

        joined = run_scatter_plot(form_data(mode="lines"), df=df)
        unjoined = run_scatter_plot(form_data(mode="markers"), df=df)

        self.assertEqual(trace_values(traces(joined)[0], "x"), [1.0, 2.0, 3.0])
        self.assertEqual(trace_values(traces(unjoined)[0], "x"), [3.0, 1.0, 2.0])

    def test_labelling_the_points_puts_the_text_on_the_trace(self):
        result = run_scatter_plot(form_data(mode="markers+text", text_column="label"))

        self.assertEqual(traces(result)[0]["mode"], "markers+text")
        self.assertEqual(list(traces(result)[0]["text"]), ["p1", "p2", "p3", "p4"])

    def test_the_title_names_both_axes(self):
        self.assertEqual(title_text(run_scatter_plot(form_data())), "weight × height")

    def test_room_is_left_for_the_legend_only_when_there_is_one(self):
        with_legend = run_scatter_plot(form_data(group_column="team"))
        without_legend = run_scatter_plot(form_data())

        self.assertEqual(with_legend["plotly_figure"]["layout"]["margin"]["r"], 100)
        self.assertEqual(without_legend["plotly_figure"]["layout"]["margin"]["r"], 48)


class ResultTests(SimpleTestCase):
    def test_the_result_describes_what_was_plotted(self):
        result = run_scatter_plot(form_data(theme="plotly", mode="lines", marker_size=15))

        self.assertEqual(result["x_column"], "height")
        self.assertEqual(result["y_column"], "weight")
        self.assertEqual(result["theme"], "plotly")
        self.assertEqual(result["mode"], "lines")
        self.assertEqual(result["marker_size"], 15.0)

    def test_the_optional_columns_are_only_reported_when_they_were_used(self):
        plain = run_scatter_plot(form_data())

        self.assertNotIn("color_column", plain)
        self.assertNotIn("text_column", plain)
        self.assertNotIn("group_column", plain)

    def test_a_chosen_optional_column_is_echoed_back(self):
        result = run_scatter_plot(form_data(color_column="score", group_column="team"))

        self.assertEqual(result["color_column"], "score")
        self.assertEqual(result["group_column"], "team")

    def test_the_text_position_is_only_reported_when_text_is_drawn(self):
        labelled = run_scatter_plot(
            form_data(mode="markers+text", text_column="label", text_position="bottom left"),
        )

        self.assertEqual(labelled["text_position"], "bottom left")
        self.assertNotIn("text_position", run_scatter_plot(form_data()))

    def test_the_scatter_gap_only_applies_when_the_points_are_grouped(self):
        """Without groups there is nothing for the gap to space out."""
        grouped = run_scatter_plot(form_data(group_column="team", scatter_gap=0.4))
        ungrouped = run_scatter_plot(form_data(scatter_gap=0.4))

        self.assertEqual(grouped["scatter_gap"], 0.4)
        self.assertNotIn("scatter_gap", ungrouped)
