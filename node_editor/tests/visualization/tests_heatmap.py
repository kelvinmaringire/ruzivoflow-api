"""
Coverage for the Heatmap node.

Heatmap is the one chart node that reshapes the data before plotting: it pivots
X × Y and aggregates the values column into each cell, so the pivot and its
failure modes are tested directly as well as through the Generate path.
"""
import pandas as pd
from django.test import SimpleTestCase

from node_editor.tests.visualization.helpers import patch_input, title_text, traces
from node_editor.utils.visualization import heatmap as heatmap_module
from node_editor.utils.visualization.heatmap import (
    DEFAULT_COLORSCALE,
    _pivot_heatmap,
    _resolve_aggfunc,
    _resolve_bool,
    _resolve_colorscale,
    _resolve_z_column,
    heatmap,
)

GRID = pd.DataFrame({
    "day": ["mon", "mon", "tue", "tue"],
    "hour": ["am", "pm", "am", "pm"],
    "load": [1.0, 2.0, 3.0, 4.0],
})


def run_heatmap(payload, *, df=GRID, err=None):
    with patch_input(heatmap_module, df, err):
        return heatmap(payload)


def form_data(**overrides):
    payload = {
        "node_item_id": 1,
        "x_column": "day",
        "y_column": "hour",
        "z_column": "load",
    }
    payload.update(overrides)
    return payload


class ResolveColorscaleTests(SimpleTestCase):
    def test_a_chosen_scale_is_used(self):
        self.assertEqual(_resolve_colorscale({"colorscale": "Plasma"}), "Plasma")

    def test_the_saved_and_camel_case_keys_are_accepted(self):
        self.assertEqual(_resolve_colorscale({"color_scale": "Cividis"}), "Cividis")
        self.assertEqual(_resolve_colorscale({"colorScale": "Cividis"}), "Cividis")

    def test_the_name_is_trimmed(self):
        self.assertEqual(_resolve_colorscale({"colorscale": " Plasma "}), "Plasma")

    def test_nothing_usable_falls_back_to_the_default(self):
        """
        The literal is pinned rather than read from the module: this default has
        to stay equal to DEFAULT_COLORSCALE in
        Visualization/utils/heatmapChartConfig.js and the heatmap colorscale
        default in formData.js, so that a payload arriving without a colorscale
        is rendered the same way the panel would have asked for.
        """
        self.assertEqual(DEFAULT_COLORSCALE, "Hot")
        self.assertEqual(_resolve_colorscale({}), "Hot")
        self.assertEqual(_resolve_colorscale({"colorscale": "   "}), "Hot")
        self.assertEqual(_resolve_colorscale({"colorscale": 7}), "Hot")


class ResolveAggfuncTests(SimpleTestCase):
    def test_every_offered_function_is_kept(self):
        for func in ("mean", "sum", "count", "min", "max", "median"):
            self.assertEqual(_resolve_aggfunc({"aggfunc": func}), func)

    def test_the_aliases_the_panel_might_have_saved_are_read(self):
        self.assertEqual(_resolve_aggfunc({"agg_func": "sum"}), "sum")
        self.assertEqual(_resolve_aggfunc({"aggFunc": "sum"}), "sum")
        self.assertEqual(_resolve_aggfunc({"aggregation": "sum"}), "sum")

    def test_the_name_is_case_insensitive(self):
        self.assertEqual(_resolve_aggfunc({"aggfunc": " SUM "}), "sum")

    def test_an_unsupported_function_falls_back_to_mean(self):
        """An unknown name would make pandas.pivot_table raise."""
        self.assertEqual(_resolve_aggfunc({"aggfunc": "teleport"}), "mean")
        self.assertEqual(_resolve_aggfunc({}), "mean")


class ResolveBoolTests(SimpleTestCase):
    def test_the_flags_a_form_can_send(self):
        for raw in (True, "1", "true", "TRUE", "yes", "on"):
            self.assertTrue(_resolve_bool({"flag": raw}, "flag"), raw)
        for raw in (False, "0", "false", "no", "off", ""):
            self.assertFalse(_resolve_bool({"flag": raw}, "flag"), raw)

    def test_the_default_applies_when_nothing_was_saved(self):
        self.assertTrue(_resolve_bool({}, "flag", default=True))
        self.assertFalse(_resolve_bool({}, "flag"))

    def test_an_explicit_choice_beats_the_default(self):
        self.assertFalse(_resolve_bool({"flag": False}, "flag", default=True))


class ResolveZColumnTests(SimpleTestCase):
    def test_every_alias_the_panel_might_have_saved_is_read(self):
        for key in (
            "z_column", "zColumn", "values_column", "valuesColumn",
            "value_column", "valueColumn",
        ):
            self.assertEqual(_resolve_z_column({key: "load"}), "load", key)

    def test_a_blank_choice_reads_as_none(self):
        self.assertIsNone(_resolve_z_column({"z_column": "  "}))
        self.assertIsNone(_resolve_z_column({}))


class PivotTests(SimpleTestCase):
    def test_the_grid_is_one_cell_per_x_y_pair(self):
        pivot, x_labels, y_labels = _pivot_heatmap(
            GRID, x_col="day", y_col="hour", z_col="load", aggfunc="mean",
        )

        self.assertEqual(x_labels, ["mon", "tue"])
        self.assertEqual(y_labels, ["am", "pm"])
        self.assertEqual(pivot.loc["am", "mon"], 1.0)

    def test_repeated_pairs_are_combined_by_the_chosen_function(self):
        df = pd.DataFrame({
            "day": ["mon", "mon"], "hour": ["am", "am"], "load": [2.0, 4.0],
        })

        mean_pivot, _, _ = _pivot_heatmap(df, x_col="day", y_col="hour", z_col="load", aggfunc="mean")
        sum_pivot, _, _ = _pivot_heatmap(df, x_col="day", y_col="hour", z_col="load", aggfunc="sum")

        self.assertEqual(mean_pivot.loc["am", "mon"], 3.0)
        self.assertEqual(sum_pivot.loc["am", "mon"], 6.0)

    def test_the_axis_labels_are_strings_for_the_plotly_axes(self):
        df = pd.DataFrame({"day": [1, 2], "hour": [10, 20], "load": [1.0, 2.0]})

        _, x_labels, y_labels = _pivot_heatmap(
            df, x_col="day", y_col="hour", z_col="load", aggfunc="mean",
        )

        self.assertEqual(x_labels, ["1", "2"])
        self.assertEqual(y_labels, ["10", "20"])

    def test_rows_missing_an_axis_value_are_dropped(self):
        df = pd.DataFrame({
            "day": ["mon", None], "hour": ["am", "pm"], "load": [1.0, 2.0],
        })

        _, x_labels, _ = _pivot_heatmap(df, x_col="day", y_col="hour", z_col="load", aggfunc="mean")

        self.assertEqual(x_labels, ["mon"])

    def test_no_rows_with_both_axes_is_refused(self):
        df = pd.DataFrame({"day": [None], "hour": [None], "load": [1.0]})

        with self.assertRaisesRegex(ValueError, "No rows remain"):
            _pivot_heatmap(df, x_col="day", y_col="hour", z_col="load", aggfunc="mean")

    def test_a_non_numeric_values_column_is_refused_by_name(self):
        df = pd.DataFrame({"day": ["mon"], "hour": ["am"], "load": ["heavy"]})

        with self.assertRaisesRegex(ValueError, '"load" must contain numeric data'):
            _pivot_heatmap(df, x_col="day", y_col="hour", z_col="load", aggfunc="mean")


class ColumnValidationTests(SimpleTestCase):
    def test_three_distinct_columns_are_required(self):
        self.assertEqual(
            run_heatmap({"node_item_id": 1})["message"],
            "Choose three distinct columns for X, Y, and values.",
        )

    def test_reusing_a_column_is_refused(self):
        self.assertEqual(
            run_heatmap(form_data(z_column="day"))["message"],
            "Choose three distinct columns for X, Y, and values.",
        )

    def test_a_missing_column_is_named(self):
        self.assertEqual(
            run_heatmap(form_data(z_column="weight"))["message"],
            'Column not found in data: "weight"',
        )

    def test_a_pivot_failure_is_reported_as_a_message_not_a_crash(self):
        df = pd.DataFrame({"day": ["mon"], "hour": ["am"], "load": ["heavy"]})

        result = run_heatmap(form_data(), df=df)

        self.assertEqual(result["message"], 'Values column "load" must contain numeric data.')
        self.assertIsNone(result["plotly_figure"])

    def test_a_missing_node_id_is_a_hard_error(self):
        with self.assertRaisesRegex(ValueError, "node_item_id is required"):
            run_heatmap({"x_column": "day", "y_column": "hour", "z_column": "load"})


class FigureTests(SimpleTestCase):
    def test_a_heatmap_trace_is_produced(self):
        result = run_heatmap(form_data())

        self.assertEqual(len(traces(result)), 1)
        self.assertEqual(traces(result)[0]["type"], "heatmap")

    def test_the_axes_carry_the_pivoted_labels(self):
        trace = traces(run_heatmap(form_data()))[0]

        self.assertEqual(list(trace["x"]), ["mon", "tue"])
        self.assertEqual(list(trace["y"]), ["am", "pm"])

    def test_the_colour_options_reach_the_trace(self):
        result = run_heatmap(form_data(
            colorscale="Plasma", showscale=False, reversescale=True, hoverongaps=True,
        ))

        trace = traces(result)[0]
        self.assertFalse(trace["showscale"])
        self.assertTrue(trace["reversescale"])
        self.assertTrue(trace["hoverongaps"])

    def test_the_colour_bar_is_shown_unless_it_is_turned_off(self):
        self.assertTrue(traces(run_heatmap(form_data()))[0]["showscale"])

    def test_the_title_names_all_three_columns(self):
        self.assertEqual(title_text(run_heatmap(form_data())), "load by hour × day")

    def test_the_x_axis_sits_on_top_the_way_a_matrix_reads(self):
        layout = run_heatmap(form_data())["plotly_figure"]["layout"]

        self.assertEqual(layout["xaxis"]["side"], "top")


class ResultTests(SimpleTestCase):
    def test_the_result_describes_what_was_plotted(self):
        result = run_heatmap(form_data(theme="plotly", colorscale="Plasma", aggfunc="sum"))

        self.assertEqual(result["x_column"], "day")
        self.assertEqual(result["y_column"], "hour")
        self.assertEqual(result["z_column"], "load")
        self.assertEqual(result["values_column"], "load")
        self.assertEqual(result["theme"], "plotly")
        self.assertEqual(result["colorscale"], "Plasma")
        self.assertEqual(result["aggfunc"], "sum")

    def test_the_figure_is_mirrored_under_both_keys(self):
        result = run_heatmap(form_data())

        self.assertEqual(result["figure"], result["plotly_figure"])

    def test_a_loader_error_reaches_the_panel(self):
        result = run_heatmap(form_data(), df=None, err={"message": "No parent data."})

        self.assertEqual(result["message"], "No parent data.")

    def test_the_upstream_stats_are_kept_when_the_panel_sent_them(self):
        result = run_heatmap(form_data(input_data={"stats": {"rows": 4}}))

        self.assertEqual(result["upstream_stats"], {"rows": 4})
