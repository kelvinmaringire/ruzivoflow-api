"""
Coverage for the Box Plot node.

Box plot is the multi-series chart: it takes a list of value columns and can
split them by a category and a group. Several value columns are melted into a
long frame before plotting, so which columns end up as facets, colours or axes
depends on the combination chosen — that mapping is the bulk of what is pinned.
"""
import pandas as pd
from django.test import SimpleTestCase

from node_editor.tests.visualization.helpers import patch_input, title_text, traces
from node_editor.utils.visualization import box_plot as box_plot_module
from node_editor.utils.visualization.box_plot import (
    MAX_Y_COLUMNS,
    SERIES_COL,
    VALUE_COL,
    _chart_title,
    _melt_value_columns,
    _prepare_plot_frame,
    _resolve_boxmean,
    _resolve_boxmode,
    _resolve_boxpoints,
    _resolve_category_column,
    _resolve_group_column,
    _resolve_jitter,
    _resolve_orientation,
    _resolve_pointpos,
    _resolve_y_columns,
    box_plot,
)

SAMPLES = pd.DataFrame({
    "batch": ["a", "a", "b", "b"],
    "shift": ["day", "night", "day", "night"],
    "weight": [1.0, 2.0, 3.0, 4.0],
    "length": [10.0, 20.0, 30.0, 40.0],
})

COLUMNS = list(SAMPLES.columns)


def run_box_plot(payload, *, df=SAMPLES, err=None):
    with patch_input(box_plot_module, df, err):
        return box_plot(payload)


def form_data(**overrides):
    payload = {"node_item_id": 1, "y_columns": ["weight"]}
    payload.update(overrides)
    return payload


class ResolveYColumnsTests(SimpleTestCase):
    def test_the_chosen_columns_are_kept_in_order(self):
        self.assertEqual(_resolve_y_columns({"y_columns": ["length", "weight"]}, COLUMNS),
                         ["length", "weight"])

    def test_the_aliases_the_panel_might_have_saved_are_read(self):
        for key in ("y_columns", "yColumns", "values_columns", "valuesColumns"):
            self.assertEqual(_resolve_y_columns({key: ["weight"]}, COLUMNS), ["weight"], key)

    def test_a_comma_separated_string_is_accepted(self):
        self.assertEqual(_resolve_y_columns({"y_columns": "weight, length"}, COLUMNS),
                         ["weight", "length"])

    def test_columns_the_data_does_not_have_are_dropped(self):
        """The picker can hold a stale name after the upstream schema changes."""
        self.assertEqual(_resolve_y_columns({"y_columns": ["weight", "density"]}, COLUMNS),
                         ["weight"])

    def test_a_repeated_column_is_only_taken_once(self):
        self.assertEqual(_resolve_y_columns({"y_columns": ["weight", "weight"]}, COLUMNS),
                         ["weight"])

    def test_blank_entries_are_ignored(self):
        self.assertEqual(_resolve_y_columns({"y_columns": ["weight", "  ", None]}, COLUMNS),
                         ["weight"])

    def test_too_many_columns_are_capped(self):
        columns = [f"c{i}" for i in range(MAX_Y_COLUMNS + 5)]

        self.assertEqual(len(_resolve_y_columns({"y_columns": columns}, columns)), MAX_Y_COLUMNS)

    def test_a_single_column_field_is_used_when_the_list_is_empty(self):
        self.assertEqual(_resolve_y_columns({"y_column": "weight"}, COLUMNS), ["weight"])
        self.assertEqual(_resolve_y_columns({"valuesColumn": "weight"}, COLUMNS), ["weight"])

    def test_the_list_wins_over_the_single_field(self):
        self.assertEqual(
            _resolve_y_columns({"y_columns": ["length"], "y_column": "weight"}, COLUMNS),
            ["length"],
        )

    def test_nothing_usable_gives_no_columns(self):
        self.assertEqual(_resolve_y_columns({}, COLUMNS), [])
        self.assertEqual(_resolve_y_columns({"y_columns": {"a": 1}}, COLUMNS), [])


class ResolveCategoryAndGroupTests(SimpleTestCase):
    def test_the_category_reads_the_axis_and_the_explicit_key(self):
        for key in ("x_column", "xColumn", "category_column", "categoryColumn"):
            self.assertEqual(_resolve_category_column({key: "batch"}), "batch", key)

    def test_the_group_has_its_own_key(self):
        self.assertEqual(_resolve_group_column({"group_column": "shift"}), "shift")
        self.assertEqual(_resolve_group_column({"groupColumn": "shift"}), "shift")

    def test_a_blank_choice_reads_as_none(self):
        self.assertIsNone(_resolve_category_column({"x_column": "  "}))
        self.assertIsNone(_resolve_group_column({}))


class ResolveBoxpointsTests(SimpleTestCase):
    def test_the_offered_choices_are_kept(self):
        for raw in ("outliers", "all", "suspectedoutliers"):
            self.assertEqual(_resolve_boxpoints({"boxpoints": raw}), raw)

    def test_the_off_choices_become_a_real_false_for_plotly(self):
        self.assertIs(_resolve_boxpoints({"boxpoints": "false"}), False)
        self.assertIs(_resolve_boxpoints({"boxpoints": "none"}), False)

    def test_a_checkbox_true_means_show_every_point(self):
        self.assertEqual(_resolve_boxpoints({"boxpoints": True}), "all")
        self.assertIs(_resolve_boxpoints({"boxpoints": False}), False)

    def test_the_aliases_the_panel_might_have_saved_are_read(self):
        for key in ("boxpoints", "box_points", "boxPoints", "points"):
            self.assertEqual(_resolve_boxpoints({key: "all"}), "all", key)

    def test_points_are_hidden_unless_asked_for(self):
        self.assertIs(_resolve_boxpoints({}), False)
        self.assertIs(_resolve_boxpoints({"boxpoints": "sometimes"}), False)


class ResolveBoxmeanTests(SimpleTestCase):
    def test_the_standard_deviation_choice_is_kept(self):
        self.assertEqual(_resolve_boxmean({"boxmean": "sd"}), "sd")

    def test_the_plain_mean_is_a_real_boolean_for_plotly(self):
        self.assertIs(_resolve_boxmean({"boxmean": "true"}), True)
        self.assertIs(_resolve_boxmean({"boxmean": True}), True)

    def test_the_off_choices_become_false(self):
        self.assertIs(_resolve_boxmean({"boxmean": "false"}), False)
        self.assertIs(_resolve_boxmean({"boxmean": "none"}), False)
        self.assertIs(_resolve_boxmean({}), False)


class ResolveOrientationTests(SimpleTestCase):
    def test_horizontal_is_normalised_to_the_plotly_letter(self):
        self.assertEqual(_resolve_orientation({"orientation": "horizontal"}), "h")
        self.assertEqual(_resolve_orientation({"orientation": "H"}), "h")

    def test_anything_else_is_vertical(self):
        self.assertEqual(_resolve_orientation({"orientation": "vertical"}), "v")
        self.assertEqual(_resolve_orientation({"orientation": "sideways"}), "v")
        self.assertEqual(_resolve_orientation({}), "v")


class ResolveBoxmodeTests(SimpleTestCase):
    def test_the_offered_modes_are_kept(self):
        self.assertEqual(_resolve_boxmode({"boxmode": "overlay"}), "overlay")
        self.assertEqual(_resolve_boxmode({"boxMode": "group"}), "group")

    def test_an_unknown_mode_falls_back_to_group(self):
        self.assertEqual(_resolve_boxmode({"boxmode": "stack"}), "group")
        self.assertEqual(_resolve_boxmode({}), "group")


class ResolveJitterAndPointposTests(SimpleTestCase):
    def test_a_chosen_jitter_is_used(self):
        self.assertEqual(_resolve_jitter({"jitter": 0.5}), 0.5)
        self.assertEqual(_resolve_jitter({"jitter": "0.5"}), 0.5)

    def test_the_jitter_is_clamped_to_what_plotly_accepts(self):
        self.assertEqual(_resolve_jitter({"jitter": 5}), 1.0)
        self.assertEqual(_resolve_jitter({"jitter": -1}), 0.0)

    def test_an_unusable_jitter_falls_back(self):
        self.assertEqual(_resolve_jitter({"jitter": "wide"}), 0.3)
        self.assertEqual(_resolve_jitter({}), 0.3)

    def test_the_point_position_may_sit_either_side_of_the_box(self):
        self.assertEqual(_resolve_pointpos({"pointpos": 1.5}), 1.5)
        self.assertEqual(_resolve_pointpos({"point_pos": -2}), -2.0)

    def test_an_unusable_point_position_falls_back(self):
        self.assertEqual(_resolve_pointpos({"pointpos": "left"}), -1.8)
        self.assertEqual(_resolve_pointpos({}), -1.8)


class PrepareFrameTests(SimpleTestCase):
    def test_only_the_columns_in_play_are_carried_forward(self):
        out = _prepare_plot_frame(
            SAMPLES, y_cols=["weight"], category_col="batch", group_col=None,
        )

        self.assertEqual(list(out.columns), ["batch", "weight"])

    def test_text_values_are_read_as_numbers(self):
        df = pd.DataFrame({"weight": ["1", "2"]})

        out = _prepare_plot_frame(df, y_cols=["weight"], category_col=None, group_col=None)

        self.assertEqual(list(out["weight"]), [1.0, 2.0])

    def test_rows_with_no_usable_value_are_dropped(self):
        df = pd.DataFrame({"weight": ["1", "heavy"]})

        out = _prepare_plot_frame(df, y_cols=["weight"], category_col=None, group_col=None)

        self.assertEqual(len(out), 1)

    def test_a_row_is_kept_when_any_of_its_value_columns_is_numeric(self):
        df = pd.DataFrame({"weight": [1.0, None], "length": [None, 2.0]})

        out = _prepare_plot_frame(
            df, y_cols=["weight", "length"], category_col=None, group_col=None,
        )

        self.assertEqual(len(out), 2)

    def test_the_input_frame_is_left_untouched(self):
        before = SAMPLES.copy(deep=True)

        _prepare_plot_frame(SAMPLES, y_cols=["weight"], category_col=None, group_col=None)

        pd.testing.assert_frame_equal(SAMPLES, before)


class MeltTests(SimpleTestCase):
    def test_several_value_columns_become_one_long_series_column(self):
        out = _melt_value_columns(
            SAMPLES[["batch", "weight", "length"]],
            y_cols=["weight", "length"],
            category_col="batch",
            group_col=None,
        )

        self.assertEqual(sorted(set(out[SERIES_COL])), ["length", "weight"])
        self.assertEqual(len(out), 8)

    def test_the_identifying_columns_survive_the_melt(self):
        out = _melt_value_columns(
            SAMPLES[["batch", "shift", "weight", "length"]],
            y_cols=["weight", "length"],
            category_col="batch",
            group_col="shift",
        )

        self.assertIn("batch", out.columns)
        self.assertIn("shift", out.columns)

    def test_rows_with_no_value_are_dropped(self):
        df = pd.DataFrame({"weight": [1.0, None], "length": [None, None]})

        out = _melt_value_columns(df, y_cols=["weight", "length"], category_col=None, group_col=None)

        self.assertEqual(list(out[VALUE_COL]), [1.0])


class ChartTitleTests(SimpleTestCase):
    def test_one_column_on_its_own(self):
        self.assertEqual(_chart_title(["weight"], None, None), "Distribution of weight")

    def test_several_columns_on_their_own(self):
        self.assertEqual(
            _chart_title(["weight", "length"], None, None),
            "Distribution of 2 value columns",
        )

    def test_split_by_a_category(self):
        self.assertEqual(_chart_title(["weight"], "batch", None), "weight by batch")

    def test_split_by_a_group(self):
        self.assertEqual(_chart_title(["weight"], None, "shift"), "weight by shift")

    def test_split_both_ways(self):
        self.assertEqual(_chart_title(["weight"], "batch", "shift"), "weight by batch and shift")

    def test_several_columns_are_counted_rather_than_listed(self):
        self.assertEqual(_chart_title(["weight", "length"], "batch", None), "2 series by batch")


class ColumnValidationTests(SimpleTestCase):
    def test_no_value_column_is_refused(self):
        self.assertEqual(
            run_box_plot({"node_item_id": 1})["message"],
            "Choose at least one value column; category and group must not duplicate values.",
        )

    def test_a_category_that_repeats_a_value_column_is_refused(self):
        self.assertEqual(
            run_box_plot(form_data(x_column="weight"))["message"],
            "Choose at least one value column; category and group must not duplicate values.",
        )

    def test_a_group_that_repeats_the_category_is_refused(self):
        self.assertEqual(
            run_box_plot(form_data(x_column="batch", group_column="batch"))["message"],
            "Choose at least one value column; category and group must not duplicate values.",
        )

    def test_a_missing_category_column_is_named(self):
        """The value columns are filtered against the data, but the category is not."""
        self.assertEqual(
            run_box_plot(form_data(x_column="operator"))["message"],
            'Column not found in data: "operator"',
        )

    def test_a_value_column_that_is_not_numeric_is_reported(self):
        df = pd.DataFrame({"weight": ["heavy", "light"]})

        self.assertEqual(
            run_box_plot(form_data(), df=df)["message"],
            "Value columns must contain numeric data.",
        )

    def test_a_missing_node_id_is_a_hard_error(self):
        with self.assertRaisesRegex(ValueError, "node_item_id is required"):
            run_box_plot({"y_columns": ["weight"]})


class FigureTests(SimpleTestCase):
    def test_a_box_trace_is_produced(self):
        result = run_box_plot(form_data())

        self.assertEqual(len(traces(result)), 1)
        self.assertEqual(traces(result)[0]["type"], "box")

    def test_a_group_column_splits_the_boxes_into_one_trace_per_group(self):
        result = run_box_plot(form_data(x_column="batch", group_column="shift"))

        self.assertEqual(len(traces(result)), 2)

    def test_several_value_columns_become_several_traces(self):
        result = run_box_plot(form_data(y_columns=["weight", "length"], x_column="batch"))

        self.assertEqual(len(traces(result)), 2)

    def test_showing_the_points_carries_the_jitter_and_position(self):
        result = run_box_plot(form_data(boxpoints="all", jitter=0.5, pointpos=1.0))

        trace = traces(result)[0]
        self.assertEqual(trace["boxpoints"], "all")
        self.assertEqual(trace["jitter"], 0.5)
        self.assertEqual(trace["pointpos"], 1.0)

    def test_hiding_the_points_leaves_the_jitter_off_the_trace(self):
        """Sending jitter with points hidden would be noise in the figure JSON."""
        trace = traces(run_box_plot(form_data()))[0]

        self.assertNotIn("jitter", trace)

    def test_the_mean_marker_is_only_added_when_asked_for(self):
        with_mean = traces(run_box_plot(form_data(boxmean="sd")))[0]

        self.assertEqual(with_mean["boxmean"], "sd")
        self.assertNotIn("boxmean", traces(run_box_plot(form_data()))[0])

    def test_a_horizontal_chart_turns_the_traces(self):
        trace = traces(run_box_plot(form_data(orientation="horizontal")))[0]

        self.assertEqual(trace["orientation"], "h")

    def test_the_title_describes_the_split(self):
        self.assertEqual(title_text(run_box_plot(form_data())), "Distribution of weight")
        self.assertEqual(
            title_text(run_box_plot(form_data(x_column="batch"))), "weight by batch",
        )


class ResultTests(SimpleTestCase):
    def test_the_result_describes_what_was_plotted(self):
        result = run_box_plot(form_data(theme="plotly", orientation="h"))

        self.assertEqual(result["y_columns"], ["weight"])
        self.assertEqual(result["values_columns"], ["weight"])
        self.assertEqual(result["theme"], "plotly")
        self.assertEqual(result["orientation"], "h")

    def test_the_first_value_column_is_also_reported_singly(self):
        """The shared panel shell reads a single y_column whichever chart it hosts."""
        result = run_box_plot(form_data(y_columns=["weight", "length"]))

        self.assertEqual(result["y_column"], "weight")
        self.assertEqual(result["values_column"], "weight")

    def test_the_category_is_reported_under_both_names_when_used(self):
        result = run_box_plot(form_data(x_column="batch"))

        self.assertEqual(result["x_column"], "batch")
        self.assertEqual(result["category_column"], "batch")

    def test_no_category_keys_appear_when_none_was_chosen(self):
        result = run_box_plot(form_data())

        self.assertNotIn("x_column", result)
        self.assertNotIn("category_column", result)

    def test_the_box_mode_is_only_reported_when_there_is_a_group_to_arrange(self):
        grouped = run_box_plot(form_data(x_column="batch", group_column="shift", boxmode="overlay"))

        self.assertEqual(grouped["group_column"], "shift")
        self.assertEqual(grouped["boxmode"], "overlay")
        self.assertNotIn("boxmode", run_box_plot(form_data()))

    def test_a_loader_error_reaches_the_panel(self):
        result = run_box_plot(form_data(), df=None, err={"message": "No parent data."})

        self.assertEqual(result["message"], "No parent data.")

    def test_the_upstream_stats_are_kept_when_the_panel_sent_them(self):
        result = run_box_plot(form_data(input_data={"stats": {"rows": 4}}))

        self.assertEqual(result["upstream_stats"], {"rows": 4})
