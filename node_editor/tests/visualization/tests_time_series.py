"""
Coverage for the Time Series node.

This node is a line chart with a date axis, so it parses the date column itself,
sorts by it, and adds the range slider and range selector chrome. The layout
margins and the selector styling change with those options and with the theme,
which is what most of the layout tests here are about.
"""
import pandas as pd
from django.test import SimpleTestCase

from node_editor.tests.visualization.helpers import (
    patch_input,
    title_text,
    trace_values,
    traces,
)
from node_editor.utils.visualization import time_series as time_series_module
from node_editor.utils.visualization.time_series import (
    LAYOUT_MARGIN_BOTTOM_DEFAULT,
    LAYOUT_MARGIN_BOTTOM_WITH_SLIDER,
    LAYOUT_MARGIN_RIGHT_DEFAULT,
    LAYOUT_MARGIN_RIGHT_WITH_LEGEND,
    LAYOUT_MARGIN_TOP_DEFAULT,
    LAYOUT_MARGIN_TOP_WITH_SELECTOR,
    MAX_Y_COLUMNS,
    _coerce_datetime_series,
    _default_range_selector,
    _is_light_theme,
    _layout_margins,
    _rangeslider_config,
    _resolve_date_column,
    _resolve_mode,
    _resolve_y_columns,
    time_series,
)

READINGS = pd.DataFrame({
    "day": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
    "sales": [10.0, 20.0, 15.0],
    "returns": [1.0, 2.0, 3.0],
})

COLUMNS = list(READINGS.columns)


def run_time_series(payload, *, df=READINGS, err=None):
    with patch_input(time_series_module, df, err):
        return time_series(payload)


def form_data(**overrides):
    payload = {"node_item_id": 1, "date_column": "day", "y_columns": ["sales"]}
    payload.update(overrides)
    return payload


class ResolveDateColumnTests(SimpleTestCase):
    def test_the_explicit_key_wins_over_the_generic_axis(self):
        self.assertEqual(
            _resolve_date_column({"date_column": "day", "x_column": "other"}), "day",
        )

    def test_every_alias_the_panel_might_have_saved_is_read(self):
        for key in ("date_column", "dateColumn", "x_column", "xColumn"):
            self.assertEqual(_resolve_date_column({key: "day"}), "day", key)

    def test_a_blank_choice_reads_as_none(self):
        self.assertIsNone(_resolve_date_column({"date_column": "  "}))
        self.assertIsNone(_resolve_date_column({}))


class ResolveYColumnsTests(SimpleTestCase):
    def test_the_chosen_columns_are_kept_in_order(self):
        self.assertEqual(
            _resolve_y_columns({"y_columns": ["returns", "sales"]}, COLUMNS),
            ["returns", "sales"],
        )

    def test_a_comma_separated_string_is_accepted(self):
        self.assertEqual(
            _resolve_y_columns({"y_columns": "sales, returns"}, COLUMNS), ["sales", "returns"],
        )

    def test_columns_the_data_does_not_have_are_dropped(self):
        self.assertEqual(_resolve_y_columns({"y_columns": ["sales", "profit"]}, COLUMNS), ["sales"])

    def test_a_repeated_column_is_only_taken_once(self):
        self.assertEqual(_resolve_y_columns({"y_columns": ["sales", "sales"]}, COLUMNS), ["sales"])

    def test_too_many_columns_are_capped(self):
        columns = [f"c{i}" for i in range(MAX_Y_COLUMNS + 3)]

        self.assertEqual(len(_resolve_y_columns({"y_columns": columns}, columns)), MAX_Y_COLUMNS)

    def test_a_single_column_field_is_used_when_the_list_is_empty(self):
        self.assertEqual(_resolve_y_columns({"y_column": "sales"}, COLUMNS), ["sales"])

    def test_nothing_usable_gives_no_columns(self):
        self.assertEqual(_resolve_y_columns({}, COLUMNS), [])


class ResolveModeTests(SimpleTestCase):
    def test_the_offered_modes_are_kept(self):
        for mode in ("lines", "markers", "lines+markers"):
            self.assertEqual(_resolve_mode({"mode": mode}), mode)

    def test_an_unknown_mode_falls_back_to_lines(self):
        self.assertEqual(_resolve_mode({"mode": "bars"}), "lines")
        self.assertEqual(_resolve_mode({}), "lines")


class CoerceDatetimeTests(SimpleTestCase):
    def test_a_datetime_column_is_left_alone(self):
        series = pd.to_datetime(pd.Series(["2026-01-01"]))

        self.assertIs(_coerce_datetime_series(series), series)

    def test_date_strings_are_parsed(self):
        out = _coerce_datetime_series(pd.Series(["2026-01-01", "2026-01-02"]))

        self.assertEqual(out.iloc[0], pd.Timestamp("2026-01-01"))

    def test_values_that_are_not_dates_become_null_rather_than_raising(self):
        out = _coerce_datetime_series(pd.Series(["2026-01-01", "someday"]))

        self.assertTrue(pd.isna(out.iloc[1]))


class ThemeBrightnessTests(SimpleTestCase):
    def test_the_light_templates_are_recognised(self):
        for theme in ("plotly", "plotly_white", "simple_white", "ggplot2", "seaborn"):
            self.assertTrue(_is_light_theme(theme), theme)

    def test_the_dark_and_neutral_templates_are_not(self):
        for theme in ("plotly_dark", "presentation", "none"):
            self.assertFalse(_is_light_theme(theme), theme)

    def test_the_range_selector_is_styled_for_the_theme(self):
        """A dark selector on a light template would be unreadable."""
        light = _default_range_selector("plotly_white")
        dark = _default_range_selector("plotly_dark")

        self.assertNotEqual(light["font"]["color"], dark["font"]["color"])
        self.assertNotEqual(light["activecolor"], dark["activecolor"])

    def test_the_range_selector_offers_the_usual_periods(self):
        labels = [b.get("label") for b in _default_range_selector("plotly_dark")["buttons"]]

        self.assertEqual(labels, ["1m", "6m", "YTD", "1y", None])

    def test_the_range_slider_is_styled_for_the_theme(self):
        light = _rangeslider_config("plotly_white")
        dark = _rangeslider_config("plotly_dark")

        self.assertTrue(light["visible"])
        self.assertNotEqual(light["bgcolor"], dark["bgcolor"])


class LayoutMarginTests(SimpleTestCase):
    def test_the_range_selector_needs_room_above_the_plot(self):
        with_selector = _layout_margins(rangeslider=False, rangeselector=True, show_legend=False)
        without = _layout_margins(rangeslider=False, rangeselector=False, show_legend=False)

        self.assertEqual(with_selector["t"], LAYOUT_MARGIN_TOP_WITH_SELECTOR)
        self.assertEqual(without["t"], LAYOUT_MARGIN_TOP_DEFAULT)

    def test_the_range_slider_needs_room_below_the_plot(self):
        with_slider = _layout_margins(rangeslider=True, rangeselector=False, show_legend=False)
        without = _layout_margins(rangeslider=False, rangeselector=False, show_legend=False)

        self.assertEqual(with_slider["b"], LAYOUT_MARGIN_BOTTOM_WITH_SLIDER)
        self.assertEqual(without["b"], LAYOUT_MARGIN_BOTTOM_DEFAULT)

    def test_the_legend_needs_room_to_the_right(self):
        with_legend = _layout_margins(rangeslider=False, rangeselector=False, show_legend=True)
        without = _layout_margins(rangeslider=False, rangeselector=False, show_legend=False)

        self.assertEqual(with_legend["r"], LAYOUT_MARGIN_RIGHT_WITH_LEGEND)
        self.assertEqual(without["r"], LAYOUT_MARGIN_RIGHT_DEFAULT)


class ColumnValidationTests(SimpleTestCase):
    def test_no_date_column_is_refused_before_the_data_is_even_loaded(self):
        self.assertEqual(
            run_time_series({"node_item_id": 1})["message"],
            "Choose a date column and at least one value column that does not duplicate it.",
        )

    def test_no_value_column_is_refused(self):
        self.assertEqual(
            run_time_series({"node_item_id": 1, "date_column": "day"})["message"],
            "Choose a date column and at least one value column that does not duplicate it.",
        )

    def test_a_value_column_that_repeats_the_date_is_refused(self):
        self.assertEqual(
            run_time_series(form_data(y_columns=["day"]))["message"],
            "Choose a date column and at least one value column that does not duplicate it.",
        )

    def test_a_missing_date_column_is_named(self):
        self.assertEqual(
            run_time_series(form_data(date_column="week"))["message"],
            'Column not found in data: "week"',
        )

    def test_a_date_column_that_cannot_be_parsed_is_named(self):
        df = pd.DataFrame({"day": ["someday", "whenever"], "sales": [1.0, 2.0]})

        self.assertEqual(
            run_time_series(form_data(), df=df)["message"],
            'Date column "day" could not be parsed as datetime.',
        )

    def test_no_numeric_values_against_valid_dates_is_reported(self):
        df = pd.DataFrame({"day": ["2026-01-01"], "sales": ["lots"]})

        self.assertEqual(
            run_time_series(form_data(), df=df)["message"],
            "No rows remain with valid dates and numeric values.",
        )

    def test_a_missing_node_id_is_a_hard_error(self):
        with self.assertRaisesRegex(ValueError, "node_item_id is required"):
            run_time_series({"date_column": "day", "y_columns": ["sales"]})


class FigureTests(SimpleTestCase):
    def test_a_scatter_trace_is_produced_per_series(self):
        single = run_time_series(form_data())
        multi = run_time_series(form_data(y_columns=["sales", "returns"]))

        self.assertEqual(len(traces(single)), 1)
        self.assertEqual(len(traces(multi)), 2)

    def test_the_rows_are_sorted_by_date(self):
        df = pd.DataFrame({
            "day": pd.to_datetime(["2026-01-03", "2026-01-01", "2026-01-02"]),
            "sales": [15.0, 10.0, 20.0],
        })

        result = run_time_series(form_data(), df=df)

        self.assertEqual(trace_values(traces(result)[0], "y"), [10.0, 20.0, 15.0])

    def test_date_strings_are_parsed_rather_than_refused(self):
        df = pd.DataFrame({"day": ["2026-01-01", "2026-01-02"], "sales": [1.0, 2.0]})

        result = run_time_series(form_data(), df=df)

        self.assertIsNotNone(result["plotly_figure"])

    def test_rows_with_an_unparseable_date_are_dropped(self):
        df = pd.DataFrame({"day": ["2026-01-01", "someday"], "sales": [1.0, 2.0]})

        result = run_time_series(form_data(), df=df)

        self.assertEqual(len(trace_values(traces(result)[0], "y")), 1)

    def test_the_x_axis_is_a_date_axis(self):
        layout = run_time_series(form_data())["plotly_figure"]["layout"]

        self.assertEqual(layout["xaxis"]["type"], "date")
        self.assertEqual(layout["xaxis"]["title"]["text"], "day")

    def test_the_range_slider_and_selector_are_on_by_default(self):
        xaxis = run_time_series(form_data())["plotly_figure"]["layout"]["xaxis"]

        self.assertTrue(xaxis["rangeslider"]["visible"])
        self.assertIn("rangeselector", xaxis)

    def test_the_chrome_can_be_turned_off(self):
        xaxis = run_time_series(
            form_data(rangeslider=False, rangeselector=False),
        )["plotly_figure"]["layout"]["xaxis"]

        self.assertNotIn("rangeselector", xaxis)
        self.assertNotIn("rangeslider", xaxis)

    def test_an_explicit_window_sets_the_axis_range(self):
        xaxis = run_time_series(
            form_data(x_range_start="2026-01-01", x_range_end="2026-01-02"),
        )["plotly_figure"]["layout"]["xaxis"]

        self.assertEqual(list(xaxis["range"]), ["2026-01-01", "2026-01-02"])

    def test_no_range_is_set_when_no_window_was_chosen(self):
        xaxis = run_time_series(form_data())["plotly_figure"]["layout"]["xaxis"]

        self.assertNotIn("range", xaxis)

    def test_the_chosen_mode_reaches_the_trace(self):
        result = run_time_series(form_data(mode="lines+markers"))

        self.assertEqual(traces(result)[0]["mode"], "lines+markers")

    def test_the_title_counts_the_series(self):
        self.assertEqual(title_text(run_time_series(form_data())), "sales over day")
        self.assertEqual(
            title_text(run_time_series(form_data(y_columns=["sales", "returns"]))),
            "2 series over day",
        )


class ResultTests(SimpleTestCase):
    def test_the_result_describes_what_was_plotted(self):
        result = run_time_series(form_data(theme="plotly", mode="markers", connect_gaps=True))

        self.assertEqual(result["date_column"], "day")
        self.assertEqual(result["x_column"], "day")
        self.assertEqual(result["y_columns"], ["sales"])
        self.assertEqual(result["y_column"], "sales")
        self.assertEqual(result["theme"], "plotly")
        self.assertEqual(result["mode"], "markers")
        self.assertTrue(result["connect_gaps"])

    def test_the_chrome_choices_are_echoed_back(self):
        result = run_time_series(form_data(rangeslider=False, rangeselector=False))

        self.assertFalse(result["rangeslider"])
        self.assertFalse(result["rangeselector"])

    def test_the_window_is_only_reported_when_one_was_chosen(self):
        windowed = run_time_series(form_data(x_range_start="2026-01-01"))

        self.assertEqual(windowed["x_range_start"], "2026-01-01")
        self.assertNotIn("x_range_start", run_time_series(form_data()))
        self.assertNotIn("x_range_end", run_time_series(form_data()))

    def test_the_camel_case_window_keys_are_accepted(self):
        result = run_time_series(form_data(xRangeStart="2026-01-01", xRangeEnd="2026-01-03"))

        self.assertEqual(result["x_range_start"], "2026-01-01")
        self.assertEqual(result["x_range_end"], "2026-01-03")

    def test_a_loader_error_reaches_the_panel(self):
        result = run_time_series(form_data(), df=None, err={"message": "No parent data."})

        self.assertEqual(result["message"], "No parent data.")

    def test_the_upstream_stats_are_kept_when_the_panel_sent_them(self):
        result = run_time_series(form_data(input_data={"stats": {"rows": 3}}))

        self.assertEqual(result["upstream_stats"], {"rows": 3})
