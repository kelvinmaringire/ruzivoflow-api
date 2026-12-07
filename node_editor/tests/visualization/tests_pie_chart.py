"""
Coverage for the Pie Chart node.

A pie only makes sense when the slices are non-negative and add up to something,
so this node has more data-shape rules than the other charts: it rejects negative
values and a zero total rather than handing Plotly a figure that renders blank.
"""
import pandas as pd
from django.test import SimpleTestCase

from node_editor.tests.visualization.helpers import patch_input, title_text, traces
from node_editor.utils.visualization import pie_chart as pie_chart_module
from node_editor.utils.visualization.pie_chart import (
    _resolve_automargin,
    _resolve_hole,
    _resolve_hoverinfo,
    _resolve_insidetextorientation,
    _resolve_labels_column,
    _resolve_textinfo,
    _resolve_textposition,
    _resolve_values_column,
    pie_chart,
)

SHARE = pd.DataFrame({
    "browser": ["chrome", "firefox", "safari"],
    "users": [60.0, 25.0, 15.0],
    "region": ["eu", "eu", "us"],
})


def run_pie_chart(payload, *, df=SHARE, err=None):
    with patch_input(pie_chart_module, df, err):
        return pie_chart(payload)


def form_data(**overrides):
    payload = {"node_item_id": 1, "labels_column": "browser", "values_column": "users"}
    payload.update(overrides)
    return payload


class ResolveLabelsColumnTests(SimpleTestCase):
    def test_the_preferred_key_wins(self):
        self.assertEqual(
            _resolve_labels_column({"labels_column": "browser", "x_column": "other"}), "browser",
        )

    def test_every_alias_the_panel_might_have_saved_is_read(self):
        for key in (
            "labels_column", "labelsColumn", "x_column", "xColumn",
            "names_column", "namesColumn", "label_column", "labelColumn",
            "name_column", "nameColumn",
        ):
            self.assertEqual(_resolve_labels_column({key: "browser"}), "browser", key)

    def test_a_blank_choice_reads_as_none(self):
        self.assertIsNone(_resolve_labels_column({"labels_column": "  "}))
        self.assertIsNone(_resolve_labels_column({}))

    def test_the_name_is_trimmed(self):
        self.assertEqual(_resolve_labels_column({"labels_column": " browser "}), "browser")


class ResolveValuesColumnTests(SimpleTestCase):
    def test_every_alias_the_panel_might_have_saved_is_read(self):
        for key in (
            "values_column", "valuesColumn", "y_column", "yColumn",
            "value_column", "valueColumn",
        ):
            self.assertEqual(_resolve_values_column({key: "users"}), "users", key)

    def test_a_blank_choice_reads_as_none(self):
        self.assertIsNone(_resolve_values_column({"values_column": ""}))


class ResolveHoleTests(SimpleTestCase):
    def test_a_chosen_hole_makes_a_donut(self):
        self.assertEqual(_resolve_hole({"hole": 0.4}), 0.4)

    def test_the_saved_and_camel_case_keys_are_accepted(self):
        self.assertEqual(_resolve_hole({"donut_hole": 0.5}), 0.5)
        self.assertEqual(_resolve_hole({"donutHole": "0.5"}), 0.5)

    def test_the_hole_is_clamped_to_leave_a_visible_ring(self):
        self.assertEqual(_resolve_hole({"hole": 5}), 0.95)
        self.assertEqual(_resolve_hole({"hole": -1}), 0.0)

    def test_an_unusable_hole_reads_as_a_solid_pie(self):
        self.assertEqual(_resolve_hole({"hole": "wide"}), 0.0)
        self.assertEqual(_resolve_hole({}), 0.0)


class ResolveTextOptionTests(SimpleTestCase):
    def test_an_offered_text_position_is_kept(self):
        for pos in ("inside", "outside", "auto", "none"):
            self.assertEqual(_resolve_textposition({"textposition": pos}), pos)

    def test_the_text_position_is_case_insensitive(self):
        self.assertEqual(_resolve_textposition({"textposition": "INSIDE"}), "inside")

    def test_an_unknown_text_position_falls_back(self):
        self.assertEqual(_resolve_textposition({"textposition": "sideways"}), "auto")
        self.assertEqual(_resolve_textposition({}), "auto")

    def test_an_offered_textinfo_is_kept(self):
        self.assertEqual(_resolve_textinfo({"textinfo": "label+value"}), "label+value")
        self.assertEqual(_resolve_textinfo({"text_info": "percent"}), "percent")

    def test_an_unknown_textinfo_falls_back(self):
        self.assertEqual(_resolve_textinfo({"textinfo": "everything"}), "label+percent")

    def test_an_offered_inside_orientation_is_kept(self):
        for orient in ("auto", "horizontal", "radial", "tangential"):
            self.assertEqual(_resolve_insidetextorientation({"insidetextorientation": orient}), orient)

    def test_an_unknown_inside_orientation_falls_back(self):
        self.assertEqual(_resolve_insidetextorientation({"insidetextorientation": "sideways"}), "auto")

    def test_an_offered_hoverinfo_is_kept(self):
        for info in ("label+percent", "label+value", "all", "none", "skip"):
            self.assertEqual(_resolve_hoverinfo({"hoverinfo": info}), info)

    def test_an_unknown_hoverinfo_falls_back(self):
        self.assertEqual(_resolve_hoverinfo({"hoverinfo": "everything"}), "label+percent")


class ResolveAutomarginTests(SimpleTestCase):
    def test_the_flags_a_form_can_send(self):
        self.assertTrue(_resolve_automargin({"automargin": True}))
        self.assertTrue(_resolve_automargin({"auto_margin": "yes"}))
        self.assertTrue(_resolve_automargin({"autoMargin": "1"}))
        self.assertFalse(_resolve_automargin({"automargin": "off"}))

    def test_it_is_off_unless_asked_for(self):
        self.assertFalse(_resolve_automargin({}))


class ColumnValidationTests(SimpleTestCase):
    def test_no_columns_chosen_asks_for_both(self):
        self.assertEqual(
            run_pie_chart({"node_item_id": 1})["message"],
            "labels_column and values_column are required.",
        )

    def test_the_same_column_twice_is_refused(self):
        self.assertEqual(
            run_pie_chart(form_data(values_column="browser"))["message"],
            "Labels and values columns must be different.",
        )

    def test_a_missing_labels_column_is_named(self):
        self.assertEqual(
            run_pie_chart(form_data(labels_column="engine"))["message"],
            'Column not found in data: "engine"',
        )

    def test_a_missing_values_column_is_named(self):
        self.assertEqual(
            run_pie_chart(form_data(values_column="sessions"))["message"],
            'Column not found in data: "sessions"',
        )

    def test_a_missing_node_id_is_a_hard_error(self):
        with self.assertRaisesRegex(ValueError, "node_item_id is required"):
            run_pie_chart({"labels_column": "browser", "values_column": "users"})


class ValueShapeTests(SimpleTestCase):
    """A pie can only be drawn from non-negative slices that sum to something."""

    def test_rows_missing_a_label_or_a_value_leave_nothing_to_plot(self):
        df = pd.DataFrame({"browser": [None, "firefox"], "users": [10.0, None]})

        self.assertEqual(
            run_pie_chart(form_data(), df=df)["message"],
            "No rows remain after removing null values in the labels and values columns.",
        )

    def test_a_values_column_that_is_not_numeric_is_named(self):
        df = pd.DataFrame({"browser": ["chrome"], "users": ["many"]})

        self.assertEqual(
            run_pie_chart(form_data(), df=df)["message"],
            'Values column "users" must contain numeric data.',
        )

    def test_a_negative_slice_is_refused(self):
        df = pd.DataFrame({"browser": ["chrome", "firefox"], "users": [10.0, -2.0]})

        self.assertEqual(
            run_pie_chart(form_data(), df=df)["message"],
            "Pie chart values must be zero or positive.",
        )

    def test_slices_that_are_all_zero_are_refused(self):
        df = pd.DataFrame({"browser": ["chrome", "firefox"], "users": [0.0, 0.0]})

        self.assertEqual(
            run_pie_chart(form_data(), df=df)["message"],
            "Pie chart values must sum to a positive total.",
        )

    def test_rows_that_cannot_be_read_as_numbers_are_dropped(self):
        df = pd.DataFrame({"browser": ["chrome", "firefox"], "users": ["10", "lots"]})

        result = run_pie_chart(form_data(), df=df)

        self.assertIsNotNone(result["plotly_figure"])
        self.assertEqual(list(traces(result)[0]["labels"]), ["chrome"])

    def test_a_loader_error_reaches_the_panel(self):
        result = run_pie_chart(form_data(), df=None, err={"message": "No parent data."})

        self.assertEqual(result["message"], "No parent data.")


class FigureTests(SimpleTestCase):
    def test_a_pie_trace_is_produced(self):
        result = run_pie_chart(form_data())

        self.assertEqual(len(traces(result)), 1)
        self.assertEqual(traces(result)[0]["type"], "pie")

    def test_the_labels_reach_the_trace(self):
        result = run_pie_chart(form_data())

        self.assertEqual(list(traces(result)[0]["labels"]), ["chrome", "firefox", "safari"])

    def test_a_hole_turns_the_pie_into_a_donut(self):
        self.assertEqual(traces(run_pie_chart(form_data(hole=0.4)))[0]["hole"], 0.4)

    def test_the_text_options_reach_the_trace(self):
        result = run_pie_chart(form_data(
            textposition="inside", textinfo="label+value", hoverinfo="all",
        ))

        trace = traces(result)[0]
        self.assertEqual(trace["textposition"], "inside")
        self.assertEqual(trace["textinfo"], "label+value")
        self.assertEqual(trace["hoverinfo"], "all")

    def test_the_title_names_both_columns(self):
        self.assertEqual(title_text(run_pie_chart(form_data())), "users by browser")

    def test_the_backgrounds_are_transparent(self):
        layout = run_pie_chart(form_data())["plotly_figure"]["layout"]

        self.assertEqual(layout["paper_bgcolor"], "rgba(0,0,0,0)")


class ResultTests(SimpleTestCase):
    def test_the_result_describes_what_was_plotted(self):
        result = run_pie_chart(form_data(theme="plotly", hole=0.3))

        self.assertEqual(result["labels_column"], "browser")
        self.assertEqual(result["values_column"], "users")
        self.assertEqual(result["theme"], "plotly")
        self.assertEqual(result["hole"], 0.3)

    def test_the_columns_are_also_reported_under_the_generic_axis_names(self):
        """The shared panel shell reads x_column/y_column whichever chart it hosts."""
        result = run_pie_chart(form_data())

        self.assertEqual(result["x_column"], "browser")
        self.assertEqual(result["y_column"], "users")

    def test_the_figure_is_mirrored_under_both_keys(self):
        result = run_pie_chart(form_data())

        self.assertEqual(result["figure"], result["plotly_figure"])

    def test_the_upstream_stats_are_kept_when_the_panel_sent_them(self):
        result = run_pie_chart(form_data(input_data={"stats": {"rows": 3}}))

        self.assertEqual(result["upstream_stats"], {"rows": 3})
