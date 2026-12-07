"""
Coverage for the Bar Chart node: the Generate path from posted formData to the
Plotly JSON that BarChart.vue hands to Plotly.react.

Bar chart is the only chart node that looks the NodeItem up itself, so both the
lookup and the upstream dataframe load are stubbed — everything else here is the
node's own validation and figure building.
"""
from unittest import mock

import pandas as pd
from django.test import SimpleTestCase

from node_editor.models import NodeItem
from node_editor.tests.visualization.helpers import (
    patch_input,
    title_text,
    trace_values,
    traces,
)
from node_editor.utils.visualization import bar_chart as bar_chart_module
from node_editor.utils.visualization.bar_chart import bar_chart

SALES = pd.DataFrame({
    "region": ["US", "EU", "AF"],
    "revenue": [10.0, 20.0, 5.0],
    "units": [1, 2, 3],
})


def _node_item_stub(side_effect=None):
    stub = mock.MagicMock()
    stub.DoesNotExist = NodeItem.DoesNotExist
    if side_effect is not None:
        stub.objects.get.side_effect = side_effect
    else:
        stub.objects.get.return_value = mock.MagicMock(
            id=1, html_id="viz1", parent_id=None, parent=None,
        )
    return stub


def run_bar_chart(form_data, *, df=SALES, err=None, lookup_fails=False):
    stub = _node_item_stub(NodeItem.DoesNotExist if lookup_fails else None)
    with mock.patch.object(bar_chart_module, "NodeItem", stub), \
            patch_input(bar_chart_module, df, err):
        return bar_chart(form_data)


def form_data(**overrides):
    payload = {"node_item_id": 1, "x_column": "region", "y_column": "revenue"}
    payload.update(overrides)
    return payload


class NodeLookupTests(SimpleTestCase):
    def test_a_payload_with_no_node_id_is_a_hard_error(self):
        """A missing node id is a bug in the caller, not a user mistake."""
        with self.assertRaisesRegex(ValueError, "node_item_id is required"):
            run_bar_chart({"x_column": "region", "y_column": "revenue"})

    def test_the_camel_case_node_id_is_accepted(self):
        result = run_bar_chart({"nodeItemId": 1, "x_column": "region", "y_column": "revenue"})

        self.assertIsNotNone(result["plotly_figure"])

    def test_a_node_that_does_not_exist_is_refused_by_id(self):
        with self.assertRaisesRegex(ValueError, "9 does not exist"):
            run_bar_chart(form_data(node_item_id=9), lookup_fails=True)


class ColumnValidationTests(SimpleTestCase):
    """Validation failures come back as a 200 with no figure, not an HTTP 4xx."""

    def test_no_columns_chosen_asks_for_both(self):
        result = run_bar_chart({"node_item_id": 1})

        self.assertEqual(result["message"], "x_column and y_column are required.")
        self.assertIsNone(result["plotly_figure"])

    def test_a_missing_y_column_asks_for_both(self):
        result = run_bar_chart(form_data(y_column=None))

        self.assertEqual(result["message"], "x_column and y_column are required.")

    def test_a_blank_column_counts_as_not_chosen(self):
        self.assertEqual(
            run_bar_chart(form_data(x_column="   "))["message"],
            "x_column and y_column are required.",
        )

    def test_the_same_column_twice_is_refused(self):
        result = run_bar_chart(form_data(y_column="region"))

        self.assertEqual(result["message"], "X and Y columns must be different.")

    def test_the_camel_case_column_keys_are_accepted(self):
        result = run_bar_chart({"node_item_id": 1, "xColumn": "region", "yColumn": "revenue"})

        self.assertEqual(result["x_column"], "region")
        self.assertEqual(result["y_column"], "revenue")

    def test_column_names_are_trimmed_before_use(self):
        result = run_bar_chart(form_data(x_column=" region ", y_column=" revenue "))

        self.assertEqual(result["x_column"], "region")
        self.assertIsNotNone(result["plotly_figure"])

    def test_a_column_missing_from_the_data_is_named(self):
        result = run_bar_chart(form_data(x_column="profit"))

        self.assertEqual(result["message"], 'Column not found in data: "profit"')
        self.assertIsNone(result["plotly_figure"])

    def test_a_missing_y_column_is_named_too(self):
        self.assertEqual(
            run_bar_chart(form_data(y_column="profit"))["message"],
            'Column not found in data: "profit"',
        )

    def test_the_data_that_did_load_is_still_described(self):
        """The panel keeps its column pickers usable after a bad choice."""
        result = run_bar_chart(form_data(x_column="profit"))

        self.assertEqual(result["stats"]["rows"], 3)
        self.assertEqual(result["stats"]["column_names"], ["region", "revenue", "units"])


class InputLoadTests(SimpleTestCase):
    def test_a_loader_error_message_reaches_the_panel(self):
        result = run_bar_chart(
            form_data(), df=None, err={"message": "Parquet file is missing.", "error": "not_found"},
        )

        self.assertEqual(result["message"], "Parquet file is missing.")
        self.assertEqual(result["error"], "not_found")
        self.assertIsNone(result["plotly_figure"])

    def test_an_error_with_only_a_code_still_says_something(self):
        result = run_bar_chart(form_data(), df=None, err={"error": "no_parent"})

        self.assertEqual(result["message"], "no_parent")

    def test_an_empty_error_falls_back_to_a_generic_message(self):
        result = run_bar_chart(form_data(), df=None, err={})

        self.assertEqual(result["message"], "Failed to load input data.")

    def test_no_frame_and_no_error_is_still_reported(self):
        result = run_bar_chart(form_data(), df=None)

        self.assertEqual(result["message"], "Failed to load input data.")


class EmptyDataTests(SimpleTestCase):
    def test_rows_that_are_all_null_leave_nothing_to_plot(self):
        df = pd.DataFrame({"region": ["US", None], "revenue": [None, 2.0]})

        result = run_bar_chart(form_data(), df=df)

        self.assertEqual(
            result["message"],
            "No rows remain after removing null values in the selected columns.",
        )
        self.assertIsNone(result["plotly_figure"])

    def test_a_partly_null_column_still_plots_the_rows_that_remain(self):
        df = pd.DataFrame({"region": ["US", None], "revenue": [1.0, 2.0]})

        result = run_bar_chart(form_data(), df=df)

        self.assertIsNotNone(result["plotly_figure"])


class FigureTests(SimpleTestCase):
    def test_a_bar_trace_is_produced(self):
        result = run_bar_chart(form_data())

        self.assertEqual(len(traces(result)), 1)
        self.assertEqual(traces(result)[0]["type"], "bar")

    def test_the_chosen_columns_become_the_trace_data(self):
        result = run_bar_chart(form_data())

        trace = traces(result)[0]
        self.assertEqual(trace_values(trace, "x"), ["US", "EU", "AF"])
        self.assertEqual(trace_values(trace, "y"), [10.0, 20.0, 5.0])

    def test_the_title_names_both_columns(self):
        self.assertEqual(title_text(run_bar_chart(form_data())), "revenue × region")

    def test_the_figure_is_mirrored_under_both_keys(self):
        """`figure` is the legacy key; the panel reads `plotly_figure`."""
        result = run_bar_chart(form_data())

        self.assertEqual(result["figure"], result["plotly_figure"])

    def test_the_backgrounds_are_transparent_so_the_panel_theme_shows_through(self):
        layout = run_bar_chart(form_data())["plotly_figure"]["layout"]

        self.assertEqual(layout["paper_bgcolor"], "rgba(0,0,0,0)")
        self.assertEqual(layout["plot_bgcolor"], "rgba(0,0,0,0)")

    def test_the_figure_is_plain_json_ready_for_the_response(self):
        result = run_bar_chart(form_data())

        self.assertIsInstance(result["plotly_figure"], dict)
        self.assertIsInstance(result["plotly_figure"]["data"], list)


class ThemeTests(SimpleTestCase):
    def test_the_chosen_theme_is_echoed_back(self):
        self.assertEqual(run_bar_chart(form_data(theme="seaborn"))["theme"], "seaborn")

    def test_an_unknown_theme_falls_back_instead_of_failing_the_build(self):
        self.assertEqual(run_bar_chart(form_data(theme="midnight"))["theme"], "plotly_dark")

    def test_none_builds_a_figure_without_a_named_template(self):
        result = run_bar_chart(form_data(theme="none"))

        self.assertEqual(result["theme"], "none")
        self.assertEqual(len(traces(result)), 1)


class ResultTests(SimpleTestCase):
    def test_the_result_describes_what_was_plotted(self):
        result = run_bar_chart(form_data(theme="plotly"))

        self.assertEqual(result["x_column"], "region")
        self.assertEqual(result["y_column"], "revenue")
        self.assertEqual(result["theme"], "plotly")
        self.assertEqual(result["stats"]["rows"], 3)

    def test_the_upstream_stats_are_kept_when_the_panel_sent_them(self):
        result = run_bar_chart(form_data(input_data={"stats": {"rows": 99}}))

        self.assertEqual(result["upstream_stats"], {"rows": 99})

    def test_nothing_is_invented_when_no_upstream_stats_were_sent(self):
        self.assertNotIn("upstream_stats", run_bar_chart(form_data()))
