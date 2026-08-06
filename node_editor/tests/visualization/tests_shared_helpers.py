"""
The payload helpers every chart node carries a copy of: `_pick`, `_empty_stats`,
`_soft_error`, `_stats_from_df` and `_resolve_theme`.

They were duplicated per module rather than shared, so each node could drift on
its own. The contract is pinned here once across all eight: a panel that saves
`theme` — or posts camelCase because it came straight from the editor — must be
read the same way whichever chart it belongs to.
"""
import pandas as pd
from django.test import SimpleTestCase

from node_editor.tests.visualization.helpers import CHART_MODULES


class PickTests(SimpleTestCase):
    def test_the_first_key_that_is_present_wins(self):
        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                self.assertEqual(module._pick({"a": 1, "b": 2}, "a", "b"), 1)

    def test_a_later_key_is_used_when_the_first_is_absent(self):
        """This is how the saved snake_case name falls back to the editor's camelCase."""
        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                self.assertEqual(module._pick({"bColumn": 2}, "b_column", "bColumn"), 2)

    def test_a_key_explicitly_set_to_none_is_skipped(self):
        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                self.assertEqual(module._pick({"a": None, "b": 2}, "a", "b"), 2)

    def test_nothing_found_gives_the_default(self):
        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                self.assertIsNone(module._pick({}, "a"))
                self.assertEqual(module._pick({}, "a", default="fallback"), "fallback")

    def test_a_falsy_value_is_still_a_value(self):
        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                self.assertEqual(module._pick({"a": 0}, "a", default=9), 0)
                self.assertEqual(module._pick({"a": ""}, "a", default="x"), "")


class EmptyStatsTests(SimpleTestCase):
    def test_the_shape_the_panel_expects_when_there_is_no_data(self):
        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                self.assertEqual(
                    module._empty_stats(),
                    {"rows": 0, "columns": 0, "column_names": []},
                )


class StatsFromDataFrameTests(SimpleTestCase):
    def test_the_frame_is_described_for_the_panel(self):
        df = pd.DataFrame({"region": ["US"], "revenue": [1.0]})

        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                self.assertEqual(
                    module._stats_from_df(df),
                    {"rows": 1, "columns": 2, "column_names": ["region", "revenue"]},
                )

    def test_an_empty_frame_still_reports_its_columns(self):
        df = pd.DataFrame({"region": [], "revenue": []})

        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                stats = module._stats_from_df(df)

                self.assertEqual(stats["rows"], 0)
                self.assertEqual(stats["column_names"], ["region", "revenue"])


class SoftErrorTests(SimpleTestCase):
    """
    Validation failures come back as a normal 200 with `plotly_figure: null`,
    never an HTTP 4xx — the panel shows the message and keeps the form open.
    """

    def test_the_message_is_carried_with_no_figure(self):
        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                out = module._soft_error("Pick a column.")

                self.assertEqual(out["message"], "Pick a column.")
                self.assertIsNone(out["plotly_figure"])
                self.assertIsNone(out["figure"])

    def test_stats_default_to_empty_so_the_panel_can_read_them(self):
        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                self.assertEqual(module._soft_error("nope")["stats"], module._empty_stats())

    def test_known_stats_are_kept_when_the_data_did_load(self):
        stats = {"rows": 3, "columns": 1, "column_names": ["a"]}

        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                self.assertEqual(module._soft_error("nope", stats=stats)["stats"], stats)

    def test_extra_context_is_echoed_back_to_the_panel(self):
        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                out = module._soft_error("nope", x_column="region", theme="plotly")

                self.assertEqual(out["x_column"], "region")
                self.assertEqual(out["theme"], "plotly")


class ResolveThemeTests(SimpleTestCase):
    def test_the_default_is_one_of_the_accepted_themes(self):
        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                self.assertIn(module.DEFAULT_THEME, module.VALID_THEMES)

    def test_every_accepted_theme_survives_the_round_trip(self):
        for name, module in CHART_MODULES:
            for theme in sorted(module.VALID_THEMES):
                with self.subTest(node=name, theme=theme):
                    self.assertEqual(module._resolve_theme({"theme": theme}), theme)

    def test_the_camel_case_and_prefixed_keys_are_accepted(self):
        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                self.assertEqual(module._resolve_theme({"plotly_theme": "plotly"}), "plotly")
                self.assertEqual(module._resolve_theme({"plotlyTheme": "plotly"}), "plotly")

    def test_surrounding_whitespace_is_trimmed(self):
        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                self.assertEqual(module._resolve_theme({"theme": "  plotly  "}), "plotly")

    def test_an_unknown_theme_falls_back_rather_than_reaching_plotly(self):
        """An unknown template name would make Plotly raise on update_layout."""
        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                self.assertEqual(
                    module._resolve_theme({"theme": "midnight"}), module.DEFAULT_THEME,
                )

    def test_a_non_string_theme_falls_back(self):
        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                for raw in (7, True, ["plotly"], {"name": "plotly"}):
                    self.assertEqual(module._resolve_theme({"theme": raw}), module.DEFAULT_THEME)

    def test_nothing_saved_gives_the_default(self):
        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                self.assertEqual(module._resolve_theme({}), module.DEFAULT_THEME)
                self.assertEqual(module._resolve_theme({"theme": None}), module.DEFAULT_THEME)

    def test_none_is_offered_as_an_explicit_no_template_choice(self):
        for name, module in CHART_MODULES:
            with self.subTest(node=name):
                self.assertIn("none", module.VALID_THEMES)
                self.assertEqual(module._resolve_theme({"theme": "none"}), "none")
