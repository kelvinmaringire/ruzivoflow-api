"""
Coverage for the Aggregation node's transform: group-by rules, time bucketing,
calculated columns, and the post-aggregation filter/sort/limit.

Two shapes of payload reach these functions — the editor's camelCase and the
saved snake_case — and the node has two modes (group-by and pivot) selected by
either a modern `aggregation_mode` or a legacy `pivot_mode` flag, so the mode
resolution is worth pinning on its own.
"""
import pandas as pd
from django.test import SimpleTestCase

from node_editor.utils.data.aggregation import (
    _apply_custom_expressions,
    _build_named_aggs,
    _flatten_columns,
    _is_pivot_mode,
    _normalize_op,
    _post_process,
    _run_groupby_agg,
    _truthy,
)


SALES = pd.DataFrame({
    "region": ["US", "US", "EU", "EU", "EU"],
    "channel": ["web", "shop", "web", "web", "shop"],
    "revenue": [10.0, 20.0, 5.0, 15.0, 30.0],
    "units": [1, 2, 1, 3, 4],
})


class TruthyTests(SimpleTestCase):
    def test_the_flags_a_form_can_send(self):
        for raw in (True, 1, "1", "true", "TRUE", "yes", "on"):
            self.assertTrue(_truthy(raw), raw)
        for raw in (False, None, 0, "0", "false", "no", "off", ""):
            self.assertFalse(_truthy(raw), raw)


class PivotModeTests(SimpleTestCase):
    def test_the_modern_mode_field_selects_pivot(self):
        self.assertTrue(_is_pivot_mode({"aggregation_mode": "pivot"}))

    def test_the_modern_mode_field_selects_group_by(self):
        for raw in ("groupby", "group_by", "group", "GROUP-BY"):
            self.assertFalse(_is_pivot_mode({"aggregation_mode": raw}), raw)

    def test_the_camel_case_field_is_accepted(self):
        self.assertTrue(_is_pivot_mode({"aggregationMode": "pivot"}))

    def test_a_legacy_payload_still_selects_pivot(self):
        self.assertTrue(_is_pivot_mode({"pivot_mode": True}))
        self.assertTrue(_is_pivot_mode({"pivotMode": "yes"}))

    def test_the_modern_field_wins_over_the_legacy_flag(self):
        self.assertFalse(_is_pivot_mode({"aggregation_mode": "groupby", "pivot_mode": True}))

    def test_an_unrecognised_mode_falls_through_to_the_legacy_flag(self):
        self.assertTrue(_is_pivot_mode({"aggregation_mode": "sideways", "pivot_mode": True}))

    def test_nothing_set_means_group_by(self):
        self.assertFalse(_is_pivot_mode({}))


class NormalizeOpTests(SimpleTestCase):
    def test_the_common_operations_are_recognised(self):
        for raw in ("sum", "SUM", " Sum "):
            self.assertEqual(_normalize_op(raw), "sum")

    def test_a_missing_operation_is_refused(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            _normalize_op(None)

    def test_an_unsupported_operation_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "teleport"):
            _normalize_op("teleport")


class BuildNamedAggsTests(SimpleTestCase):
    def test_a_rule_without_an_output_name_gets_column_op(self):
        named = _build_named_aggs([{"column": "revenue", "operation": "sum"}], SALES)

        self.assertEqual(list(named), ["revenue_sum"])

    def test_an_explicit_output_name_is_used(self):
        named = _build_named_aggs(
            [{"column": "revenue", "operation": "sum", "output_column": "total"}], SALES,
        )

        self.assertEqual(list(named), ["total"])

    def test_the_camel_case_output_key_is_accepted(self):
        named = _build_named_aggs(
            [{"column": "revenue", "operation": "sum", "outputColumn": "total"}], SALES,
        )

        self.assertEqual(list(named), ["total"])

    def test_two_rules_that_would_share_a_name_are_suffixed(self):
        named = _build_named_aggs([
            {"column": "revenue", "operation": "sum"},
            {"column": "revenue", "operation": "sum"},
        ], SALES)

        self.assertEqual(list(named), ["revenue_sum", "revenue_sum_1"])

    def test_a_rule_with_no_column_is_refused_by_position(self):
        with self.assertRaisesRegex(ValueError, "rule #1"):
            _build_named_aggs([{"operation": "sum"}], SALES)

    def test_an_unknown_column_points_at_calculated_columns(self):
        """The usual cause is a rule referring to a column the user meant to
        calculate first."""
        with self.assertRaisesRegex(ValueError, "Calculated columns"):
            _build_named_aggs([{"column": "profit", "operation": "sum"}], SALES)

    def test_at_least_one_rule_is_required(self):
        with self.assertRaisesRegex(ValueError, "at least one aggregation rule"):
            _build_named_aggs([], SALES)


class GroupByTests(SimpleTestCase):
    def rules(self, **overrides):
        payload = {
            "group_by": ["region"],
            "aggregation_rules": [{"column": "revenue", "operation": "sum"}],
        }
        payload.update(overrides)
        return payload

    def test_one_row_per_group(self):
        out = _run_groupby_agg(SALES, self.rules())

        self.assertEqual(sorted(out["region"]), ["EU", "US"])
        self.assertEqual(len(out), 2)

    def test_the_aggregate_is_computed_per_group(self):
        out = _run_groupby_agg(SALES, self.rules()).set_index("region")

        self.assertEqual(out.loc["US", "revenue_sum"], 30.0)
        self.assertEqual(out.loc["EU", "revenue_sum"], 50.0)

    def test_grouping_on_several_columns(self):
        out = _run_groupby_agg(SALES, self.rules(group_by=["region", "channel"]))

        self.assertEqual(len(out), 4)

    def test_a_single_group_column_may_be_a_bare_string(self):
        out = _run_groupby_agg(SALES, self.rules(group_by="region"))

        self.assertEqual(len(out), 2)

    def test_several_rules_produce_several_columns(self):
        out = _run_groupby_agg(SALES, self.rules(aggregation_rules=[
            {"column": "revenue", "operation": "sum"},
            {"column": "units", "operation": "max"},
        ]))

        self.assertIn("revenue_sum", out.columns)
        self.assertIn("units_max", out.columns)

    def test_the_camel_case_payload_works_the_same(self):
        out = _run_groupby_agg(SALES, {
            "groupBy": ["region"],
            "aggregationRules": [{"column": "revenue", "operation": "sum"}],
        })

        self.assertEqual(len(out), 2)

    def test_the_group_key_becomes_a_column_not_an_index(self):
        out = _run_groupby_agg(SALES, self.rules())

        self.assertIn("region", out.columns)
        self.assertEqual(list(out.index), [0, 1])

    def test_rows_with_a_null_group_key_are_kept_as_their_own_group(self):
        df = pd.DataFrame({"region": ["US", None], "revenue": [1.0, 2.0]})

        out = _run_groupby_agg(df, self.rules())

        self.assertEqual(len(out), 2)

    def test_grouping_by_nothing_is_refused(self):
        with self.assertRaisesRegex(ValueError, "at least one group_by column"):
            _run_groupby_agg(SALES, self.rules(group_by=[]))

    def test_an_unknown_group_column_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "nope"):
            _run_groupby_agg(SALES, self.rules(group_by=["nope"]))

    def test_rules_must_be_a_list(self):
        with self.assertRaisesRegex(ValueError, "must be a list"):
            _run_groupby_agg(SALES, self.rules(aggregation_rules={"column": "revenue"}))


class TimeBucketTests(SimpleTestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "day": pd.to_datetime([
                "2026-01-01", "2026-01-01", "2026-01-08", "2026-02-03",
            ]),
            "region": ["US", "US", "US", "US"],
            "revenue": [1.0, 2.0, 4.0, 8.0],
        })
        self.rules = [{"column": "revenue", "operation": "sum"}]

    def test_bucketing_by_day_collapses_same_day_rows(self):
        out = _run_groupby_agg(self.df, {
            "time_bucket_column": "day",
            "time_bucket": "day",
            "aggregation_rules": self.rules,
        })

        # The two 2026-01-01 rows become one bucket.
        first_day = out.loc[out["day"] == pd.Timestamp("2026-01-01"), "revenue_sum"]
        self.assertEqual(first_day.iloc[0], 3.0)

    def test_daily_buckets_span_the_whole_period_including_empty_days(self):
        """pd.Grouper resamples across the full range, so a day with no rows
        still gets a bucket — a continuous axis for the chart downstream."""
        out = _run_groupby_agg(self.df, {
            "time_bucket_column": "day",
            "time_bucket": "day",
            "aggregation_rules": self.rules,
        })

        span_days = (self.df["day"].max() - self.df["day"].min()).days + 1
        self.assertEqual(len(out), span_days)
        self.assertEqual(out["revenue_sum"].sum(), 15.0)

    def test_bucketing_by_month(self):
        out = _run_groupby_agg(self.df, {
            "time_bucket_column": "day",
            "time_bucket": "month",
            "aggregation_rules": self.rules,
        })

        self.assertEqual(len(out), 2)
        self.assertEqual(sorted(out["revenue_sum"]), [7.0, 8.0])

    def test_bucketing_needs_no_separate_group_by(self):
        """Time bucketing is itself the grouping."""
        out = _run_groupby_agg(self.df, {
            "time_bucket_column": "day",
            "time_bucket": "day",
            "aggregation_rules": self.rules,
        })

        self.assertTrue(len(out) > 0)

    def test_a_group_column_can_be_combined_with_the_bucket(self):
        out = _run_groupby_agg(self.df, {
            "group_by": ["region"],
            "time_bucket_column": "day",
            "time_bucket": "month",
            "aggregation_rules": self.rules,
        })

        self.assertIn("region", out.columns)
        self.assertEqual(len(out), 2)

    def test_naming_the_time_column_twice_does_not_double_group_it(self):
        out = _run_groupby_agg(self.df, {
            "group_by": ["day"],
            "time_bucket_column": "day",
            "time_bucket": "month",
            "aggregation_rules": self.rules,
        })

        self.assertEqual(len(out), 2)

    def test_a_bucket_without_a_column_is_refused(self):
        with self.assertRaisesRegex(ValueError, "requires time_bucket_column"):
            _run_groupby_agg(self.df, {"time_bucket": "day", "aggregation_rules": self.rules})

    def test_an_unknown_time_column_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not found"):
            _run_groupby_agg(self.df, {
                "time_bucket_column": "nope",
                "time_bucket": "day",
                "aggregation_rules": self.rules,
            })

    def test_an_unsupported_bucket_names_the_ones_that_work(self):
        with self.assertRaisesRegex(ValueError, "day, week, or month"):
            _run_groupby_agg(self.df, {
                "time_bucket_column": "day",
                "time_bucket": "fortnight",
                "aggregation_rules": self.rules,
            })


class CustomExpressionTests(SimpleTestCase):
    def test_a_calculated_column_is_added(self):
        out = _apply_custom_expressions(
            SALES, [{"output_column": "unit_price", "expression": "revenue / units"}],
        )

        self.assertEqual(out["unit_price"].iloc[0], 10.0)

    def test_a_later_expression_can_use_an_earlier_one(self):
        out = _apply_custom_expressions(SALES, [
            {"output_column": "double", "expression": "revenue * 2"},
            {"output_column": "quad", "expression": "double * 2"},
        ])

        self.assertEqual(out["quad"].iloc[0], 40.0)

    def test_the_camel_case_output_key_is_accepted(self):
        out = _apply_custom_expressions(
            SALES, [{"outputColumn": "double", "expression": "revenue * 2"}],
        )

        self.assertIn("double", out.columns)

    def test_rows_missing_a_name_or_expression_are_skipped(self):
        out = _apply_custom_expressions(SALES, [
            {"output_column": "", "expression": "revenue * 2"},
            {"output_column": "x", "expression": "   "},
        ])

        self.assertEqual(list(out.columns), list(SALES.columns))

    def test_nothing_to_do_returns_the_frame_unchanged(self):
        self.assertIs(_apply_custom_expressions(SALES, None), SALES)
        self.assertIs(_apply_custom_expressions(SALES, []), SALES)

    def test_a_broken_expression_names_the_column_it_was_for(self):
        with self.assertRaisesRegex(ValueError, "unit_price"):
            _apply_custom_expressions(
                SALES, [{"output_column": "unit_price", "expression": "revenue / nope"}],
            )

    def test_the_input_frame_is_left_untouched(self):
        before = SALES.copy(deep=True)

        _apply_custom_expressions(SALES, [{"output_column": "d", "expression": "revenue * 2"}])

        pd.testing.assert_frame_equal(SALES, before)


class PostProcessTests(SimpleTestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "region": ["US", "EU", "AF"],
            "total": [30.0, 50.0, 10.0],
        })

    def test_sorting_ascending_by_default(self):
        out = _post_process(self.df, {"sort_column": "total"})

        self.assertEqual(list(out["total"]), [10.0, 30.0, 50.0])

    def test_sorting_descending_on_request(self):
        out = _post_process(self.df, {"sort_column": "total", "sort_descending": True})

        self.assertEqual(list(out["total"]), [50.0, 30.0, 10.0])

    def test_limiting_the_row_count(self):
        out = _post_process(self.df, {"sort_column": "total", "sort_descending": True, "limit_rows": 2})

        self.assertEqual(list(out["region"]), ["EU", "US"])

    def test_a_limit_of_zero_or_less_is_ignored(self):
        out = _post_process(self.df, {"limit_rows": 0})

        self.assertEqual(len(out), 3)

    def test_filtering_the_aggregated_rows(self):
        out = _post_process(self.df, {"post_aggregation_filter": "total > 20"})

        self.assertEqual(sorted(out["region"]), ["EU", "US"])

    def test_the_camel_case_keys_are_accepted(self):
        out = _post_process(self.df, {"sortColumn": "total", "sortDescending": True, "limitRows": 1})

        self.assertEqual(list(out["region"]), ["EU"])

    def test_the_index_is_reset_after_sorting(self):
        out = _post_process(self.df, {"sort_column": "total"})

        self.assertEqual(list(out.index), [0, 1, 2])

    def test_an_unknown_sort_column_is_refused(self):
        with self.assertRaisesRegex(ValueError, "sort_column not found"):
            _post_process(self.df, {"sort_column": "nope"})

    def test_a_broken_filter_is_reported_as_invalid(self):
        with self.assertRaisesRegex(ValueError, "post_aggregation_filter is invalid"):
            _post_process(self.df, {"post_aggregation_filter": "total >"})

    def test_a_non_integer_limit_is_refused(self):
        with self.assertRaisesRegex(ValueError, "limit_rows must be an integer"):
            _post_process(self.df, {"limit_rows": "many"})

    def test_no_options_leaves_the_rows_alone(self):
        out = _post_process(self.df, {})

        self.assertEqual(list(out["region"]), ["US", "EU", "AF"])


class FlattenColumnsTests(SimpleTestCase):
    """Pivot output arrives with a MultiIndex header that has to become flat
    strings before it can be written to Parquet."""

    def test_a_plain_header_is_left_alone(self):
        df = pd.DataFrame({"a": [1]})

        self.assertIs(_flatten_columns(df), df)

    def test_multiindex_levels_are_joined_with_underscores(self):
        df = pd.DataFrame([[1, 2]], columns=pd.MultiIndex.from_tuples(
            [("revenue", "US"), ("revenue", "EU")],
        ))

        out = _flatten_columns(df)

        self.assertEqual(list(out.columns), ["revenue_US", "revenue_EU"])

    def test_empty_levels_are_dropped_from_the_name(self):
        df = pd.DataFrame([[1]], columns=pd.MultiIndex.from_tuples([("revenue", "")]))

        out = _flatten_columns(df)

        self.assertEqual(list(out.columns), ["revenue"])

    def test_names_that_collide_after_flattening_are_suffixed(self):
        df = pd.DataFrame([[1, 2]], columns=pd.MultiIndex.from_tuples(
            [("revenue", "US"), ("revenue_US", "")],
        ))

        out = _flatten_columns(df)

        self.assertEqual(list(out.columns), ["revenue_US", "revenue_US_1"])
