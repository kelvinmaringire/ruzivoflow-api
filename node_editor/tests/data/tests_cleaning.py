"""
Coverage for the Cleaning node's pipeline steps.

Every step is configured from a saved JSON pipeline, so each config key is
accepted in both snake_case (what the backend writes) and camelCase (what the
editor sends), and booleans arrive as real booleans, strings, or 0/1 toggles.
A step only runs when it is explicitly enabled — a saved pipeline carries the
steps the user switched off too.
"""
import numpy as np
import pandas as pd
from django.test import SimpleTestCase

from node_editor.utils.data.cleaning import (
    _coerce_bool,
    _column_name_list,
    _normalize_case_mode,
    _run_pipeline,
    _step_column_names,
    _step_duplicates,
    _step_is_enabled,
    _step_missing_values,
    _step_outliers,
    _step_text_clean,
    _to_snake_case,
)


def step(name, enabled=True, **config):
    return {"step": name, "enabled": enabled, "config": config}


class CoerceBoolTests(SimpleTestCase):
    def test_real_booleans_pass_through(self):
        self.assertTrue(_coerce_bool(True))
        self.assertFalse(_coerce_bool(False))

    def test_the_strings_a_form_posts_are_understood(self):
        for truthy in ("1", "true", "TRUE", "yes", "on", " True "):
            self.assertTrue(_coerce_bool(truthy), truthy)
        for falsy in ("0", "false", "no", "off", ""):
            self.assertFalse(_coerce_bool(falsy), falsy)

    def test_numeric_toggles_are_understood(self):
        self.assertTrue(_coerce_bool(1))
        self.assertFalse(_coerce_bool(0))
        self.assertTrue(_coerce_bool(np.int64(1)))

    def test_an_unrecognised_string_falls_back_to_the_default(self):
        self.assertFalse(_coerce_bool("maybe", default=False))
        self.assertTrue(_coerce_bool("maybe", default=True))

    def test_none_takes_the_default(self):
        self.assertTrue(_coerce_bool(None, default=True))


class StepIsEnabledTests(SimpleTestCase):
    def test_a_step_runs_only_when_switched_on(self):
        self.assertTrue(_step_is_enabled({"enabled": True}))
        self.assertFalse(_step_is_enabled({"enabled": False}))

    def test_the_camel_case_flag_the_editor_sends_is_accepted(self):
        self.assertTrue(_step_is_enabled({"isEnabled": True}))
        self.assertTrue(_step_is_enabled({"is_enabled": "yes"}))

    def test_a_step_with_no_flag_stays_off(self):
        """Opt-in rather than opt-out: an unflagged step must not silently run."""
        self.assertFalse(_step_is_enabled({"step": "duplicates"}))

    def test_a_non_dict_entry_is_not_a_step(self):
        self.assertFalse(_step_is_enabled("duplicates"))


class ColumnNameListTests(SimpleTestCase):
    def test_a_list_is_cleaned_up(self):
        self.assertEqual(_column_name_list([" a ", "b", None, "  "]), ["a", "b"])

    def test_a_delimited_string_is_split(self):
        self.assertEqual(_column_name_list("a, b;c\nd"), ["a", "b", "c", "d"])

    def test_nothing_named_is_an_empty_list(self):
        self.assertEqual(_column_name_list(None), [])
        self.assertEqual(_column_name_list(""), [])


class SnakeCaseTests(SimpleTestCase):
    def test_spaces_and_dashes_become_underscores(self):
        self.assertEqual(_to_snake_case("First Name"), "first_name")
        self.assertEqual(_to_snake_case("first-name"), "first_name")

    def test_punctuation_is_dropped(self):
        self.assertEqual(_to_snake_case("Revenue ($)"), "revenue")

    def test_runs_of_separators_collapse(self):
        self.assertEqual(_to_snake_case("a   b--c"), "a_b_c")

    def test_leading_and_trailing_underscores_are_trimmed(self):
        self.assertEqual(_to_snake_case("  _Total_  "), "total")


class DuplicateStepTests(SimpleTestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "email": ["a@x.com", "a@x.com", "b@x.com"],
            "visits": [1, 2, 3],
        })

    def test_whole_row_duplicates_are_removed_by_default(self):
        df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})

        out = _step_duplicates(df, {})

        self.assertEqual(len(out), 2)

    def test_rows_differing_in_any_column_are_kept(self):
        out = _step_duplicates(self.df, {"mode": "all"})

        self.assertEqual(len(out), 3)

    def test_subset_mode_dedupes_on_the_named_columns_only(self):
        out = _step_duplicates(self.df, {"mode": "subset", "subset_columns": ["email"]})

        self.assertEqual(list(out["email"]), ["a@x.com", "b@x.com"])

    def test_the_first_occurrence_is_the_one_kept(self):
        out = _step_duplicates(self.df, {"mode": "subset", "subset_columns": ["email"]})

        self.assertEqual(list(out["visits"]), [1, 3])

    def test_the_subset_can_be_given_as_a_comma_separated_string(self):
        out = _step_duplicates(self.df, {"mode": "subset", "subset": "email"})

        self.assertEqual(len(out), 2)

    def test_the_camel_case_key_is_accepted(self):
        out = _step_duplicates(self.df, {"mode": "subset", "subsetColumns": ["email"]})

        self.assertEqual(len(out), 2)

    def test_subset_mode_without_columns_is_refused(self):
        with self.assertRaisesRegex(ValueError, "at least one column"):
            _step_duplicates(self.df, {"mode": "subset"})

    def test_an_unknown_subset_column_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "nope"):
            _step_duplicates(self.df, {"mode": "subset", "subset_columns": ["nope"]})

    def test_the_index_is_reset_so_downstream_nodes_see_0_n(self):
        out = _step_duplicates(self.df, {"mode": "subset", "subset_columns": ["email"]})

        self.assertEqual(list(out.index), [0, 1])


class MissingValueStepTests(SimpleTestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "score": [10.0, None, 20.0, None],
            "label": ["a", None, "a", "b"],
        })

    def test_drop_rows_keeps_only_complete_rows(self):
        out = _step_missing_values(self.df, {"strategy": "drop_rows"})

        self.assertEqual(len(out), 2)
        self.assertEqual(list(out["score"]), [10.0, 20.0])

    def test_fill_mean_fills_numeric_columns_only(self):
        out = _step_missing_values(self.df, {"strategy": "fill_mean"})

        self.assertEqual(list(out["score"]), [10.0, 15.0, 20.0, 15.0])
        # The text column is left for the text steps to handle.
        self.assertTrue(pd.isna(out["label"].iloc[1]))

    def test_fill_median_uses_the_median(self):
        df = pd.DataFrame({"score": [1.0, 2.0, 90.0, None]})

        out = _step_missing_values(df, {"strategy": "fill_median"})

        self.assertEqual(out["score"].iloc[3], 2.0)

    def test_fill_mode_fills_text_columns_too(self):
        out = _step_missing_values(self.df, {"strategy": "fill_mode"})

        self.assertEqual(out["label"].iloc[1], "a")

    def test_fill_constant_coerces_the_value_for_numeric_columns(self):
        out = _step_missing_values(self.df, {"strategy": "fill_constant", "fill_constant_value": "0"})

        self.assertEqual(out["score"].iloc[1], 0)
        self.assertEqual(out["label"].iloc[1], "0")

    def test_forward_and_backward_fill(self):
        forward = _step_missing_values(self.df, {"strategy": "ffill"})
        backward = _step_missing_values(self.df, {"strategy": "bfill"})

        self.assertEqual(forward["score"].iloc[1], 10.0)
        self.assertEqual(backward["score"].iloc[1], 20.0)

    def test_drop_columns_removes_the_emptiest_columns(self):
        df = pd.DataFrame({
            "mostly_null": [1.0, None, None, None],
            "mostly_there": [1.0, 2.0, 3.0, None],
        })

        out = _step_missing_values(df, {"strategy": "drop_columns"})

        self.assertEqual(list(out.columns), ["mostly_there"])

    def test_the_drop_threshold_is_configurable(self):
        df = pd.DataFrame({"half_null": [1.0, None, 2.0, None]})

        kept = _step_missing_values(df, {"strategy": "drop_columns"})
        dropped = _step_missing_values(
            df, {"strategy": "drop_columns", "drop_columns_max_null_fraction": 0.4},
        )

        # Exactly at the default 0.5 threshold the column survives.
        self.assertEqual(list(kept.columns), ["half_null"])
        self.assertEqual(list(dropped.columns), [])

    def test_drop_columns_on_an_empty_frame_does_nothing(self):
        df = pd.DataFrame({"a": pd.Series(dtype="float64")})

        out = _step_missing_values(df, {"strategy": "drop_columns"})

        self.assertEqual(list(out.columns), ["a"])

    def test_an_unsupported_strategy_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Unsupported missing-values strategy"):
            _step_missing_values(self.df, {"strategy": "guess"})


class TextCleanStepTests(SimpleTestCase):
    def setUp(self):
        self.df = pd.DataFrame({"name": ["  Ann  ", "BOB", None], "age": [1, 2, 3]})

    def test_trimming_whitespace(self):
        out = _step_text_clean(self.df, {"trim_whitespace": True, "columns": ["name"]})

        self.assertEqual(out["name"].iloc[0], "Ann")

    def test_case_normalisation(self):
        lower = _step_text_clean(
            self.df, {"case_normalization": "lower", "columns": ["name"]},
        )
        upper = _step_text_clean(
            self.df, {"case_normalization": "upper", "columns": ["name"]},
        )

        self.assertEqual(lower["name"].iloc[1], "bob")
        self.assertEqual(upper["name"].iloc[1], "BOB")

    def test_nulls_are_left_alone(self):
        out = _step_text_clean(self.df, {"trim_whitespace": True, "columns": ["name"]})

        self.assertTrue(pd.isna(out["name"].iloc[2]))

    def test_special_characters_can_be_stripped(self):
        df = pd.DataFrame({"name": ["a-b!c"]})

        out = _step_text_clean(df, {"remove_special_characters": True, "columns": ["name"]})

        self.assertEqual(out["name"].iloc[0], "abc")

    def test_spacing_can_be_standardised(self):
        df = pd.DataFrame({"name": ["a   b"]})

        out = _step_text_clean(df, {"standardize_spacing": True, "columns": ["name"]})

        self.assertEqual(out["name"].iloc[0], "a b")

    def test_the_camel_case_keys_the_editor_sends_are_accepted(self):
        out = _step_text_clean(
            self.df, {"trimWhitespace": True, "caseNormalization": "lower", "textColumns": ["name"]},
        )

        self.assertEqual(out["name"].iloc[0], "ann")

    def test_numeric_columns_are_untouched(self):
        out = _step_text_clean(self.df, {"trim_whitespace": True, "columns": ["name"]})

        self.assertEqual(list(out["age"]), [1, 2, 3])


class ColumnNameStepTests(SimpleTestCase):
    def test_headers_are_snake_cased(self):
        df = pd.DataFrame({"First Name": [1], "Revenue ($)": [2]})

        out = _step_column_names(df, {})

        self.assertEqual(list(out.columns), ["first_name", "revenue"])

    def test_names_that_collide_after_conversion_are_suffixed(self):
        """Two headers can normalise to the same thing; the frame still needs
        unique column names."""
        df = pd.DataFrame([[1, 2]], columns=["First Name", "first-name"])

        out = _step_column_names(df, {})

        self.assertEqual(list(out.columns), ["first_name", "first_name_2"])

    def test_a_header_that_normalises_to_nothing_gets_a_placeholder(self):
        df = pd.DataFrame([[1]], columns=["!!!"])

        out = _step_column_names(df, {})

        self.assertEqual(list(out.columns), ["column"])

    def test_an_unsupported_style_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Unsupported column name style"):
            _step_column_names(pd.DataFrame({"a": [1]}), {"style": "camelCase"})


class OutlierStepTests(SimpleTestCase):
    def setUp(self):
        # 1..10 plus a clear outlier well outside the box-plot fences.
        self.df = pd.DataFrame({"value": [*range(1, 11), 1000]})

    def test_outliers_are_removed_by_the_iqr_rule(self):
        out = _step_outliers(self.df, {"columns": ["value"]})

        self.assertNotIn(1000, list(out["value"]))
        self.assertEqual(len(out), 10)

    def test_a_wider_multiplier_keeps_more(self):
        tight = _step_outliers(self.df, {"columns": ["value"], "iqr_multiplier": 1.5})
        loose = _step_outliers(self.df, {"columns": ["value"], "iqr_multiplier": 1000})

        self.assertLess(len(tight), len(loose))
        self.assertEqual(len(loose), 11)

    def test_nulls_are_not_treated_as_outliers(self):
        df = pd.DataFrame({"value": [1.0, 2.0, 3.0, None]})

        out = _step_outliers(df, {"columns": ["value"]})

        self.assertEqual(len(out), 4)


class RunPipelineTests(SimpleTestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "First Name": ["  Ann  ", "  Ann  ", "Bob"],
            "score": [1.0, 1.0, None],
        })

    def test_steps_run_in_the_order_listed(self):
        """Renaming first means the later step must use the new header."""
        out, _extra = _run_pipeline(self.df, [
            step("column_names"),
            step("text_clean", trim_whitespace=True, columns=["first_name"]),
        ])

        self.assertEqual(out["first_name"].iloc[0], "Ann")

    def test_a_disabled_step_is_skipped(self):
        out, _extra = _run_pipeline(self.df, [step("column_names", enabled=False)])

        self.assertEqual(list(out.columns), ["First Name", "score"])

    def test_a_step_with_no_enabled_flag_is_skipped(self):
        out, _extra = _run_pipeline(self.df, [{"step": "column_names", "config": {}}])

        self.assertEqual(list(out.columns), ["First Name", "score"])

    def test_several_steps_compose(self):
        out, _extra = _run_pipeline(self.df, [
            step("duplicates", mode="all"),
            step("missing_values", strategy="fill_mean"),
        ])

        self.assertEqual(len(out), 2)
        self.assertEqual(out["score"].iloc[1], 1.0)

    def test_the_legacy_dtypes_step_is_ignored_rather_than_failing(self):
        """Saved pipelines still list a step the editor no longer offers."""
        out, _extra = _run_pipeline(self.df, [step("dtypes", to="string")])

        self.assertEqual(len(out), 3)

    def test_an_unknown_step_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Unknown cleaning pipeline step"):
            _run_pipeline(self.df, [step("teleport")])

    def test_a_non_dict_entry_is_skipped(self):
        out, _extra = _run_pipeline(self.df, ["duplicates", None])

        self.assertEqual(len(out), 3)

    def test_an_empty_pipeline_returns_the_data_unchanged(self):
        out, extra = _run_pipeline(self.df, [])

        pd.testing.assert_frame_equal(out, self.df)
        self.assertEqual(extra, {})

    def test_the_input_frame_is_left_untouched(self):
        before = self.df.copy(deep=True)

        _run_pipeline(self.df, [step("column_names")])

        pd.testing.assert_frame_equal(self.df, before)


class CaseModeTests(SimpleTestCase):
    def test_the_spellings_the_ui_can_send(self):
        for raw in ("lower", "lowercase", "LOW", "Lower"):
            self.assertEqual(_normalize_case_mode(raw), "lower")
        for raw in ("upper", "uppercase", "UP"):
            self.assertEqual(_normalize_case_mode(raw), "upper")

    def test_anything_else_means_leave_the_case_alone(self):
        self.assertEqual(_normalize_case_mode(None), "none")
        self.assertEqual(_normalize_case_mode("title"), "none")
