"""
Coverage for the Split Data node: turning a frame into train/test sets.

Two things carry the risk. The size can be given as a fraction, a percent, or
an integer sample count, and reading "25" as 25 rows instead of 25% would
quietly train a model on almost nothing. And stratification has to hold the
class balance across the split — but only when it is actually possible, so
"auto" mode degrades to an unstratified split with a warning rather than
failing a run that would otherwise have worked.
"""
import pandas as pd
from django.test import SimpleTestCase

from node_editor.utils.machine_learning.split_data import (
    _detect_task_type,
    _normalize_stratify_mode,
    _normalize_task_type,
    _normalize_test_size,
    _normalize_train_size,
    _parse_fraction_or_percent,
    _resolve_stratify,
    _split_config,
    _stratify_class_check,
    _truthy,
)


class TruthyTests(SimpleTestCase):
    def test_the_flags_a_form_can_send(self):
        for raw in (True, 1, "1", "true", "TRUE", "yes", "on"):
            self.assertTrue(_truthy(raw), raw)
        for raw in (False, None, 0, "0", "false", "no", "off", ""):
            self.assertFalse(_truthy(raw), raw)


class FractionOrPercentTests(SimpleTestCase):
    def test_a_fraction_is_taken_as_is(self):
        self.assertEqual(_parse_fraction_or_percent(0.25, name="test_size"), 0.25)

    def test_a_percent_is_converted(self):
        self.assertEqual(_parse_fraction_or_percent(25, name="test_size"), 0.25)

    def test_a_percent_string_is_accepted(self):
        self.assertEqual(_parse_fraction_or_percent("25%", name="test_size"), 0.25)
        self.assertEqual(_parse_fraction_or_percent(" 25 % ", name="test_size"), 0.25)

    def test_one_is_read_as_one_hundred_percent(self):
        """The boundary belongs to the percent branch."""
        self.assertEqual(_parse_fraction_or_percent(1, name="test_size"), 0.01)

    def test_a_value_outside_the_range_is_refused(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            _parse_fraction_or_percent(101, name="test_size")
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            _parse_fraction_or_percent(0, name="test_size")

    def test_something_that_is_not_a_number_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "test_size must be a number"):
            _parse_fraction_or_percent("most", name="test_size")


class TestSizeTests(SimpleTestCase):
    def test_it_defaults_to_a_quarter(self):
        self.assertEqual(_normalize_test_size(None), 0.25)
        self.assertEqual(_normalize_test_size("  "), 0.25)

    def test_a_fraction_stays_a_fraction(self):
        self.assertEqual(_normalize_test_size(0.3), 0.3)

    def test_an_integer_is_a_sample_count_not_a_percent(self):
        """sklearn reads an int as "this many rows"; the node passes it through."""
        self.assertEqual(_normalize_test_size(50), 50)

    def test_a_numeric_string_is_read_as_a_percent(self):
        self.assertEqual(_normalize_test_size("25"), 0.25)

    def test_an_integer_below_one_sample_is_refused(self):
        with self.assertRaisesRegex(ValueError, "at least 1 sample"):
            _normalize_test_size(0)

    def test_a_boolean_is_refused_rather_than_read_as_one(self):
        with self.assertRaisesRegex(ValueError, "must be a number"):
            _normalize_test_size(True)

    def test_train_size_is_optional(self):
        self.assertIsNone(_normalize_train_size(None))
        self.assertIsNone(_normalize_train_size(""))

    def test_train_size_takes_the_same_forms(self):
        self.assertEqual(_normalize_train_size(0.8), 0.8)
        self.assertEqual(_normalize_train_size("80%"), 0.8)


class DetectTaskTypeTests(SimpleTestCase):
    def test_text_labels_mean_classification(self):
        self.assertEqual(_detect_task_type(pd.Series(["a", "b"])), "classification")

    def test_a_few_whole_numbers_mean_classification(self):
        self.assertEqual(_detect_task_type(pd.Series([0, 1, 0, 1])), "classification")

    def test_continuous_values_mean_regression(self):
        self.assertEqual(_detect_task_type(pd.Series([1.5, 2.7, 3.1])), "regression")

    def test_many_distinct_whole_numbers_mean_regression(self):
        self.assertEqual(_detect_task_type(pd.Series(range(100))), "regression")

    def test_an_empty_column_falls_back_to_regression(self):
        self.assertEqual(_detect_task_type(pd.Series([None, None], dtype="float64")), "regression")

    def test_an_explicit_task_type_wins(self):
        series = pd.Series([1.5, 2.5])

        self.assertEqual(_normalize_task_type("classification", series), "classification")

    def test_auto_defers_to_the_data(self):
        self.assertEqual(_normalize_task_type("auto", pd.Series(["a", "b"])), "classification")
        self.assertEqual(_normalize_task_type(None, pd.Series([1.5, 2.5])), "regression")

    def test_an_unknown_task_type_is_refused(self):
        with self.assertRaisesRegex(ValueError, "task_type must be"):
            _normalize_task_type("clustering", pd.Series([1]))


class StratifyModeTests(SimpleTestCase):
    def test_it_defaults_to_auto(self):
        self.assertEqual(_normalize_stratify_mode({}), "auto")

    def test_the_explicit_modes(self):
        self.assertEqual(_normalize_stratify_mode({"stratify_mode": "none"}), "none")
        self.assertEqual(_normalize_stratify_mode({"stratifyMode": "column"}), "column")

    def test_the_legacy_boolean_flag_still_works(self):
        self.assertEqual(_normalize_stratify_mode({"stratify": True}), "auto")
        self.assertEqual(_normalize_stratify_mode({"stratify": False}), "none")

    def test_an_unknown_mode_is_refused(self):
        with self.assertRaisesRegex(ValueError, "stratify_mode must be one of"):
            _normalize_stratify_mode({"stratify_mode": "sideways"})


class StratifyClassCheckTests(SimpleTestCase):
    def test_a_usable_class_column_passes(self):
        ok, reason = _stratify_class_check(pd.Series(["a", "a", "b", "b"]))

        self.assertTrue(ok)
        self.assertIsNone(reason)

    def test_nulls_make_it_impossible(self):
        ok, reason = _stratify_class_check(pd.Series(["a", "a", None, "b"]))

        self.assertFalse(ok)
        self.assertIn("null", reason)

    def test_a_single_class_makes_it_pointless(self):
        ok, reason = _stratify_class_check(pd.Series(["a", "a"]))

        self.assertFalse(ok)
        self.assertIn("at least 2 classes", reason)

    def test_a_class_with_one_sample_cannot_appear_on_both_sides(self):
        ok, reason = _stratify_class_check(pd.Series(["a", "a", "b"]))

        self.assertFalse(ok)
        self.assertIn("at least 2 samples", reason)


class ResolveStratifyTests(SimpleTestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "feature": range(8),
            "label": ["a", "a", "a", "a", "b", "b", "b", "b"],
        })

    def resolve(self, form_data, shuffle=True, df=None):
        return _resolve_stratify(df if df is not None else self.df, form_data, None, shuffle=shuffle)

    def test_switching_it_off_stratifies_on_nothing(self):
        values, meta = self.resolve({"stratify_mode": "none"})

        self.assertIsNone(values)
        self.assertFalse(meta["stratify_enabled"])

    def test_an_explicit_column_is_used(self):
        values, meta = self.resolve({"stratify_mode": "column", "stratify_column": "label"})

        self.assertIsNotNone(values)
        self.assertTrue(meta["stratify_enabled"])
        self.assertEqual(meta["stratify_column"], "label")

    def test_column_mode_without_a_column_is_refused(self):
        with self.assertRaisesRegex(ValueError, "stratify_column was not found"):
            self.resolve({"stratify_mode": "column"})

    def test_column_mode_requires_shuffling(self):
        """An unshuffled split takes the rows in order, which cannot honour a
        class balance."""
        with self.assertRaisesRegex(ValueError, "requires shuffle=True"):
            self.resolve(
                {"stratify_mode": "column", "stratify_column": "label"}, shuffle=False,
            )

    def test_auto_mode_skips_rather_than_fails_without_shuffling(self):
        values, meta = self.resolve({"stratify_column": "label"}, shuffle=False)

        self.assertIsNone(values)
        self.assertIn("shuffle=False", meta["stratify_warning"])

    def test_auto_mode_skips_when_no_target_is_configured(self):
        values, meta = self.resolve({})

        self.assertIsNone(values)
        self.assertIn("no target column", meta["stratify_warning"])

    def test_auto_mode_skips_for_a_regression_target(self):
        df = pd.DataFrame({"label": [1.5, 2.5, 3.5, 4.5]})

        values, meta = self.resolve({"stratify_column": "label"}, df=df)

        self.assertIsNone(values)
        self.assertIn("regression", meta["stratify_warning"])

    def test_auto_mode_skips_when_a_class_is_too_small(self):
        df = pd.DataFrame({"label": ["a", "a", "b"]})

        values, meta = self.resolve({"stratify_column": "label"}, df=df)

        self.assertIsNone(values)
        self.assertIn("at least 2 samples", meta["stratify_warning"])

    def test_column_mode_fails_loudly_where_auto_would_skip(self):
        """The user asked for it explicitly, so silently ignoring it would be
        worse than refusing."""
        df = pd.DataFrame({"label": ["a", "a", "b"]})

        with self.assertRaisesRegex(ValueError, "Stratified split not possible"):
            self.resolve({"stratify_mode": "column", "stratify_column": "label"}, df=df)

    def test_auto_mode_skips_a_high_cardinality_column(self):
        df = pd.DataFrame({"label": [str(i) for i in range(200)] * 2})

        values, meta = self.resolve({"stratify_column": "label"}, df=df)

        self.assertIsNone(values)
        self.assertIn("classes", meta["stratify_warning"])

    def test_text_classes_are_factorized_for_sklearn(self):
        values, _meta = self.resolve({"stratify_mode": "column", "stratify_column": "label"})

        self.assertEqual(len(values), len(self.df))

    def test_numeric_classes_are_passed_through(self):
        df = pd.DataFrame({"label": [0, 0, 1, 1]})

        values, meta = _resolve_stratify(
            df, {"stratify_mode": "column", "stratify_column": "label"}, None, shuffle=True,
        )

        self.assertTrue(meta["stratify_enabled"])
        self.assertEqual(list(values), [0, 0, 1, 1])


class SplitConfigTests(SimpleTestCase):
    def test_the_row_counts_and_fractions_are_reported(self):
        cfg = _split_config({}, train_rows=75, test_rows=25)

        self.assertEqual(cfg["train_rows"], 75)
        self.assertEqual(cfg["test_rows"], 25)
        self.assertEqual(cfg["total_rows"], 100)
        self.assertEqual(cfg["train_fraction"], 0.75)
        self.assertEqual(cfg["test_fraction"], 0.25)

    def test_an_empty_split_reports_no_fractions_rather_than_dividing_by_zero(self):
        cfg = _split_config({}, train_rows=0, test_rows=0)

        self.assertIsNone(cfg["train_fraction"])
        self.assertIsNone(cfg["test_fraction"])

    def test_the_defaults_are_carried_into_the_config(self):
        cfg = _split_config({})

        self.assertEqual(cfg["test_size"], 0.25)
        self.assertEqual(cfg["random_state"], 42)
        self.assertTrue(cfg["shuffle"])
        self.assertEqual(cfg["status"], "pending")

    def test_the_camel_case_form_fields_are_read(self):
        cfg = _split_config({"testSize": 0.4, "randomState": 7})

        self.assertEqual(cfg["test_size"], 0.4)
        self.assertEqual(cfg["random_state"], 7)

    def test_the_resolved_values_win_over_the_form(self):
        """After a run the config reports what was really used, not what was asked."""
        cfg = _split_config({"test_size": 25}, resolved_test_size=0.25, status="complete")

        self.assertEqual(cfg["test_size"], 0.25)
        self.assertEqual(cfg["status"], "complete")

    def test_the_sklearn_version_is_recorded(self):
        self.assertTrue(_split_config({})["sklearn_version"])

    def test_the_stratify_metadata_is_merged_in(self):
        cfg = _split_config({}, stratify_meta={"stratify_enabled": True, "stratify_column": "label"})

        self.assertTrue(cfg["stratify_enabled"])
        self.assertEqual(cfg["stratify_column"], "label")
