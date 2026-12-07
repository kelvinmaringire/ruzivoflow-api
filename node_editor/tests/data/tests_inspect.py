"""
Coverage for the Inspect node's data profiling.

The node reports what each column really holds, which is rarely what its dtype
says: a CSV read brings numbers and dates in as strings, and an API response
brings mixed types in one object column. The profile drives the conversion
suggestions the user acts on, so the inference and the suggestion have to agree.

Everything the node returns is serialized to JSON for the panel, so numpy
scalars and NaN have to be converted on the way out.
"""
import math
from datetime import datetime

import numpy as np
import pandas as pd
from django.test import SimpleTestCase

from node_editor.utils.data.inspect import (
    _cardinality_label,
    _detect_mixed_types,
    _infer_logical_type,
    _json_safe,
    _logical_family,
    _normalize_category_key,
    _safe_duplicate_row_count,
    _safe_nunique,
    _stored_family,
    _suggested_conversion,
)


class JsonSafeTests(SimpleTestCase):
    def test_numpy_scalars_become_plain_python(self):
        self.assertIsInstance(_json_safe(np.int64(3)), int)
        self.assertIsInstance(_json_safe(np.float64(1.5)), float)
        self.assertIsInstance(_json_safe(np.bool_(True)), bool)

    def test_a_numpy_bool_stays_a_bool(self):
        """np.bool_ subclasses the integer types, so order matters here."""
        self.assertIs(_json_safe(np.bool_(True)), True)
        self.assertIs(_json_safe(np.bool_(False)), False)

    def test_values_json_cannot_represent_become_null(self):
        self.assertIsNone(_json_safe(float("nan")))
        self.assertIsNone(_json_safe(float("inf")))
        self.assertIsNone(_json_safe(-math.inf))

    def test_timestamps_become_iso_strings(self):
        self.assertEqual(_json_safe(pd.Timestamp("2026-01-02")), "2026-01-02T00:00:00")
        self.assertEqual(_json_safe(datetime(2026, 1, 2)), "2026-01-02T00:00:00")

    def test_arrays_and_series_become_lists(self):
        self.assertEqual(_json_safe(np.array([1, 2])), [1, 2])
        self.assertEqual(_json_safe(pd.Series([1, 2])), [1, 2])

    def test_nested_structures_are_converted_throughout(self):
        value = {"counts": [np.int64(1), float("nan")], "ok": np.bool_(True)}

        self.assertEqual(_json_safe(value), {"counts": [1, None], "ok": True})

    def test_dict_keys_become_strings(self):
        self.assertEqual(_json_safe({1: "a"}), {"1": "a"})

    def test_none_and_plain_values_pass_through(self):
        self.assertIsNone(_json_safe(None))
        self.assertEqual(_json_safe("text"), "text")


class InferLogicalTypeTests(SimpleTestCase):
    def test_the_native_dtypes_are_recognised(self):
        self.assertEqual(_infer_logical_type(pd.Series([1, 2])), "integer")
        self.assertEqual(_infer_logical_type(pd.Series([1.5, 2.5])), "float")
        self.assertEqual(_infer_logical_type(pd.Series([True, False])), "boolean")
        self.assertEqual(
            _infer_logical_type(pd.Series(pd.to_datetime(["2026-01-01"]))), "datetime",
        )

    def test_a_float_column_holding_whole_numbers_reads_as_integer(self):
        """Any NaN forces a float dtype, so whole numbers routinely arrive as
        floats — the node reports what the values actually are."""
        self.assertEqual(_infer_logical_type(pd.Series([1.0, 2.0, None])), "integer")

    def test_a_genuinely_fractional_column_stays_float(self):
        self.assertEqual(_infer_logical_type(pd.Series([1.0, 2.5])), "float")

    def test_a_categorical_column_is_recognised(self):
        series = pd.Series(["a", "b"], dtype="category")

        self.assertEqual(_infer_logical_type(series), "categorical")

    def test_text_reads_as_string(self):
        self.assertEqual(_infer_logical_type(pd.Series(["a", "b"])), "string")

    def test_an_object_column_of_numbers_reads_as_its_values(self):
        series = pd.Series([1, 2, 3], dtype=object)

        self.assertEqual(_infer_logical_type(series), "integer")

    def test_a_column_of_lists_or_dicts_reads_as_nested(self):
        self.assertEqual(_infer_logical_type(pd.Series([[1], [2]])), "nested")
        self.assertEqual(_infer_logical_type(pd.Series([{"a": 1}])), "nested")

    def test_a_column_of_several_python_types_reads_as_mixed(self):
        self.assertEqual(_infer_logical_type(pd.Series([1, "a", 2.5])), "mixed")

    def test_an_entirely_empty_column_is_unknown(self):
        self.assertEqual(_infer_logical_type(pd.Series([None, None], dtype=object)), "unknown")


class FamilyTests(SimpleTestCase):
    def test_the_numeric_logical_types_share_a_family(self):
        self.assertEqual(_logical_family("integer"), "numeric")
        self.assertEqual(_logical_family("float"), "numeric")

    def test_the_other_families_map_to_themselves(self):
        self.assertEqual(_logical_family("datetime"), "datetime")
        self.assertEqual(_logical_family("boolean"), "boolean")
        self.assertEqual(_logical_family("categorical"), "categorical")
        self.assertEqual(_logical_family("mixed"), "mixed")

    def test_anything_else_is_treated_as_text(self):
        self.assertEqual(_logical_family("string"), "string")
        self.assertEqual(_logical_family("unknown"), "string")
        self.assertEqual(_logical_family("nested"), "string")

    def test_the_stored_family_follows_the_dtype_not_the_values(self):
        self.assertEqual(_stored_family(pd.Series(["1", "2"])), "string")
        self.assertEqual(_stored_family(pd.Series([1, 2])), "numeric")
        self.assertEqual(_stored_family(pd.Series([True])), "boolean")
        self.assertEqual(
            _stored_family(pd.Series(pd.to_datetime(["2026-01-01"]))), "datetime",
        )


class SuggestedConversionTests(SimpleTestCase):
    def test_an_object_column_holding_real_numbers_is_offered_a_numeric_conversion(self):
        series = pd.Series([1, 2, 3], dtype=object)

        self.assertEqual(_suggested_conversion(series, _infer_logical_type(series)), "float")

    def test_a_column_of_numeric_text_is_reported_as_text(self):
        """pandas infers "string" from str values whatever they spell, so digits
        stored as text get no conversion suggestion here — _detect_mixed_types
        is what flags the column worth looking at."""
        series = pd.Series(["1", "2", "3"])

        self.assertEqual(_infer_logical_type(series), "string")
        self.assertIsNone(_suggested_conversion(series, _infer_logical_type(series)))

    def test_dates_read_as_text_are_offered_a_datetime_conversion(self):
        series = pd.Series(["2026-01-01", "2026-01-02"])

        self.assertEqual(_suggested_conversion(series, "datetime"), "datetime")

    def test_booleans_read_as_text_are_offered_a_boolean_conversion(self):
        self.assertEqual(_suggested_conversion(pd.Series(["true", "false"]), "boolean"), "boolean")

    def test_a_float_column_of_whole_numbers_is_offered_integer(self):
        series = pd.Series([1.0, 2.0])

        self.assertEqual(_suggested_conversion(series, "integer"), "integer")

    def test_a_column_already_stored_correctly_is_left_alone(self):
        self.assertIsNone(_suggested_conversion(pd.Series([1, 2]), "integer"))
        self.assertIsNone(_suggested_conversion(pd.Series(["a"]), "string"))
        self.assertIsNone(_suggested_conversion(pd.Series([1.5]), "float"))

    def test_a_mixed_column_gets_no_suggestion(self):
        """There is no single conversion that would be right for it."""
        series = pd.Series([1, "a"])

        self.assertIsNone(_suggested_conversion(series, "mixed"))


class DetectMixedTypesTests(SimpleTestCase):
    def test_a_column_of_one_python_type_is_not_mixed(self):
        self.assertFalse(_detect_mixed_types(pd.Series(["a", "b"])))

    def test_several_python_types_in_one_column_are_flagged(self):
        self.assertTrue(_detect_mixed_types(pd.Series([1, "a"], dtype=object)))

    def test_numbers_stored_alongside_text_markers_are_flagged(self):
        """The classic export: numeric values with "na"/"*" for suppressed rows."""
        self.assertTrue(_detect_mixed_types(pd.Series(["1", "2", "na"])))

    def test_a_column_of_numeric_strings_is_not_flagged(self):
        self.assertFalse(_detect_mixed_types(pd.Series(["1", "2", "3"])))

    def test_a_typed_column_is_never_flagged(self):
        self.assertFalse(_detect_mixed_types(pd.Series([1, 2, 3])))

    def test_an_empty_column_is_not_flagged(self):
        self.assertFalse(_detect_mixed_types(pd.Series([], dtype=object)))

    def test_nulls_alone_do_not_make_a_column_mixed(self):
        self.assertFalse(_detect_mixed_types(pd.Series(["a", None, "b"])))


class SafeCountTests(SimpleTestCase):
    def test_distinct_values_are_counted(self):
        self.assertEqual(_safe_nunique(pd.Series([1, 1, 2])), 2)

    def test_nulls_are_not_counted_as_a_value(self):
        self.assertEqual(_safe_nunique(pd.Series([1, None, 1])), 1)

    def test_a_column_of_unhashable_values_can_still_be_counted(self):
        """nunique() raises on list cells; the node has to survive an API
        response with a nested column."""
        self.assertIsInstance(_safe_nunique(pd.Series([[1], [1], [2]])), int)

    def test_duplicate_rows_are_counted(self):
        df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})

        self.assertEqual(_safe_duplicate_row_count(df), 1)

    def test_a_frame_with_no_duplicates_reports_none(self):
        df = pd.DataFrame({"a": [1, 2, 3]})

        self.assertEqual(_safe_duplicate_row_count(df), 0)

    def test_duplicate_counting_survives_unhashable_cells(self):
        df = pd.DataFrame({"a": [[1], [1]]})

        self.assertIsInstance(_safe_duplicate_row_count(df), int)


class CardinalityTests(SimpleTestCase):
    def test_a_few_distinct_values_is_low(self):
        self.assertEqual(_cardinality_label(3, 1000), "low")

    def test_a_lot_of_distinct_values_is_high(self):
        self.assertEqual(_cardinality_label(9999, 10000), "high")

    def test_the_labels_rise_with_the_count(self):
        labels = [_cardinality_label(n, 10000) for n in (1, 100, 5000)]

        self.assertEqual(labels[0], "low")
        self.assertEqual(labels[-1], "high")

    def test_an_empty_frame_is_low_rather_than_undefined(self):
        self.assertEqual(_cardinality_label(0, 0), "low")


class CategoryKeyTests(SimpleTestCase):
    def test_spellings_of_the_same_category_collapse(self):
        self.assertEqual(_normalize_category_key("United States"), _normalize_category_key("united-states"))
        self.assertEqual(_normalize_category_key(" US "), _normalize_category_key("u.s."))

    def test_different_categories_stay_apart(self):
        self.assertNotEqual(_normalize_category_key("US"), _normalize_category_key("EU"))

    def test_nulls_normalise_to_an_empty_key(self):
        self.assertEqual(_normalize_category_key(None), "")
        self.assertEqual(_normalize_category_key(float("nan")), "")
