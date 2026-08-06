"""
Coverage for the Flatten node's transform: exploding list-of-objects columns
into one row per element, with the parent row's fields repeated alongside.

The cells arriving here come from upstream nodes (a Get API response, a JSON
file, a SQL jsonb column), so the same logical value shows up as a real list,
a JSON string, or a numpy array depending on which node produced it — and a
row whose list is empty must survive rather than vanish.
"""
import numpy as np
import pandas as pd
from django.test import SimpleTestCase

from node_editor.utils.data.flatten import (
    _cell_to_sequence,
    _pick_nested_columns,
    flatten_dataframe,
)


class PickNestedColumnsTests(SimpleTestCase):
    def test_reads_the_snake_case_field(self):
        self.assertEqual(_pick_nested_columns({"nested_columns": ["items"]}), ["items"])

    def test_falls_back_to_the_camel_case_field_the_ui_sends(self):
        self.assertEqual(_pick_nested_columns({"nestedColumns": ["items"]}), ["items"])

    def test_snake_case_wins_when_both_are_present(self):
        form_data = {"nested_columns": ["a"], "nestedColumns": ["b"]}

        self.assertEqual(_pick_nested_columns(form_data), ["a"])

    def test_a_single_column_name_is_accepted_as_a_bare_string(self):
        self.assertEqual(_pick_nested_columns({"nested_columns": "items"}), ["items"])

    def test_a_blank_string_names_nothing(self):
        self.assertEqual(_pick_nested_columns({"nested_columns": "   "}), [])

    def test_an_absent_field_names_nothing(self):
        self.assertEqual(_pick_nested_columns({}), [])

    def test_names_are_coerced_to_strings(self):
        self.assertEqual(_pick_nested_columns({"nested_columns": [1, "b"]}), ["1", "b"])


class CellToSequenceTests(SimpleTestCase):
    def test_a_list_passes_through(self):
        self.assertEqual(_cell_to_sequence([{"a": 1}]), [{"a": 1}])

    def test_a_lone_object_is_wrapped(self):
        self.assertEqual(_cell_to_sequence({"a": 1}), [{"a": 1}])

    def test_a_json_string_is_parsed(self):
        self.assertEqual(_cell_to_sequence('[{"a": 1}]'), [{"a": 1}])

    def test_a_numpy_array_is_converted(self):
        """Parquet round-trips a list column back as an ndarray."""
        cell = np.array([{"a": 1}, {"a": 2}], dtype=object)

        self.assertEqual(_cell_to_sequence(cell), [{"a": 1}, {"a": 2}])

    def test_an_empty_cell_yields_nothing(self):
        self.assertEqual(_cell_to_sequence(None), [])
        self.assertEqual(_cell_to_sequence(float("nan")), [])
        self.assertEqual(_cell_to_sequence("   "), [])

    def test_malformed_json_is_reported_as_such(self):
        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            _cell_to_sequence("[{oops}]")

    def test_a_scalar_cell_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "list or dict"):
            _cell_to_sequence(7)


class FlattenDataFrameTests(SimpleTestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "order_id": [1, 2],
            "customer": ["ann", "bob"],
            "items": [
                [{"sku": "A", "qty": 2}, {"sku": "B", "qty": 1}],
                [{"sku": "C", "qty": 5}],
            ],
        })

    def test_one_row_per_nested_element(self):
        out = flatten_dataframe(self.df, ["items"])

        self.assertEqual(len(out), 3)
        self.assertEqual(list(out["sku"]), ["A", "B", "C"])

    def test_parent_fields_are_repeated_onto_every_child_row(self):
        out = flatten_dataframe(self.df, ["items"])

        self.assertEqual(list(out["order_id"]), [1, 1, 2])
        self.assertEqual(list(out["customer"]), ["ann", "ann", "bob"])

    def test_the_exploded_column_is_replaced_by_its_keys(self):
        out = flatten_dataframe(self.df, ["items"])

        self.assertNotIn("items", out.columns)
        self.assertIn("sku", out.columns)
        self.assertIn("qty", out.columns)

    def test_a_row_with_an_empty_list_is_kept_rather_than_dropped(self):
        df = pd.DataFrame({"order_id": [1, 2], "items": [[], [{"sku": "A"}]]})

        out = flatten_dataframe(df, ["items"])

        self.assertEqual(list(out["order_id"]), [1, 2])
        # The child column simply has nothing to put in that row.
        self.assertTrue(pd.isna(out.loc[0, "sku"]))

    def test_a_row_with_a_null_cell_is_kept(self):
        df = pd.DataFrame({"order_id": [1, 2], "items": [None, [{"sku": "A"}]]})

        out = flatten_dataframe(df, ["items"])

        self.assertEqual(list(out["order_id"]), [1, 2])

    def test_json_string_cells_are_flattened_the_same_way(self):
        df = pd.DataFrame({
            "order_id": [1],
            "items": ['[{"sku": "A"}, {"sku": "B"}]'],
        })

        out = flatten_dataframe(df, ["items"])

        self.assertEqual(list(out["sku"]), ["A", "B"])

    def test_a_child_key_overrides_the_parent_column_it_collides_with(self):
        df = pd.DataFrame({
            "status": ["order-level"],
            "items": [[{"status": "item-level"}]],
        })

        out = flatten_dataframe(df, ["items"])

        self.assertEqual(list(out["status"]), ["item-level"])

    def test_columns_are_exploded_in_the_order_given(self):
        df = pd.DataFrame({
            "order_id": [1],
            "items": [[{"sku": "A"}, {"sku": "B"}]],
            "notes": [[{"note": "n1"}, {"note": "n2"}]],
        })

        out = flatten_dataframe(df, ["items", "notes"])

        # Each of the 2 items pairs with each of the 2 notes.
        self.assertEqual(len(out), 4)
        self.assertEqual(sorted(set(out["sku"])), ["A", "B"])
        self.assertEqual(sorted(set(out["note"])), ["n1", "n2"])

    def test_the_input_frame_is_left_untouched(self):
        before = self.df.copy(deep=True)

        flatten_dataframe(self.df, ["items"])

        pd.testing.assert_frame_equal(self.df, before)

    def test_naming_no_column_is_refused(self):
        with self.assertRaisesRegex(ValueError, "at least one column"):
            flatten_dataframe(self.df, [])

    def test_an_unknown_column_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "nope"):
            flatten_dataframe(self.df, ["nope"])

    def test_a_list_of_scalars_is_refused(self):
        """Flatten merges object keys into columns, so elements must be objects."""
        df = pd.DataFrame({"order_id": [1], "items": [["A", "B"]]})

        with self.assertRaisesRegex(ValueError, "must be an object"):
            flatten_dataframe(df, ["items"])
