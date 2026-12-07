import threading

import pandas as pd
from django.test import SimpleTestCase, override_settings

from node_editor.utils.data.merge import (
    MergeTimeoutError,
    _enforce_input_row_limits,
    _enforce_pre_merge_limits,
    _estimate_join_rows,
    _resolve_merge_limits,
    _resolve_merge_step_keys,
    _merge_timeout,
    _validate_distinct_upstream_pair,
    _validate_manual_renames,
    detect_join_cardinality,
    merge_pair,
)


class MergeCardinalityTests(SimpleTestCase):
    def test_one_to_one(self):
        left = pd.DataFrame({"id": [1, 2, 3], "a": ["x", "y", "z"]})
        right = pd.DataFrame({"id": [1, 2, 3], "b": [10, 20, 30]})
        card = detect_join_cardinality(left, right, ["id"], ["id"], "inner")
        self.assertEqual(card["relationship"], "one_to_one")
        self.assertEqual(card["label"], "1:1")
        self.assertEqual(card["estimated_output_rows"], 3)
        self.assertFalse(card["left"]["has_duplicate_keys"])
        self.assertFalse(card["right"]["has_duplicate_keys"])

    def test_one_to_many(self):
        left = pd.DataFrame({"id": [1, 2], "a": ["x", "y"]})
        right = pd.DataFrame({"id": [1, 1, 2], "b": [10, 11, 20]})
        card = detect_join_cardinality(left, right, ["id"], ["id"], "inner")
        self.assertEqual(card["relationship"], "one_to_many")
        self.assertEqual(card["estimated_output_rows"], 3)
        self.assertEqual(card["right"]["duplicate_key_rows"], 2)

    def test_many_to_many_explosion(self):
        left = pd.DataFrame({"id": [1, 1, 2, 2]})
        right = pd.DataFrame({"id": [1, 1, 2, 2]})
        card = detect_join_cardinality(left, right, ["id"], ["id"], "inner")
        self.assertEqual(card["relationship"], "many_to_many")
        self.assertEqual(card["label"], "M:N")
        self.assertEqual(card["estimated_output_rows"], 8)
        self.assertEqual(card["naive_cartesian_ceiling"], 16)

    def test_estimate_matches_pandas_inner(self):
        left = pd.DataFrame({"k": [1, 1, 2], "lv": [0, 0, 0]})
        right = pd.DataFrame({"k": [1, 1, 2, 2], "rv": [0, 0, 0, 0]})
        est = _estimate_join_rows(left, right, ["k"], ["k"], "inner")
        actual = len(left.merge(right, on=["k"], how="inner"))
        self.assertEqual(est, actual)


class MergeResourceLimitTests(SimpleTestCase):
    @override_settings(
        MERGE_MAX_INPUT_ROWS=100,
        MERGE_MAX_RESULT_ROWS=200,
        MERGE_MAX_MEMORY_MB=1024,
        MERGE_TIMEOUT_SECONDS=300,
    )
    def test_input_row_limit(self):
        df = pd.DataFrame({"id": range(150)})
        limits = _resolve_merge_limits({})
        with self.assertRaises(ValueError) as ctx:
            _enforce_input_row_limits(df, limits, side="left")
        self.assertIn("150", str(ctx.exception))
        self.assertIn("100", str(ctx.exception))

    @override_settings(
        MERGE_MAX_INPUT_ROWS=1_000_000,
        MERGE_MAX_RESULT_ROWS=5,
        MERGE_MAX_MEMORY_MB=1024,
        MERGE_TIMEOUT_SECONDS=300,
    )
    def test_estimated_result_row_limit(self):
        left = pd.DataFrame({"id": [1, 1, 2, 2]})
        right = pd.DataFrame({"id": [1, 1, 2, 2]})
        card = detect_join_cardinality(left, right, ["id"], ["id"], "inner")
        limits = _resolve_merge_limits({})
        with self.assertRaises(ValueError) as ctx:
            _enforce_pre_merge_limits(left, right, card, limits)
        self.assertIn("8", str(ctx.exception))
        self.assertIn("5", str(ctx.exception))

    def test_form_data_overrides_settings(self):
        limits = _resolve_merge_limits({"maxInputRows": 50, "maxResultRows": 75})
        self.assertEqual(limits["max_input_rows"], 50)
        self.assertEqual(limits["max_result_rows"], 75)

    def test_merge_timeout_error_type(self):
        self.assertTrue(issubclass(MergeTimeoutError, TimeoutError))

    def test_merge_timeout_works_in_worker_thread(self):
        errors: list = []

        def run() -> None:
            try:
                with _merge_timeout(300) as deadline:
                    assert deadline is not None
            except Exception as exc:
                errors.append(exc)

        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
        self.assertEqual(errors, [])


class MergeManualRenameTests(SimpleTestCase):
    def test_rename_to_existing_left_column_rejected(self):
        left = pd.DataFrame({"id": [1], "name": ["a"]})
        right = pd.DataFrame({"id": [1], "name": ["b"]})
        form_data = {
            "join_keys": {"left": ["id"], "right": ["id"]},
            "conflict_resolution": "manual",
            "manual_renames": {"name": "id"},
        }
        with self.assertRaises(ValueError) as ctx:
            merge_pair(left, right, form_data)
        msg = str(ctx.exception)
        self.assertTrue(
            "join key" in msg or "duplicate output column" in msg,
            msg,
        )

    def test_rename_list_format_rejected(self):
        left = pd.DataFrame({"id": [1], "name": ["a"]})
        right = pd.DataFrame({"id": [1], "name": ["b"]})
        form_data = {
            "join_keys": {"left": ["id"], "right": ["id"]},
            "conflict_resolution": "manual",
            "manualRenames": [{"column": "name", "newName": "id"}],
        }
        with self.assertRaises(ValueError):
            merge_pair(left, right, form_data)

    def test_nested_conflict_resolution_rejected(self):
        left = pd.DataFrame({"id": [1], "name": ["a"]})
        right = pd.DataFrame({"id": [1], "name": ["b"]})
        form_data = {
            "join_keys": {"left": ["id"], "right": ["id"]},
            "conflictResolution": {
                "mode": "manual",
                "renames": {"name": "id"},
            },
        }
        with self.assertRaises(ValueError):
            merge_pair(left, right, form_data)

    def test_missing_overlap_rename_rejected(self):
        left = pd.DataFrame({"id": [1], "name": ["a"]})
        right = pd.DataFrame({"id": [1], "name": ["b"]})
        form_data = {
            "join_keys": {"left": ["id"], "right": ["id"]},
            "conflict_resolution": "manual",
            "manual_renames": {},
        }
        with self.assertRaises(ValueError) as ctx:
            merge_pair(left, right, form_data)
        self.assertIn("Missing", str(ctx.exception))

    def test_duplicate_rename_targets_rejected(self):
        left = pd.DataFrame({"id": [1], "a": [1], "b": [2]})
        right = pd.DataFrame({"id": [1], "a": [3], "b": [4]})
        with self.assertRaises(ValueError) as ctx:
            _validate_manual_renames(
                left,
                right,
                ["id"],
                ["id"],
                {"a": "value", "b": "value"},
            )
        self.assertIn("duplicate target", str(ctx.exception))

    def test_valid_manual_rename(self):
        left = pd.DataFrame({"id": [1], "name": ["a"]})
        right = pd.DataFrame({"id": [1], "name": ["b"]})
        form_data = {
            "join_keys": {"left": ["id"], "right": ["id"]},
            "conflict_resolution": "manual",
            "manual_renames": {"name": "right_name"},
        }
        out = merge_pair(left, right, form_data)
        self.assertIn("name", out.columns)
        self.assertIn("right_name", out.columns)
        self.assertEqual(list(out.columns), ["id", "name", "right_name"])


class MergeMultiInputTests(SimpleTestCase):
    def test_extra_inputs_require_per_step_join_keys(self):
        form_data = {
            "join_keys": {"left": ["customer_id"], "right": ["customer_id"]},
            "additional_node_item_ids": [99],
        }
        with self.assertRaises(ValueError) as ctx:
            _resolve_merge_step_keys(form_data, 1)
        self.assertIn("merge_steps", str(ctx.exception))

    def test_per_step_join_keys_resolved(self):
        form_data = {
            "join_keys": {"left": ["customer_id"], "right": ["customer_id"]},
            "additionalJoinKeys": [
                {"left": ["order_id"], "right": ["order_id"]},
            ],
        }
        keys = _resolve_merge_step_keys(form_data, 1)
        self.assertEqual(keys[0], (["customer_id"], ["customer_id"]))
        self.assertEqual(keys[1], (["order_id"], ["order_id"]))

    def test_three_way_merge_uses_different_keys_per_step(self):
        customers = pd.DataFrame(
            {"customer_id": [1], "customer_name": ["Acme"]}
        )
        orders = pd.DataFrame({"customer_id": [1], "order_id": [10]})
        invoices = pd.DataFrame({"order_id": [10], "invoice_id": [100]})

        merged = merge_pair(
            customers,
            orders,
            {
                "join_keys": {"left": ["customer_id"], "right": ["customer_id"]},
            },
            left_on=["customer_id"],
            right_on=["customer_id"],
        )
        self.assertIn("order_id", merged.columns)

        result = merge_pair(
            merged,
            invoices,
            {},
            left_on=["order_id"],
            right_on=["order_id"],
        )
        self.assertEqual(len(result), 1)
        self.assertIn("invoice_id", result.columns)
        self.assertIn("customer_name", result.columns)


class MergeUpstreamDistinctTests(SimpleTestCase):
    def test_rejects_same_node_item_ids(self):
        with self.assertRaises(ValueError) as ctx:
            _validate_distinct_upstream_pair(7, 7)
        self.assertEqual(str(ctx.exception), "Left and right datasets must be different.")

    def test_accepts_different_node_item_ids(self):
        left_id, right_id = _validate_distinct_upstream_pair(7, 8)
        self.assertEqual((left_id, right_id), (7, 8))


class MergeSuffixTests(SimpleTestCase):
    def test_rejects_identical_suffixes(self):
        left = pd.DataFrame({"id": [1], "name": ["a"]})
        right = pd.DataFrame({"id": [1], "name": ["b"]})
        form_data = {
            "join_keys": {"left": ["id"], "right": ["id"]},
            "conflict_resolution": "suffix",
            "left_suffix": "_data",
            "right_suffix": "_data",
        }
        with self.assertRaises(ValueError) as ctx:
            merge_pair(left, right, form_data)
        self.assertIn("suffixes must be different", str(ctx.exception))


class MergeOutputColumnTests(SimpleTestCase):
    def test_missing_output_column_raises(self):
        left = pd.DataFrame({"id": [1], "name": ["a"]})
        right = pd.DataFrame({"id": [1], "value": [10]})
        form_data = {
            "join_keys": {"left": ["id"], "right": ["id"]},
            "keep_all_columns": False,
            "output_columns": ["id", "name", "salary"],
        }
        with self.assertRaises(ValueError) as ctx:
            merge_pair(left, right, form_data)
        self.assertIn("salary", str(ctx.exception))
        self.assertIn("does not exist", str(ctx.exception))

    def test_valid_output_columns_selected(self):
        left = pd.DataFrame({"id": [1], "name": ["a"]})
        right = pd.DataFrame({"id": [1], "value": [10]})
        form_data = {
            "join_keys": {"left": ["id"], "right": ["id"]},
            "keep_all_columns": False,
            "output_columns": ["id", "name"],
        }
        out = merge_pair(left, right, form_data)
        self.assertEqual(list(out.columns), ["id", "name"])
