from django.test import SimpleTestCase

from node_editor.utils.miscellaneous.ai_assistant.node_field_schema import (
    missing_required_fields,
)


class MissingRequiredFieldsTestCase(SimpleTestCase):
    def test_reader_node_needs_file_id(self):
        self.assertEqual(missing_required_fields("read_csv", {}), ["file_id"])
        self.assertEqual(missing_required_fields("read_csv", {"file_id": 5}), [])

    def test_bar_chart_needs_both_columns(self):
        self.assertEqual(missing_required_fields("bar_chart", {"x_column": "a"}), ["y_column"])
        self.assertEqual(
            missing_required_fields("bar_chart", {"x_column": "a", "y_column": "b"}), []
        )

    def test_unknown_node_type_has_no_requirements(self):
        self.assertEqual(missing_required_fields("save_code", {}), [])

    # --- Deep validation: a present-but-empty/garbage list must still be flagged.
    # (This is the exact shape of bug reported live: Gemini returned
    # aggregation_rules=[] or aggregation_rules=[{}], which is truthy at the
    # top level, so a naive "is this key present" check waved it through and
    # the node failed at run time with "Add at least one aggregation rule".)

    def test_aggregation_empty_rules_list_flagged(self):
        self.assertTrue(missing_required_fields("aggregation", {"aggregation_rules": []}))

    def test_aggregation_garbage_rule_entries_flagged(self):
        self.assertTrue(missing_required_fields("aggregation", {"aggregation_rules": [{}]}))

    def test_aggregation_rule_missing_column_flagged(self):
        self.assertTrue(
            missing_required_fields("aggregation", {"aggregation_rules": [{"operation": "sum"}]})
        )

    def test_aggregation_valid_rule_passes(self):
        self.assertEqual(
            missing_required_fields(
                "aggregation",
                {"aggregation_rules": [{"column": "signups", "operation": "sum"}]},
            ),
            [],
        )

    def test_aggregation_pivot_mode_passes_without_aggregation_rules(self):
        self.assertEqual(
            missing_required_fields("aggregation", {"pivot_rows": ["region"]}), []
        )

    def test_filter_garbage_condition_flagged(self):
        self.assertTrue(missing_required_fields("filter", {"filter_pipeline": [{}]}))

    def test_filter_valid_condition_passes(self):
        self.assertEqual(
            missing_required_fields(
                "filter",
                {"filter_pipeline": [{"column": "x", "operator": "equals", "value": 1}]},
            ),
            [],
        )

    def test_merge_empty_join_key_lists_flagged(self):
        self.assertTrue(
            missing_required_fields("merge", {"join_keys": {"left": [], "right": []}})
        )

    def test_merge_valid_join_keys_passes(self):
        self.assertEqual(
            missing_required_fields(
                "merge", {"join_keys": {"left": ["id"], "right": ["id"]}}
            ),
            [],
        )

    def test_fuzzy_join_empty_match_keys_flagged(self):
        self.assertTrue(
            missing_required_fields("fuzzy_join", {"match_keys": {"left": [], "right": []}})
        )

    def test_fuzzy_join_valid_match_keys_passes(self):
        self.assertEqual(
            missing_required_fields(
                "fuzzy_join", {"match_keys": {"left": ["name"], "right": ["name"]}}
            ),
            [],
        )
