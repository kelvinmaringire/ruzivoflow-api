from django.test import SimpleTestCase

from node_editor.ai_assistant.node_field_schema import (
    missing_required_fields,
)
from node_editor.utils.node_schemas import default_form_data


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
                {
                    "aggregation_rules": [{"column": "signups", "operation": "sum"}],
                    "group_by": ["region"],
                },
            ),
            [],
        )

    def test_aggregation_pivot_mode_passes_without_aggregation_rules(self):
        self.assertEqual(
            missing_required_fields(
                "aggregation",
                {
                    "pivot_mode": True,
                    "pivot_rows": ["region"],
                    "pivot_values": ["quantity"],
                    "pivot_aggfunc": "sum",
                },
            ),
            [],
        )

    def test_aggregation_mode_pivot_alias_passes(self):
        # aggregate_dataframe honors aggregation_mode: "pivot" over pivot_mode,
        # so the validator has to read the branch the same way.
        self.assertEqual(
            missing_required_fields(
                "aggregation",
                {
                    "aggregation_mode": "pivot",
                    "pivot_rows": ["region"],
                    "pivot_values": ["quantity"],
                },
            ),
            [],
        )

    # --- Reported live: an AI-generated "Pivot Sales" node stored
    # pivot_rows: ["region"] on top of default_form_data's pivot_mode: False,
    # with no pivot_values and no aggregation_rules. missing_required_fields
    # treated a truthy pivot_rows as proof of a complete pivot config without
    # checking the switch, so the node was reported ready and then failed the
    # workflow run with "Add at least one aggregation rule (column +
    # operation)" — raised by the group-by branch, which is what actually ran.

    def test_aggregation_pivot_rows_without_pivot_mode_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "aggregation",
                {**default_form_data("aggregation"), "pivot_rows": ["region"]},
            )
        )

    def test_aggregation_pivot_mode_without_values_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "aggregation",
                {"pivot_mode": True, "pivot_rows": ["region"]},
            )
        )

    def test_aggregation_pivot_mode_without_rows_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "aggregation",
                {"pivot_mode": True, "pivot_values": ["quantity"]},
            )
        )

    # --- Reported live: an AI-generated aggregation node had valid
    # aggregation_rules but no group_by, and the scheduled run failed at run
    # time with "Provide at least one group_by column, or use pivot mode /
    # time bucketing" — group_by presence wasn't checked at all.

    def test_aggregation_rules_without_group_by_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "aggregation",
                {"aggregation_rules": [{"column": "signups", "operation": "sum"}]},
            ),
        )

    def test_aggregation_rules_with_empty_group_by_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "aggregation",
                {
                    "aggregation_rules": [{"column": "signups", "operation": "sum"}],
                    "group_by": [],
                },
            ),
        )

    def test_aggregation_rules_with_time_bucket_passes_without_group_by(self):
        self.assertEqual(
            missing_required_fields(
                "aggregation",
                {
                    "aggregation_rules": [{"column": "signups", "operation": "sum"}],
                    "time_bucket_column": "created_at",
                    "time_bucket": "week",
                },
            ),
            [],
        )

    def test_aggregation_rules_with_time_bucket_column_only_flagged(self):
        # time_bucket_column without time_bucket doesn't satisfy the handler
        # (it raises "time_bucket requires time_bucket_column" the other way
        # around, but either alone still leaves no real grouping key).
        self.assertTrue(
            missing_required_fields(
                "aggregation",
                {
                    "aggregation_rules": [{"column": "signups", "operation": "sum"}],
                    "time_bucket_column": "created_at",
                },
            ),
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

    # --- cleaning/schema_editor: the default pipeline is every step present but
    # enabled=False — syntactically a full, present, truthy "cleaning_pipeline"
    # list, so it must be inspected for at least one enabled step rather than
    # just checked for presence, or an AI-generated node that never actually
    # turns anything on would pass silently.

    def test_cleaning_all_disabled_default_flagged(self):
        default_pipeline = [
            {"step": "duplicates", "enabled": False, "config": {"mode": "all", "subset_columns": []}},
            {"step": "missing_values", "enabled": False, "config": {"strategy": "fill_mean"}},
        ]
        self.assertTrue(
            missing_required_fields("cleaning", {"cleaning_pipeline": default_pipeline})
        )

    def test_cleaning_one_enabled_step_passes(self):
        pipeline = [
            {"step": "duplicates", "enabled": True, "config": {"mode": "all", "subset_columns": []}},
            {"step": "missing_values", "enabled": False, "config": {"strategy": "fill_mean"}},
        ]
        self.assertEqual(
            missing_required_fields("cleaning", {"cleaning_pipeline": pipeline}), []
        )

    def test_schema_editor_all_disabled_flagged(self):
        pipeline = [{"step": "rename", "enabled": False, "config": {"renames": []}}]
        self.assertTrue(
            missing_required_fields("schema_editor", {"schema_pipeline": pipeline})
        )

    def test_schema_editor_one_enabled_step_passes(self):
        pipeline = [{"step": "rename", "enabled": True, "config": {"renames": [{"from": "a", "to": "b"}]}}]
        self.assertEqual(
            missing_required_fields("schema_editor", {"schema_pipeline": pipeline}), []
        )

    def test_schema_editor_enabled_but_empty_step_flagged(self):
        # Enabled, but renames is empty — schema_editor.py's _compile_ui_step
        # returns None for this (silent no-op), not a raise, so it must be
        # caught the same way as an all-disabled pipeline.
        pipeline = [{"step": "rename", "enabled": True, "config": {"renames": []}}]
        self.assertTrue(
            missing_required_fields("schema_editor", {"schema_pipeline": pipeline})
        )

    def test_schema_editor_unknown_step_name_flagged(self):
        pipeline = [{"step": "not_a_real_step", "enabled": True, "config": {}}]
        self.assertTrue(
            missing_required_fields("schema_editor", {"schema_pipeline": pipeline})
        )

    # --- cleaning: an enabled duplicates step in subset mode with no columns
    # raises "Duplicate removal by column requires at least one column in
    # subset_columns" at run time — enabled alone isn't enough for this step.

    def test_cleaning_duplicates_subset_mode_without_columns_flagged(self):
        pipeline = [
            {"step": "duplicates", "enabled": True, "config": {"mode": "subset", "subset_columns": []}},
        ]
        self.assertTrue(
            missing_required_fields("cleaning", {"cleaning_pipeline": pipeline})
        )

    def test_cleaning_duplicates_subset_mode_with_columns_passes(self):
        pipeline = [
            {"step": "duplicates", "enabled": True, "config": {"mode": "subset", "subset_columns": ["email"]}},
        ]
        self.assertEqual(
            missing_required_fields("cleaning", {"cleaning_pipeline": pipeline}), []
        )

    # --- filter: gte/lte need a real value or filter.py raises 'Filter
    # operator "..." requires a value for column "..."'.

    def test_filter_gte_without_value_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "filter", {"filter_pipeline": [{"column": "age", "operator": "gte"}]}
            )
        )

    def test_filter_gte_with_blank_value_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "filter",
                {"filter_pipeline": [{"column": "age", "operator": "gte", "value": "  "}]},
            )
        )

    def test_filter_gte_with_value_passes(self):
        self.assertEqual(
            missing_required_fields(
                "filter",
                {"filter_pipeline": [{"column": "age", "operator": "gte", "value": 18}]},
            ),
            [],
        )

    def test_filter_contains_without_value_still_passes(self):
        # "contains" isn't a comparison op — filter.py doesn't require a
        # value for it the way it does for gte/lte.
        self.assertEqual(
            missing_required_fields(
                "filter", {"filter_pipeline": [{"column": "name", "operator": "contains"}]}
            ),
            [],
        )

    # --- condition_router: a valid condition with no branch wiring at all
    # raises "At least one branch must contain nodes." at run time.

    def test_condition_router_without_branches_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "condition_router", {"column": "score", "threshold": "50"}
            )
        )

    def test_condition_router_with_true_branch_passes(self):
        self.assertEqual(
            missing_required_fields(
                "condition_router",
                {"column": "score", "threshold": "50", "true_branch": ["n2"]},
            ),
            [],
        )

    # --- get_api / rest_api: an AI-created node can never already have a
    # browser-fetched `response`, so without execute_request the handlers
    # either raise (get_api) or silently no-op (rest_api) on the next run.

    def test_get_api_without_execute_request_flagged(self):
        self.assertTrue(missing_required_fields("get_api", {"url": "https://example.com"}))

    def test_get_api_with_execute_request_passes(self):
        self.assertEqual(
            missing_required_fields(
                "get_api", {"url": "https://example.com", "execute_request": True}
            ),
            [],
        )

    def test_rest_api_without_execute_request_flagged(self):
        self.assertTrue(
            missing_required_fields(
                "rest_api", {"url": "https://example.com", "method": "POST"}
            )
        )

    def test_rest_api_with_execute_request_passes(self):
        self.assertEqual(
            missing_required_fields(
                "rest_api",
                {"url": "https://example.com", "method": "POST", "execute_request": True},
            ),
            [],
        )

    # --- time_series: canonical/AI-facing field is x_column, not the legacy
    # date_column alias — the hint has to name the field the Planner is
    # actually shown and told to fill in.

    def test_time_series_needs_x_column(self):
        self.assertEqual(
            missing_required_fields("time_series", {"y_columns": ["revenue"]}),
            ["x_column"],
        )

    def test_time_series_with_x_column_passes(self):
        self.assertEqual(
            missing_required_fields(
                "time_series", {"x_column": "date", "y_columns": ["revenue"]}
            ),
            [],
        )
