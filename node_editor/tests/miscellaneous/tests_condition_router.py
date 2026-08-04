from django.test import SimpleTestCase

from node_editor.utils.miscellaneous.condition_router import (
    _series_as_bool,
    evaluate_condition,
    normalize_router_operator,
    parse_router_config,
    resolve_column_value,
    validate_branch_html_ids,
)
from node_editor.run_workflow.runner import inactive_branch_skip_ids


class ConditionRouterUnitTests(SimpleTestCase):
    def test_normalize_operators(self):
        self.assertEqual(normalize_router_operator(">"), "gt")
        self.assertEqual(normalize_router_operator(">="), "gte")
        self.assertEqual(normalize_router_operator("greater_than"), "gt")
        self.assertEqual(normalize_router_operator("=="), "eq")

    def test_evaluate_numeric_threshold(self):
        self.assertTrue(evaluate_condition(0.9, ">", 0.8))
        self.assertFalse(evaluate_condition(0.7, ">", 0.8))
        self.assertTrue(evaluate_condition(0.8, ">=", 0.8))
        self.assertFalse(evaluate_condition(0.8, ">", 0.8))
        self.assertTrue(evaluate_condition("0.91", "gt", "0.8"))

    def test_evaluate_equality_and_contains(self):
        self.assertTrue(evaluate_condition("ok", "eq", "ok"))
        self.assertTrue(evaluate_condition("hello world", "contains", "world"))
        self.assertTrue(evaluate_condition("Accuracy Score", "contains", "accuracy"))
        self.assertFalse(evaluate_condition("hello", "contains", "xyz"))
        self.assertFalse(evaluate_condition(None, "contains", "abc"))
        self.assertFalse(evaluate_condition("abc", "contains", None))

    def test_booleans_do_not_match_integers(self):
        self.assertTrue(evaluate_condition(True, "eq", True))
        self.assertTrue(evaluate_condition(False, "eq", False))
        self.assertFalse(evaluate_condition(True, "eq", 1))
        self.assertFalse(evaluate_condition(False, "eq", 0))
        self.assertTrue(evaluate_condition(True, "ne", 1))
        self.assertTrue(evaluate_condition(False, "ne", 0))
        self.assertFalse(evaluate_condition(True, "eq", "1"))

    def test_series_as_bool_does_not_treat_false_string_as_true(self):
        import pandas as pd

        flags = _series_as_bool(pd.Series(["False", "false", "0", ""]))
        self.assertFalse(bool(flags.any()))
        truths = _series_as_bool(pd.Series(["true", "TRUE", "1", "yes"]))
        self.assertTrue(bool(truths.all()))
        mixed = _series_as_bool(pd.Series(["false", "true"]))
        self.assertTrue(bool(mixed.any()))
        self.assertFalse(bool(mixed.all()))

    def test_resolve_column_aggregate_source(self):
        import pandas as pd

        df = pd.DataFrame({"revenue": [10, 20, 30]})
        value, source = resolve_column_value(
            {"column": "revenue", "aggregate": "sum"},
            df=df,
        )
        self.assertEqual(value, 60.0)
        self.assertEqual(source, {
            "value_source": "column",
            "column": "revenue",
            "aggregate": "sum",
        })

    def test_resolve_column_first(self):
        import pandas as pd

        df = pd.DataFrame({"status": ["pass", "fail"]})
        value, source = resolve_column_value(
            {"column": "status", "aggregate": "first"},
            df=df,
        )
        self.assertEqual(value, "pass")
        self.assertEqual(source["aggregate"], "first")

    def test_resolve_column_missing_raises(self):
        import pandas as pd

        df = pd.DataFrame({"revenue": [10]})
        with self.assertRaises(ValueError) as ctx:
            resolve_column_value({"column": "missing"}, df=df)
        self.assertIn("Column not found", str(ctx.exception))

    def test_parse_router_config_requires_column(self):
        with self.assertRaises(ValueError) as ctx:
            parse_router_config({
                "operator": ">",
                "threshold": 0.8,
                "true_branch": "save1",
            })
        self.assertIn("column is required", str(ctx.exception))

    def test_parse_router_config_branches(self):
        cfg = parse_router_config({
            "column": "accuracy",
            "aggregate": "mean",
            "operator": ">",
            "threshold": 0.8,
            "true_branch": "save1",
            "false_branch": ["tune1", "notify1"],
        })
        self.assertEqual(cfg["operator"], "gt")
        self.assertEqual(cfg["column"], "accuracy")
        self.assertEqual(cfg["aggregate"], "mean")
        self.assertEqual(cfg["true_branch"], ["save1"])
        self.assertEqual(cfg["false_branch"], ["tune1", "notify1"])

    def test_validate_branch_html_ids_allows_connected_only(self):
        allowed = {"save1", "tune1"}
        self.assertEqual(
            validate_branch_html_ids(["save1"], allowed=allowed, label="true_branch"),
            ["save1"],
        )
        self.assertEqual(
            validate_branch_html_ids([], allowed=allowed, label="true_branch"),
            [],
        )
        with self.assertRaises(ValueError) as ctx:
            validate_branch_html_ids(
                ["delete_database_node"],
                allowed=allowed,
                label="true_branch",
            )
        self.assertIn("delete_database_node", str(ctx.exception))
        self.assertIn("not direct downstream", str(ctx.exception))

    def test_validate_branch_html_ids_rejects_partial_injection(self):
        allowed = {"save1"}
        with self.assertRaises(ValueError):
            validate_branch_html_ids(
                ["save1", "unrelated_node"],
                allowed=allowed,
                label="false_branch",
            )

    def test_empty_branches_raise(self):
        from node_editor.utils.miscellaneous.condition_router import resolve_validated_branches
        from unittest.mock import MagicMock, patch

        node_item = MagicMock()
        node_item.workflow_id = 1
        node_item.html_id = "cond1"
        with patch(
            "node_editor.utils.miscellaneous.condition_router.downstream_connection_html_ids",
            return_value=set(),
        ):
            with self.assertRaises(ValueError) as ctx:
                resolve_validated_branches(node_item, [], [])
        self.assertIn("At least one branch must contain nodes", str(ctx.exception))

    def test_branch_overlap_raises(self):
        from node_editor.utils.miscellaneous.condition_router import resolve_validated_branches
        from unittest.mock import MagicMock, patch

        node_item = MagicMock()
        with patch(
            "node_editor.utils.miscellaneous.condition_router.downstream_connection_html_ids",
            return_value={"node1", "node2"},
        ):
            with self.assertRaises(ValueError) as ctx:
                resolve_validated_branches(node_item, ["node1"], ["node1"])
        self.assertIn("Nodes cannot exist in both branches", str(ctx.exception))
        self.assertIn("node1", str(ctx.exception))

    def test_inactive_branch_skip_keeps_shared_join(self):
        graph = {
            "nodes": [
                {"id": "cond"},
                {"id": "save"},
                {"id": "tune"},
                {"id": "merge"},
            ],
            "edges": [
                {"source": "cond", "target": "save"},
                {"source": "cond", "target": "tune"},
                {"source": "save", "target": "merge"},
                {"source": "tune", "target": "merge"},
            ],
        }
        result = {
            "active_branch_html_ids": ["save"],
            "inactive_branch_html_ids": ["tune"],
        }
        skip = inactive_branch_skip_ids(graph, result)
        self.assertEqual(skip, {"tune"})
        self.assertNotIn("merge", skip)
