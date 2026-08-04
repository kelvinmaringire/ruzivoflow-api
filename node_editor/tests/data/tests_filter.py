import pandas as pd
from django.test import SimpleTestCase

from node_editor.utils.data.filter import (
    apply_filter_pipeline,
    build_filter_mask,
    normalize_filter_operator,
    parse_filter_conditions,
)


class FilterPipelineTests(SimpleTestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "status": ["active", "inactive", "active", "pending"],
            "amount": [10, 5, 20, 15],
            "name": ["Alpha", "Beta", "Gamma", "Delta"],
        })

    def test_normalize_legacy_gt_lt_to_inclusive_ops(self):
        self.assertEqual(normalize_filter_operator("gt"), "greater_than_or_equal")
        self.assertEqual(normalize_filter_operator("lt"), "less_than_or_equal")
        self.assertEqual(normalize_filter_operator("gte"), "greater_than_or_equal")
        self.assertEqual(normalize_filter_operator("lte"), "less_than_or_equal")

    def test_parse_filter_pipeline_and_legacy_single(self):
        pipeline_form = {
            "filter_pipeline": [
                {"column": "status", "operator": "eq", "value": "active"},
                {"column": "amount", "operator": "gte", "value": "10"},
            ],
        }
        self.assertEqual(len(parse_filter_conditions(pipeline_form)), 2)

        legacy_form = {
            "filter_column": "status",
            "filter_operator": "eq",
            "filter_value": "active",
        }
        self.assertEqual(parse_filter_conditions(legacy_form), [{
            "column": "status",
            "operator": "eq",
            "value": "active",
        }])

    def test_apply_filter_pipeline_uses_and_logic(self):
        conditions = [
            {"column": "status", "operator": "eq", "value": "active"},
            {"column": "amount", "operator": "gte", "value": "15"},
        ]
        out = apply_filter_pipeline(self.df, conditions)
        self.assertEqual(len(out), 1)
        self.assertEqual(out.iloc[0]["name"], "Gamma")

    def test_gte_lte_numeric_compare(self):
        gte_mask = build_filter_mask(self.df, "amount", "gte", "15")
        self.assertEqual(int(gte_mask.sum()), 2)

        lte_mask = build_filter_mask(self.df, "amount", "lte", "10")
        self.assertEqual(int(lte_mask.sum()), 2)

    def test_text_contains_still_works(self):
        mask = build_filter_mask(self.df, "name", "contains", "ta")
        self.assertEqual(int(mask.sum()), 2)
