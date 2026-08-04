import pandas as pd
from django.test import SimpleTestCase
from unittest.mock import MagicMock

from node_editor.utils.machine_learning.feature_select import (
    _schema_feature_columns,
    execute_feature_schema,
)
from node_editor.utils.machine_learning.preprocess import (
    _apply_feature_selection,
    _normalize_selection_method,
    _split_column_types,
    execute_fit_preprocess,
)


class _NodeStub:
    def __init__(self, parent=None):
        self.parent = parent
        self.response_data = {}


class FeatureSchemaTests(SimpleTestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "customer_id": [1, 2, 3],
            "region": ["US", "EU", "US"],
            "plan_tier": ["basic", "pro", "basic"],
            "revenue": [10.0, 20.0, 15.0],
            "churned": [0, 1, 0],
        })

    def test_schema_allows_string_columns(self):
        cols = _schema_feature_columns(
            self.df,
            "churned",
            passthrough=["customer_id"],
            ignored=[],
            explicit=["region", "plan_tier", "revenue"],
        )
        self.assertEqual(cols, ["region", "plan_tier", "revenue"])

    def test_execute_feature_schema_emits_ml_config_without_subsetting(self):
        node = _NodeStub()
        form_data = {
            "target_column": "churned",
            "task_type": "classification",
            "id_column": "customer_id",
            "feature_columns": ["region", "plan_tier", "revenue"],
        }
        result = execute_feature_schema(self.df, form_data, node)
        ml = result["ml_config"]
        self.assertEqual(ml["status"], "complete")
        self.assertIn("region", ml["selected_features"])
        self.assertEqual(ml["passthrough_columns"], ["customer_id"])
        self.assertEqual(len(self.df.columns), 5)

    def test_missing_target_raises(self):
        node = _NodeStub()
        with self.assertRaises(ValueError):
            execute_feature_schema(self.df, {"feature_columns": ["revenue"]}, node)


class PreprocessSelectionTests(SimpleTestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "customer_id": [1, 2, 3, 4],
            "region": ["US", "EU", "US", "EU"],
            "plan_tier": ["basic", "pro", "basic", "pro"],
            "revenue": [10.0, 20.0, 15.0, 25.0],
            "churned": [0, 1, 0, 1],
        })
        self.parent = MagicMock()
        self.parent.response_data = {
            "ml_config": {
                "target_column": "churned",
                "task_type": "classification",
                "selected_features": ["region", "plan_tier", "revenue"],
                "passthrough_columns": ["customer_id"],
                "status": "complete",
            },
        }
        self.node = MagicMock()
        self.node.parent = self.parent

    def test_split_column_types_includes_strings(self):
        numeric, categorical = _split_column_types(
            self.df,
            ["region", "plan_tier", "revenue"],
        )
        self.assertEqual(categorical, ["region", "plan_tier"])
        self.assertEqual(numeric, ["revenue"])

    def test_selection_method_defaults_to_none(self):
        self.assertEqual(_normalize_selection_method(None), "none")
        self.assertEqual(_normalize_selection_method("select_k_best"), "select_k_best")

    def test_apply_feature_selection_none_is_noop(self):
        import numpy as np

        matrix = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
        names = ["a", "b"]
        out, out_names, selector, meta = _apply_feature_selection(
            matrix,
            names,
            self.df["churned"],
            "classification",
            {"selection_method": "none"},
        )
        self.assertIsNone(selector)
        self.assertIsNone(meta)
        self.assertEqual(out_names, names)

    def test_fit_preprocess_encodes_categorical_columns(self):
        form_data = {
            "mode": "fit",
            "categorical_encoder": "onehot",
            "selection_method": "none",
            "encode_target": True,
            "drop_constant": False,
        }
        out_df, artifact = execute_fit_preprocess(self.df, form_data, self.node)
        self.assertGreater(len(artifact["output_feature_names"]), 1)
        encoded = artifact["output_feature_names"]
        self.assertTrue(any(name.startswith("cat_") for name in encoded))
        self.assertIn("churned", out_df.columns)
        self.assertIn("customer_id", out_df.columns)

    def test_fit_preprocess_label_encoder_produces_single_column_per_category(self):
        form_data = {
            "mode": "fit",
            "categorical_encoder": "label",
            "selection_method": "none",
            "encode_target": True,
            "drop_constant": False,
        }
        out_df, artifact = execute_fit_preprocess(self.df, form_data, self.node)
        encoded = artifact["output_feature_names"]
        self.assertEqual(len([name for name in encoded if name.startswith("cat_")]), 2)
        self.assertIn("churned", out_df.columns)

    def test_fit_preprocess_per_column_categorical_encoders(self):
        form_data = {
            "mode": "fit",
            "categorical_encoder": "onehot",
            "categorical_encoders": {
                "region": "label",
                "plan_tier": "ordinal",
            },
            "selection_method": "none",
            "encode_target": True,
            "drop_constant": False,
        }
        _out_df, artifact = execute_fit_preprocess(self.df, form_data, self.node)
        encoders = artifact["config"]["categorical_encoders"]
        self.assertEqual(encoders["region"], "label")
        self.assertEqual(encoders["plan_tier"], "ordinal")
        encoded = artifact["output_feature_names"]
        self.assertEqual(len([name for name in encoded if name.startswith("cat_")]), 2)
        mapping = {row["source_column"]: row["transform"] for row in artifact["column_mapping"]}
        self.assertEqual(mapping["region"], "label")
        self.assertEqual(mapping["plan_tier"], "ordinal")

    def test_fit_preprocess_select_k_best_reduces_features(self):
        form_data = {
            "mode": "fit",
            "categorical_encoder": "ordinal",
            "selection_method": "select_k_best",
            "k": 1,
            "drop_constant": False,
            "encode_target": True,
        }
        out_df, artifact = execute_fit_preprocess(self.df, form_data, self.node)
        self.assertEqual(len(artifact["output_feature_names"]), 1)
        self.assertIsNotNone(artifact.get("feature_selector"))
        self.assertIn("feature_selection", artifact["config"])
