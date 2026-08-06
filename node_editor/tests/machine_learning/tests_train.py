"""
Coverage for the Train node: resolving what to train on, and with what.

The node reads most of its configuration from an upstream ml_config rather
than its own form, so the resolution order matters. The rest is defending the
fit: a target with nulls, a non-numeric classification label, or no usable
feature columns all have to be refused with something the user can act on
rather than surfacing a LightGBM error from three frames down.
"""
import numpy as np
import pandas as pd
from django.test import SimpleTestCase

from node_editor.utils.machine_learning.train import (
    _build_model,
    _float_param,
    _hyperparameters,
    _int_param,
    _json_safe,
    _normalize_task_type,
    _prepare_xy,
    _resolve_feature_columns,
    _resolve_target_column,
    _truthy,
)


class _NodeStub:
    """Stands in for a NodeItem in the upstream walk.

    Deliberately not a MagicMock: _find_upstream_ml_config loops on
    ``node.parent`` until it runs out, and a mock manufactures a new truthy
    parent forever, so the walk never terminates.
    """

    def __init__(self, response_data=None, parent=None):
        self.response_data = response_data or {}
        self.parent = parent


def node_with_config(ml_config):
    """A node whose parent carries an ml_config, as Feature Select /
    Preprocess leave behind. The chain ends at the parent."""
    return _NodeStub(parent=_NodeStub(response_data={"ml_config": ml_config}))


TRAIN_DF = pd.DataFrame({
    "revenue": [10.0, 20.0, 30.0, 40.0],
    "visits": [1, 2, 3, 4],
    "region": ["US", "EU", "US", "EU"],
    "churned": [0, 1, 0, 1],
})


class JsonSafeTests(SimpleTestCase):
    def test_numpy_scalars_become_plain_python(self):
        self.assertIsInstance(_json_safe(np.int64(3)), int)
        self.assertIsInstance(_json_safe(np.float64(1.5)), float)
        self.assertIs(_json_safe(np.bool_(True)), True)

    def test_values_json_cannot_represent_become_null(self):
        self.assertIsNone(_json_safe(float("nan")))
        self.assertIsNone(_json_safe(float("inf")))

    def test_nested_structures_are_converted_throughout(self):
        self.assertEqual(
            _json_safe({"a": [np.int64(1), float("nan")]}), {"a": [1, None]},
        )

    def test_arrays_become_lists(self):
        self.assertEqual(_json_safe(np.array([1, 2])), [1, 2])


class ParamCoercionTests(SimpleTestCase):
    def test_a_numeric_string_from_the_form_is_coerced(self):
        self.assertEqual(_float_param({"learning_rate": "0.05"}, "learning_rate", default=0.1), 0.05)
        self.assertEqual(_int_param({"n_estimators": "300"}, "n_estimators", default=100), 300)

    def test_the_default_is_used_when_the_field_is_absent(self):
        self.assertEqual(_float_param({}, "learning_rate", default=0.1), 0.1)
        self.assertEqual(_int_param({}, "n_estimators", default=100), 100)

    def test_the_camel_case_alias_is_read(self):
        self.assertEqual(
            _int_param({"nEstimators": 50}, "n_estimators", "nEstimators", default=100), 50,
        )

    def test_something_unusable_is_refused_by_field_name(self):
        with self.assertRaisesRegex(ValueError, "learning_rate must be a number"):
            _float_param({"learning_rate": "fast"}, "learning_rate", default=0.1)
        with self.assertRaisesRegex(ValueError, "n_estimators must be an integer"):
            _int_param({"n_estimators": "many"}, "n_estimators", default=100)


class TaskTypeTests(SimpleTestCase):
    def test_the_known_task_types_are_kept(self):
        self.assertEqual(_normalize_task_type("classification"), "classification")
        self.assertEqual(_normalize_task_type(" REGRESSION "), "regression")

    def test_anything_else_resolves_to_nothing_so_upstream_decides(self):
        self.assertIsNone(_normalize_task_type("clustering"))
        self.assertIsNone(_normalize_task_type(None))
        self.assertIsNone(_normalize_task_type(""))


class ResolveTargetTests(SimpleTestCase):
    def test_the_form_field_wins(self):
        node = node_with_config({"target_column": "upstream"})

        self.assertEqual(_resolve_target_column({"target_column": "chosen"}, node), "chosen")

    def test_the_camel_case_field_is_read(self):
        node = node_with_config({})

        self.assertEqual(_resolve_target_column({"targetColumn": "chosen"}, node), "chosen")

    def test_it_falls_back_to_the_upstream_schema(self):
        """Feature Select is where the target is normally chosen."""
        node = node_with_config({"target_column": "churned"})

        self.assertEqual(_resolve_target_column({}, node), "churned")

    def test_a_blank_form_field_does_not_shadow_upstream(self):
        node = node_with_config({"target_column": "churned"})

        self.assertEqual(_resolve_target_column({"target_column": "  "}, node), "churned")

    def test_no_target_anywhere_is_refused(self):
        with self.assertRaisesRegex(ValueError, "target_column is required"):
            _resolve_target_column({}, node_with_config({}))


class ResolveFeatureColumnsTests(SimpleTestCase):
    @staticmethod
    def schema(selected):
        """An upstream ml_config. It must name a target column — that is what
        _find_upstream_ml_config looks for when deciding a node carries a
        usable schema, so a config without one is passed over entirely."""
        return node_with_config({"target_column": "churned", "selected_features": selected})

    def test_the_upstream_selection_is_used(self):
        node = self.schema(["revenue", "visits"])

        self.assertEqual(
            _resolve_feature_columns(TRAIN_DF, node, "churned"), ["revenue", "visits"],
        )

    def test_the_target_is_never_a_feature(self):
        node = self.schema(["revenue", "churned"])

        self.assertEqual(_resolve_feature_columns(TRAIN_DF, node, "churned"), ["revenue"])

    def test_a_selected_column_that_is_gone_is_dropped(self):
        node = self.schema(["revenue", "vanished"])

        self.assertEqual(_resolve_feature_columns(TRAIN_DF, node, "churned"), ["revenue"])

    def test_a_schema_that_names_no_target_is_passed_over(self):
        """Falls through to the numeric-column default rather than trusting a
        half-configured upstream node."""
        node = node_with_config({"selected_features": ["revenue"]})

        self.assertEqual(
            _resolve_feature_columns(TRAIN_DF, node, "churned"), ["revenue", "visits"],
        )

    def test_without_a_selection_every_numeric_column_is_used(self):
        """Text columns are excluded — LightGBM needs them encoded first."""
        features = _resolve_feature_columns(TRAIN_DF, node_with_config({}), "churned")

        self.assertEqual(features, ["revenue", "visits"])
        self.assertNotIn("region", features)


class PrepareXyTests(SimpleTestCase):
    def test_the_features_and_target_are_separated(self):
        X, y = _prepare_xy(TRAIN_DF, "churned", ["revenue", "visits"], "classification")

        self.assertEqual(list(X.columns), ["revenue", "visits"])
        self.assertEqual(list(y), [0, 1, 0, 1])

    def test_rows_with_a_null_target_are_dropped(self):
        df = TRAIN_DF.copy()
        df.loc[0, "churned"] = None

        X, y = _prepare_xy(df, "churned", ["revenue"], "classification")

        self.assertEqual(len(X), 3)
        self.assertEqual(len(y), 3)

    def test_rows_with_a_null_feature_are_dropped(self):
        df = TRAIN_DF.copy()
        df.loc[0, "revenue"] = None

        X, _y = _prepare_xy(df, "churned", ["revenue"], "classification")

        self.assertEqual(len(X), 3)

    def test_a_column_that_is_not_there_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "vanished"):
            _prepare_xy(TRAIN_DF, "churned", ["vanished"], "classification")

    def test_training_on_no_features_is_refused(self):
        with self.assertRaisesRegex(ValueError, "No feature columns"):
            _prepare_xy(TRAIN_DF, "churned", [], "classification")

    def test_a_frame_with_nothing_left_after_dropping_nulls_is_refused(self):
        df = pd.DataFrame({"churned": [None, None], "revenue": [1.0, 2.0]})

        with self.assertRaisesRegex(ValueError, "No rows remain"):
            _prepare_xy(df, "churned", ["revenue"], "classification")

    def test_a_text_classification_target_is_refused_with_advice(self):
        """LightGBM needs encoded labels; the message says where to do it."""
        df = TRAIN_DF.assign(churned=["yes", "no", "yes", "no"])

        with self.assertRaisesRegex(ValueError, "Encode labels in a preprocessing node"):
            _prepare_xy(df, "churned", ["revenue"], "classification")

    def test_a_regression_target_is_coerced_to_float(self):
        df = TRAIN_DF.assign(churned=["1.5", "2.5", "3.5", "4.5"])

        _X, y = _prepare_xy(df, "churned", ["revenue"], "regression")

        self.assertEqual(y.dtype, float)
        self.assertEqual(list(y), [1.5, 2.5, 3.5, 4.5])

    def test_a_regression_target_that_will_not_convert_is_refused(self):
        df = TRAIN_DF.assign(churned=["a", "b", "c", "d"])

        with self.assertRaisesRegex(ValueError, "Regression target must be numeric"):
            _prepare_xy(df, "churned", ["revenue"], "regression")

    def test_the_input_frame_is_left_untouched(self):
        before = TRAIN_DF.copy(deep=True)

        _prepare_xy(TRAIN_DF, "churned", ["revenue"], "classification")

        pd.testing.assert_frame_equal(TRAIN_DF, before)


class HyperparameterTests(SimpleTestCase):
    def test_the_defaults_are_complete(self):
        params = _hyperparameters({}, "regression")

        for key in (
            "n_estimators", "learning_rate", "max_depth", "num_leaves",
            "min_child_samples", "subsample", "colsample_bytree", "random_state",
        ):
            self.assertIn(key, params)

    def test_the_form_overrides_a_default(self):
        params = _hyperparameters({"n_estimators": 500, "learning_rate": 0.01}, "regression")

        self.assertEqual(params["n_estimators"], 500)
        self.assertEqual(params["learning_rate"], 0.01)

    def test_the_camel_case_fields_are_read(self):
        params = _hyperparameters({"nEstimators": 500, "maxDepth": 3}, "regression")

        self.assertEqual(params["n_estimators"], 500)
        self.assertEqual(params["max_depth"], 3)

    def test_the_run_is_seeded_so_a_re_run_reproduces(self):
        self.assertEqual(_hyperparameters({}, "regression")["random_state"], 42)
        self.assertEqual(_hyperparameters({"random_state": 7}, "regression")["random_state"], 7)

    def test_class_weight_applies_to_classification_only(self):
        classification = _hyperparameters({"class_weight": "balanced"}, "classification")
        regression = _hyperparameters({"class_weight": "balanced"}, "regression")

        self.assertEqual(classification["class_weight"], "balanced")
        self.assertNotIn("class_weight", regression)

    def test_an_empty_class_weight_is_treated_as_unset(self):
        for raw in ("", "none", "null", "  "):
            params = _hyperparameters({"class_weight": raw}, "classification")

            self.assertNotIn("class_weight", params, raw)

    def test_a_bad_hyperparameter_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "n_estimators must be an integer"):
            _hyperparameters({"n_estimators": "lots"}, "regression")


class BuildModelTests(SimpleTestCase):
    def test_the_task_type_picks_the_estimator(self):
        classifier = _build_model("classification", {"n_estimators": 10})
        regressor = _build_model("regression", {"n_estimators": 10})

        self.assertIn("Classifier", type(classifier).__name__)
        self.assertIn("Regressor", type(regressor).__name__)

    def test_the_hyperparameters_reach_the_estimator(self):
        model = _build_model("regression", {"n_estimators": 33, "learning_rate": 0.07})

        self.assertEqual(model.n_estimators, 33)
        self.assertEqual(model.learning_rate, 0.07)

    def test_the_estimator_is_quiet(self):
        """LightGBM's chatter would otherwise land in the worker logs on every run."""
        self.assertEqual(_build_model("regression", {}).verbosity, -1)


class TrainedModelTests(SimpleTestCase):
    """A real fit on a tiny frame — cheap, and the only way to know the pieces
    above actually compose into a usable model."""

    def test_a_classifier_fits_and_predicts(self):
        df = pd.DataFrame({
            "x": list(range(20)),
            "label": [0] * 10 + [1] * 10,
        })
        X, y = _prepare_xy(df, "label", ["x"], "classification")

        model = _build_model("classification", _hyperparameters({"n_estimators": 5}, "classification"))
        model.fit(X, y)

        self.assertEqual(len(model.predict(X)), 20)

    def test_a_regressor_fits_and_predicts(self):
        df = pd.DataFrame({"x": list(range(20)), "y": [i * 2.0 for i in range(20)]})
        X, y = _prepare_xy(df, "y", ["x"], "regression")

        model = _build_model("regression", _hyperparameters({"n_estimators": 5}, "regression"))
        model.fit(X, y)

        self.assertEqual(len(model.predict(X)), 20)

    def test_the_same_seed_reproduces_the_same_model(self):
        df = pd.DataFrame({"x": list(range(20)), "y": [i * 2.0 for i in range(20)]})
        X, y = _prepare_xy(df, "y", ["x"], "regression")

        first = _build_model("regression", _hyperparameters({"random_state": 1}, "regression"))
        second = _build_model("regression", _hyperparameters({"random_state": 1}, "regression"))
        first.fit(X, y)
        second.fit(X, y)

        np.testing.assert_array_equal(first.predict(X), second.predict(X))


class TruthyTests(SimpleTestCase):
    def test_the_flags_a_form_can_send(self):
        for raw in (True, 1, "1", "true", "yes", "on"):
            self.assertTrue(_truthy(raw), raw)
        for raw in (False, None, 0, "0", "false", "no", ""):
            self.assertFalse(_truthy(raw), raw)
