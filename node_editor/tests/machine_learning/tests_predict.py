"""
Coverage for the Predict node: scoring new rows with a trained model.

Predict has two upstream nodes rather than one — a model side and a data side —
so most of the risk is in telling them apart and in getting the labels back out.
A classifier returns class *indices*, and handing those to the user instead of
the original labels would be silently wrong rather than an error, so the
decoding path (and its fallbacks when the encoder cannot be used) is the bulk
of what is pinned here.
"""
import numpy as np
import pandas as pd
from django.test import SimpleTestCase

from node_editor.utils.machine_learning.predict import (
    _append_prediction_columns,
    _decode_class_predictions,
    _empty_response,
    _is_data_source_node,
    _is_model_source_node,
    _json_safe,
    _label_classes_from_artifact,
    _node_original_id,
    _normalize_task_type,
    _parquet_id_from_response,
    _pick,
    _prediction_output_column,
    _prediction_stats,
    _resolve_classification_threshold,
    _round_probabilities,
    _train_config_from_eval_config,
)


class _NodeStub:
    """An upstream node as predict reads it — type and last response only."""

    def __init__(self, original_id=None, response_data=None):
        self.original_id = original_id
        self.response_data = response_data


class _EncoderStub:
    """Stands in for the fitted LabelEncoder inside a preprocessor artifact."""

    def __init__(self, classes, *, broken=False):
        self.classes_ = list(classes)
        self.broken = broken

    def inverse_transform(self, indices):
        if self.broken:
            raise ValueError("unseen label")
        return np.array([self.classes_[i] for i in indices])


class PickTests(SimpleTestCase):
    def test_the_first_key_that_carries_a_value_wins(self):
        self.assertEqual(_pick({"a": 1, "b": 2}, "a", "b"), 1)

    def test_a_key_set_to_none_is_skipped(self):
        self.assertEqual(_pick({"a": None, "b": 2}, "a", "b"), 2)

    def test_nothing_found_gives_the_default(self):
        self.assertEqual(_pick({}, "a", default="fallback"), "fallback")


class JsonSafeTests(SimpleTestCase):
    def test_numpy_scalars_become_plain_python(self):
        self.assertIsInstance(_json_safe(np.int64(3)), int)
        self.assertIsInstance(_json_safe(np.float64(1.5)), float)
        self.assertIsInstance(_json_safe(np.bool_(False)), bool)

    def test_values_json_cannot_hold_become_null(self):
        self.assertIsNone(_json_safe(float("nan")))
        self.assertIsNone(_json_safe(float("inf")))

    def test_nested_structures_are_converted_throughout(self):
        self.assertEqual(_json_safe({"a": [np.int64(1), float("nan")]}), {"a": [1, None]})

    def test_dictionary_keys_become_strings(self):
        self.assertEqual(_json_safe({1: "a"}), {"1": "a"})


class NormalizeTaskTypeTests(SimpleTestCase):
    def test_the_two_supported_tasks_are_kept(self):
        self.assertEqual(_normalize_task_type("classification"), "classification")
        self.assertEqual(_normalize_task_type("regression"), "regression")

    def test_the_value_is_case_insensitive_and_trimmed(self):
        self.assertEqual(_normalize_task_type("  Classification "), "classification")

    def test_an_unknown_or_missing_task_reads_as_unknown(self):
        """Predict cannot guess: unknown means the node stays pending."""
        self.assertIsNone(_normalize_task_type("clustering"))
        self.assertIsNone(_normalize_task_type(None))
        self.assertIsNone(_normalize_task_type("   "))


class NodeOriginalIdTests(SimpleTestCase):
    def test_the_node_type_is_read_case_insensitively(self):
        self.assertEqual(_node_original_id(_NodeStub("Train")), "train")
        self.assertEqual(_node_original_id(_NodeStub("  TRAIN ")), "train")

    def test_a_node_with_no_type_reads_as_empty(self):
        self.assertEqual(_node_original_id(_NodeStub(None)), "")


class ModelSourceTests(SimpleTestCase):
    def test_a_train_node_is_a_model_source(self):
        self.assertTrue(_is_model_source_node(_NodeStub("train")))

    def test_an_evaluation_node_is_a_model_source_under_either_spelling(self):
        self.assertTrue(_is_model_source_node(_NodeStub("evaluation")))
        self.assertTrue(_is_model_source_node(_NodeStub("evaluate")))

    def test_any_node_carrying_a_model_and_its_config_counts(self):
        """A renamed or custom node is still a model source if it produced one."""
        node = _NodeStub("something_else", {"model_file_id": 7, "train_config": {"task_type": "regression"}})

        self.assertTrue(_is_model_source_node(node))

    def test_the_camel_case_config_key_is_accepted(self):
        node = _NodeStub("x", {"model_file_id": 7, "trainConfig": {"a": 1}})

        self.assertTrue(_is_model_source_node(node))

    def test_an_eval_config_counts_as_the_config(self):
        node = _NodeStub("x", {"model_file_id": 7, "eval_config": {"a": 1}})

        self.assertTrue(_is_model_source_node(node))

    def test_a_model_file_with_no_config_is_not_enough(self):
        self.assertFalse(_is_model_source_node(_NodeStub("x", {"model_file_id": 7})))

    def test_a_plain_data_node_is_not_a_model_source(self):
        self.assertFalse(_is_model_source_node(_NodeStub("read_csv", {"parquet_file_id": 3})))

    def test_a_node_that_has_never_run_is_not_a_model_source(self):
        self.assertFalse(_is_model_source_node(_NodeStub("read_csv", None)))


class DataSourceTests(SimpleTestCase):
    def test_a_node_that_produced_a_table_is_a_data_source(self):
        self.assertTrue(_is_data_source_node(_NodeStub("read_csv", {"parquet_file_id": 3})))

    def test_a_model_source_is_never_also_the_data_source(self):
        """Train writes a parquet too, but it is not the rows to score."""
        node = _NodeStub("train", {"parquet_file_id": 3, "model_file_id": 7, "train_config": {}})

        self.assertFalse(_is_data_source_node(node))

    def test_a_node_with_no_table_is_not_a_data_source(self):
        self.assertFalse(_is_data_source_node(_NodeStub("filter", {})))
        self.assertFalse(_is_data_source_node(_NodeStub("filter", None)))


class ParquetIdTests(SimpleTestCase):
    def test_the_id_is_read_under_either_spelling(self):
        self.assertEqual(_parquet_id_from_response({"parquet_file_id": 3}), 3)
        self.assertEqual(_parquet_id_from_response({"parquetFileId": 3}), 3)

    def test_a_numeric_string_is_coerced(self):
        self.assertEqual(_parquet_id_from_response({"parquet_file_id": "3"}), 3)

    def test_no_table_reads_as_none(self):
        self.assertIsNone(_parquet_id_from_response({}))
        self.assertIsNone(_parquet_id_from_response({"parquet_file_id": None}))


class TrainConfigFromEvalConfigTests(SimpleTestCase):
    def test_the_fields_predict_needs_are_carried_across(self):
        out = _train_config_from_eval_config({
            "task_type": "classification",
            "target_column": "y",
            "preprocessor_file_id": 5,
            "feature_names": ["a", "b"],
            "status": "complete",
        })

        self.assertEqual(out["task_type"], "classification")
        self.assertEqual(out["target_column"], "y")
        self.assertEqual(out["preprocessor_file_id"], 5)
        self.assertEqual(out["feature_names"], ["a", "b"])

    def test_fields_the_evaluation_did_not_have_are_left_out(self):
        """An absent key must not become an explicit None downstream."""
        out = _train_config_from_eval_config({"task_type": "regression"})

        self.assertEqual(out, {"task_type": "regression"})
        self.assertNotIn("target_column", out)

    def test_an_empty_evaluation_gives_nothing(self):
        self.assertEqual(_train_config_from_eval_config({}), {})


class ClassificationThresholdTests(SimpleTestCase):
    def test_it_splits_at_the_halfway_point_by_default(self):
        threshold, _ = _resolve_classification_threshold(None, {})

        self.assertEqual(threshold, 0.5)

    def test_an_explicit_threshold_is_used(self):
        threshold, _ = _resolve_classification_threshold(None, {"classification_threshold": 0.7})

        self.assertEqual(threshold, 0.7)

    def test_every_alias_the_panel_might_have_saved_is_read(self):
        for key in (
            "classification_threshold", "classificationThreshold",
            "decision_threshold", "decisionThreshold", "threshold",
        ):
            threshold, _ = _resolve_classification_threshold(None, {key: 0.7})
            self.assertEqual(threshold, 0.7, key)

    def test_a_numeric_string_from_the_form_is_accepted(self):
        threshold, _ = _resolve_classification_threshold(None, {"threshold": "0.7"})

        self.assertEqual(threshold, 0.7)


class LabelClassesTests(SimpleTestCase):
    def test_the_classes_are_read_off_the_fitted_encoder(self):
        artifact = {"target_encoder": _EncoderStub(["no", "yes"])}

        self.assertEqual(_label_classes_from_artifact(artifact), ["no", "yes"])

    def test_the_classes_are_returned_as_strings(self):
        artifact = {"target_encoder": _EncoderStub([0, 1])}

        self.assertEqual(_label_classes_from_artifact(artifact), ["0", "1"])

    def test_nothing_to_read_gives_an_empty_list(self):
        self.assertEqual(_label_classes_from_artifact(None), [])
        self.assertEqual(_label_classes_from_artifact({}), [])
        self.assertEqual(_label_classes_from_artifact({"target_encoder": None}), [])


class DecodeClassPredictionsTests(SimpleTestCase):
    def test_a_regression_prediction_is_left_as_the_number_it_is(self):
        prediction = np.array([1.5, 2.5])

        out = _decode_class_predictions(prediction, task_type="regression")

        self.assertIs(out, prediction)

    def test_class_indices_become_the_original_labels(self):
        """Handing back 0 and 1 instead of "no" and "yes" would be silently wrong."""
        artifact = {"target_encoder": _EncoderStub(["no", "yes"])}

        out = _decode_class_predictions(
            np.array([0, 1, 1]), task_type="classification", preprocessor_artifact=artifact,
        )

        self.assertEqual(list(out), ["no", "yes", "yes"])

    def test_probabilities_rounded_to_a_class_are_decoded(self):
        """LightGBM returns floats even for a class index."""
        artifact = {"target_encoder": _EncoderStub(["no", "yes"])}

        out = _decode_class_predictions(
            np.array([0.0, 1.0]), task_type="classification", preprocessor_artifact=artifact,
        )

        self.assertEqual(list(out), ["no", "yes"])

    def test_a_broken_encoder_falls_back_to_the_stored_class_list(self):
        artifact = {"target_encoder": _EncoderStub(["no", "yes"], broken=True)}

        out = _decode_class_predictions(
            np.array([0, 1]), task_type="classification", preprocessor_artifact=artifact,
        )

        self.assertEqual(list(out), ["no", "yes"])

    def test_an_index_outside_the_known_classes_falls_back_to_its_number(self):
        artifact = {"target_encoder": _EncoderStub(["no", "yes"], broken=True)}

        out = _decode_class_predictions(
            np.array([5]), task_type="classification", preprocessor_artifact=artifact,
        )

        self.assertEqual(list(out), ["5"])

    def test_with_no_artifact_the_indices_are_returned_as_they_are(self):
        out = _decode_class_predictions(np.array([0, 1]), task_type="classification")

        self.assertEqual(list(out), [0, 1])


class PredictionOutputColumnTests(SimpleTestCase):
    def test_the_prediction_takes_the_target_column_name(self):
        self.assertEqual(_prediction_output_column("churn"), "churn")

    def test_the_name_is_trimmed(self):
        self.assertEqual(_prediction_output_column("  churn "), "churn")

    def test_an_unknown_target_falls_back_to_a_generic_name(self):
        self.assertEqual(_prediction_output_column(None), "prediction")
        self.assertEqual(_prediction_output_column("   "), "prediction")


class AppendPredictionColumnsTests(SimpleTestCase):
    def setUp(self):
        self.raw = pd.DataFrame({"id": [1, 2], "age": [30, 40]})

    def test_the_prediction_is_added_beside_the_original_rows(self):
        out = _append_prediction_columns(
            self.raw, np.array([0.1, 0.2]), None, target_column="score",
        )

        self.assertEqual(list(out.columns), ["id", "age", "score"])
        self.assertEqual(list(out["score"]), [0.1, 0.2])

    def test_the_input_frame_is_left_untouched(self):
        before = self.raw.copy(deep=True)

        _append_prediction_columns(self.raw, np.array([1, 2]), None)

        pd.testing.assert_frame_equal(self.raw, before)

    def test_the_decoded_labels_are_shown_rather_than_the_indices(self):
        out = _append_prediction_columns(
            self.raw,
            np.array([0, 1]),
            None,
            decoded_prediction=np.array(["no", "yes"]),
            target_column="churn",
        )

        self.assertEqual(list(out["churn"]), ["no", "yes"])

    def test_a_column_is_added_per_class_probability(self):
        proba = np.array([[0.9, 0.1], [0.2, 0.8]])

        out = _append_prediction_columns(self.raw, np.array([0, 1]), proba)

        self.assertIn("probability_class_0", out.columns)
        self.assertIn("probability_class_1", out.columns)
        self.assertEqual(list(out["probability_class_1"]), [0.1, 0.8])

    def test_the_probabilities_are_rounded_for_display(self):
        proba = np.array([[0.123456789, 0.876543211]])
        raw = pd.DataFrame({"id": [1]})

        out = _append_prediction_columns(raw, np.array([1]), proba)

        self.assertEqual(out["probability_class_0"].iloc[0], 0.1235)

    def test_no_probability_columns_are_added_for_a_regression(self):
        out = _append_prediction_columns(self.raw, np.array([1.0, 2.0]), None)

        self.assertEqual(list(out.columns), ["id", "age", "prediction"])


class RoundProbabilitiesTests(SimpleTestCase):
    def test_probabilities_are_rounded_to_four_places(self):
        out = _round_probabilities(np.array([0.123456789]))

        self.assertEqual(out[0], 0.1235)

    def test_the_shape_is_preserved(self):
        out = _round_probabilities(np.array([[0.1, 0.9], [0.2, 0.8]]))

        self.assertEqual(out.shape, (2, 2))


class PredictionStatsTests(SimpleTestCase):
    def test_a_regression_is_summarised_by_its_range(self):
        stats = _prediction_stats(np.array([1.0, 2.0, 3.0]), "regression")

        self.assertEqual(stats["task_type"], "regression")
        self.assertEqual(stats["count"], 3)
        self.assertEqual(stats["min"], 1.0)
        self.assertEqual(stats["max"], 3.0)
        self.assertEqual(stats["mean"], 2.0)

    def test_a_regression_that_predicted_nothing_usable_reports_no_range(self):
        stats = _prediction_stats(np.array([np.nan, np.nan]), "regression")

        self.assertEqual(stats["count"], 0)
        self.assertIsNone(stats["min"])
        self.assertIsNone(stats["mean"])

    def test_a_classification_is_summarised_by_its_class_counts(self):
        stats = _prediction_stats(np.array(["yes", "no", "yes"]), "classification")

        self.assertEqual(stats["task_type"], "classification")
        self.assertEqual(stats["count"], 3)
        self.assertEqual(stats["class_distribution"], {"yes": 2, "no": 1})

    def test_the_decoded_labels_are_counted_rather_than_the_indices(self):
        stats = _prediction_stats(
            np.array([0, 1, 1]), "classification", decoded_prediction=np.array(["no", "yes", "yes"]),
        )

        self.assertEqual(stats["class_distribution"], {"yes": 2, "no": 1})

    def test_the_counts_are_plain_integers_for_the_json_response(self):
        stats = _prediction_stats(np.array([1, 1]), "classification")

        for value in stats["class_distribution"].values():
            self.assertIsInstance(value, int)


class EmptyResponseTests(SimpleTestCase):
    def test_it_carries_the_message_and_an_unavailable_status(self):
        out = _empty_response("Connect a model and a data source.")

        self.assertEqual(out["message"], "Connect a model and a data source.")
        self.assertEqual(out["predict_config"]["status"], "unavailable")

    def test_the_panel_can_read_either_spelling(self):
        out = _empty_response("nope")

        self.assertEqual(out["predictConfig"], out["predict_config"])

    def test_the_stats_are_the_shape_the_panel_expects(self):
        self.assertEqual(
            _empty_response("nope")["stats"], {"rows": 0, "columns": 0, "column_names": []},
        )
