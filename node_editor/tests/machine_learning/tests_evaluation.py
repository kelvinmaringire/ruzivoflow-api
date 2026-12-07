"""
Coverage for the Evaluation node: scoring a trained model against the held-out
test split.

The evaluation is only trustworthy if the test rows were never seen during
training, so the artifact leak check (target must not appear among the feature
columns) and the feature-name reconciliation between train config and
preprocessor output are the load-bearing parts here. The metrics themselves
also have to degrade gracefully: a test split that happens to contain one class
cannot produce a ROC AUC, and reporting one anyway would be a lie.
"""
from unittest import mock

import numpy as np
import pandas as pd
from django.test import SimpleTestCase

from node_editor.utils.machine_learning.evaluation import (
    _assert_artifact_leak_safe,
    _build_response_data,
    _classification_metrics,
    _confusion_matrix_figure,
    _dark_layout,
    _feature_names_from_train_config,
    _json_safe,
    _label_classes_from_artifact,
    _normalize_average,
    _pick,
    _preprocessor_id_from_node_response,
    _regression_metrics,
    _split_holdout_metadata,
    _target_from_train_config,
    _task_type_from_train_config,
)
from node_editor.utils.plotly_table import PREVIEW_MAX_ROWS


class _EncoderStub:
    def __init__(self, classes):
        self.classes_ = list(classes)


class PickTests(SimpleTestCase):
    def test_the_first_key_that_carries_a_value_wins(self):
        self.assertEqual(_pick({"a": 1, "b": 2}, "a", "b"), 1)

    def test_a_key_set_to_none_is_skipped(self):
        self.assertEqual(_pick({"a": None, "b": 2}, "a", "b"), 2)

    def test_nothing_found_gives_the_default(self):
        self.assertEqual(_pick({}, "a", default=5), 5)


class JsonSafeTests(SimpleTestCase):
    def test_numpy_scalars_become_plain_python(self):
        self.assertIsInstance(_json_safe(np.float64(0.5)), float)
        self.assertIsInstance(_json_safe(np.int64(3)), int)

    def test_a_metric_that_could_not_be_computed_becomes_null(self):
        """r2 on a constant target is nan; JSON cannot carry that."""
        self.assertIsNone(_json_safe(float("nan")))
        self.assertIsNone(_json_safe(float("inf")))

    def test_nested_structures_are_converted_throughout(self):
        """A confusion matrix arrives as a list of lists of numpy ints."""
        self.assertEqual(_json_safe([[np.int64(1)], [float("nan")]]), [[1], [None]])


class NormalizeAverageTests(SimpleTestCase):
    def test_the_supported_averages_are_kept(self):
        for avg in ("micro", "macro", "weighted"):
            self.assertEqual(_normalize_average(avg), avg)

    def test_the_value_is_case_insensitive_and_trimmed(self):
        self.assertEqual(_normalize_average("  MACRO "), "macro")

    def test_an_unsupported_average_falls_back_to_weighted(self):
        """Weighted is the safe choice on an imbalanced test split."""
        self.assertEqual(_normalize_average("binary"), "weighted")
        self.assertEqual(_normalize_average(None), "weighted")
        self.assertEqual(_normalize_average(""), "weighted")


class ArtifactLeakSafetyTests(SimpleTestCase):
    """
    If the target ever reaches the feature transform, the model has effectively
    seen the answer and every metric downstream is meaningless.
    """

    def test_a_clean_artifact_passes(self):
        artifact = {"target_column": "y", "feature_columns": ["a", "b"]}

        self.assertIsNone(_assert_artifact_leak_safe(artifact))

    def test_the_target_appearing_as_a_feature_is_refused(self):
        artifact = {"target_column": "y", "feature_columns": ["a", "y"]}

        with self.assertRaisesRegex(ValueError, "refit Preprocess upstream"):
            _assert_artifact_leak_safe(artifact)

    def test_the_target_named_in_the_message_so_it_can_be_found(self):
        artifact = {"target_column": "churn", "feature_columns": ["churn"]}

        with self.assertRaisesRegex(ValueError, "churn"):
            _assert_artifact_leak_safe(artifact)

    def test_the_target_carried_through_untransformed_is_also_refused(self):
        artifact = {
            "target_column": "y",
            "feature_columns": ["a"],
            "passthrough_columns": ["y"],
        }

        with self.assertRaisesRegex(ValueError, "passthrough_columns"):
            _assert_artifact_leak_safe(artifact)

    def test_an_artifact_with_no_target_cannot_be_checked_and_is_refused(self):
        with self.assertRaisesRegex(ValueError, "missing target_column"):
            _assert_artifact_leak_safe({"feature_columns": ["a"]})

    def test_an_artifact_with_no_features_is_refused(self):
        with self.assertRaisesRegex(ValueError, "missing feature_columns"):
            _assert_artifact_leak_safe({"target_column": "y"})


class SplitHoldoutMetadataTests(SimpleTestCase):
    def test_the_test_and_train_tables_are_read_off_the_split_response(self):
        test_id, train_id, rows = _split_holdout_metadata({
            "test_parquet_file_id": 9,
            "parquet_file_id": 8,
            "split_config": {"test_rows": 20},
        })

        self.assertEqual(test_id, 9)
        self.assertEqual(train_id, 8)
        self.assertEqual(rows, 20)

    def test_the_camel_case_keys_are_accepted(self):
        test_id, train_id, _ = _split_holdout_metadata({
            "testParquetFileId": 9, "parquetFileId": 8,
        })

        self.assertEqual(test_id, 9)
        self.assertEqual(train_id, 8)

    def test_the_row_count_falls_back_to_the_test_stats(self):
        _, _, rows = _split_holdout_metadata({"test_stats": {"rows": 15}})

        self.assertEqual(rows, 15)

    def test_the_split_config_wins_over_the_stats(self):
        _, _, rows = _split_holdout_metadata({
            "split_config": {"test_rows": 20}, "test_stats": {"rows": 15},
        })

        self.assertEqual(rows, 20)

    def test_a_split_that_has_not_run_reports_nothing(self):
        self.assertEqual(_split_holdout_metadata({}), (None, None, None))


class PreprocessorIdTests(SimpleTestCase):
    def test_a_completed_preprocess_offers_its_artifact(self):
        response = {
            "preprocessor_file_id": 5,
            "preprocess_config": {"status": "complete"},
        }

        self.assertEqual(_preprocessor_id_from_node_response(response), 5)

    def test_an_artifact_with_no_status_recorded_is_accepted(self):
        self.assertEqual(_preprocessor_id_from_node_response({"preprocessor_file_id": 5}), 5)

    def test_a_preprocess_still_running_is_not_used(self):
        """A half-finished artifact would transform the test rows differently."""
        response = {
            "preprocessor_file_id": 5,
            "preprocess_config": {"status": "pending"},
        }

        self.assertIsNone(_preprocessor_id_from_node_response(response))

    def test_the_camel_case_keys_are_accepted(self):
        response = {"preprocessorFileId": 5, "preprocessConfig": {"status": "complete"}}

        self.assertEqual(_preprocessor_id_from_node_response(response), 5)

    def test_a_node_with_no_artifact_offers_nothing(self):
        self.assertIsNone(_preprocessor_id_from_node_response({}))


class TrainConfigReadingTests(SimpleTestCase):
    def test_the_task_type_is_read(self):
        self.assertEqual(_task_type_from_train_config({"task_type": "classification"}), "classification")
        self.assertEqual(_task_type_from_train_config({"task_type": " Regression "}), "regression")

    def test_an_unusable_task_type_is_refused(self):
        with self.assertRaisesRegex(ValueError, "classification"):
            _task_type_from_train_config({"task_type": "clustering"})
        with self.assertRaisesRegex(ValueError, "classification"):
            _task_type_from_train_config({})

    def test_the_target_is_read(self):
        self.assertEqual(_target_from_train_config({"target_column": "y"}), "y")

    def test_a_missing_target_is_refused(self):
        with self.assertRaisesRegex(ValueError, "target_column is missing"):
            _target_from_train_config({})


class FeatureNameReconciliationTests(SimpleTestCase):
    def test_the_trained_feature_names_are_used(self):
        names, warnings = _feature_names_from_train_config(
            {"feature_names": ["a", "b"]}, "y",
        )

        self.assertEqual(names, ["a", "b"])
        self.assertEqual(warnings, [])

    def test_the_target_is_never_treated_as_a_feature(self):
        names, _ = _feature_names_from_train_config({"feature_names": ["a", "y"]}, "y")

        self.assertEqual(names, ["a"])

    def test_a_train_config_with_no_feature_names_is_refused(self):
        with self.assertRaisesRegex(ValueError, "feature_names is required"):
            _feature_names_from_train_config({}, "y")

    def test_a_config_naming_only_the_target_is_refused(self):
        with self.assertRaisesRegex(ValueError, "feature_names is empty"):
            _feature_names_from_train_config({"feature_names": ["y"]}, "y")

    def test_a_feature_the_preprocessor_does_not_produce_is_refused_by_name(self):
        """Feeding the model a missing column would score it on garbage."""
        with self.assertRaisesRegex(ValueError, "gone"):
            _feature_names_from_train_config(
                {"feature_names": ["a", "gone"]}, "y", ["a", "b"],
            )

    def test_extra_preprocessor_columns_are_a_note_not_a_failure(self):
        names, warnings = _feature_names_from_train_config(
            {"feature_names": ["a"]}, "y", ["a", "b"],
        )

        self.assertEqual(names, ["a"])
        self.assertEqual(warnings[0]["code"], "preprocessor_features_unused")
        self.assertEqual(warnings[0]["severity"], "info")

    def test_a_different_column_order_is_a_note_and_the_train_order_wins(self):
        """LightGBM matches features positionally, so the train order is the one that counts."""
        names, warnings = _feature_names_from_train_config(
            {"feature_names": ["b", "a"]}, "y", ["a", "b"],
        )

        self.assertEqual(names, ["b", "a"])
        self.assertEqual(warnings[0]["code"], "feature_order_differs")

    def test_a_matching_order_raises_no_note(self):
        _, warnings = _feature_names_from_train_config(
            {"feature_names": ["a", "b"]}, "y", ["a", "b"],
        )

        self.assertEqual(warnings, [])


class LabelClassesTests(SimpleTestCase):
    def test_the_classes_are_read_off_the_fitted_encoder(self):
        self.assertEqual(
            _label_classes_from_artifact({"target_encoder": _EncoderStub(["no", "yes"])}),
            ["no", "yes"],
        )

    def test_the_classes_are_returned_as_strings(self):
        self.assertEqual(
            _label_classes_from_artifact({"target_encoder": _EncoderStub([0, 1])}), ["0", "1"],
        )

    def test_a_regression_artifact_has_no_classes(self):
        self.assertEqual(_label_classes_from_artifact({}), [])
        self.assertEqual(_label_classes_from_artifact({"target_encoder": None}), [])


class ClassificationMetricTests(SimpleTestCase):
    def metrics(self, y_true, y_pred, **kwargs):
        params = {
            "class_labels": [0, 1],
            "display_labels": ["no", "yes"],
        }
        params.update(kwargs)
        return _classification_metrics(
            np.asarray(y_true), np.asarray(y_pred), "weighted", **params,
        )

    def test_a_perfect_prediction_scores_one(self):
        out = self.metrics([0, 1, 0, 1], [0, 1, 0, 1])

        self.assertEqual(out["accuracy"], 1.0)
        self.assertEqual(out["f1"], 1.0)

    def test_the_sample_and_class_counts_are_reported(self):
        out = self.metrics([0, 1], [0, 1])

        self.assertEqual(out["n_samples"], 2)
        self.assertEqual(out["n_classes"], 2)

    def test_the_confusion_matrix_is_json_ready_with_readable_labels(self):
        out = self.metrics([0, 1, 0], [0, 1, 1])

        self.assertEqual(out["confusion_matrix"], [[1, 1], [0, 1]])
        self.assertEqual(out["confusion_matrix_labels"], ["no", "yes"])

    def test_a_class_never_predicted_scores_zero_rather_than_erroring(self):
        out = self.metrics([0, 1], [0, 0])

        self.assertIsNotNone(out["precision"])
        self.assertIsNotNone(out["recall"])

    def test_the_ranking_metrics_are_added_when_scores_are_available(self):
        out = self.metrics([0, 1, 0, 1], [0, 1, 0, 1], y_score=np.array([0.1, 0.9, 0.2, 0.8]))

        self.assertIn("roc_auc", out)
        self.assertIn("pr_auc", out)
        self.assertEqual(out["roc_auc"], 1.0)

    def test_a_test_split_with_one_class_cannot_be_ranked(self):
        """ROC AUC is undefined with a single class; reporting one would be a lie."""
        out = self.metrics([1, 1], [1, 1], y_score=np.array([0.9, 0.8]))

        self.assertNotIn("roc_auc", out)

    def test_a_multiclass_run_reports_a_one_vs_rest_auc(self):
        out = self.metrics(
            [0, 1, 2],
            [0, 1, 2],
            class_labels=[0, 1, 2],
            display_labels=["a", "b", "c"],
            y_proba=np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]),
        )

        self.assertIn("roc_auc_ovr", out)
        self.assertNotIn("roc_auc", out)

    def test_every_metric_is_json_safe(self):
        out = self.metrics([0, 1], [0, 1])

        for key in ("accuracy", "precision", "recall", "f1"):
            self.assertIsInstance(out[key], float)


class RegressionMetricTests(SimpleTestCase):
    def test_a_perfect_prediction_scores_no_error(self):
        out = _regression_metrics(np.array([1.0, 2.0]), np.array([1.0, 2.0]))

        self.assertEqual(out["mae"], 0.0)
        self.assertEqual(out["mse"], 0.0)
        self.assertEqual(out["rmse"], 0.0)
        self.assertEqual(out["r2"], 1.0)

    def test_the_errors_are_computed(self):
        out = _regression_metrics(np.array([1.0, 2.0]), np.array([2.0, 4.0]))

        self.assertEqual(out["mae"], 1.5)
        self.assertEqual(out["mse"], 2.5)
        self.assertAlmostEqual(out["rmse"], 2.5 ** 0.5)

    def test_the_root_error_is_the_square_root_of_the_squared_error(self):
        out = _regression_metrics(np.array([0.0, 0.0]), np.array([3.0, 4.0]))

        self.assertAlmostEqual(out["rmse"], out["mse"] ** 0.5)

    def test_the_sample_count_is_reported(self):
        out = _regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))

        self.assertEqual(out["n_samples"], 3)

    def test_a_constant_target_predicted_exactly_still_scores_one(self):
        """
        sklearn treats a perfect fit as r2 1.0 even with no variance to explain,
        rather than the nan the 1 - SS_res/SS_tot formula would give.
        """
        out = _regression_metrics(np.array([2.0, 2.0]), np.array([2.0, 2.0]))

        self.assertEqual(out["r2"], 1.0)

    def test_a_constant_target_predicted_badly_scores_zero_not_minus_infinity(self):
        """
        With no variance to explain, 1 - SS_res/SS_tot would divide by zero.
        sklearn returns 0.0 instead, so the panel gets a number it can render.
        """
        out = _regression_metrics(np.array([2.0, 2.0]), np.array([1.0, 3.0]))

        self.assertEqual(out["r2"], 0.0)

    def test_every_metric_is_json_safe(self):
        out = _regression_metrics(np.array([1.0, 2.0]), np.array([2.0, 4.0]))

        for key in ("mae", "mse", "rmse"):
            self.assertIsInstance(out[key], float)


class ChartLayoutTests(SimpleTestCase):
    def test_the_charts_share_a_transparent_dark_layout(self):
        layout = _dark_layout()

        self.assertEqual(layout["template"], "plotly_dark")
        self.assertEqual(layout["paper_bgcolor"], "rgba(0,0,0,0)")
        self.assertEqual(layout["plot_bgcolor"], "rgba(0,0,0,0)")

    def test_a_caller_can_add_to_the_layout(self):
        self.assertEqual(_dark_layout(title="Confusion matrix")["title"], "Confusion matrix")

    def test_a_caller_can_override_the_shared_defaults(self):
        self.assertEqual(_dark_layout(template="plotly")["template"], "plotly")

    def test_the_confusion_matrix_is_drawn_as_a_labelled_heatmap(self):
        fig = _confusion_matrix_figure(
            np.array([0, 1, 0]),
            np.array([0, 1, 1]),
            class_labels=[0, 1],
            display_labels=["no", "yes"],
        )

        self.assertEqual(fig["data"][0]["type"], "heatmap")
        self.assertEqual(list(fig["data"][0]["x"]), ["no", "yes"])
        self.assertEqual(list(fig["data"][0]["y"]), ["no", "yes"])

    def test_the_confusion_matrix_axes_say_which_way_round_it_is(self):
        fig = _confusion_matrix_figure(
            np.array([0, 1]), np.array([0, 1]), class_labels=[0, 1], display_labels=["no", "yes"],
        )

        self.assertEqual(fig["layout"]["xaxis"]["title"]["text"], "Predicted")
        self.assertEqual(fig["layout"]["yaxis"]["title"]["text"], "Actual")

    def test_each_cell_carries_its_count_as_text(self):
        fig = _confusion_matrix_figure(
            np.array([0, 0]), np.array([0, 0]), class_labels=[0, 1], display_labels=["no", "yes"],
        )

        self.assertEqual(fig["data"][0]["text"][0][0], "2")


class HoldoutPreviewTests(SimpleTestCase):
    """
    The panel has no way to read a parquet itself, so the holdout rows it shows
    have to travel in response_data. They cannot ride on `plotly_figure` — that
    key already carries the evaluation chart, and the panel would show one in
    place of the other.
    """

    HOLDOUT = pd.DataFrame({"age": [31, 44, 25], "churned": [0, 1, 0]})

    def _build(self, *, form_data=None, figures=None, test_parquet_file_id=20):
        cfg = {"status": "not_executed"}
        if test_parquet_file_id is not None:
            cfg["test_parquet_file_id"] = test_parquet_file_id

        doc = mock.MagicMock(id=20, title="test.parquet")
        doc.file.url = "/media/test.parquet"

        with mock.patch(
            "node_editor.utils.machine_learning.evaluation.Document"
        ) as document, mock.patch(
            "node_editor.utils.machine_learning.evaluation.pd.read_parquet",
            return_value=self.HOLDOUT,
        ):
            document.objects.get.return_value = doc
            return _build_response_data(cfg, figures=figures, form_data=form_data)

    def test_the_holdout_rows_are_previewed_as_a_table(self):
        trace = self._build()["holdout_preview"]["data"][0]

        self.assertEqual(trace["type"], "table")
        self.assertEqual(list(trace["header"]["values"]), [["age"], ["churned"]])
        self.assertEqual(list(trace["cells"]["values"][0]), ["31", "44", "25"])

    def test_the_preview_defaults_to_the_shared_row_cap(self):
        self.assertEqual(self._build()["preview_max_rows"], PREVIEW_MAX_ROWS)

    def test_the_row_count_the_panel_asked_for_is_honoured(self):
        result = self._build(form_data={"preview_max_rows": 5})

        self.assertEqual(result["preview_max_rows"], 5)

    def test_an_unusable_row_count_falls_back_to_the_default(self):
        result = self._build(form_data={"preview_max_rows": 99})

        self.assertEqual(result["preview_max_rows"], PREVIEW_MAX_ROWS)

    def test_the_evaluation_chart_keeps_the_figure_keys(self):
        chart = {"data": [{"type": "heatmap", "z": [[1, 0], [0, 1]]}]}

        result = self._build(figures={"confusion_matrix": chart})

        self.assertEqual(result["plotly_figure"], chart)
        self.assertEqual(result["figure"], chart)
        self.assertEqual(result["holdout_preview"]["data"][0]["type"], "table")

    def test_a_node_with_no_holdout_yet_previews_nothing(self):
        result = self._build(test_parquet_file_id=None)

        self.assertNotIn("holdout_preview", result)
        self.assertNotIn("preview_max_rows", result)
