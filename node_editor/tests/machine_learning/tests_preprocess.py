"""
Coverage for the Preprocess node: raw schema features → an ML-ready matrix.

This is the node that actually changes the data, and almost everything that
can go wrong here is silent. An encoder that drops a column leaves the model
training on less than the user chose; a transformer name that does not survive
the round trip breaks the column mapping the panel shows; a passthrough id
that gets filtered out before the output frame is assembled means predictions
come back with nothing to join them to.

The fitted artifact is the other half of the contract — Predict reloads it and
has to find the same pipeline, selector, target encoder, and output column
order that fit produced.
"""
import numpy as np
import pandas as pd
from django.test import SimpleTestCase
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from node_editor.utils.machine_learning.preprocess import (
    _CategoricalLabelEncoder,
    _apply_feature_selection,
    _assemble_output_frame,
    _build_categorical_pipeline_for_encoder,
    _build_column_mapping,
    _build_encoder_step,
    _build_feature_selector,
    _build_fitting_pipeline,
    _build_ml_config,
    _build_numeric_pipeline,
    _cat_transformer_name,
    _categorical_encoder,
    _categorical_encoders_map,
    _empty_response,
    _encode_target,
    _feature_scores,
    _json_safe,
    _match_categorical_source_column,
    _normalize_encoder_name,
    _normalize_random_state,
    _normalize_selection_method,
    _normalize_task_type,
    _numeric_scaler,
    _output_feature_names,
    _passthrough_columns,
    _preprocess_config_from_form,
    _resolve_feature_columns,
    _resolve_score_func,
    _resolve_target_column,
    _resolve_task_type,
    _run_result_from_artifact,
    _split_column_types,
    _target_for_scoring,
    _truthy,
    execute_fit_preprocess,
)


class _NodeStub:
    def __init__(self, parent=None, response_data=None):
        self.parent = parent
        self.response_data = response_data or {}


def _frame():
    return pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5, 6],
        "region": ["US", "EU", "US", "EU", "US", "EU"],
        "plan_tier": ["basic", "pro", "basic", "pro", "pro", "basic"],
        "revenue": [10.0, 20.0, 15.0, 25.0, 30.0, 5.0],
        "seats": [1, 4, 2, 8, 9, 1],
        "churned": [0, 1, 0, 1, 1, 0],
    })


def _node_with_schema(**overrides):
    ml_config = {
        "target_column": "churned",
        "task_type": "classification",
        "selected_features": ["region", "plan_tier", "revenue", "seats"],
        "passthrough_columns": ["customer_id"],
        "status": "complete",
    }
    ml_config.update(overrides)
    return _NodeStub(parent=_NodeStub(response_data={"ml_config": ml_config}))


class TruthyTests(SimpleTestCase):
    def test_the_flags_a_form_can_send(self):
        for raw in (True, 1, 1.0, "1", "true", "TRUE", " yes ", "on"):
            self.assertTrue(_truthy(raw), raw)
        for raw in (False, None, 0, "0", "false", "no", "off", ""):
            self.assertFalse(_truthy(raw), raw)


class JsonSafeTests(SimpleTestCase):
    def test_a_score_function_serializes_by_name(self):
        """selector_params carries the callable itself; the response has to
        survive being written to JSONField."""
        from sklearn.feature_selection import f_classif

        self.assertEqual(_json_safe(f_classif), "f_classif")

    def test_a_partial_keeps_its_function_and_bound_arguments(self):
        """mutual_info scorers are wrapped in a partial to pin random_state,
        so the config must still show which seed was used."""
        from functools import partial

        from sklearn.feature_selection import mutual_info_classif

        out = _json_safe(partial(mutual_info_classif, random_state=7))
        self.assertEqual(out, {"func": "mutual_info_classif", "keywords": {"random_state": 7}})

    def test_values_json_cannot_hold_become_null(self):
        self.assertIsNone(_json_safe(np.float64("nan")))
        self.assertIsNone(_json_safe(float("inf")))

    def test_a_bool_stays_a_bool(self):
        self.assertIs(_json_safe(np.bool_(True)), True)


class SelectionMethodTests(SimpleTestCase):
    def test_the_canonical_names_pass_through(self):
        for raw in ("none", "select_k_best", "select_percentile"):
            self.assertEqual(_normalize_selection_method(raw), raw)

    def test_the_spellings_the_ui_has_used_are_accepted(self):
        for raw in ("selectkbest", "select-k-best", "k_best", "SelectKBest"):
            self.assertEqual(_normalize_selection_method(raw), "select_k_best", raw)
        for raw in ("selectpercentile", "select-percentile", "percentile"):
            self.assertEqual(_normalize_selection_method(raw), "select_percentile", raw)

    def test_anything_else_means_no_selection(self):
        self.assertEqual(_normalize_selection_method(None), "none")
        self.assertEqual(_normalize_selection_method(""), "none")
        self.assertEqual(_normalize_selection_method("lasso"), "none")


class RandomStateTests(SimpleTestCase):
    def test_it_defaults_to_a_fixed_seed_so_runs_repeat(self):
        self.assertEqual(_normalize_random_state(None), 42)
        self.assertEqual(_normalize_random_state("  "), 42)

    def test_a_numeric_string_is_accepted(self):
        self.assertEqual(_normalize_random_state("7"), 7)

    def test_something_that_is_not_an_integer_is_refused(self):
        with self.assertRaisesRegex(ValueError, "random_state must be an integer"):
            _normalize_random_state("seven")


class TaskTypeTests(SimpleTestCase):
    def test_only_the_two_real_task_types_survive(self):
        self.assertEqual(_normalize_task_type("classification"), "classification")
        self.assertEqual(_normalize_task_type(" REGRESSION "), "regression")

    def test_auto_is_not_resolvable_here(self):
        """Feature Selection resolves "auto"; by this point it is a gap."""
        self.assertIsNone(_normalize_task_type("auto"))
        self.assertIsNone(_normalize_task_type(None))
        self.assertIsNone(_normalize_task_type("ranking"))

    def test_a_missing_task_type_points_at_the_upstream_node(self):
        with self.assertRaisesRegex(ValueError, "Feature Selection"):
            _resolve_task_type({"task_type": "auto"})

    def test_a_resolved_task_type_comes_straight_back(self):
        self.assertEqual(_resolve_task_type({"task_type": "regression"}), "regression")


class TargetForScoringTests(SimpleTestCase):
    def test_a_numeric_regression_target_is_used_as_is(self):
        out = _target_for_scoring(pd.Series([1.5, 2.5, 3.5]), "regression")
        np.testing.assert_allclose(out, [1.5, 2.5, 3.5])

    def test_numeric_text_is_coerced_for_regression(self):
        out = _target_for_scoring(pd.Series([" 1.5 ", "2.5"]), "regression")
        np.testing.assert_allclose(out, [1.5, 2.5])

    def test_non_numeric_text_is_refused_for_regression(self):
        with self.assertRaisesRegex(ValueError, "must be numeric for regression"):
            _target_for_scoring(pd.Series(["high", "low"]), "regression")

    def test_a_text_classification_target_is_factorized(self):
        out = _target_for_scoring(pd.Series(["yes", "no", "yes"]), "classification")
        self.assertEqual(out[0], out[2])
        self.assertNotEqual(out[0], out[1])

    def test_a_numeric_classification_target_is_left_alone(self):
        out = _target_for_scoring(pd.Series([0, 1, 0]), "classification")
        np.testing.assert_array_equal(out, [0, 1, 0])


class ScoreFuncTests(SimpleTestCase):
    def test_the_default_follows_the_task_type(self):
        _, key, _ = _resolve_score_func({}, "classification")
        self.assertEqual(key, "f_classif")
        _, key, _ = _resolve_score_func({}, "regression")
        self.assertEqual(key, "f_regression")

    def test_a_scorer_for_the_wrong_task_is_refused_in_both_directions(self):
        with self.assertRaisesRegex(ValueError, "is for regression, not classification"):
            _resolve_score_func({"score_func": "f_regression"}, "classification")
        with self.assertRaisesRegex(ValueError, "is for classification, not regression"):
            _resolve_score_func({"score_func": "f_classif"}, "regression")

    def test_an_unknown_scorer_lists_the_real_ones(self):
        with self.assertRaisesRegex(ValueError, "mutual_info_classif"):
            _resolve_score_func({"score_func": "chi2"}, "classification")

    def test_mutual_info_gets_a_seed_bound_so_scores_repeat(self):
        func, key, random_state = _resolve_score_func(
            {"score_func": "mutual_info_classif", "random_state": 7}, "classification",
        )
        self.assertEqual(key, "mutual_info_classif")
        self.assertEqual(random_state, 7)
        self.assertEqual(func.keywords, {"random_state": 7})

    def test_the_deterministic_scorers_carry_no_seed(self):
        _, _, random_state = _resolve_score_func({"score_func": "f_classif"}, "classification")
        self.assertIsNone(random_state)

    def test_the_camel_case_alias_is_accepted(self):
        _, key, _ = _resolve_score_func({"scoreFunc": "f_regression"}, "regression")
        self.assertEqual(key, "f_regression")


class BuildFeatureSelectorTests(SimpleTestCase):
    def test_no_selection_is_not_a_selector(self):
        with self.assertRaisesRegex(ValueError, "selection_method is none"):
            _build_feature_selector({"selection_method": "none"}, "classification", 5)

    def test_k_is_capped_at_the_number_of_features(self):
        """Asking SelectKBest for more features than exist raises inside
        sklearn, so the cap has to happen here."""
        _, selector, _, _ = _build_feature_selector(
            {"selection_method": "select_k_best", "k": 50}, "classification", 3,
        )
        self.assertEqual(selector.k, 3)

    def test_k_below_one_is_refused(self):
        with self.assertRaisesRegex(ValueError, "k must be at least 1"):
            _build_feature_selector(
                {"selection_method": "select_k_best", "k": 0}, "classification", 5,
            )

    def test_a_non_integer_k_is_refused(self):
        with self.assertRaisesRegex(ValueError, "k must be an integer"):
            _build_feature_selector(
                {"selection_method": "select_k_best", "k": "ten"}, "classification", 5,
            )

    def test_k_defaults_to_ten(self):
        _, selector, _, _ = _build_feature_selector(
            {"selection_method": "select_k_best"}, "classification", 25,
        )
        self.assertEqual(selector.k, 10)

    def test_percentile_defaults_to_a_quarter(self):
        _, selector, _, _ = _build_feature_selector(
            {"selection_method": "select_percentile"}, "classification", 8,
        )
        self.assertEqual(selector.percentile, 25)

    def test_a_non_numeric_percentile_is_refused(self):
        with self.assertRaisesRegex(ValueError, "percentile must be a number"):
            _build_feature_selector(
                {"selection_method": "select_percentile", "percentile": "most"},
                "classification", 8,
            )


class FeatureScoresTests(SimpleTestCase):
    def test_rows_come_back_best_first_and_flag_what_was_kept(self):
        rows = _feature_scores(
            np.array([1.0, 9.0, 5.0]),
            ["a", "b", "c"],
            np.array([False, True, True]),
        )
        self.assertEqual([r["feature"] for r in rows], ["b", "c", "a"])
        self.assertEqual([r["rank"] for r in rows], [1, 2, 3])
        self.assertEqual([r["selected"] for r in rows], [True, True, False])

    def test_an_unscorable_feature_sorts_last_rather_than_first(self):
        """A constant column scores NaN; nan_to_num sends it to the bottom so
        it cannot outrank a real feature."""
        rows = _feature_scores(
            np.array([np.nan, 3.0]),
            ["constant", "real"],
            np.array([False, True]),
        )
        self.assertEqual([r["feature"] for r in rows], ["real", "constant"])
        self.assertIsNone(rows[1]["score"])


class ApplyFeatureSelectionTests(SimpleTestCase):
    def setUp(self):
        # "strong" separates the classes cleanly but not perfectly (perfect
        # separation makes f_classif divide by zero); "weak" barely does;
        # "constant" cannot be scored at all.
        self.matrix = np.array([
            [0.1, 0.5, 5.0],
            [0.9, 0.4, 5.0],
            [0.8, 0.6, 5.0],
            [0.2, 0.5, 5.0],
            [0.3, 0.4, 5.0],
            [0.7, 0.6, 5.0],
        ])
        self.names = ["strong", "weak", "constant"]
        self.y = pd.Series([0, 1, 1, 0, 0, 1])

    def test_no_selection_is_a_pass_through(self):
        matrix, names, selector, meta = _apply_feature_selection(
            self.matrix, self.names, self.y, "classification", {"selection_method": "none"},
        )
        self.assertIs(matrix, self.matrix)
        self.assertEqual(names, self.names)
        self.assertIsNone(selector)
        self.assertIsNone(meta)

    def test_an_empty_matrix_short_circuits(self):
        matrix, names, selector, meta = _apply_feature_selection(
            np.empty((6, 0)), [], self.y, "classification",
            {"selection_method": "select_k_best", "k": 1},
        )
        self.assertEqual(names, [])
        self.assertIsNone(selector)
        self.assertIsNone(meta)

    def test_select_k_best_keeps_exactly_k_and_reports_them(self):
        matrix, names, selector, meta = _apply_feature_selection(
            self.matrix, self.names, self.y, "classification",
            {"selection_method": "select_k_best", "k": 1},
        )
        self.assertEqual(names, ["strong"])
        self.assertEqual(matrix.shape, (6, 1))
        self.assertIsNotNone(selector)
        self.assertEqual(meta["selection_method"], "select_k_best")
        self.assertEqual(meta["score_func"], "f_classif")
        self.assertEqual(meta["status"], "complete")

    def test_the_metadata_says_what_the_scores_do_not_capture(self):
        """The panel shows this next to the scores — univariate ranking looks
        authoritative and is not."""
        _, _, _, meta = _apply_feature_selection(
            self.matrix, self.names, self.y, "classification",
            {"selection_method": "select_k_best", "k": 2},
        )
        self.assertEqual(meta["selection_scope"], "univariate")
        self.assertIn("interactions", meta["selection_limitation"])
        self.assertIn("sklearn_version", meta)

    def test_every_feature_is_scored_not_just_the_survivors(self):
        _, _, _, meta = _apply_feature_selection(
            self.matrix, self.names, self.y, "classification",
            {"selection_method": "select_k_best", "k": 1},
        )
        self.assertEqual(len(meta["scores"]), 3)
        self.assertEqual(sum(1 for row in meta["scores"] if row["selected"]), 1)

    def test_the_selector_params_survive_serialization(self):
        _, _, _, meta = _apply_feature_selection(
            self.matrix, self.names, self.y, "classification",
            {"selection_method": "select_k_best", "k": 1},
        )
        self.assertEqual(meta["selector_params"]["score_func"], "f_classif")

    def test_percentile_selection_keeps_the_better_half(self):
        _, names, selector, meta = _apply_feature_selection(
            self.matrix[:, :2], ["strong", "weak"], self.y, "classification",
            {"selection_method": "select_percentile", "percentile": 50},
        )
        self.assertEqual(names, ["strong"])
        self.assertIsNotNone(selector)
        self.assertEqual(meta["selection_method"], "select_percentile")

    def test_a_selection_that_keeps_nothing_is_reported(self):
        """A percentile low enough to select nothing stops the run with an
        explanation rather than handing Train an empty matrix."""
        with self.assertRaisesRegex(ValueError, "returned no features"):
            _apply_feature_selection(
                self.matrix, self.names, self.y, "classification",
                {"selection_method": "select_percentile", "percentile": 0},
            )

    def test_a_target_that_scores_nothing_is_reported_rather_than_passed_on(self):
        constant_only = np.ones((6, 2))
        with self.assertRaisesRegex(ValueError, "no valid scores"):
            _apply_feature_selection(
                constant_only, ["a", "b"], self.y, "classification",
                {"selection_method": "select_k_best", "k": 1},
            )


class PassthroughAndTargetTests(SimpleTestCase):
    def test_passthrough_columns_are_trimmed(self):
        self.assertEqual(
            _passthrough_columns({"passthrough_columns": [" cid ", "", "other"]}),
            ["cid", "other"],
        )

    def test_no_passthrough_is_an_empty_list(self):
        self.assertEqual(_passthrough_columns({}), [])
        self.assertEqual(_passthrough_columns({"passthrough_columns": []}), [])

    def test_a_missing_target_points_at_the_upstream_node(self):
        with self.assertRaisesRegex(ValueError, "Feature Selection"):
            _resolve_target_column({})
        with self.assertRaisesRegex(ValueError, "target_column is required"):
            _resolve_target_column({"target_column": "  "})

    def test_the_target_is_trimmed(self):
        self.assertEqual(_resolve_target_column({"target_column": " churned "}), "churned")


class ResolveFeatureColumnsTests(SimpleTestCase):
    def setUp(self):
        self.df = _frame()

    def test_upstream_selection_is_filtered_to_what_the_frame_has(self):
        cols = _resolve_feature_columns(
            self.df, {"selected_features": ["revenue", "ghost", "seats"]}, "churned",
        )
        self.assertEqual(cols, ["revenue", "seats"])

    def test_the_target_is_never_a_feature(self):
        cols = _resolve_feature_columns(
            self.df, {"selected_features": ["revenue", "churned"]}, "churned",
        )
        self.assertEqual(cols, ["revenue"])

    def test_no_upstream_selection_names_the_node_to_connect(self):
        with self.assertRaisesRegex(ValueError, "Connect Feature Selection upstream"):
            _resolve_feature_columns(self.df, {}, "churned")

    def test_a_selection_that_matches_nothing_is_distinguished_from_having_none(self):
        """Renamed columns upstream produce this; the message has to say the
        selection went stale rather than that it was never set."""
        with self.assertRaisesRegex(ValueError, "did not match any columns"):
            _resolve_feature_columns(self.df, {"selected_features": ["ghost"]}, "churned")


class SplitColumnTypeTests(SimpleTestCase):
    def setUp(self):
        self.df = _frame()

    def test_text_columns_are_categorical_and_numbers_are_not(self):
        numeric, categorical = _split_column_types(
            self.df, ["region", "plan_tier", "revenue", "seats"],
        )
        self.assertEqual(numeric, ["revenue", "seats"])
        self.assertEqual(categorical, ["region", "plan_tier"])

    def test_a_column_the_frame_lacks_is_skipped_silently(self):
        numeric, categorical = _split_column_types(self.df, ["revenue", "ghost"])
        self.assertEqual(numeric, ["revenue"])
        self.assertEqual(categorical, [])

    def test_a_boolean_column_counts_as_numeric(self):
        df = self.df.assign(is_trial=[True, False, True, False, True, False])
        numeric, _ = _split_column_types(df, ["is_trial"])
        self.assertEqual(numeric, ["is_trial"])

    def test_a_datetime_column_counts_as_categorical(self):
        df = self.df.assign(signed_up=pd.to_datetime(["2024-01-0%d" % (i + 1) for i in range(6)]))
        _, categorical = _split_column_types(df, ["signed_up"])
        self.assertEqual(categorical, ["signed_up"])


class ScalerAndEncoderNameTests(SimpleTestCase):
    def test_the_scalers_on_offer(self):
        for raw in ("none", "standard", "robust", "minmax"):
            self.assertEqual(_numeric_scaler({"numeric_scaler": raw}), raw)

    def test_an_unknown_scaler_means_no_scaling(self):
        self.assertEqual(_numeric_scaler({"numeric_scaler": "quantile"}), "none")
        self.assertEqual(_numeric_scaler({}), "none")

    def test_the_camel_case_alias_is_accepted(self):
        self.assertEqual(_numeric_scaler({"numericScaler": "standard"}), "standard")

    def test_the_encoders_on_offer(self):
        for raw in ("none", "onehot", "ordinal", "label"):
            self.assertEqual(_normalize_encoder_name(raw), raw)

    def test_an_unknown_encoder_means_no_encoding(self):
        self.assertEqual(_normalize_encoder_name("target"), "none")
        self.assertEqual(_categorical_encoder({}), "none")


class CategoricalEncodersMapTests(SimpleTestCase):
    def test_every_categorical_column_gets_an_entry(self):
        out = _categorical_encoders_map(
            {"categorical_encoder": "onehot"}, ["region", "plan_tier"],
        )
        self.assertEqual(out, {"region": "onehot", "plan_tier": "onehot"})

    def test_a_per_column_choice_overrides_the_default(self):
        out = _categorical_encoders_map(
            {"categorical_encoder": "onehot", "categorical_encoders": {"region": "label"}},
            ["region", "plan_tier"],
        )
        self.assertEqual(out, {"region": "label", "plan_tier": "onehot"})

    def test_an_override_for_a_column_that_is_not_categorical_is_ignored(self):
        out = _categorical_encoders_map(
            {"categorical_encoder": "onehot", "categorical_encoders": {"revenue": "label"}},
            ["region"],
        )
        self.assertEqual(out, {"region": "onehot"})

    def test_a_malformed_override_falls_back_to_the_default(self):
        out = _categorical_encoders_map(
            {"categorical_encoder": "ordinal", "categorical_encoders": "region=label"},
            ["region"],
        )
        self.assertEqual(out, {"region": "ordinal"})


class TransformerNameTests(SimpleTestCase):
    def test_a_plain_name_is_prefixed(self):
        self.assertEqual(_cat_transformer_name("region"), "cat_region")

    def test_punctuation_and_spaces_collapse_to_single_underscores(self):
        """The name goes into a ColumnTransformer, whose feature names come
        back as ``{transformer}__{feature}`` — anything exotic in a column
        header has to be flattened before it gets there."""
        self.assertEqual(_cat_transformer_name("plan tier"), "cat_plan_tier")
        self.assertEqual(_cat_transformer_name("cost ($)"), "cat_cost")
        self.assertEqual(_cat_transformer_name("a-b/c"), "cat_a_b_c")

    def test_a_name_with_nothing_usable_still_produces_a_name(self):
        self.assertEqual(_cat_transformer_name("!!!"), "cat_column")

    def test_a_non_string_column_name_is_handled(self):
        self.assertEqual(_cat_transformer_name(2024), "cat_2024")


class MatchCategoricalSourceColumnTests(SimpleTestCase):
    def test_an_output_name_is_traced_back_to_its_column(self):
        self.assertEqual(
            _match_categorical_source_column("cat_region__region_US", ["region", "plan_tier"]),
            "region",
        )

    def test_the_longest_column_name_wins_over_a_prefix_of_it(self):
        """"plan" and "plan_tier" both prefix cat_plan_tier__…; matching the
        short one would file the column under the wrong source."""
        self.assertEqual(
            _match_categorical_source_column("cat_plan_tier__plan_tier_pro", ["plan", "plan_tier"]),
            "plan_tier",
        )

    def test_the_legacy_shared_prefix_is_still_understood(self):
        """Artifacts fitted before per-column transformers used a single
        "cat" transformer for every categorical column."""
        self.assertEqual(
            _match_categorical_source_column("cat__region_US", ["region"]),
            "region",
        )
        self.assertEqual(
            _match_categorical_source_column("cat__region", ["region"]),
            "region",
        )

    def test_a_numeric_output_name_matches_nothing(self):
        self.assertIsNone(_match_categorical_source_column("num__revenue", ["region"]))


class EncoderStepTests(SimpleTestCase):
    def test_each_encoder_name_builds_its_own_estimator(self):
        self.assertIsInstance(_build_encoder_step("ordinal"), OrdinalEncoder)
        self.assertIsInstance(_build_encoder_step("label"), _CategoricalLabelEncoder)
        self.assertIsInstance(_build_encoder_step("onehot"), OneHotEncoder)

    def test_the_ordinal_encoder_survives_a_category_it_never_saw(self):
        """Test-set categories absent from train would otherwise raise at
        transform time and fail the whole run."""
        encoder = _build_encoder_step("ordinal")
        self.assertEqual(encoder.handle_unknown, "use_encoded_value")
        self.assertEqual(encoder.unknown_value, -1)

    def test_the_onehot_encoder_survives_a_category_it_never_saw(self):
        encoder = _build_encoder_step("onehot")
        self.assertEqual(encoder.handle_unknown, "infrequent_if_exist")
        self.assertFalse(encoder.sparse_output)

    def test_the_pipeline_wrapper_names_the_step(self):
        pipeline = _build_categorical_pipeline_for_encoder("ordinal")
        self.assertIn("encoder", pipeline.named_steps)

    def test_no_scaler_is_a_passthrough_rather_than_an_identity_step(self):
        self.assertEqual(_build_numeric_pipeline({}), "passthrough")

    def test_a_named_scaler_becomes_a_pipeline(self):
        pipeline = _build_numeric_pipeline({"numeric_scaler": "standard"})
        self.assertIn("scaler", pipeline.named_steps)


class CategoricalLabelEncoderTests(SimpleTestCase):
    def test_each_column_becomes_one_integer_column(self):
        encoder = _CategoricalLabelEncoder()
        X = np.array([["US", "basic"], ["EU", "pro"], ["US", "pro"]], dtype=object)
        out = encoder.fit(X).transform(X)
        self.assertEqual(out.shape, (3, 2))
        self.assertEqual(out[0, 0], out[2, 0])
        self.assertNotEqual(out[0, 0], out[1, 0])

    def test_a_category_it_never_saw_encodes_to_minus_one(self):
        """LabelEncoder alone raises on unseen values; this wrapper exists so
        an unfamiliar test-set category does not fail inference."""
        encoder = _CategoricalLabelEncoder()
        encoder.fit(np.array([["US"], ["EU"]], dtype=object))
        out = encoder.transform(np.array([["APAC"]], dtype=object))
        self.assertEqual(out[0, 0], -1.0)

    def test_a_one_dimensional_input_is_treated_as_one_column(self):
        encoder = _CategoricalLabelEncoder()
        out = encoder.fit(np.array(["a", "b", "a"])).transform(np.array(["a", "b", "a"]))
        self.assertEqual(out.shape, (3, 1))

    def test_a_different_column_count_at_transform_time_is_refused(self):
        encoder = _CategoricalLabelEncoder()
        encoder.fit(np.array([["US", "basic"], ["EU", "pro"]], dtype=object))
        with self.assertRaisesRegex(ValueError, "Column count mismatch"):
            encoder.transform(np.array([["US"]], dtype=object))

    def test_it_reports_the_input_names_back_out(self):
        encoder = _CategoricalLabelEncoder()
        encoder.fit(np.array([["US", "basic"], ["EU", "pro"]], dtype=object))
        self.assertEqual(list(encoder.get_feature_names_out(["region", "plan"])), ["region", "plan"])
        self.assertEqual(list(encoder.get_feature_names_out()), ["x0", "x1"])


class BuildFittingPipelineTests(SimpleTestCase):
    def test_numeric_and_categorical_columns_each_get_a_transformer(self):
        pipeline = _build_fitting_pipeline(
            ["revenue"], ["region"], {"categorical_encoder": "onehot"},
        )
        names = [name for name, _, _ in pipeline.named_steps["preprocess"].transformers]
        self.assertEqual(names, ["num", "cat_region"])

    def test_a_column_with_no_encoder_gets_no_transformer(self):
        pipeline = _build_fitting_pipeline(
            ["revenue"], ["region"], {"categorical_encoder": "none"},
        )
        names = [name for name, _, _ in pipeline.named_steps["preprocess"].transformers]
        self.assertEqual(names, ["num"])

    def test_nothing_to_transform_is_an_error_rather_than_an_empty_pipeline(self):
        with self.assertRaisesRegex(ValueError, "No feature columns available"):
            _build_fitting_pipeline([], ["region"], {"categorical_encoder": "none"})

    def test_constant_column_removal_is_on_by_default(self):
        pipeline = _build_fitting_pipeline(["revenue"], [], {})
        self.assertIn("variance", pipeline.named_steps)

    def test_constant_column_removal_can_be_switched_off(self):
        pipeline = _build_fitting_pipeline(["revenue"], [], {"drop_constant": False})
        self.assertNotIn("variance", pipeline.named_steps)

    def test_the_variance_threshold_is_configurable(self):
        pipeline = _build_fitting_pipeline(["revenue"], [], {"variance_threshold": 0.5})
        self.assertEqual(pipeline.named_steps["variance"].threshold, 0.5)

    def test_a_non_numeric_variance_threshold_is_refused(self):
        with self.assertRaisesRegex(ValueError, "variance_threshold must be a number"):
            _build_fitting_pipeline(["revenue"], [], {"variance_threshold": "low"})

    def test_unlisted_columns_are_dropped_rather_than_carried(self):
        pipeline = _build_fitting_pipeline(["revenue"], [], {})
        self.assertEqual(pipeline.named_steps["preprocess"].remainder, "drop")


class OutputFeatureNameTests(SimpleTestCase):
    def test_names_reflect_what_the_variance_step_kept(self):
        df = _frame()
        pipeline = _build_fitting_pipeline(
            ["revenue", "seats"], [], {"drop_constant": True},
        )
        pipeline.fit(df[["revenue", "seats"]])
        self.assertEqual(_output_feature_names(pipeline), ["num__revenue", "num__seats"])

    def test_a_constant_column_is_gone_from_the_names(self):
        df = _frame().assign(flat=1.0)
        pipeline = _build_fitting_pipeline(["revenue", "flat"], [], {"drop_constant": True})
        pipeline.fit(df[["revenue", "flat"]])
        self.assertEqual(_output_feature_names(pipeline), ["num__revenue"])

    def test_without_the_variance_step_every_name_survives(self):
        df = _frame().assign(flat=1.0)
        pipeline = _build_fitting_pipeline(["revenue", "flat"], [], {"drop_constant": False})
        pipeline.fit(df[["revenue", "flat"]])
        self.assertEqual(_output_feature_names(pipeline), ["num__revenue", "num__flat"])


class BuildColumnMappingTests(SimpleTestCase):
    def test_a_numeric_column_reports_its_scaler(self):
        mapping = _build_column_mapping(
            ["num__revenue"], ["revenue"], [], {"numeric_scaler": "standard"},
        )
        self.assertEqual(mapping[0]["source_column"], "revenue")
        self.assertEqual(mapping[0]["transform"], "standard")
        self.assertEqual(mapping[0]["encoded_columns"], ["num__revenue"])

    def test_an_unscaled_numeric_column_says_passthrough(self):
        mapping = _build_column_mapping(["num__revenue"], ["revenue"], [], {})
        self.assertEqual(mapping[0]["transform"], "passthrough")

    def test_a_one_hot_column_lists_every_column_it_became(self):
        mapping = _build_column_mapping(
            ["cat_region__region_US", "cat_region__region_EU"],
            [], ["region"], {"categorical_encoder": "onehot"},
        )
        self.assertEqual(
            mapping[0]["encoded_columns"],
            ["cat_region__region_US", "cat_region__region_EU"],
        )
        self.assertEqual(mapping[0]["transform"], "onehot")

    def test_a_column_with_no_encoder_is_reported_as_dropped(self):
        """The panel needs to say why a chosen feature is not in the output."""
        mapping = _build_column_mapping([], [], ["region"], {"categorical_encoder": "none"})
        self.assertEqual(mapping[0]["encoded_columns"], [])
        self.assertEqual(mapping[0]["transform"], "dropped (no encoder)")

    def test_per_column_encoders_are_reported_per_column(self):
        mapping = _build_column_mapping(
            ["cat_region__region", "cat_plan_tier__plan_tier"],
            [],
            ["region", "plan_tier"],
            {
                "categorical_encoder": "onehot",
                "categorical_encoders": {"region": "label", "plan_tier": "ordinal"},
            },
        )
        by_source = {row["source_column"]: row["transform"] for row in mapping}
        self.assertEqual(by_source, {"region": "label", "plan_tier": "ordinal"})

    def test_every_chosen_column_appears_even_if_variance_removed_it(self):
        mapping = _build_column_mapping(
            [], ["revenue"], [], {"numeric_scaler": "none"},
        )
        self.assertEqual(len(mapping), 1)
        self.assertEqual(mapping[0]["encoded_columns"], ["num__revenue"])


class EncodeTargetTests(SimpleTestCase):
    def setUp(self):
        self.df = _frame()

    def test_a_text_classification_target_gets_a_reusable_encoder(self):
        """Predict calls inverse_transform on this to hand back real labels."""
        df = self.df.assign(churned=["no", "yes", "no", "yes", "yes", "no"])
        encoder, values = _encode_target(df, "churned", "classification", {})
        self.assertIsNotNone(encoder)
        self.assertEqual(list(encoder.classes_), ["no", "yes"])
        self.assertEqual(list(encoder.inverse_transform(values))[:2], ["no", "yes"])

    def test_target_encoding_can_be_switched_off_for_numeric_labels(self):
        encoder, values = _encode_target(
            self.df, "churned", "classification", {"encode_target": False},
        )
        self.assertIsNone(encoder)
        np.testing.assert_array_equal(values, [0, 1, 0, 1, 1, 0])

    def test_switching_it_off_on_a_text_target_is_refused(self):
        df = self.df.assign(churned=["no", "yes", "no", "yes", "yes", "no"])
        with self.assertRaisesRegex(ValueError, "must be numeric when encode_target is disabled"):
            _encode_target(df, "churned", "classification", {"encode_target": False})

    def test_a_regression_target_is_never_encoded(self):
        encoder, values = _encode_target(self.df, "revenue", "regression", {})
        self.assertIsNone(encoder)
        np.testing.assert_allclose(values, [10.0, 20.0, 15.0, 25.0, 30.0, 5.0])

    def test_a_non_numeric_regression_target_is_refused(self):
        df = self.df.assign(revenue=["a", "b", "c", "d", "e", "f"])
        with self.assertRaisesRegex(ValueError, "Regression target must be numeric"):
            _encode_target(df, "revenue", "regression", {})


class AssembleOutputFrameTests(SimpleTestCase):
    def setUp(self):
        self.source = _frame()
        self.transformed = np.arange(12, dtype=float).reshape(6, 2)

    def test_features_come_first_then_the_target(self):
        out = _assemble_output_frame(
            self.transformed, ["f0", "f1"], self.source, "churned",
            np.array([0, 1, 0, 1, 1, 0]), [],
        )
        self.assertEqual(list(out.columns), ["f0", "f1", "churned"])

    def test_a_passthrough_id_is_carried_onto_the_output(self):
        """Predict joins its output back on this id, so losing it here makes
        the predictions unattributable."""
        out = _assemble_output_frame(
            self.transformed, ["f0", "f1"], self.source, "churned",
            np.array([0, 1, 0, 1, 1, 0]), ["customer_id"],
        )
        self.assertEqual(list(out.columns), ["f0", "f1", "churned", "customer_id"])
        self.assertEqual(list(out["customer_id"]), [1, 2, 3, 4, 5, 6])

    def test_the_encoded_target_replaces_the_raw_one(self):
        out = _assemble_output_frame(
            self.transformed, ["f0", "f1"], self.source, "churned",
            np.array([9, 9, 9, 9, 9, 9]), [],
        )
        self.assertEqual(set(out["churned"]), {9})

    def test_a_passthrough_that_is_also_the_target_is_not_duplicated(self):
        out = _assemble_output_frame(
            self.transformed, ["f0", "f1"], self.source, "churned",
            np.array([0, 1, 0, 1, 1, 0]), ["churned"],
        )
        self.assertEqual(list(out.columns), ["f0", "f1", "churned"])

    def test_a_passthrough_the_frame_lacks_is_skipped(self):
        out = _assemble_output_frame(
            self.transformed, ["f0", "f1"], self.source, "churned",
            np.array([0, 1, 0, 1, 1, 0]), ["ghost"],
        )
        self.assertEqual(list(out.columns), ["f0", "f1", "churned"])

    def test_the_source_index_is_preserved(self):
        source = self.source.set_index(pd.Index([10, 11, 12, 13, 14, 15]))
        out = _assemble_output_frame(
            self.transformed, ["f0", "f1"], source, "churned",
            np.array([0, 1, 0, 1, 1, 0]), [],
        )
        self.assertEqual(list(out.index), [10, 11, 12, 13, 14, 15])


class BuildMlConfigTests(SimpleTestCase):
    def test_selected_features_become_the_encoded_column_names(self):
        """Train reads selected_features off this; leaving the raw names in
        would have it look for columns the transformed parquet does not have."""
        out = _build_ml_config(
            {"target_column": "churned", "selected_features": ["region"], "extra": "kept"},
            target="churned", task_type="classification",
            output_feature_names=["cat_region__region_US"],
        )
        self.assertEqual(out["selected_features"], ["cat_region__region_US"])
        self.assertEqual(out["status"], "complete")

    def test_the_rest_of_the_upstream_config_is_carried_forward(self):
        out = _build_ml_config(
            {"target_column": "churned", "passthrough_columns": ["cid"], "id_column": "cid"},
            target="churned", task_type="classification", output_feature_names=["f0"],
        )
        self.assertEqual(out["passthrough_columns"], ["cid"])
        self.assertEqual(out["id_column"], "cid")

    def test_the_upstream_dict_is_not_mutated(self):
        upstream = {"target_column": "churned", "selected_features": ["region"]}
        _build_ml_config(
            upstream, target="churned", task_type="classification", output_feature_names=["f0"],
        )
        self.assertEqual(upstream["selected_features"], ["region"])


class PreprocessConfigFromFormTests(SimpleTestCase):
    def test_the_defaults_a_blank_form_produces(self):
        cfg = _preprocess_config_from_form({}, {"target_column": "churned"})
        self.assertEqual(cfg["mode"], "fit")
        self.assertEqual(cfg["numeric_scaler"], "none")
        self.assertEqual(cfg["categorical_encoder"], "none")
        self.assertTrue(cfg["encode_target"])
        self.assertTrue(cfg["drop_constant"])
        self.assertEqual(cfg["selection_method"], "none")
        self.assertEqual(cfg["status"], "pending")
        self.assertEqual(cfg["library"], "sklearn")

    def test_k_is_only_reported_for_the_method_that_uses_it(self):
        k_best = _preprocess_config_from_form({"selection_method": "select_k_best", "k": 5}, {})
        self.assertEqual(k_best["k"], 5)
        self.assertNotIn("percentile", k_best)

        pct = _preprocess_config_from_form(
            {"selection_method": "select_percentile", "percentile": 40}, {},
        )
        self.assertEqual(pct["percentile"], 40)
        self.assertNotIn("k", pct)

    def test_neither_is_reported_when_no_selection_runs(self):
        cfg = _preprocess_config_from_form({"k": 5, "percentile": 40}, {})
        self.assertNotIn("k", cfg)
        self.assertNotIn("percentile", cfg)

    def test_an_optional_scorer_and_seed_only_appear_when_set(self):
        bare = _preprocess_config_from_form({}, {})
        self.assertNotIn("score_func", bare)
        self.assertNotIn("random_state", bare)

        full = _preprocess_config_from_form(
            {"score_func": " F_CLASSIF ", "random_state": 7}, {},
        )
        self.assertEqual(full["score_func"], "f_classif")
        self.assertEqual(full["random_state"], 7)

    def test_the_upstream_target_and_task_are_echoed(self):
        cfg = _preprocess_config_from_form(
            {}, {"target_column": "churned", "task_type": "classification"},
        )
        self.assertEqual(cfg["target_column"], "churned")
        self.assertEqual(cfg["task_type"], "classification")


class EmptyAndRunResultTests(SimpleTestCase):
    def test_an_unrunnable_node_still_reports_a_shaped_config(self):
        """The panel reads preprocess_config unconditionally."""
        out = _empty_response("No parent connected.")
        self.assertEqual(out["message"], "No parent connected.")
        self.assertEqual(out["preprocess_config"]["status"], "unavailable")
        self.assertEqual(out["column_mapping"], [])

    def test_the_run_result_pulls_only_what_the_response_needs(self):
        artifact = {
            "config": {"status": "complete"},
            "column_mapping": [{"source_column": "revenue"}],
            "ml_config": {"target_column": "churned"},
            "pipeline": object(),
        }
        out = _run_result_from_artifact(artifact)
        self.assertEqual(set(out), {"preprocess_config", "column_mapping", "ml_config"})

    def test_missing_optional_pieces_become_empty_rather_than_none(self):
        out = _run_result_from_artifact({"config": {}})
        self.assertEqual(out["column_mapping"], [])
        self.assertEqual(out["ml_config"], {})


class ExecuteFitPreprocessTests(SimpleTestCase):
    def setUp(self):
        self.df = _frame()
        self.node = _node_with_schema()
        self.form = {
            "mode": "fit",
            "categorical_encoder": "onehot",
            "selection_method": "none",
            "encode_target": True,
            "drop_constant": False,
        }

    def test_the_output_carries_features_target_and_the_id(self):
        out_df, artifact = execute_fit_preprocess(self.df, self.form, self.node)
        self.assertIn("churned", out_df.columns)
        self.assertIn("customer_id", out_df.columns)
        for name in artifact["output_feature_names"]:
            self.assertIn(name, out_df.columns)

    def test_categorical_columns_are_encoded(self):
        _, artifact = execute_fit_preprocess(self.df, self.form, self.node)
        encoded = artifact["output_feature_names"]
        self.assertTrue(any(name.startswith("cat_") for name in encoded))
        self.assertGreater(len(encoded), 1)

    def test_label_encoding_produces_one_column_per_categorical_column(self):
        form = {**self.form, "categorical_encoder": "label"}
        _, artifact = execute_fit_preprocess(self.df, form, self.node)
        cat_names = [n for n in artifact["output_feature_names"] if n.startswith("cat_")]
        self.assertEqual(len(cat_names), 2)

    def test_per_column_encoders_are_applied_and_recorded(self):
        form = {
            **self.form,
            "categorical_encoders": {"region": "label", "plan_tier": "ordinal"},
        }
        _, artifact = execute_fit_preprocess(self.df, form, self.node)
        self.assertEqual(
            artifact["config"]["categorical_encoders"],
            {"region": "label", "plan_tier": "ordinal"},
        )
        mapping = {r["source_column"]: r["transform"] for r in artifact["column_mapping"]}
        self.assertEqual(mapping["region"], "label")
        self.assertEqual(mapping["plan_tier"], "ordinal")

    def test_select_k_best_reduces_the_output_and_stores_the_selector(self):
        form = {
            **self.form,
            "categorical_encoder": "ordinal",
            "selection_method": "select_k_best",
            "k": 1,
        }
        _, artifact = execute_fit_preprocess(self.df, form, self.node)
        self.assertEqual(len(artifact["output_feature_names"]), 1)
        self.assertIsNotNone(artifact["feature_selector"])
        self.assertIn("feature_selection", artifact["config"])

    def test_a_scaler_changes_the_values_but_not_the_column_names(self):
        unscaled, _ = execute_fit_preprocess(self.df, self.form, self.node)
        scaled, artifact = execute_fit_preprocess(
            self.df, {**self.form, "numeric_scaler": "standard"}, self.node,
        )
        self.assertEqual(list(unscaled.columns), list(scaled.columns))
        self.assertAlmostEqual(float(scaled["num__revenue"].mean()), 0.0, places=9)
        mapping = {r["source_column"]: r["transform"] for r in artifact["column_mapping"]}
        self.assertEqual(mapping["revenue"], "standard")

    def test_rows_with_no_target_are_dropped(self):
        df = self.df.copy()
        df.loc[0, "churned"] = np.nan
        out_df, artifact = execute_fit_preprocess(df, self.form, self.node)
        self.assertEqual(len(out_df), 5)
        self.assertEqual(artifact["config"]["n_rows"], 5)

    def test_a_frame_with_no_usable_target_rows_is_refused(self):
        df = self.df.assign(churned=np.nan)
        with self.assertRaisesRegex(ValueError, "No rows remain after dropping null targets"):
            execute_fit_preprocess(df, self.form, self.node)

    def test_a_constant_column_is_removed_when_asked(self):
        df = self.df.assign(flat=1.0)
        node = _node_with_schema(selected_features=["revenue", "flat"])
        _, artifact = execute_fit_preprocess(
            df, {**self.form, "drop_constant": True}, node,
        )
        self.assertEqual(artifact["output_feature_names"], ["num__revenue"])

    def test_the_artifact_holds_everything_predict_needs_to_replay_the_fit(self):
        _, artifact = execute_fit_preprocess(self.df, self.form, self.node)
        self.assertEqual(
            set(artifact),
            {
                "pipeline", "feature_selector", "target_encoder", "target_column",
                "feature_columns", "passthrough_columns", "output_feature_names",
                "column_mapping", "config", "ml_config",
            },
        )
        self.assertEqual(artifact["target_column"], "churned")
        self.assertEqual(artifact["passthrough_columns"], ["customer_id"])

    def test_the_downstream_ml_config_names_the_encoded_columns(self):
        _, artifact = execute_fit_preprocess(self.df, self.form, self.node)
        self.assertEqual(
            artifact["ml_config"]["selected_features"],
            artifact["output_feature_names"],
        )
        self.assertEqual(artifact["ml_config"]["status"], "complete")

    def test_a_text_target_leaves_a_decoder_on_the_artifact(self):
        df = self.df.assign(churned=["no", "yes", "no", "yes", "yes", "no"])
        _, artifact = execute_fit_preprocess(df, self.form, self.node)
        self.assertIsNotNone(artifact["target_encoder"])
        self.assertEqual(list(artifact["target_encoder"].classes_), ["no", "yes"])

    def test_a_regression_run_leaves_no_decoder(self):
        node = _node_with_schema(
            target_column="revenue",
            task_type="regression",
            selected_features=["region", "plan_tier", "seats"],
        )
        _, artifact = execute_fit_preprocess(self.df, self.form, node)
        self.assertIsNone(artifact["target_encoder"])
        self.assertEqual(artifact["config"]["task_type"], "regression")

    def test_the_config_counts_the_columns_it_produced(self):
        _, artifact = execute_fit_preprocess(self.df, self.form, self.node)
        cfg = artifact["config"]
        self.assertEqual(cfg["n_output_features"], len(artifact["output_feature_names"]))
        self.assertEqual(cfg["numeric_columns"], ["revenue", "seats"])
        self.assertEqual(cfg["categorical_columns"], ["region", "plan_tier"])
        self.assertEqual(cfg["status"], "complete")

    def test_a_target_the_frame_lacks_is_refused(self):
        node = _node_with_schema(target_column="ghost")
        with self.assertRaisesRegex(ValueError, "target_column 'ghost' not found"):
            execute_fit_preprocess(self.df, self.form, node)

    def test_an_unresolved_task_type_is_refused(self):
        node = _node_with_schema(task_type="auto")
        with self.assertRaisesRegex(ValueError, "task_type must be"):
            execute_fit_preprocess(self.df, self.form, node)

    def test_no_upstream_schema_at_all_is_refused(self):
        with self.assertRaisesRegex(ValueError, "target_column is required"):
            execute_fit_preprocess(self.df, self.form, _NodeStub())

    def test_the_input_frame_is_not_mutated(self):
        before = self.df.copy()
        execute_fit_preprocess(self.df, self.form, self.node)
        pd.testing.assert_frame_equal(self.df, before)
