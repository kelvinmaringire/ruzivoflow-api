"""
Coverage for the Feature Selection node: the modeling schema, and nothing else.

This node is deliberately inert — it never subsets the parquet or touches a
cell value. All it produces is an ml_config that everything downstream reads,
so the risk is entirely in what that dict says. Naming a feature the frame
does not have, or letting an empty ``feature_columns`` mean "zero features"
instead of "auto-detect", breaks Preprocess and Train several nodes later,
where the cause is much harder to see.

The other job is resolution order: target and task type can come from the
form, from an ml_config further upstream, or be inferred from the target's
own values, and they have to be tried in that order.
"""
import numpy as np
import pandas as pd
from django.test import SimpleTestCase

from node_editor.utils.machine_learning.feature_select import (
    _build_response_data,
    _detect_task_type,
    _explicit_feature_columns,
    _find_upstream_ml_config,
    _id_column,
    _ignored_columns,
    _json_safe,
    _ml_config_from_form,
    _normalize_target_series,
    _normalize_task_type,
    _parse_column_list,
    _passthrough_columns,
    _pick,
    _resolve_parquet_file_id,
    _resolve_target_column,
    _resolve_task_type_for_schema,
    _schema_feature_columns,
    _validate_schema_columns,
    execute_feature_schema,
)


class _NodeStub:
    """Stands in for a NodeItem: the module only reads parent, response_data,
    and formData off it."""

    def __init__(self, parent=None, response_data=None, form_data=None):
        self.parent = parent
        self.response_data = response_data or {}
        self.formData = form_data if form_data is not None else {}


def _frame():
    return pd.DataFrame({
        "customer_id": [1, 2, 3, 4],
        "region": ["US", "EU", "US", "EU"],
        "plan_tier": ["basic", "pro", "basic", "pro"],
        "revenue": [10.0, 20.0, 15.0, 25.0],
        "churned": [0, 1, 0, 1],
    })


class PickTests(SimpleTestCase):
    def test_the_first_key_that_carries_a_value_wins(self):
        self.assertEqual(_pick({"a": 1, "b": 2}, "a", "b"), 1)

    def test_a_camel_case_alias_is_reached_when_snake_case_is_absent(self):
        self.assertEqual(_pick({"targetColumn": "y"}, "target_column", "targetColumn"), "y")

    def test_a_key_present_but_null_is_skipped(self):
        """The frontend sends explicit nulls for cleared fields."""
        self.assertEqual(_pick({"a": None, "b": 2}, "a", "b"), 2)

    def test_the_default_comes_back_when_nothing_matches(self):
        self.assertEqual(_pick({}, "a", default="fallback"), "fallback")


class JsonSafeTests(SimpleTestCase):
    def test_numpy_scalars_become_plain_python(self):
        self.assertIsInstance(_json_safe(np.int64(3)), int)
        self.assertIsInstance(_json_safe(np.float64(1.5)), float)
        self.assertIsInstance(_json_safe(np.bool_(True)), bool)

    def test_a_bool_stays_a_bool_rather_than_becoming_one(self):
        """bool is a subclass of int, so the order of the isinstance checks
        matters — True must not serialize as 1."""
        self.assertIs(_json_safe(True), True)
        self.assertIs(_json_safe(False), False)

    def test_values_json_cannot_hold_become_null(self):
        self.assertIsNone(_json_safe(float("nan")))
        self.assertIsNone(_json_safe(float("inf")))
        self.assertIsNone(_json_safe(float("-inf")))

    def test_it_reaches_into_nested_containers(self):
        out = _json_safe({"a": [np.int64(1), {"b": np.float64(2.0)}], "c": (np.bool_(False),)})
        self.assertEqual(out, {"a": [1, {"b": 2.0}], "c": [False]})

    def test_dict_keys_are_stringified(self):
        self.assertEqual(_json_safe({1: "a"}), {"1": "a"})


class TaskTypeNormalizationTests(SimpleTestCase):
    def test_the_three_accepted_values_pass_through(self):
        for raw in ("auto", "classification", "regression"):
            self.assertEqual(_normalize_task_type(raw), raw)

    def test_case_and_padding_are_forgiven(self):
        self.assertEqual(_normalize_task_type("  CLASSIFICATION "), "classification")

    def test_anything_unrecognized_falls_back_to_the_default(self):
        self.assertEqual(_normalize_task_type("ranking"), "auto")
        self.assertEqual(_normalize_task_type("ranking", default="classification"), "classification")

    def test_nothing_at_all_falls_back_to_the_default(self):
        self.assertEqual(_normalize_task_type(None), "auto")
        self.assertEqual(_normalize_task_type(""), "auto")


class ColumnListParsingTests(SimpleTestCase):
    def test_nothing_gives_an_empty_list(self):
        self.assertEqual(_parse_column_list(None), [])

    def test_a_comma_string_is_split_and_trimmed(self):
        self.assertEqual(_parse_column_list("a, b ,c"), ["a", "b", "c"])

    def test_blank_entries_are_dropped(self):
        self.assertEqual(_parse_column_list("a,,  ,b"), ["a", "b"])
        self.assertEqual(_parse_column_list(["a", "  ", "b"]), ["a", "b"])

    def test_a_list_is_trimmed_and_stringified(self):
        self.assertEqual(_parse_column_list([" a ", 2]), ["a", "2"])


class ExplicitFeatureColumnsTests(SimpleTestCase):
    def test_an_explicit_list_is_returned(self):
        self.assertEqual(_explicit_feature_columns({"feature_columns": ["a", "b"]}), ["a", "b"])

    def test_the_camel_case_alias_is_accepted(self):
        self.assertEqual(_explicit_feature_columns({"featureColumns": ["a"]}), ["a"])

    def test_an_absent_key_means_auto_detect(self):
        self.assertIsNone(_explicit_feature_columns({}))

    def test_an_empty_list_means_auto_detect_not_zero_features(self):
        """A schema-driven default (an AI-created node, say) can arrive as [];
        reading that as "select nothing" would leave the node with no
        features at all."""
        self.assertIsNone(_explicit_feature_columns({"feature_columns": []}))

    def test_a_non_list_is_ignored_here(self):
        self.assertIsNone(_explicit_feature_columns({"feature_columns": "a,b"}))


class IdAndIgnoredColumnTests(SimpleTestCase):
    def test_the_id_column_is_trimmed(self):
        self.assertEqual(_id_column({"id_column": "  cid  "}), "cid")

    def test_a_blank_id_column_is_no_id_column(self):
        self.assertIsNone(_id_column({"id_column": "   "}))
        self.assertIsNone(_id_column({}))

    def test_the_id_column_becomes_the_passthrough_list(self):
        self.assertEqual(_passthrough_columns({"id_column": "cid"}), ["cid"])
        self.assertEqual(_passthrough_columns({}), [])

    def test_ignored_columns_accept_every_spelling(self):
        for key in ("exclude_columns", "excludeColumns", "ignored_columns", "ignoredColumns"):
            self.assertEqual(_ignored_columns({key: ["a", "b"]}), ["a", "b"], key)

    def test_the_id_column_is_never_also_ignored(self):
        """Passthrough and ignored mean opposite things downstream — the id
        has to stay carried, so it is removed from the ignore list."""
        form = {"id_column": "cid", "exclude_columns": ["cid", "junk"]}
        self.assertEqual(_ignored_columns(form), ["junk"])


class UpstreamMlConfigTests(SimpleTestCase):
    def test_the_nearest_parent_with_a_target_is_used(self):
        grandparent = _NodeStub(response_data={"ml_config": {"target_column": "old"}})
        parent = _NodeStub(parent=grandparent, response_data={"ml_config": {"target_column": "new"}})
        self.assertEqual(_find_upstream_ml_config(_NodeStub(parent=parent))["target_column"], "new")

    def test_the_walk_skips_nodes_that_carry_no_schema(self):
        grandparent = _NodeStub(response_data={"ml_config": {"target_column": "churned"}})
        parent = _NodeStub(parent=grandparent, response_data={"stats": {}})
        self.assertEqual(
            _find_upstream_ml_config(_NodeStub(parent=parent))["target_column"],
            "churned",
        )

    def test_an_ml_config_without_a_target_does_not_count(self):
        """A node that only echoed a half-filled config must not stop the walk."""
        grandparent = _NodeStub(response_data={"ml_config": {"target_column": "churned"}})
        parent = _NodeStub(parent=grandparent, response_data={"ml_config": {"task_type": "auto"}})
        self.assertEqual(
            _find_upstream_ml_config(_NodeStub(parent=parent))["target_column"],
            "churned",
        )

    def test_a_chain_with_nothing_to_find_gives_an_empty_dict(self):
        self.assertEqual(_find_upstream_ml_config(_NodeStub()), {})


class ResolveTargetColumnTests(SimpleTestCase):
    def test_the_form_wins_over_upstream(self):
        parent = _NodeStub(response_data={"ml_config": {"target_column": "upstream"}})
        node = _NodeStub(parent=parent)
        self.assertEqual(_resolve_target_column({"target_column": "form"}, node), "form")

    def test_upstream_is_the_fallback(self):
        parent = _NodeStub(response_data={"ml_config": {"target_column": "upstream"}})
        self.assertEqual(_resolve_target_column({}, _NodeStub(parent=parent)), "upstream")

    def test_a_blank_form_value_falls_through_to_upstream(self):
        parent = _NodeStub(response_data={"ml_config": {"target_column": "upstream"}})
        node = _NodeStub(parent=parent)
        self.assertEqual(_resolve_target_column({"target_column": "  "}, node), "upstream")

    def test_no_target_anywhere_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "target_column is required"):
            _resolve_target_column({}, _NodeStub())


class SchemaFeatureColumnTests(SimpleTestCase):
    def setUp(self):
        self.df = _frame()

    def test_auto_detect_takes_everything_that_is_not_spoken_for(self):
        cols = _schema_feature_columns(
            self.df, "churned", passthrough=["customer_id"], ignored=["plan_tier"], explicit=None,
        )
        self.assertEqual(cols, ["region", "revenue"])

    def test_an_explicit_list_is_honoured_including_string_columns(self):
        cols = _schema_feature_columns(
            self.df, "churned",
            passthrough=["customer_id"], ignored=[],
            explicit=["region", "plan_tier", "revenue"],
        )
        self.assertEqual(cols, ["region", "plan_tier", "revenue"])

    def test_an_explicit_list_may_name_a_passthrough_or_ignored_column(self):
        """Explicit means explicit — only the target and unknown names are
        filtered out."""
        cols = _schema_feature_columns(
            self.df, "churned",
            passthrough=["customer_id"], ignored=["plan_tier"],
            explicit=["customer_id", "plan_tier"],
        )
        self.assertEqual(cols, ["customer_id", "plan_tier"])

    def test_the_target_is_never_a_feature_of_itself(self):
        cols = _schema_feature_columns(
            self.df, "churned", passthrough=[], ignored=[], explicit=["revenue", "churned"],
        )
        self.assertEqual(cols, ["revenue"])

    def test_a_name_the_frame_does_not_have_is_dropped(self):
        cols = _schema_feature_columns(
            self.df, "churned", passthrough=[], ignored=[], explicit=["revenue", "ghost"],
        )
        self.assertEqual(cols, ["revenue"])

    def test_auto_detect_preserves_frame_column_order(self):
        cols = _schema_feature_columns(self.df, "churned", [], [], None)
        self.assertEqual(cols, ["customer_id", "region", "plan_tier", "revenue"])


class DetectTaskTypeTests(SimpleTestCase):
    def test_a_small_set_of_whole_numbers_reads_as_classification(self):
        self.assertEqual(_detect_task_type(pd.Series([0, 1, 0, 1])), "classification")

    def test_continuous_values_read_as_regression(self):
        self.assertEqual(_detect_task_type(pd.Series([1.5, 2.25, 3.75])), "regression")

    def test_many_distinct_integers_read_as_regression(self):
        """Twenty is the cutoff; an id-like integer column is not a label set."""
        self.assertEqual(_detect_task_type(pd.Series(range(21))), "regression")
        self.assertEqual(_detect_task_type(pd.Series(range(20))), "classification")

    def test_text_always_reads_as_classification(self):
        self.assertEqual(_detect_task_type(pd.Series(["yes", "no", "yes"])), "classification")

    def test_an_all_null_numeric_column_falls_back_to_regression(self):
        self.assertEqual(
            _detect_task_type(pd.Series([np.nan, np.nan], dtype="float64")),
            "regression",
        )

    def test_nulls_do_not_change_the_verdict(self):
        self.assertEqual(
            _detect_task_type(pd.Series([0.0, 1.0, np.nan, 1.0])),
            "classification",
        )


class NormalizeTargetSeriesTests(SimpleTestCase):
    def test_blank_text_becomes_missing(self):
        out = _normalize_target_series(pd.Series(["yes", "  ", "no", ""]))
        self.assertEqual(list(out.dropna()), ["yes", "no"])

    def test_a_numeric_column_is_left_alone(self):
        original = pd.Series([1, 2, 3])
        pd.testing.assert_series_equal(_normalize_target_series(original), original)


class ResolveTaskTypeForSchemaTests(SimpleTestCase):
    def test_an_explicit_form_value_wins(self):
        node = _NodeStub()
        y = pd.Series([1.5, 2.5, 3.5])
        self.assertEqual(
            _resolve_task_type_for_schema({"task_type": "classification"}, node, y),
            "classification",
        )

    def test_upstream_is_used_when_the_form_is_silent(self):
        parent = _NodeStub(response_data={
            "ml_config": {"target_column": "churned", "task_type": "regression"},
        })
        node = _NodeStub(parent=parent)
        self.assertEqual(
            _resolve_task_type_for_schema({}, node, pd.Series([0, 1, 0])),
            "regression",
        )

    def test_auto_defers_to_the_data(self):
        node = _NodeStub()
        self.assertEqual(
            _resolve_task_type_for_schema({"task_type": "auto"}, node, pd.Series([0, 1, 0])),
            "classification",
        )
        self.assertEqual(
            _resolve_task_type_for_schema({"task_type": "auto"}, node, pd.Series([1.5, 2.5])),
            "regression",
        )

    def test_an_unrecognized_value_is_treated_as_auto(self):
        """"ranking" normalizes to "auto" before the branch that would have
        defaulted it to classification, so the data decides instead."""
        node = _NodeStub()
        self.assertEqual(
            _resolve_task_type_for_schema({"task_type": "ranking"}, node, pd.Series([1.5, 2.5])),
            "regression",
        )
        self.assertEqual(
            _resolve_task_type_for_schema({"task_type": "ranking"}, node, pd.Series([0, 1, 0])),
            "classification",
        )


class ValidateSchemaColumnTests(SimpleTestCase):
    def setUp(self):
        self.df = _frame()

    def test_a_valid_schema_raises_nothing(self):
        _validate_schema_columns(
            self.df, target="churned", passthrough=["customer_id"],
            ignored=["plan_tier"], feature_cols=["region", "revenue"],
        )

    def test_each_kind_of_missing_column_names_itself(self):
        cases = [
            ({"target": "ghost"}, 'target_column not found: "ghost"'),
            ({"passthrough": ["ghost"]}, 'passthrough column not found: "ghost"'),
            ({"ignored": ["ghost"]}, 'ignored column not found: "ghost"'),
            ({"feature_cols": ["ghost"]}, 'feature column not found: "ghost"'),
        ]
        for override, expected in cases:
            kwargs = {
                "target": "churned", "passthrough": [], "ignored": [],
                "feature_cols": ["revenue"], **override,
            }
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(ValueError, expected):
                    _validate_schema_columns(self.df, **kwargs)


class MlConfigFromFormTests(SimpleTestCase):
    def setUp(self):
        self.df = _frame()

    def test_an_unrun_node_reports_pending(self):
        config = _ml_config_from_form(self.df, {"target_column": "churned"}, _NodeStub())
        self.assertEqual(config["status"], "pending")

    def test_the_counts_match_the_lists(self):
        config = _ml_config_from_form(
            self.df,
            {"target_column": "churned", "id_column": "customer_id"},
            _NodeStub(),
        )
        self.assertEqual(config["n_candidates"], len(config["candidate_features"]))
        self.assertEqual(config["n_selected"], len(config["selected_features"]))
        self.assertEqual(config["candidate_features"], ["region", "plan_tier", "revenue"])

    def test_without_an_explicit_list_the_candidates_are_the_selection(self):
        config = _ml_config_from_form(self.df, {"target_column": "churned"}, _NodeStub())
        self.assertEqual(config["selected_features"], config["candidate_features"])
        self.assertEqual(config["feature_columns"], [])

    def test_an_explicit_list_narrows_the_selection_but_not_the_candidates(self):
        """The panel renders "n_selected / n_candidates columns" off this
        config before a re-run, so the denominator has to stay the number of
        columns available — not the number the user picked."""
        config = _ml_config_from_form(
            self.df,
            {"target_column": "churned", "feature_columns": ["revenue"]},
            _NodeStub(),
        )
        self.assertEqual(config["selected_features"], ["revenue"])
        self.assertEqual(config["candidate_features"], ["customer_id", "region", "plan_tier", "revenue"])
        self.assertEqual(config["n_selected"], 1)
        self.assertEqual(config["n_candidates"], 4)

    def test_it_agrees_with_the_schema_a_run_would_produce(self):
        """The pending summary and the one that replaces it after a run are
        built by different functions; they must not disagree about the same
        form."""
        form = {
            "target_column": "churned",
            "id_column": "customer_id",
            "feature_columns": ["region", "revenue"],
        }
        pending = _ml_config_from_form(self.df, form, _NodeStub())
        complete = execute_feature_schema(self.df, form, _NodeStub())["ml_config"]

        for key in ("candidate_features", "selected_features", "n_candidates", "n_selected"):
            self.assertEqual(pending[key], complete[key], key)

    def test_an_explicit_column_the_frame_lacks_is_dropped_from_the_selection(self):
        """A schema saved before an upstream rename would otherwise report a
        column the run itself will filter out."""
        config = _ml_config_from_form(
            self.df,
            {"target_column": "churned", "feature_columns": ["revenue", "ghost"]},
            _NodeStub(),
        )
        self.assertEqual(config["selected_features"], ["revenue"])
        self.assertEqual(config["feature_columns"], ["revenue", "ghost"])

    def test_exclude_columns_is_mirrored_as_ignored_columns(self):
        """Both spellings ship because different downstream nodes read
        different keys."""
        config = _ml_config_from_form(
            self.df,
            {"target_column": "churned", "exclude_columns": ["plan_tier"]},
            _NodeStub(),
        )
        self.assertEqual(config["ignored_columns"], ["plan_tier"])
        self.assertEqual(config["exclude_columns"], ["plan_tier"])

    def test_a_target_the_frame_lacks_yields_no_candidates(self):
        config = _ml_config_from_form(self.df, {"target_column": "ghost"}, _NodeStub())
        self.assertEqual(config["candidate_features"], [])
        self.assertEqual(config["n_candidates"], 0)

    def test_the_target_can_come_from_upstream(self):
        parent = _NodeStub(response_data={
            "ml_config": {"target_column": "churned", "task_type": "classification"},
        })
        config = _ml_config_from_form(self.df, {}, _NodeStub(parent=parent))
        self.assertEqual(config["target_column"], "churned")
        self.assertEqual(config["task_type"], "classification")


class BuildResponseDataTests(SimpleTestCase):
    def setUp(self):
        self.df = _frame()

    def test_the_stats_describe_the_frame(self):
        result = _build_response_data(self.df, {"target_column": "churned"}, _NodeStub(), None)
        self.assertEqual(result["stats"]["rows"], 4)
        self.assertEqual(result["stats"]["columns"], 5)
        self.assertEqual(result["stats"]["column_names"], list(self.df.columns))

    def test_no_parquet_document_means_no_parquet_keys(self):
        result = _build_response_data(self.df, {"target_column": "churned"}, _NodeStub(), None)
        self.assertNotIn("parquet_file_id", result)

    def test_a_message_without_a_schema_marks_the_config_unavailable(self):
        result = _build_response_data(
            self.df, {"target_column": "churned"}, _NodeStub(), None,
            message="Run the parent node first.",
        )
        self.assertEqual(result["ml_config"]["status"], "unavailable")
        self.assertEqual(result["message"], "Run the parent node first.")

    def test_a_validated_schema_marks_the_config_complete(self):
        result = _build_response_data(
            self.df, {"target_column": "churned"}, _NodeStub(), None,
            schema_extra={"ml_config": {"selected_features": ["revenue"]}},
        )
        self.assertEqual(result["ml_config"]["status"], "complete")
        self.assertEqual(result["ml_config"]["selected_features"], ["revenue"])

    def test_a_schema_wins_over_a_message(self):
        result = _build_response_data(
            self.df, {"target_column": "churned"}, _NodeStub(), None,
            schema_extra={"ml_config": {"selected_features": ["revenue"]}},
            message="heads up",
        )
        self.assertEqual(result["ml_config"]["status"], "complete")


class ResolveParquetFileIdTests(SimpleTestCase):
    def test_the_parent_output_is_the_input(self):
        parent = _NodeStub(response_data={"parquet_file_id": "17"})
        self.assertEqual(_resolve_parquet_file_id(_NodeStub(parent=parent)), 17)

    def test_form_input_data_is_the_fallback(self):
        form = {"input_data": {"parquet_file_id": 9}}
        self.assertEqual(_resolve_parquet_file_id(_NodeStub(), form), 9)

    def test_an_unrun_parent_falls_through_to_the_form(self):
        parent = _NodeStub(response_data={})
        form = {"input_data": {"parquet_file_id": 9}}
        self.assertEqual(_resolve_parquet_file_id(_NodeStub(parent=parent), form), 9)

    def test_nothing_connected_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "No input data"):
            _resolve_parquet_file_id(_NodeStub())


class ExecuteFeatureSchemaTests(SimpleTestCase):
    def setUp(self):
        self.df = _frame()

    def test_it_emits_a_complete_schema_without_touching_the_frame(self):
        form = {
            "target_column": "churned",
            "task_type": "classification",
            "id_column": "customer_id",
            "feature_columns": ["region", "plan_tier", "revenue"],
        }
        ml = execute_feature_schema(self.df, form, _NodeStub())["ml_config"]

        self.assertEqual(ml["status"], "complete")
        self.assertEqual(ml["selected_features"], ["region", "plan_tier", "revenue"])
        self.assertEqual(ml["passthrough_columns"], ["customer_id"])
        self.assertEqual(list(self.df.columns), [
            "customer_id", "region", "plan_tier", "revenue", "churned",
        ])
        self.assertEqual(len(self.df), 4)

    def test_string_columns_survive_into_the_selection(self):
        """Encoding is Preprocess's job, so the schema must not quietly drop
        text features for being non-numeric."""
        ml = execute_feature_schema(self.df, {"target_column": "churned"}, _NodeStub())["ml_config"]
        self.assertIn("region", ml["selected_features"])
        self.assertIn("plan_tier", ml["selected_features"])

    def test_candidates_ignore_the_explicit_narrowing(self):
        form = {
            "target_column": "churned",
            "id_column": "customer_id",
            "feature_columns": ["revenue"],
        }
        ml = execute_feature_schema(self.df, form, _NodeStub())["ml_config"]
        self.assertEqual(ml["selected_features"], ["revenue"])
        self.assertEqual(ml["candidate_features"], ["region", "plan_tier", "revenue"])
        self.assertEqual(ml["n_selected"], 1)
        self.assertEqual(ml["n_candidates"], 3)

    def test_auto_task_type_is_resolved_before_it_is_stored(self):
        """Downstream Preprocess rejects "auto", so it must never be written."""
        ml = execute_feature_schema(
            self.df, {"target_column": "churned", "task_type": "auto"}, _NodeStub(),
        )["ml_config"]
        self.assertEqual(ml["task_type"], "classification")

    def test_a_text_target_resolves_to_classification(self):
        df = self.df.assign(churned=["no", "yes", "no", "yes"])
        ml = execute_feature_schema(df, {"target_column": "churned"}, _NodeStub())["ml_config"]
        self.assertEqual(ml["task_type"], "classification")

    def test_a_missing_target_is_refused(self):
        with self.assertRaisesRegex(ValueError, "target_column is required"):
            execute_feature_schema(self.df, {"feature_columns": ["revenue"]}, _NodeStub())

    def test_a_target_the_frame_does_not_have_is_refused(self):
        with self.assertRaisesRegex(ValueError, "target_column not found"):
            execute_feature_schema(self.df, {"target_column": "ghost"}, _NodeStub())

    def test_feature_columns_has_to_be_a_list(self):
        with self.assertRaisesRegex(ValueError, "must be a list"):
            execute_feature_schema(
                self.df, {"target_column": "churned", "feature_columns": "revenue"}, _NodeStub(),
            )

    def test_a_schema_that_leaves_no_features_is_refused(self):
        form = {
            "target_column": "churned",
            "id_column": "customer_id",
            "exclude_columns": ["region", "plan_tier", "revenue"],
        }
        with self.assertRaisesRegex(ValueError, "No feature columns in schema"):
            execute_feature_schema(self.df, form, _NodeStub())

    def test_an_ignored_column_the_frame_lacks_is_refused(self):
        form = {"target_column": "churned", "exclude_columns": ["ghost"]}
        with self.assertRaisesRegex(ValueError, "ignored column not found"):
            execute_feature_schema(self.df, form, _NodeStub())

    def test_a_passthrough_column_the_frame_lacks_is_refused(self):
        form = {"target_column": "churned", "id_column": "ghost"}
        with self.assertRaisesRegex(ValueError, "passthrough column not found"):
            execute_feature_schema(self.df, form, _NodeStub())
