"""
Coverage for the Feature Rank node: turning a trained booster's importance
numbers into a ranked table and a bar chart.

The ranking is where the risk sits. Importances arrive as a bare array that has
to be lined up with feature names coming from either the train config or the
booster itself, and a mismatch would silently label every score with the wrong
feature. Zero-importance features are dropped by default, which also changes
what the percentages are a percentage *of*.
"""
import math
from unittest.mock import MagicMock

import numpy as np
from django.test import SimpleTestCase

from node_editor.utils.machine_learning.feature_rank import (
    _build_response_data,
    _empty_response,
    _importance_bar_chart,
    _int_param,
    _json_safe,
    _node_original_id,
    _normalize_importance_type,
    _pending_rank_config,
    _pick,
    _ranked_importance,
    _resolve_chart_theme,
    _resolve_feature_names,
    _resolve_ignore_zero,
    _resolve_importance_type,
    _truthy,
)


def booster_stub(*, feature_names=None, num_features=0):
    booster = MagicMock()
    booster.feature_name.return_value = feature_names if feature_names is not None else []
    booster.num_feature.return_value = num_features
    return booster


class PickTests(SimpleTestCase):
    def test_the_first_key_that_carries_a_value_wins(self):
        self.assertEqual(_pick({"a": 1, "b": 2}, "a", "b"), 1)
        self.assertEqual(_pick({"topN": 5}, "top_n", "topN"), 5)

    def test_a_key_set_to_none_is_skipped(self):
        self.assertEqual(_pick({"a": None, "b": 2}, "a", "b"), 2)

    def test_nothing_found_gives_the_default(self):
        self.assertEqual(_pick({}, "a", default=25), 25)


class TruthyTests(SimpleTestCase):
    def test_the_flags_a_form_can_send(self):
        for raw in (True, 1, "1", "true", "TRUE", "yes", "on", " on "):
            self.assertTrue(_truthy(raw), raw)
        for raw in (False, None, 0, "0", "false", "no", "off", ""):
            self.assertFalse(_truthy(raw), raw)

    def test_a_number_other_than_one_is_not_a_yes(self):
        self.assertFalse(_truthy(2))


class JsonSafeTests(SimpleTestCase):
    """response_data is stored as JSON, so numpy scalars have to come out first."""

    def test_numpy_scalars_become_plain_python(self):
        self.assertIsInstance(_json_safe(np.int64(3)), int)
        self.assertIsInstance(_json_safe(np.float64(1.5)), float)
        self.assertIsInstance(_json_safe(np.bool_(True)), bool)

    def test_values_json_cannot_hold_become_null(self):
        self.assertIsNone(_json_safe(float("nan")))
        self.assertIsNone(_json_safe(float("inf")))
        self.assertIsNone(_json_safe(float("-inf")))

    def test_an_array_becomes_a_list(self):
        self.assertEqual(_json_safe(np.array([1, 2])), [1, 2])

    def test_nested_structures_are_converted_throughout(self):
        out = _json_safe({"scores": [np.float64(1.0), float("nan")]})

        self.assertEqual(out, {"scores": [1.0, None]})

    def test_dictionary_keys_become_strings(self):
        self.assertEqual(_json_safe({1: "a"}), {"1": "a"})

    def test_a_plain_value_is_left_alone(self):
        self.assertEqual(_json_safe("gain"), "gain")
        self.assertIsNone(_json_safe(None))


class ImportanceTypeTests(SimpleTestCase):
    def test_the_offered_types_are_kept(self):
        for raw in ("gain", "split", "cover", "auto"):
            self.assertEqual(_normalize_importance_type(raw), raw)

    def test_the_type_is_case_insensitive_and_trimmed(self):
        self.assertEqual(_normalize_importance_type("  GAIN "), "gain")

    def test_an_unknown_type_falls_back_to_gain(self):
        self.assertEqual(_normalize_importance_type("magic"), "gain")
        self.assertEqual(_normalize_importance_type(None), "gain")
        self.assertEqual(_normalize_importance_type(""), "gain")

    def test_auto_resolves_to_split_for_the_booster(self):
        """LightGBM's own plot_importance treats auto as split for a Booster."""
        self.assertEqual(_resolve_importance_type("auto"), "split")

    def test_a_named_type_survives_resolution(self):
        self.assertEqual(_resolve_importance_type("gain"), "gain")
        self.assertEqual(_resolve_importance_type("cover"), "cover")


class IntParamTests(SimpleTestCase):
    def test_a_saved_number_is_read(self):
        self.assertEqual(_int_param({"top_n": 10}, "top_n", default=25), 10)

    def test_a_numeric_string_from_the_form_is_accepted(self):
        self.assertEqual(_int_param({"top_n": "10"}, "top_n", default=25), 10)

    def test_the_camel_case_key_is_accepted(self):
        self.assertEqual(_int_param({"topN": 10}, "top_n", "topN", default=25), 10)

    def test_nothing_saved_gives_the_default(self):
        self.assertEqual(_int_param({}, "top_n", default=25), 25)

    def test_a_value_that_is_not_a_number_is_refused_by_field_name(self):
        with self.assertRaisesRegex(ValueError, "top_n must be an integer"):
            _int_param({"top_n": "many"}, "top_n", default=25)


class IgnoreZeroTests(SimpleTestCase):
    def test_unused_features_are_hidden_by_default(self):
        """A feature the model never split on tells the user nothing."""
        self.assertTrue(_resolve_ignore_zero({}))

    def test_an_explicit_choice_is_honoured(self):
        self.assertTrue(_resolve_ignore_zero({"ignore_zero": True}))
        self.assertFalse(_resolve_ignore_zero({"ignore_zero": False}))

    def test_the_camel_case_key_is_accepted(self):
        self.assertFalse(_resolve_ignore_zero({"ignoreZero": "false"}))

    def test_the_inverted_field_is_read_the_other_way_round(self):
        self.assertFalse(_resolve_ignore_zero({"include_zero": True}))
        self.assertTrue(_resolve_ignore_zero({"include_zero": False}))

    def test_the_direct_field_wins_over_the_inverted_one(self):
        self.assertTrue(_resolve_ignore_zero({"ignore_zero": True, "include_zero": True}))


class ResolveFeatureNamesTests(SimpleTestCase):
    def test_the_train_config_names_are_preferred(self):
        """They are the names the model was actually fitted with."""
        names = _resolve_feature_names(
            booster_stub(feature_names=["b0", "b1"]),
            {"feature_names": ["age", "income"]},
        )

        self.assertEqual(names, ["age", "income"])

    def test_the_booster_names_are_used_when_the_config_has_none(self):
        names = _resolve_feature_names(booster_stub(feature_names=["age", "income"]), {})

        self.assertEqual(names, ["age", "income"])

    def test_positional_names_are_invented_as_a_last_resort(self):
        names = _resolve_feature_names(booster_stub(feature_names=[], num_features=3), {})

        self.assertEqual(names, ["feature_0", "feature_1", "feature_2"])

    def test_the_names_are_always_strings(self):
        names = _resolve_feature_names(booster_stub(), {"feature_names": [1, 2]})

        self.assertEqual(names, ["1", "2"])


class RankedImportanceTests(SimpleTestCase):
    def rank(self, names, scores, *, top_n=25, ignore_zero=True, precision=3):
        return _ranked_importance(
            names, np.asarray(scores, dtype=float),
            top_n=top_n, ignore_zero=ignore_zero, precision=precision,
        )

    def test_the_strongest_feature_ranks_first(self):
        ranked = self.rank(["a", "b", "c"], [1.0, 5.0, 3.0])

        self.assertEqual([r["feature"] for r in ranked], ["b", "c", "a"])
        self.assertEqual([r["rank"] for r in ranked], [1, 2, 3])

    def test_the_percentages_share_out_the_total(self):
        ranked = self.rank(["a", "b"], [1.0, 3.0])

        self.assertEqual(ranked[0]["importance_pct"], 75.0)
        self.assertEqual(ranked[1]["importance_pct"], 25.0)

    def test_only_the_top_n_are_returned(self):
        ranked = self.rank(["a", "b", "c"], [1.0, 5.0, 3.0], top_n=2)

        self.assertEqual([r["feature"] for r in ranked], ["b", "c"])

    def test_unused_features_are_dropped(self):
        ranked = self.rank(["a", "b"], [0.0, 5.0])

        self.assertEqual([r["feature"] for r in ranked], ["b"])

    def test_unused_features_can_be_kept(self):
        ranked = self.rank(["a", "b"], [0.0, 5.0], ignore_zero=False)

        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[1]["importance"], 0.0)

    def test_dropping_zeros_changes_what_the_percentages_are_of(self):
        """The remaining features have to still add up to 100%."""
        ranked = self.rank(["a", "b", "c"], [0.0, 1.0, 3.0])

        self.assertEqual(sum(r["importance_pct"] for r in ranked), 100.0)

    def test_the_scores_are_rounded_to_the_requested_precision(self):
        ranked = self.rank(["a"], [1.23456], precision=2)

        self.assertEqual(ranked[0]["importance"], 1.23)

    def test_a_model_with_no_useful_splits_ranks_nothing(self):
        self.assertEqual(self.rank(["a", "b"], [0.0, 0.0]), [])

    def test_a_zero_total_does_not_divide_by_zero(self):
        ranked = self.rank(["a"], [0.0], ignore_zero=False)

        self.assertEqual(ranked[0]["importance_pct"], 0.0)

    def test_extra_names_are_ignored_rather_than_mislabelling_scores(self):
        """Lining these up wrongly would attribute a score to the wrong feature."""
        ranked = self.rank(["a", "b", "c"], [5.0, 1.0])

        self.assertEqual([r["feature"] for r in ranked], ["a", "b"])

    def test_extra_scores_are_ignored_too(self):
        ranked = self.rank(["a"], [5.0, 1.0])

        self.assertEqual([r["feature"] for r in ranked], ["a"])

    def test_every_row_is_json_safe(self):
        ranked = self.rank(["a"], [np.float64(2.0)])

        self.assertIsInstance(ranked[0]["importance"], float)
        self.assertIsInstance(ranked[0]["rank"], int)


class ChartThemeTests(SimpleTestCase):
    def test_an_offered_theme_is_kept(self):
        for theme in ("plotly", "seaborn", "none"):
            self.assertEqual(_resolve_chart_theme({"theme": theme}), theme)

    def test_the_aliases_are_read(self):
        self.assertEqual(_resolve_chart_theme({"plotly_theme": "plotly"}), "plotly")
        self.assertEqual(_resolve_chart_theme({"plotlyTheme": "plotly"}), "plotly")

    def test_an_unknown_theme_falls_back(self):
        self.assertEqual(_resolve_chart_theme({"theme": "midnight"}), "plotly_dark")
        self.assertEqual(_resolve_chart_theme({}), "plotly_dark")
        self.assertEqual(_resolve_chart_theme(None), "plotly_dark")


class ImportanceChartTests(SimpleTestCase):
    RANKED = [
        {"rank": 1, "feature": "b", "importance": 5.0, "importance_pct": 62.5},
        {"rank": 2, "feature": "a", "importance": 3.0, "importance_pct": 37.5},
    ]

    def test_a_bar_trace_is_produced(self):
        fig = _importance_bar_chart(self.RANKED, "gain")

        self.assertEqual(len(fig["data"]), 1)
        self.assertEqual(fig["data"][0]["type"], "bar")

    def test_the_bars_run_horizontally_so_names_stay_readable(self):
        fig = _importance_bar_chart(self.RANKED, "gain")

        self.assertEqual(fig["data"][0]["orientation"], "h")

    def test_the_weakest_feature_is_plotted_first_so_the_strongest_sits_on_top(self):
        fig = _importance_bar_chart(self.RANKED, "gain")

        self.assertEqual(list(fig["data"][0]["y"]), ["a", "b"])

    def test_the_title_names_the_importance_type(self):
        fig = _importance_bar_chart(self.RANKED, "split")

        self.assertEqual(fig["layout"]["title"]["text"], "Feature importance (split)")

    def test_the_background_is_transparent_so_the_panel_theme_shows_through(self):
        layout = _importance_bar_chart(self.RANKED, "gain")["layout"]

        self.assertEqual(layout["paper_bgcolor"], "rgba(0,0,0,0)")
        self.assertEqual(layout["plot_bgcolor"], "rgba(0,0,0,0)")

    def test_nothing_to_rank_gives_an_empty_figure_rather_than_raising(self):
        self.assertEqual(_importance_bar_chart([], "gain"), {"data": [], "layout": {}})

    def test_the_figure_is_plain_json_ready_for_the_response(self):
        fig = _importance_bar_chart(self.RANKED, "gain")

        self.assertIsInstance(fig, dict)
        self.assertIsInstance(fig["data"], list)


class PendingRankConfigTests(SimpleTestCase):
    def test_it_describes_what_would_be_ranked(self):
        config = _pending_rank_config(
            {"importance_type": "split", "top_n": 10},
            {"model_file_id": 7, "train_config": {"task_type": "classification", "target_column": "y"}},
            status="pending",
        )

        self.assertEqual(config["importance_type"], "split")
        self.assertEqual(config["top_n"], 10)
        self.assertEqual(config["model_file_id"], 7)
        self.assertEqual(config["task_type"], "classification")
        self.assertEqual(config["target_column"], "y")
        self.assertEqual(config["status"], "pending")

    def test_auto_is_kept_as_chosen_until_the_run_resolves_it(self):
        config = _pending_rank_config({"importance_type": "auto"}, None, status="pending")

        self.assertEqual(config["importance_type"], "auto")

    def test_it_copes_with_no_model_connected_yet(self):
        config = _pending_rank_config({}, None, status="pending")

        self.assertIsNone(config["model_file_id"])
        self.assertIsNone(config["task_type"])
        self.assertEqual(config["top_n"], 25)


class EmptyResponseTests(SimpleTestCase):
    def test_it_carries_the_message_and_an_unavailable_status(self):
        out = _empty_response("Connect Feature Rank to a Train or Evaluation node.")

        self.assertEqual(out["message"], "Connect Feature Rank to a Train or Evaluation node.")
        self.assertEqual(out["rank_config"]["status"], "unavailable")
        self.assertEqual(out["feature_importance"]["scores"], [])

    def test_the_panel_can_read_either_spelling(self):
        out = _empty_response("nope")

        self.assertEqual(out["rankConfig"], out["rank_config"])
        self.assertEqual(out["featureImportance"], out["feature_importance"])


class BuildResponseDataTests(SimpleTestCase):
    MODEL_CTX = {
        "model_file_id": 7,
        "train_config": {
            "task_type": "classification",
            "target_column": "y",
            "feature_names": ["age", "income"],
        },
    }
    PAYLOAD = {
        "rank_config": {"importance_type": "gain", "status": "complete"},
        "feature_importance": {
            "scores": [{"rank": 1, "feature": "age", "importance": 5.0, "importance_pct": 100.0}],
            "status": "complete",
        },
        "plotly_figure": {"data": [{"type": "bar"}], "layout": {}},
    }

    def test_a_completed_run_carries_the_scores_and_the_figure(self):
        out = _build_response_data({}, model_ctx=self.MODEL_CTX, payload=self.PAYLOAD)

        self.assertEqual(out["feature_importance"]["status"], "complete")
        self.assertEqual(out["plotly_figure"]["data"][0]["type"], "bar")
        self.assertEqual(out["rank_config"]["status"], "complete")

    def test_both_spellings_are_offered_for_every_field(self):
        """The panel and older saved workflows read different cases."""
        out = _build_response_data({}, model_ctx=self.MODEL_CTX, payload=self.PAYLOAD)

        self.assertEqual(out["featureImportance"], out["feature_importance"])
        self.assertEqual(out["rankConfig"], out["rank_config"])
        self.assertEqual(out["trainConfig"], out["train_config"])
        self.assertEqual(out["figure"], out["plotly_figure"])

    def test_the_model_context_is_echoed_back(self):
        out = _build_response_data({}, model_ctx=self.MODEL_CTX, payload=self.PAYLOAD)

        self.assertEqual(out["model_file_id"], 7)
        self.assertEqual(out["feature_names"], ["age", "income"])
        self.assertEqual(out["task_type"], "classification")

    def test_the_scores_are_described_as_a_table_for_the_preview(self):
        out = _build_response_data({}, model_ctx=self.MODEL_CTX, payload=self.PAYLOAD)

        self.assertEqual(out["stats"]["rows"], 1)
        self.assertEqual(
            out["stats"]["column_names"], ["rank", "feature", "importance", "importance_pct"],
        )

    def test_a_pending_node_still_describes_what_it_would_do(self):
        out = _build_response_data({"top_n": 10}, model_ctx=None, payload=None, status="pending")

        self.assertEqual(out["rank_config"]["status"], "pending")
        self.assertEqual(out["rank_config"]["top_n"], 10)
        self.assertNotIn("plotly_figure", out)

    def test_a_message_is_carried_when_there_is_one(self):
        out = _build_response_data({}, message="Run Train first.")

        self.assertEqual(out["message"], "Run Train first.")

    def test_no_message_key_is_added_when_there_is_nothing_to_say(self):
        self.assertNotIn("message", _build_response_data({}))

    def test_no_stats_are_invented_for_an_empty_ranking(self):
        payload = {"feature_importance": {"scores": [], "status": "complete"}}

        self.assertNotIn("stats", _build_response_data({}, payload=payload))


class NodeOriginalIdTests(SimpleTestCase):
    def test_the_node_type_is_read_case_insensitively(self):
        self.assertEqual(_node_original_id(MagicMock(original_id="Train")), "train")
        self.assertEqual(_node_original_id(MagicMock(original_id="  TRAIN  ")), "train")

    def test_a_node_with_no_type_reads_as_empty(self):
        self.assertEqual(_node_original_id(MagicMock(original_id=None)), "")


class MathSanityTests(SimpleTestCase):
    def test_the_percentages_of_a_full_ranking_add_up(self):
        ranked = _ranked_importance(
            ["a", "b", "c"], np.asarray([2.0, 3.0, 5.0]),
            top_n=25, ignore_zero=True, precision=6,
        )

        self.assertTrue(math.isclose(sum(r["importance_pct"] for r in ranked), 100.0))
