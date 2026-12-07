"""
Coverage for the Clustering node: choosing features, building the estimator,
and scoring the result.

Two things carry the risk. Clustering is unsupervised, so a bad feature choice
produces a confident-looking answer rather than an error — which is why a
non-numeric or missing column is refused up front instead of reaching sklearn.
And DBSCAN labels outliers -1, so noise has to be kept out of the cluster count
and out of the quality metrics, or a run with one real cluster plus noise would
report two clusters and a meaningless silhouette score.
"""
import numpy as np
import pandas as pd
from django.test import SimpleTestCase
from sklearn.cluster import DBSCAN, Birch, KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

from node_editor.utils.machine_learning.clustering import (
    _build_clusterer,
    _cluster_config_from_form,
    _cluster_label_name,
    _cluster_sizes,
    _compute_cluster_metrics,
    _extract_cluster_centers,
    _feature_matrix,
    _float_param,
    _id_column,
    _ignored_columns,
    _int_param,
    _json_safe,
    _label_display,
    _normalize_algorithm,
    _normalize_kmeans_algorithm,
    _numeric_feature_columns,
    _parse_column_list,
    _passthrough_columns,
    _pick,
    _resolve_chart_theme,
    _resolve_feature_columns,
    _scale_matrix,
    _truthy,
)


CUSTOMERS = pd.DataFrame({
    "customer_id": ["a", "b", "c", "d"],
    "spend": [10.0, 12.0, 90.0, 95.0],
    "visits": [1.0, 2.0, 30.0, 33.0],
    "segment": ["x", "y", "x", "y"],
})


class PickAndTruthyTests(SimpleTestCase):
    def test_the_first_key_that_carries_a_value_wins(self):
        self.assertEqual(_pick({"n_clusters": 3, "nClusters": 9}, "n_clusters", "nClusters"), 3)

    def test_a_key_set_to_none_is_skipped(self):
        self.assertEqual(_pick({"a": None, "b": 2}, "a", "b"), 2)

    def test_the_flags_a_form_can_send(self):
        for raw in (True, 1, "1", "true", "yes", "on"):
            self.assertTrue(_truthy(raw), raw)
        for raw in (False, None, 0, "0", "false", "no", "off", ""):
            self.assertFalse(_truthy(raw), raw)


class JsonSafeTests(SimpleTestCase):
    def test_numpy_scalars_become_plain_python(self):
        self.assertIsInstance(_json_safe(np.int64(3)), int)
        self.assertIsInstance(_json_safe(np.float64(1.5)), float)

    def test_values_json_cannot_hold_become_null(self):
        self.assertIsNone(_json_safe(float("nan")))
        self.assertIsNone(_json_safe(float("inf")))

    def test_nested_structures_are_converted_throughout(self):
        self.assertEqual(_json_safe({"a": [np.int64(1), float("nan")]}), {"a": [1, None]})


class NumberParamTests(SimpleTestCase):
    def test_a_saved_number_is_read(self):
        self.assertEqual(_int_param({"n_clusters": 4}, "n_clusters", default=3), 4)
        self.assertEqual(_float_param({"eps": 0.7}, "eps", default=0.5), 0.7)

    def test_a_numeric_string_from_the_form_is_accepted(self):
        self.assertEqual(_int_param({"n_clusters": "4"}, "n_clusters", default=3), 4)
        self.assertEqual(_float_param({"eps": "0.7"}, "eps", default=0.5), 0.7)

    def test_nothing_saved_gives_the_default(self):
        self.assertEqual(_int_param({}, "n_clusters", default=3), 3)
        self.assertEqual(_float_param({}, "eps", default=0.5), 0.5)

    def test_a_value_that_is_not_a_number_is_refused_by_field_name(self):
        with self.assertRaisesRegex(ValueError, "n_clusters must be an integer"):
            _int_param({"n_clusters": "many"}, "n_clusters", default=3)
        with self.assertRaisesRegex(ValueError, "eps must be a number"):
            _float_param({"eps": "wide"}, "eps", default=0.5)


class ParseColumnListTests(SimpleTestCase):
    def test_a_list_is_trimmed(self):
        self.assertEqual(_parse_column_list([" a ", "b"]), ["a", "b"])

    def test_a_comma_separated_string_is_accepted(self):
        self.assertEqual(_parse_column_list("a, b"), ["a", "b"])

    def test_blank_entries_are_dropped(self):
        self.assertEqual(_parse_column_list(["a", "  ", ""]), ["a"])
        self.assertEqual(_parse_column_list("a,,b"), ["a", "b"])

    def test_nothing_chosen_gives_an_empty_list(self):
        self.assertEqual(_parse_column_list(None), [])


class NormalizeAlgorithmTests(SimpleTestCase):
    def test_the_supported_algorithms_are_kept(self):
        for algo in ("kmeans", "dbscan", "agglomerative", "birch"):
            self.assertEqual(_normalize_algorithm(algo), algo)

    def test_the_value_is_case_insensitive_and_trimmed(self):
        self.assertEqual(_normalize_algorithm("  KMeans "), "kmeans")

    def test_the_names_a_user_might_type_are_accepted(self):
        for alias in ("k-means", "k_means"):
            self.assertEqual(_normalize_algorithm(alias), "kmeans")
        for alias in ("hierarchical", "hierarchical_clustering", "agg"):
            self.assertEqual(_normalize_algorithm(alias), "agglomerative")

    def test_nothing_chosen_means_kmeans(self):
        self.assertEqual(_normalize_algorithm(None), "kmeans")

    def test_an_unsupported_algorithm_names_the_ones_that_work(self):
        with self.assertRaisesRegex(ValueError, "agglomerative, birch, dbscan, kmeans"):
            _normalize_algorithm("spectral")

    def test_the_kmeans_solver_is_validated_separately(self):
        self.assertEqual(_normalize_kmeans_algorithm("elkan"), "elkan")
        self.assertEqual(_normalize_kmeans_algorithm(None), "lloyd")
        with self.assertRaisesRegex(ValueError, "elkan, lloyd"):
            _normalize_kmeans_algorithm("newton")


class IdAndIgnoredColumnTests(SimpleTestCase):
    def test_the_id_column_is_read_and_trimmed(self):
        self.assertEqual(_id_column({"id_column": " customer_id "}), "customer_id")
        self.assertEqual(_id_column({"idColumn": "customer_id"}), "customer_id")

    def test_no_id_column_reads_as_none(self):
        self.assertIsNone(_id_column({}))
        self.assertIsNone(_id_column({"id_column": "   "}))

    def test_the_id_column_is_carried_through_to_the_output(self):
        self.assertEqual(_passthrough_columns({"id_column": "customer_id"}), ["customer_id"])
        self.assertEqual(_passthrough_columns({}), [])

    def test_the_excluded_columns_are_read_under_either_name(self):
        self.assertEqual(_ignored_columns({"exclude_columns": ["a"]}), ["a"])
        self.assertEqual(_ignored_columns({"ignoredColumns": ["a"]}), ["a"])

    def test_the_id_column_is_not_listed_twice_as_ignored(self):
        """It is already carried through, so excluding it again is a no-op."""
        ignored = _ignored_columns({"id_column": "customer_id", "exclude_columns": ["customer_id", "a"]})

        self.assertEqual(ignored, ["a"])


class NumericFeatureColumnTests(SimpleTestCase):
    def columns(self, **kwargs):
        params = {
            "explicit": None,
            "passthrough": [],
            "ignored": [],
            "upstream_features": None,
        }
        params.update(kwargs)
        return _numeric_feature_columns(CUSTOMERS, **params)

    def test_every_numeric_column_is_used_by_default(self):
        self.assertEqual(self.columns(), ["spend", "visits"])

    def test_a_text_column_is_left_out_rather_than_breaking_the_fit(self):
        self.assertNotIn("segment", self.columns())

    def test_an_explicit_choice_wins(self):
        self.assertEqual(self.columns(explicit=["spend"]), ["spend"])

    def test_the_upstream_feature_list_is_used_when_nothing_was_chosen(self):
        self.assertEqual(self.columns(upstream_features=["spend"]), ["spend"])

    def test_an_upstream_column_the_data_no_longer_has_is_dropped(self):
        """The upstream list can go stale after a schema change."""
        self.assertEqual(self.columns(upstream_features=["spend", "gone"]), ["spend"])

    def test_the_id_and_excluded_columns_are_never_features(self):
        cols = self.columns(passthrough=["customer_id"], ignored=["visits"])

        self.assertEqual(cols, ["spend"])

    def test_an_explicit_text_column_is_refused_with_a_way_forward(self):
        with self.assertRaisesRegex(ValueError, "Use Preprocess upstream"):
            self.columns(explicit=["segment"])

    def test_an_explicit_column_that_does_not_exist_is_named(self):
        with self.assertRaisesRegex(ValueError, "gone"):
            self.columns(explicit=["gone"])


class ResolveFeatureColumnsTests(SimpleTestCase):
    def test_it_reports_the_features_and_what_was_set_aside(self):
        features, passthrough, ignored = _resolve_feature_columns(
            CUSTOMERS, {"id_column": "customer_id", "exclude_columns": ["visits"]}, None,
        )

        self.assertEqual(features, ["spend"])
        self.assertEqual(passthrough, ["customer_id"])
        self.assertEqual(ignored, ["visits"])

    def test_a_feature_list_that_is_not_a_list_is_refused(self):
        with self.assertRaisesRegex(ValueError, "must be a list"):
            _resolve_feature_columns(CUSTOMERS, {"feature_columns": "spend"}, None)

    def test_nothing_numeric_left_is_refused_with_a_way_forward(self):
        df = pd.DataFrame({"segment": ["x", "y"]})

        with self.assertRaisesRegex(ValueError, "connect Preprocess upstream"):
            _resolve_feature_columns(df, {}, None)


class FeatureMatrixTests(SimpleTestCase):
    def test_the_chosen_columns_become_a_float_matrix(self):
        X = _feature_matrix(CUSTOMERS, ["spend", "visits"])

        self.assertEqual(X.shape, (4, 2))
        self.assertEqual(X.dtype, np.dtype(float))

    def test_a_missing_value_is_refused_with_a_way_forward(self):
        """sklearn would raise from three frames down instead."""
        df = pd.DataFrame({"spend": [1.0, np.nan]})

        with self.assertRaisesRegex(ValueError, "Cleaning node"):
            _feature_matrix(df, ["spend"])

    def test_the_offending_column_is_named(self):
        df = pd.DataFrame({"spend": [1.0, 2.0], "visits": [1.0, np.nan]})

        with self.assertRaisesRegex(ValueError, "visits"):
            _feature_matrix(df, ["spend", "visits"])

    def test_an_infinite_value_is_refused_too(self):
        df = pd.DataFrame({"spend": [1.0, np.inf]})

        with self.assertRaisesRegex(ValueError, "non-finite"):
            _feature_matrix(df, ["spend"])


class ScaleMatrixTests(SimpleTestCase):
    def test_scaling_centres_the_features(self):
        X = np.array([[1.0], [3.0]])

        scaled, scaler = _scale_matrix(X, scale=True)

        self.assertIsInstance(scaler, StandardScaler)
        self.assertAlmostEqual(float(scaled.mean()), 0.0)

    def test_not_scaling_leaves_the_matrix_and_reports_no_scaler(self):
        X = np.array([[1.0], [3.0]])

        scaled, scaler = _scale_matrix(X, scale=False)

        self.assertIs(scaled, X)
        self.assertIsNone(scaler)


class BuildClustererTests(SimpleTestCase):
    def test_kmeans_is_built_from_the_form(self):
        model = _build_clusterer({"n_clusters": 4, "max_iter": 100}, "kmeans")

        self.assertIsInstance(model, KMeans)
        self.assertEqual(model.n_clusters, 4)
        self.assertEqual(model.max_iter, 100)

    def test_kmeans_is_seeded_so_a_rerun_gives_the_same_clusters(self):
        self.assertEqual(_build_clusterer({}, "kmeans").random_state, 42)

    def test_kmeans_needs_at_least_two_clusters(self):
        with self.assertRaisesRegex(ValueError, "at least 2 for kmeans"):
            _build_clusterer({"n_clusters": 1}, "kmeans")

    def test_dbscan_is_built_from_the_form(self):
        model = _build_clusterer({"eps": 0.7, "min_samples": 3, "metric": "manhattan"}, "dbscan")

        self.assertIsInstance(model, DBSCAN)
        self.assertEqual(model.eps, 0.7)
        self.assertEqual(model.min_samples, 3)
        self.assertEqual(model.metric, "manhattan")

    def test_dbscan_refuses_a_neighbourhood_of_zero(self):
        with self.assertRaisesRegex(ValueError, "eps must be greater than 0"):
            _build_clusterer({"eps": 0}, "dbscan")

    def test_dbscan_refuses_an_unsupported_distance(self):
        with self.assertRaisesRegex(ValueError, "cosine, euclidean, manhattan, minkowski"):
            _build_clusterer({"metric": "hamming"}, "dbscan")

    def test_dbscan_needs_at_least_one_sample_per_neighbourhood(self):
        with self.assertRaisesRegex(ValueError, "min_samples must be at least 1"):
            _build_clusterer({"min_samples": 0}, "dbscan")

    def test_agglomerative_is_built_from_the_form(self):
        model = _build_clusterer({"n_clusters": 4, "linkage": "complete"}, "agglomerative")

        self.assertIsInstance(model, AgglomerativeClustering)
        self.assertEqual(model.n_clusters, 4)
        self.assertEqual(model.linkage, "complete")

    def test_agglomerative_can_cut_the_tree_at_a_distance_instead(self):
        model = _build_clusterer(
            {"distance_threshold": 1.5, "linkage": "average"}, "agglomerative",
        )

        self.assertIsNone(model.n_clusters)
        self.assertEqual(model.distance_threshold, 1.5)

    def test_a_distance_cut_is_refused_with_ward_linkage(self):
        """sklearn does not support the combination; say so before it raises."""
        with self.assertRaisesRegex(ValueError, "not supported with ward linkage"):
            _build_clusterer({"distance_threshold": 1.5, "linkage": "ward"}, "agglomerative")

    def test_agglomerative_refuses_an_unsupported_linkage(self):
        with self.assertRaisesRegex(ValueError, "average, complete, single, ward"):
            _build_clusterer({"linkage": "centroid"}, "agglomerative")

    def test_agglomerative_needs_at_least_two_clusters(self):
        with self.assertRaisesRegex(ValueError, "at least 2 for agglomerative"):
            _build_clusterer({"n_clusters": 1}, "agglomerative")

    def test_birch_is_built_from_the_form(self):
        model = _build_clusterer({"threshold": 0.3, "branching_factor": 20}, "birch")

        self.assertIsInstance(model, Birch)
        self.assertEqual(model.threshold, 0.3)
        self.assertEqual(model.branching_factor, 20)

    def test_birch_only_passes_a_cluster_count_when_one_was_asked_for(self):
        """
        Left out of the constructor, so an unset field means sklearn's own
        default (3) rather than the node imposing one.
        """
        self.assertEqual(_build_clusterer({}, "birch").n_clusters, 3)
        self.assertEqual(_build_clusterer({"n_clusters": 4}, "birch").n_clusters, 4)

    def test_a_blank_birch_cluster_count_is_treated_as_unset(self):
        self.assertEqual(_build_clusterer({"n_clusters": "  "}, "birch").n_clusters, 3)

    def test_birch_refuses_settings_that_cannot_build_a_tree(self):
        with self.assertRaisesRegex(ValueError, "threshold must be greater than 0"):
            _build_clusterer({"threshold": 0}, "birch")
        with self.assertRaisesRegex(ValueError, "branching_factor must be at least 2"):
            _build_clusterer({"branching_factor": 1}, "birch")


class ClusterLabelNameTests(SimpleTestCase):
    def test_the_output_column_defaults_to_cluster(self):
        self.assertEqual(_cluster_label_name({}), "cluster")

    def test_a_chosen_name_is_used_and_trimmed(self):
        self.assertEqual(_cluster_label_name({"cluster_label_column": " segment "}), "segment")
        self.assertEqual(_cluster_label_name({"clusterLabelColumn": "segment"}), "segment")

    def test_a_blank_name_is_refused(self):
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            _cluster_label_name({"cluster_label_column": "   "})


class ClusterSizeTests(SimpleTestCase):
    def test_each_cluster_is_counted(self):
        self.assertEqual(_cluster_sizes(np.array([0, 0, 1])), {"0": 2, "1": 1})

    def test_outliers_are_reported_under_their_own_name(self):
        """DBSCAN marks outliers -1; "-1" would read as a cluster to the user."""
        self.assertEqual(_cluster_sizes(np.array([-1, 0, 0])), {"noise": 1, "0": 2})

    def test_the_counts_are_plain_integers_for_the_json_response(self):
        for value in _cluster_sizes(np.array([0, 1])).values():
            self.assertIsInstance(value, int)


class LabelDisplayTests(SimpleTestCase):
    def test_a_cluster_shows_its_number(self):
        self.assertEqual(_label_display(2), "2")

    def test_an_outlier_is_named_rather_than_numbered(self):
        self.assertEqual(_label_display(-1), "Noise")


class ClusterCenterTests(SimpleTestCase):
    class _Centered:
        def __init__(self, centers):
            self.cluster_centers_ = np.asarray(centers, dtype=float)

    def test_the_centers_are_reported_per_feature(self):
        out = _extract_cluster_centers(
            self._Centered([[1.0, 2.0], [3.0, 4.0]]), ["spend", "visits"], None,
        )

        self.assertEqual(out["feature_columns"], ["spend", "visits"])
        self.assertEqual(out["centers"][0]["center"], {"spend": 1.0, "visits": 2.0})
        self.assertEqual(out["centers"][1]["cluster"], 1)

    def test_the_centers_are_reported_in_the_original_units(self):
        """A center in scaled space would be meaningless to the user."""
        scaler = StandardScaler().fit(np.array([[10.0], [20.0]]))

        out = _extract_cluster_centers(self._Centered([[0.0]]), ["spend"], scaler)

        self.assertAlmostEqual(out["centers"][0]["center"]["spend"], 15.0)

    def test_an_algorithm_without_centers_reports_none(self):
        """DBSCAN and agglomerative have no centroids to report."""
        self.assertIsNone(_extract_cluster_centers(DBSCAN(), ["spend"], None))

    def test_centers_that_do_not_match_the_features_are_not_reported(self):
        self.assertIsNone(
            _extract_cluster_centers(self._Centered([[1.0, 2.0]]), ["spend"], None),
        )


class ClusterMetricTests(SimpleTestCase):
    X = np.array([[0.0], [0.1], [10.0], [10.1]])

    def test_the_run_is_summarised(self):
        metrics = _compute_cluster_metrics(
            self.X, np.array([0, 0, 1, 1]), algorithm="kmeans",
        )

        self.assertEqual(metrics["n_samples"], 4)
        self.assertEqual(metrics["n_clusters"], 2)
        self.assertEqual(metrics["n_noise"], 0)
        self.assertEqual(metrics["algorithm"], "kmeans")
        self.assertEqual(metrics["cluster_sizes"], {"0": 2, "1": 2})

    def test_a_clean_split_scores_well(self):
        metrics = _compute_cluster_metrics(
            self.X, np.array([0, 0, 1, 1]), algorithm="kmeans",
        )

        self.assertGreater(metrics["silhouette_score"], 0.9)
        self.assertIsNotNone(metrics["davies_bouldin_score"])
        self.assertIsNotNone(metrics["calinski_harabasz_score"])

    def test_outliers_are_counted_but_not_treated_as_a_cluster(self):
        metrics = _compute_cluster_metrics(
            self.X, np.array([-1, 0, 0, 1]), algorithm="dbscan",
        )

        self.assertEqual(metrics["n_noise"], 1)
        self.assertEqual(metrics["n_clusters"], 2)

    def test_a_single_cluster_cannot_be_scored_and_says_so(self):
        metrics = _compute_cluster_metrics(
            self.X, np.array([0, 0, 0, 0]), algorithm="kmeans",
        )

        self.assertIsNone(metrics["silhouette_score"])
        self.assertIn("at least 2 clusters", metrics["metrics_note"])

    def test_too_few_clustered_points_cannot_be_scored_either(self):
        metrics = _compute_cluster_metrics(
            np.array([[0.0], [1.0]]), np.array([0, 1]), algorithm="dbscan",
        )

        self.assertIsNone(metrics["silhouette_score"])
        self.assertIn("metrics_note", metrics)

    def test_the_inertia_is_reported_when_the_algorithm_has_one(self):
        metrics = _compute_cluster_metrics(
            self.X, np.array([0, 0, 1, 1]), algorithm="kmeans", inertia=1.5,
        )

        self.assertEqual(metrics["inertia"], 1.5)

    def test_no_inertia_key_when_the_algorithm_has_none(self):
        metrics = _compute_cluster_metrics(
            self.X, np.array([0, 0, 1, 1]), algorithm="dbscan",
        )

        self.assertNotIn("inertia", metrics)


class ClusterConfigTests(SimpleTestCase):
    def config(self, form_data, algorithm):
        return _cluster_config_from_form(
            form_data,
            algorithm=algorithm,
            feature_columns=["spend"],
            cluster_label_column="cluster",
            scale_features=True,
            status="complete",
        )

    def test_the_shared_fields_describe_the_run(self):
        cfg = self.config({}, "kmeans")

        self.assertEqual(cfg["algorithm"], "kmeans")
        self.assertEqual(cfg["feature_columns"], ["spend"])
        self.assertEqual(cfg["cluster_label_column"], "cluster")
        self.assertTrue(cfg["scale_features"])
        self.assertEqual(cfg["status"], "complete")
        self.assertEqual(cfg["library"], "sklearn")

    def test_kmeans_records_the_settings_that_reproduce_it(self):
        cfg = self.config({"n_clusters": 4, "random_state": 7}, "kmeans")

        self.assertEqual(cfg["n_clusters"], 4)
        self.assertEqual(cfg["random_state"], 7)
        self.assertEqual(cfg["kmeans_algorithm"], "lloyd")

    def test_dbscan_records_its_own_settings(self):
        cfg = self.config({"eps": 0.7, "min_samples": 3}, "dbscan")

        self.assertEqual(cfg["eps"], 0.7)
        self.assertEqual(cfg["min_samples"], 3)
        self.assertEqual(cfg["metric"], "euclidean")
        self.assertNotIn("n_clusters", cfg)

    def test_agglomerative_records_the_cut_it_actually_used(self):
        by_count = self.config({"n_clusters": 4}, "agglomerative")
        by_distance = self.config({"distance_threshold": 1.5}, "agglomerative")

        self.assertEqual(by_count["n_clusters"], 4)
        self.assertNotIn("distance_threshold", by_count)
        self.assertEqual(by_distance["distance_threshold"], 1.5)
        self.assertNotIn("n_clusters", by_distance)

    def test_birch_records_its_own_settings(self):
        cfg = self.config({"threshold": 0.3}, "birch")

        self.assertEqual(cfg["threshold"], 0.3)
        self.assertEqual(cfg["branching_factor"], 50)
        self.assertNotIn("n_clusters", cfg)

    def test_birch_records_a_cluster_count_only_when_one_was_asked_for(self):
        self.assertEqual(self.config({"n_clusters": 4}, "birch")["n_clusters"], 4)


class ChartThemeTests(SimpleTestCase):
    def test_an_offered_theme_is_kept(self):
        for theme in ("plotly", "seaborn", "none"):
            self.assertEqual(_resolve_chart_theme({"theme": theme}), theme)

    def test_the_aliases_are_read(self):
        self.assertEqual(_resolve_chart_theme({"plotlyTheme": "plotly"}), "plotly")

    def test_an_unknown_theme_falls_back(self):
        self.assertEqual(_resolve_chart_theme({"theme": "midnight"}), "plotly_dark")
        self.assertEqual(_resolve_chart_theme(None), "plotly_dark")
