"""
The Similarity Search test-data fixtures shipped with the frontend.

ruzivoflow-web/src/test-data/text-ai/similarity_search holds help_centre_articles.json and a set
of .form.json files, and those files publish numbers: 0.831645 for the best
match, a corpus mean of 0.3247 for the query that works and 0.5737 for the one
that does not, a similarity floor of 0.533 between any two rows.

Those numbers are the argument the fixtures make — that the gap between the top
score and the mean is what tells a search that found something from one that
did not. Published prose can drift away from the code silently. Published
numbers cannot, once they are measured here.

Fixture 09 is the one worth protecting most: it documents a query the node gets
wrong, with the wrong answer named. If the embedding path changed enough to fix
it, that fixture would be quietly lying about the node's limits, and this file
is what notices.

Everything runs against the real spaCy pipeline, so the tests skip rather than
fail on a machine without it. Nothing here needs a network or an API key.
"""
import json
from pathlib import Path
from unittest import skipUnless

import numpy as np
import pandas as pd
from django.test import SimpleTestCase

import node_editor
from node_editor.utils.text_ai.similarity_search import (
    METRICS,
    SimilaritySearchError,
    apply_similarity_search,
    assert_vectors_are_comparable,
    embed_texts,
)
from node_editor.utils.text_ai.text_embedding import (
    DEFAULT_SPACY_MODEL,
    apply_text_embedding,
    l2_normalize,
)

_API_ROOT = Path(node_editor.__file__).resolve().parent.parent
FIXTURE_DIR = (
    _API_ROOT.parent / "ruzivoflow-web" / "src" / "test-data" / "text-ai"
    / "similarity_search"
)

SOURCE_FILE = "help_centre_articles.json"
PIPELINE_FILE = "similarity_search_test_00_full_pipeline.json"

HEADLINE_QUERY = "How can I reset my password?"


def _model_installed() -> bool:
    try:
        import spacy.util

        return DEFAULT_SPACY_MODEL in spacy.util.get_installed_models()
    except Exception:  # pragma: no cover - spacy absent entirely
        return False


needs_model = skipUnless(
    _model_installed(), f"{DEFAULT_SPACY_MODEL} is not installed on this machine",
)


class SimilarityFixtureTestCase(SimpleTestCase):
    def setUp(self):
        if not FIXTURE_DIR.exists():
            self.skipTest(
                "ruzivoflow-web checkout not present alongside ruzivoflow-api; "
                "skipping test-data fixture check."
            )

    def source_frame(self):
        with open(FIXTURE_DIR / SOURCE_FILE, encoding="utf-8") as f:
            return pd.DataFrame(json.load(f))

    def fixture(self, name):
        with open(FIXTURE_DIR / name, encoding="utf-8") as f:
            return json.load(f)

    def form_data(self, name):
        """The fixture's settings, minus the keys that document it.

        ``upstream_text_embedding`` describes the node in front of this one, so
        it is fixture metadata rather than a field on this form.
        """
        config = self.fixture(name)
        return {
            key: value for key, value in config.items()
            if key not in (
                "description", "expected", "node_item_id", "upstream_text_embedding",
            )
        }

    def run_fixture(self, name, frame=None):
        frame = self.source_frame() if frame is None else frame
        return apply_similarity_search(frame, self.form_data(name))

    def assertStats(self, name, out=None, stats=None):
        """Every key published under expected.search_stats, measured."""
        if stats is None:
            out, stats = self.run_fixture(name)
        expected = self.fixture(name)["expected"]
        for key, value in (expected.get("search_stats") or {}).items():
            if isinstance(value, float):
                self.assertAlmostEqual(
                    stats[key], value, places=6, msg=f"{name}: search_stats.{key}",
                )
            else:
                self.assertEqual(stats[key], value, f"{name}: search_stats.{key}")
        return out, stats

    def assertPublishedRows(self, name, key, out, stats):
        """Every row published under expected[key], in the published order."""
        column = stats["output_column"]
        published = self.fixture(name)["expected"][key]

        self.assertGreaterEqual(len(out), len(published), f"{name}: {key} row count")
        for position, row in enumerate(published):
            got = out.iloc[position]
            if "rank" in row:
                self.assertEqual(int(got["rank"]), row["rank"], f"{name}: {key} rank")
            self.assertEqual(
                int(got["article_id"]), row["article_id"],
                f"{name}: {key} article at position {position}",
            )
            if "topic" in row:
                self.assertEqual(got["topic"], row["topic"], f"{name}: {key} topic")
            self.assertAlmostEqual(
                float(got[column]), row["similarity"], places=6,
                msg=f"{name}: {key} score for article {row['article_id']}",
            )

    def assertPrecisionAt3(self, name, out, topic):
        published = self.fixture(name)["expected"]["precision_at_3"]
        hits, of = (int(part) for part in published.split("/"))

        self.assertEqual(of, 3, f"{name}: precision is published out of 3")
        self.assertEqual(
            sum(1 for value in out["topic"].head(3) if value == topic), hits,
            f"{name}: precision@3 for {topic}",
        )

    def assertRefused(self, name, frame=None):
        with self.assertRaises(SimilaritySearchError) as caught:
            self.run_fixture(name, frame)
        self.assertEqual(str(caught.exception), self.fixture(name)["expected"]["error"])

    def mean_score(self, query):
        out, stats = apply_similarity_search(
            self.source_frame(), {"query": query, "top_k": 0},
        )
        return float(out[stats["output_column"]].mean())


class SourceDataTests(SimilarityFixtureTestCase):
    def test_the_source_file_is_present_and_shaped_as_documented(self):
        df = self.source_frame()

        self.assertEqual(len(df), 18)
        self.assertEqual(list(df.columns), ["article_id", "topic", "text"])

    def test_the_text_column_is_the_documented_size(self):
        self.assertEqual(int(self.source_frame()["text"].str.len().sum()), 1019)

    def test_the_article_ids_are_the_ones_the_fixtures_cite(self):
        self.assertEqual(list(self.source_frame()["article_id"]), list(range(1, 19)))

    def test_the_topics_are_distributed_as_documented(self):
        counts = self.source_frame()["topic"].value_counts().to_dict()

        self.assertEqual(
            counts,
            {
                "password": 4, "account": 3, "billing": 3,
                "delivery": 3, "refunds": 3, "privacy": 2,
            },
        )

    def test_the_discrimination_pair_is_still_a_pair(self):
        """Articles 3 and 5 are the same sentence with a different subject.
        Rewording either one removes the only test in the corpus that a search
        is matching meaning rather than sentence shape."""
        df = self.source_frame().set_index("article_id")

        self.assertTrue(df.loc[3, "text"].startswith("Change your password"))
        self.assertTrue(df.loc[5, "text"].startswith("Change your username"))

    def test_the_keyword_answer_and_the_meaning_answer_are_different_rows(self):
        """The claim fixture 01 rests on. Article 1 is what a keyword search
        would return — it contains "reset" and "password" verbatim. Article 2
        shares only "password" and is the better answer, so the two rows have
        to keep being different rows for the fixture to prove anything."""
        df = self.source_frame().set_index("article_id")
        query_words = set(HEADLINE_QUERY.lower().strip("?").split())

        def content_overlap(article_id):
            words = set(df.loc[article_id, "text"].lower().split())
            return (query_words & words) - {"your", "my", "the", "a", "and", "from", "i"}

        self.assertEqual(content_overlap(1), {"reset", "password"})
        self.assertEqual(content_overlap(2), {"password"})
        self.assertEqual(content_overlap(3), {"password"})


@needs_model
class CorpusGeometryTests(SimilarityFixtureTestCase):
    """The three numbers the pipeline file uses to explain why scores read
    higher than they feel. They are properties of the corpus and the model
    together, so either one changing should show up here."""

    def setUp(self):
        super().setUp()
        df = self.source_frame()
        matrix, _ = embed_texts(list(df["text"]), {})
        normalized = l2_normalize(matrix)
        self.similarity = normalized @ normalized.T
        self.topics = list(df["topic"])

    def test_the_similarity_floor_is_the_published_one(self):
        off_diagonal = self.similarity[~np.eye(len(self.topics), dtype=bool)]

        self.assertAlmostEqual(float(off_diagonal.mean()), 0.533, places=3)

    def test_the_topic_margin_is_the_published_one(self):
        same, different = [], []
        for i in range(len(self.topics)):
            for j in range(len(self.topics)):
                if i == j:
                    continue
                bucket = same if self.topics[i] == self.topics[j] else different
                bucket.append(self.similarity[i, j])

        self.assertAlmostEqual(float(np.mean(same)), 0.642, places=3)
        self.assertAlmostEqual(float(np.mean(different)), 0.517, places=3)


@needs_model
class RankingFixtureTests(SimilarityFixtureTestCase):
    def test_01_the_defaults_return_the_password_articles(self):
        out, stats = self.assertStats("similarity_search_test_01_cosine_defaults.form.json")

        self.assertPublishedRows(
            "similarity_search_test_01_cosine_defaults.form.json", "top_five", out, stats,
        )
        self.assertPrecisionAt3(
            "similarity_search_test_01_cosine_defaults.form.json", out, "password",
        )
        for column in ("rank", "similarity"):
            self.assertIn(column, out.columns)

    def test_01_the_gap_the_fixture_calls_a_cliff_is_really_there(self):
        out, _ = self.run_fixture("similarity_search_test_01_cosine_defaults.form.json")
        scores = list(out["similarity"])

        self.assertGreater(scores[2] - scores[3], 0.35)

    def test_02_euclidean_returns_the_same_three_on_a_different_scale(self):
        name = "similarity_search_test_02_euclidean.form.json"
        out, stats = self.assertStats(name)

        self.assertPublishedRows(name, "top_four", out, stats)

    def test_02_the_published_divergence_from_cosine_is_exact(self):
        """The fixture names where the two metrics stop agreeing and what each
        returns after that. Both halves are measured."""
        name = "similarity_search_test_02_euclidean.form.json"
        cosine, _ = apply_similarity_search(
            self.source_frame(), {"query": HEADLINE_QUERY, "top_k": 10},
        )
        euclidean, _ = self.run_fixture(name)
        agree_through = self.fixture(name)["expected"]["same_order_as_cosine_through_rank"]

        self.assertEqual(
            list(cosine["article_id"])[:agree_through],
            list(euclidean["article_id"])[:agree_through],
        )
        self.assertEqual(list(cosine["article_id"])[6:10], [15, 17, 12, 8])
        self.assertEqual(list(euclidean["article_id"])[6:10], [17, 12, 15, 13])

    def test_03_dot_product_returns_the_same_three_unbounded(self):
        name = "similarity_search_test_03_dot_product.form.json"
        out, stats = self.assertStats(name)

        self.assertPublishedRows(name, "top_four", out, stats)

    def test_03_the_near_tie_the_fixture_describes_is_real(self):
        """Cosine separates ranks 2 and 3 by 0.083; dot product by 0.362 out of
        20, which is the length leak the fixture warns about."""
        dot, _ = self.run_fixture("similarity_search_test_03_dot_product.form.json")
        cosine, _ = apply_similarity_search(
            self.source_frame(), {"query": HEADLINE_QUERY, "top_k": 10},
        )

        self.assertAlmostEqual(
            float(cosine["similarity"].iloc[1] - cosine["similarity"].iloc[2]),
            0.083, places=3,
        )
        self.assertAlmostEqual(
            float(dot["similarity"].iloc[1] - dot["similarity"].iloc[2]),
            0.362, places=3,
        )

    def test_04_zero_returns_the_whole_corpus_ranked(self):
        name = "similarity_search_test_04_everything_ranked.form.json"
        out, stats = self.assertStats(name)

        self.assertEqual(len(out), 18)
        self.assertEqual(list(out["rank"]), list(range(1, 19)))
        self.assertAlmostEqual(
            float(out["similarity"].mean()),
            self.fixture(name)["expected"]["mean_similarity_over_all_18"],
            places=4,
        )

    def test_05_the_cut_off_returns_the_topic_and_nothing_else(self):
        name = "similarity_search_test_05_minimum_score.form.json"
        out, stats = self.assertStats(name)

        self.assertEqual(
            list(out["article_id"]), self.fixture(name)["expected"]["article_ids_returned"],
        )
        self.assertEqual(set(out["topic"]), {"password"})

    def test_05_any_threshold_inside_the_cliff_gives_the_same_three(self):
        """The fixture claims 0.35 to 0.70 all behave alike, which is what
        makes 0.6 a choice rather than a fit."""
        for threshold in (0.36, 0.5, 0.6, 0.70):
            out, _ = apply_similarity_search(
                self.source_frame(),
                {"query": HEADLINE_QUERY, "top_k": 0, "min_similarity": threshold},
            )
            self.assertEqual(list(out["article_id"]), [2, 1, 3], f"at {threshold}")

    def test_06_the_same_cut_off_lets_a_wrong_row_through(self):
        name = "similarity_search_test_06_second_query.form.json"
        out, stats = self.assertStats(name)

        self.assertPublishedRows(name, "returned", out, stats)
        self.assertPrecisionAt3(name, out, "refunds")
        self.assertEqual(out["topic"].iloc[2], "delivery")

    def test_06_the_two_queries_sit_at_the_published_distances_from_the_corpus(self):
        """The explanation for why one threshold cannot serve both queries."""
        self.assertAlmostEqual(self.mean_score("How do I get my money back?"), 0.5244, places=4)
        self.assertAlmostEqual(self.mean_score(HEADLINE_QUERY), 0.3247, places=4)

    def test_08_the_output_column_is_renamed_and_the_rank_dropped(self):
        name = "similarity_search_test_08_renamed_output.form.json"
        out, stats = self.assertStats(name)

        self.assertEqual(list(out.columns), self.fixture(name)["expected"]["columns"])
        self.assertNotIn("rank", out.columns)

    def test_08_dropping_the_rank_does_not_change_the_order(self):
        ranked, _ = apply_similarity_search(
            self.source_frame(), {"query": HEADLINE_QUERY, "top_k": 3},
        )
        unranked, _ = self.run_fixture("similarity_search_test_08_renamed_output.form.json")

        self.assertEqual(list(ranked["article_id"]), list(unranked["article_id"]))


@needs_model
class ReusedVectorFixtureTests(SimilarityFixtureTestCase):
    """Fixture 07 and the two refusals that guard it."""

    def embedded(self, **overrides):
        upstream = dict(
            self.fixture("similarity_search_test_07_reuse_vectors.form.json")[
                "upstream_text_embedding"
            ],
            **overrides,
        )
        frame, _ = apply_text_embedding(self.source_frame(), upstream)
        return frame

    def test_07_reusing_stored_vectors_is_the_same_search(self):
        name = "similarity_search_test_07_reuse_vectors.form.json"
        out, stats = self.run_fixture(name, self.embedded())
        self.assertStats(name, out, stats)

        self.assertPublishedRows(name, "top_four", out, stats)

    def test_07_the_published_agreement_with_fixture_01_is_exact(self):
        """Not just the top four the fixture prints — all 18 rows, against the
        run that embedded its own text. The fixture publishes how far apart
        they are and why, so both halves are measured: the ranking is the same
        and the scores differ only where the stored vectors were rounded."""
        published = self.fixture(
            "similarity_search_test_07_reuse_vectors.form.json",
        )["expected"]["agreement_with_fixture_01"]
        reused, _ = apply_similarity_search(
            self.embedded(),
            {"query": HEADLINE_QUERY, "vector_column": "embedding", "top_k": 0},
        )
        fresh, _ = apply_similarity_search(
            self.source_frame(), {"query": HEADLINE_QUERY, "top_k": 0},
        )
        deviation = (
            reused.set_index("article_id")["similarity"]
            - fresh.set_index("article_id")["similarity"]
        ).abs()
        differing, of = (
            int(part) for part in published["rows_differing_at_all"].split(" of ")
        )

        self.assertEqual(
            list(reused["article_id"]) == list(fresh["article_id"]),
            published["same_order"],
        )
        self.assertEqual(len(deviation), of)
        self.assertEqual(int((deviation > 0).sum()), differing)
        self.assertLessEqual(float(deviation.max()), published["largest_difference"] * 1.01)

    def test_11_narrowed_vectors_are_refused_in_the_published_words(self):
        name = "similarity_search_test_11_reduced_vectors.form.json"
        narrowed = self.embedded(dimensions=64)

        self.assertRefused(name, narrowed)

    def test_12_tfidf_vectors_are_refused_in_the_published_words(self):
        """This one is raised by the node from the upstream node's own report
        rather than by the pure function, so it is checked at its source."""
        published = self.fixture(
            "similarity_search_test_12_tfidf_vectors.form.json",
        )["expected"]["error"]

        with self.assertRaises(SimilaritySearchError) as caught:
            assert_vectors_are_comparable("tfidf")
        self.assertEqual(str(caught.exception), published)


@needs_model
class TheDocumentedLimitTests(SimilarityFixtureTestCase):
    """Fixture 09 publishes a wrong answer, the right answer it beat, and the
    two numbers that explain it. All of that is measured — a fixture that
    documents a limitation has to keep being true about the limitation."""

    NAME = "similarity_search_test_09_the_limit.form.json"

    def test_the_wrong_ranking_is_still_the_published_wrong_ranking(self):
        out, stats = self.assertStats(self.NAME)

        self.assertPublishedRows(self.NAME, "returned", out, stats)
        self.assertEqual(out["topic"].iloc[0], "delivery")

    def test_the_right_answer_is_still_beaten_by_what_the_fixture_says(self):
        published = self.fixture(self.NAME)["expected"][
            "the_right_answer_did_not_make_the_list"
        ]
        out, _ = apply_similarity_search(
            self.source_frame(),
            {"query": "I want to delete my account", "top_k": 0},
        )
        row = out[out["article_id"] == published["article_id"]].iloc[0]

        self.assertAlmostEqual(float(row["similarity"]), published["similarity"], places=6)
        self.assertEqual(int(row["rank"]), published["rank"])
        self.assertEqual(
            row["text"], self.source_frame().set_index("article_id").loc[7, "text"],
        )

    def test_the_narrow_margin_that_explains_the_miss_is_the_published_one(self):
        published = self.fixture(self.NAME)["expected"]["mean_similarity_over_all_18"]

        self.assertAlmostEqual(
            self.mean_score("I want to delete my account"), published, places=4,
        )

    def test_the_fix_the_fixture_offers_actually_works(self):
        """A query sharing the article's own words puts it first, at the
        highest score anywhere in these fixtures."""
        out, _ = apply_similarity_search(
            self.source_frame(), {"query": "close my account permanently", "top_k": 3},
        )

        self.assertEqual(int(out["article_id"].iloc[0]), 7)
        self.assertAlmostEqual(float(out["similarity"].iloc[0]), 0.888572, places=6)

    def test_no_threshold_can_separate_the_right_answer_from_the_wrong_one(self):
        """The fixture tells the reader not to reach for a minimum score here.
        That is only honest if the wrong row really is above the right one."""
        out, _ = apply_similarity_search(
            self.source_frame(),
            {"query": "I want to delete my account", "top_k": 0},
        )
        scores = out.set_index("article_id")["similarity"]

        self.assertGreater(float(scores.loc[11]), float(scores.loc[7]))


@needs_model
class RefusalFixtureTests(SimilarityFixtureTestCase):
    def test_10_an_unknown_metric_is_refused_in_the_published_words(self):
        self.assertRefused("similarity_search_test_10_unknown_metric.form.json")

    def test_13_a_blank_query_is_refused_in_the_published_words(self):
        self.assertRefused("similarity_search_test_13_no_query.form.json")


class FormFixtureTests(SimilarityFixtureTestCase):
    def test_every_form_fixture_is_valid_and_names_real_settings(self):
        forms = sorted(FIXTURE_DIR.glob("similarity_search_test_*.form.json"))
        self.assertTrue(forms, "no Similarity Search form fixtures found")

        for path in forms:
            config = self.fixture(path.name)
            self.assertIn("description", config, path.name)
            self.assertIn("node_item_id", config, path.name)
            self.assertIn("expected", config, path.name)
            self.assertIn("query", config, path.name)
            # The one deliberate exception is the fixture whose point is a
            # metric the node does not have.
            if "unknown_metric" not in path.name and "metric" in config:
                self.assertIn(config["metric"], METRICS, path.name)

    def test_every_fixture_either_publishes_stats_or_an_error(self):
        for path in sorted(FIXTURE_DIR.glob("similarity_search_test_*.form.json")):
            expected = self.fixture(path.name)["expected"]
            self.assertTrue(
                ("search_stats" in expected) != ("error" in expected),
                f"{path.name}: publishes both a result and an error, or neither",
            )

    def test_the_full_pipeline_file_lists_every_form_fixture(self):
        listed = set(self.fixture(PIPELINE_FILE)["form_files"].values())
        on_disk = {
            path.name for path in
            FIXTURE_DIR.glob("similarity_search_test_*.form.json")
        }

        self.assertEqual(listed, on_disk)

    def test_the_full_pipeline_file_points_at_the_real_source(self):
        pipeline = self.fixture(PIPELINE_FILE)

        self.assertEqual(pipeline["source_file"], SOURCE_FILE)
        self.assertTrue((FIXTURE_DIR / pipeline["source_file"]).exists())

    def test_the_fixtures_that_need_an_upstream_embedding_node_say_so(self):
        """A vector_column fixture is unrunnable on its own — the reader has to
        know to put a Text Embedding node in front of it."""
        for path in FIXTURE_DIR.glob("similarity_search_test_*.form.json"):
            config = self.fixture(path.name)
            if config.get("vector_column"):
                self.assertIn("upstream_text_embedding", config, path.name)
