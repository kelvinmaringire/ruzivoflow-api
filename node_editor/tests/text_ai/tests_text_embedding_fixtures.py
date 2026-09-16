"""
The Text Embedding test-data fixtures shipped with the frontend.

ruzivoflow-web/src/test-data/text-ai/text_embedding holds semantic_pairs.json and a set of
.form.json files. Since the node moved off a hosted model, every one of them is
deterministic — nothing can be updated on somebody else's server — so every
number they publish is measured here rather than described.

The headline number is an uncomfortable one and that is precisely why it is
pinned: on eight four-word paraphrases the semantic provider finds 1 twin and
the lexical one finds 2. The panel, the docs and the fixtures all say so. If a
change to pooling, reduction or the model default moves those counts, this
suite fails and the copy has to be rewritten with it — which is the point.

The spaCy fixtures are gated on en_core_web_md being installed. Their numbers
are exact, not approximate; they are just not checkable on a machine without
the pipeline, so those tests skip rather than fail — the same guard as the
missing-frontend-checkout one below.

Nothing in this file needs a network or an API key.
"""
import json
from pathlib import Path
from unittest import skipUnless

import numpy as np
import pandas as pd
from django.test import SimpleTestCase

import node_editor
from node_editor.utils.text_ai.text_embedding import (
    POOLINGS,
    PROVIDERS,
    TextEmbeddingError,
    _MODEL_CACHE,
    apply_text_embedding,
    embed_with_tfidf,
    l2_normalize,
    resolve_spacy_model,
)

_API_ROOT = Path(node_editor.__file__).resolve().parent.parent
FIXTURE_DIR = (
    _API_ROOT.parent / "ruzivoflow-web" / "src" / "test-data" / "text-ai"
    / "text_embedding"
)

SOURCE_FILE = "semantic_pairs.json"
REAL_MODEL = "en_core_web_md"


def _real_model_installed() -> bool:
    try:
        import spacy.util

        return REAL_MODEL in spacy.util.get_installed_models()
    except Exception:  # pragma: no cover - spacy absent entirely
        return False


needs_real_model = skipUnless(
    _real_model_installed(), f"{REAL_MODEL} is not installed on this machine",
)


class TextEmbeddingFixtureTestCase(SimpleTestCase):
    def setUp(self):
        if not FIXTURE_DIR.exists():
            self.skipTest(
                "ruzivoflow-web checkout not present alongside ruzivoflow-api; "
                "skipping test-data fixture check."
            )
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def source_frame(self):
        with open(FIXTURE_DIR / SOURCE_FILE, encoding="utf-8") as f:
            return pd.DataFrame(json.load(f))

    def fixture(self, name):
        with open(FIXTURE_DIR / name, encoding="utf-8") as f:
            return json.load(f)

    def form_data(self, name):
        config = self.fixture(name)
        return {
            key: value for key, value in config.items()
            if key not in ("description", "expected", "node_item_id")
        }

    def twins_found(self, matrix, df):
        """How many rows have their declared twin as nearest neighbour."""
        normalized = l2_normalize(matrix)
        similarity = normalized @ normalized.T
        np.fill_diagonal(similarity, -np.inf)
        hits = 0
        for position in range(len(df)):
            nearest = int(np.argmax(similarity[position]))
            if int(df["row_id"].iloc[nearest]) == int(df["twin_id"].iloc[position]):
                hits += 1
        return hits

    def matrix_for(self, name):
        """The raw vectors a fixture's settings produce, before they are written
        onto the frame."""
        out, _ = apply_text_embedding(self.source_frame(), self.form_data(name))
        return np.array([json.loads(value) for value in out["embedding"]])


class SourceDataTests(TextEmbeddingFixtureTestCase):
    def test_the_source_file_is_present_and_shaped_as_documented(self):
        df = self.source_frame()

        self.assertEqual(len(df), 8)
        self.assertEqual(list(df.columns), ["row_id", "topic", "twin_id", "text"])

    def test_the_text_column_is_the_documented_size(self):
        self.assertEqual(int(self.source_frame()["text"].str.len().sum()), 245)

    def test_every_row_names_a_twin_that_names_it_back(self):
        """The twin relation has to be symmetric or 'did it work' is unanswerable."""
        df = self.source_frame()
        twins = dict(zip(df["row_id"], df["twin_id"]))

        for row_id, twin_id in twins.items():
            self.assertEqual(twins[twin_id], row_id, f"row {row_id} <-> {twin_id}")

    def test_the_pairs_share_no_content_words(self):
        """What makes this a fair test of meaning rather than a rigged one. Only
        function words are allowed to overlap."""
        function_words = {
            "i", "this", "is", "the", "does", "not", "at", "all", "up", "after",
            "a", "of", "within", "on", "in", "to", "and",
        }
        df = self.source_frame()
        texts = dict(zip(df["row_id"], df["text"]))

        for row_id, twin_id in zip(df["row_id"], df["twin_id"]):
            if row_id > twin_id:
                continue
            left = {w.lower().strip(".,") for w in texts[row_id].split()} - function_words
            right = {w.lower().strip(".,") for w in texts[twin_id].split()} - function_words
            self.assertEqual(
                left & right, set(),
                f"rows {row_id} and {twin_id} share content words, "
                f"which would let a lexical model pass by accident",
            )

    def test_there_are_four_topics_of_two_rows_each(self):
        counts = self.source_frame()["topic"].value_counts()

        self.assertEqual(len(counts), 4)
        self.assertTrue((counts == 2).all())

    def test_the_rows_really_are_as_short_as_the_notes_claim(self):
        """The fixture set's whole conclusion is 'this is too short for averaged
        word vectors'. If the data grew, that conclusion would stop following
        from it."""
        words = self.source_frame()["text"].str.split().str.len()

        self.assertLessEqual(int(words.max()), 9)


class FormFixtureTests(TextEmbeddingFixtureTestCase):
    def test_every_form_fixture_is_valid_and_names_real_settings(self):
        forms = sorted(FIXTURE_DIR.glob("text_embedding_test_*.form.json"))
        self.assertTrue(forms, "no Text Embedding form fixtures found")

        for path in forms:
            config = self.fixture(path.name)
            self.assertIn("description", config, path.name)
            self.assertIn("node_item_id", config, path.name)
            self.assertIn("provider", config, path.name)
            self.assertIn("expected", config, path.name)
            # The one deliberate exception is the fixture whose point is a
            # provider the node does not have.
            if "unknown_provider" not in path.name:
                self.assertIn(config["provider"], PROVIDERS, path.name)
            if config.get("pooling"):
                self.assertIn(config["pooling"], POOLINGS, path.name)
            # The model-not-installed fixture names one on purpose that no
            # server has; it still has to be a well-formed model NAME, or it
            # would fail at the wrong check and never reach the message it
            # exists to document.
            if config.get("spacy_model"):
                resolve_spacy_model(config)

    def test_the_full_pipeline_file_lists_every_form_fixture(self):
        pipeline = self.fixture("text_embedding_test_00_full_pipeline.json")
        listed = set(pipeline["form_files"].values())
        on_disk = {p.name for p in FIXTURE_DIR.glob("text_embedding_test_*.form.json")}

        self.assertEqual(listed, on_disk)

    def test_the_full_pipeline_file_points_at_the_real_source(self):
        pipeline = self.fixture("text_embedding_test_00_full_pipeline.json")

        self.assertEqual(pipeline["source_file"], SOURCE_FILE)
        self.assertTrue((FIXTURE_DIR / pipeline["source_file"]).exists())

    def test_every_fixture_declares_whether_it_is_checked_automatically(self):
        """A reader has to be able to tell a measured number from a described
        expectation without running anything."""
        for path in FIXTURE_DIR.glob("text_embedding_test_*.form.json"):
            expected = self.fixture(path.name)["expected"]
            self.assertIn("verified_automatically", expected, path.name)

    def test_every_fixture_is_checked_automatically(self):
        """There is no hosted model left in this node, so there is no longer any
        excuse for a fixture that only describes what should happen."""
        for path in FIXTURE_DIR.glob("text_embedding_test_*.form.json"):
            expected = self.fixture(path.name)["expected"]
            self.assertTrue(expected["verified_automatically"], path.name)

    def test_a_fixture_needing_a_model_says_which_one(self):
        """That declaration is what lets this suite skip precisely, instead of
        skipping everything whenever spaCy is missing."""
        for path in FIXTURE_DIR.glob("text_embedding_test_*.form.json"):
            config = self.fixture(path.name)
            if config.get("provider") != "spacy" or not config.get("execute_embedding"):
                continue
            if "not_installed" in path.name:
                continue
            self.assertIn("requires_spacy_model", config["expected"], path.name)

    def test_both_providers_have_a_fixture(self):
        providers = {
            self.fixture(p.name).get("provider")
            for p in FIXTURE_DIR.glob("text_embedding_test_*.form.json")
        }

        self.assertTrue(set(PROVIDERS).issubset(providers), f"covered: {providers}")

    def test_both_pooling_settings_have_a_fixture(self):
        """The pair is the demonstration that pooling matters; one without the
        other demonstrates nothing."""
        poolings = {
            self.fixture(p.name).get("pooling")
            for p in FIXTURE_DIR.glob("text_embedding_test_*.form.json")
        }

        self.assertTrue(set(POOLINGS).issubset(poolings), f"covered: {poolings}")


class LocalProviderFixtureTests(TextEmbeddingFixtureTestCase):
    """The lexical half. No model needed, so this always runs."""

    NAME = "text_embedding_test_04_local_tfidf.form.json"

    def test_the_stats_match_what_the_fixture_publishes(self):
        expected = self.fixture(self.NAME)["expected"]

        _, stats = apply_text_embedding(self.source_frame(), self.form_data(self.NAME))

        for key, value in expected["embedding_stats"].items():
            self.assertEqual(stats[key], value, f"embedding_stats.{key}")

    def test_the_top_similar_pairs_match(self):
        expected = self.fixture(self.NAME)["expected"]["top_similar_pairs"]

        _, stats = apply_text_embedding(self.source_frame(), self.form_data(self.NAME))

        for index, published in enumerate(expected):
            actual = stats["similar_pairs"][index]
            self.assertEqual(actual["row_a"], published["row_a"], f"pair {index} row_a")
            self.assertEqual(actual["row_b"], published["row_b"], f"pair {index} row_b")
            self.assertAlmostEqual(
                actual["similarity"], published["similarity"], places=3,
                msg=f"pair {index} similarity",
            )

    def test_the_lexical_provider_really_does_miss_most_of_the_twins(self):
        """The measurement behind the panel's warning. If this ever passes 8/8,
        either the provider changed or the fixture data stopped being a fair
        test — and the docs would be wrong either way."""
        fixture = self.fixture(self.NAME)["expected"]
        df = self.source_frame()

        matrix = embed_with_tfidf(list(df["text"]), fixture["embedding_stats"]["dimensions"])

        self.assertEqual(self.twins_found(matrix, df), fixture["twins_found"])
        self.assertEqual(len(df), fixture["twins_total"])

    def test_the_second_pair_really_is_the_accidental_match_the_note_describes(self):
        """The note calls out 'smartphone is great' pairing with 'Photo quality
        is outstanding' on the strength of the word "is". Worth pinning: it is
        the most persuasive line in the fixture."""
        df = self.source_frame()

        _, stats = apply_text_embedding(df, self.form_data(self.NAME))

        pair = stats["similar_pairs"][1]
        self.assertIn("smartphone", pair["text_a"])
        self.assertIn("Photo quality", pair["text_b"])
        self.assertNotEqual(
            int(df["twin_id"].iloc[pair["row_a"]]), int(df["row_id"].iloc[pair["row_b"]]),
            "these two are not twins — that is the point of the example",
        )


@needs_real_model
class SemanticProviderFixtureTests(TextEmbeddingFixtureTestCase):
    """The spaCy half, against the real pipeline."""

    NAME = "text_embedding_test_01_spacy_similarity.form.json"
    EVERY_WORD = "text_embedding_test_02_spacy_every_word.form.json"

    def test_the_stats_match_what_the_fixture_publishes(self):
        expected = self.fixture(self.NAME)["expected"]

        _, stats = apply_text_embedding(self.source_frame(), self.form_data(self.NAME))

        for key, value in expected["embedding_stats"].items():
            self.assertEqual(stats[key], value, f"embedding_stats.{key}")

    def test_the_top_similar_pairs_match(self):
        expected = self.fixture(self.NAME)["expected"]["top_similar_pairs"]

        _, stats = apply_text_embedding(self.source_frame(), self.form_data(self.NAME))

        for index, published in enumerate(expected):
            actual = stats["similar_pairs"][index]
            self.assertEqual(actual["row_a"], published["row_a"], f"pair {index} row_a")
            self.assertEqual(actual["row_b"], published["row_b"], f"pair {index} row_b")
            self.assertAlmostEqual(
                actual["similarity"], published["similarity"], places=3,
                msg=f"pair {index} similarity",
            )

    def test_the_semantic_provider_finds_as_few_twins_as_the_fixture_admits(self):
        """The uncomfortable number, pinned. Averaged word vectors are not a
        sentence model, and on four-word rows this is what that costs. The
        panel and the docs both quote it; if it moves, they are wrong."""
        fixture = self.fixture(self.NAME)["expected"]
        df = self.source_frame()

        found = self.twins_found(self.matrix_for(self.NAME), df)

        self.assertEqual(found, fixture["twins_found"])
        self.assertEqual(len(df), fixture["twins_total"])

    def test_the_lexical_provider_really_does_beat_it_on_text_this_short(self):
        """Stated on the panel, in the docs and in both fixtures' notes. It is
        the single most surprising claim the node makes, so it is measured
        rather than asserted."""
        df = self.source_frame()
        lexical = self.fixture("text_embedding_test_04_local_tfidf.form.json")

        semantic_twins = self.twins_found(self.matrix_for(self.NAME), df)

        self.assertLess(semantic_twins, lexical["expected"]["twins_found"])

    def test_averaging_every_word_is_measurably_worse_than_content_words(self):
        """Why 'content' is the default. Function words are most of a four-word
        row and they are the same in every row, so averaging them in pulls
        everything toward one point."""
        df = self.source_frame()
        expected = self.fixture(self.EVERY_WORD)["expected"]

        every_word = self.twins_found(self.matrix_for(self.EVERY_WORD), df)
        content = self.twins_found(self.matrix_for(self.NAME), df)

        self.assertEqual(every_word, expected["twins_found"])
        self.assertLess(every_word, content)

    def test_the_every_word_fixture_pairs_two_unrelated_rows_confidently(self):
        """The note's evidence: 0.90 between 'I love this phone' and 'Charge
        does not last long at all'. A high score for two rows with nothing in
        common is more persuasive than a low twin count."""
        expected = self.fixture(self.EVERY_WORD)["expected"]

        _, stats = apply_text_embedding(
            self.source_frame(), self.form_data(self.EVERY_WORD),
        )

        top = stats["similar_pairs"][0]
        self.assertGreater(top["similarity"], 0.85)
        self.assertEqual(top["row_a"], expected["top_similar_pairs"][0]["row_a"])
        self.assertEqual(top["row_b"], expected["top_similar_pairs"][0]["row_b"])


class GuardFixtureTests(TextEmbeddingFixtureTestCase):
    def test_the_save_only_fixture_really_does_leave_the_flag_off(self):
        config = self.fixture("text_embedding_test_05_save_settings_only.form.json")

        self.assertFalse(config["execute_embedding"])
        self.assertTrue(config["expected"]["preserve_previous_output"])

    def test_every_running_fixture_sets_the_execute_flag(self):
        """Otherwise it would document a run that never happens."""
        for path in FIXTURE_DIR.glob("text_embedding_test_*.form.json"):
            config = self.fixture(path.name)
            if "save_settings_only" in path.name:
                continue
            self.assertTrue(
                config.get("execute_embedding"),
                f"{path.name} would produce nothing without execute_embedding",
            )

    def test_the_unknown_provider_message_reads_the_way_fixture_06_quotes_it(self):
        name = "text_embedding_test_06_unknown_provider.form.json"
        config = self.fixture(name)

        with self.assertRaises(TextEmbeddingError) as ctx:
            apply_text_embedding(self.source_frame(), self.form_data(name))

        self.assertEqual(str(ctx.exception), config["expected"]["error"])

    def test_the_column_limit_message_reads_the_way_fixture_07_quotes_it(self):
        name = "text_embedding_test_07_too_many_columns.form.json"
        config = self.fixture(name)

        with self.assertRaises(TextEmbeddingError) as ctx:
            apply_text_embedding(self.source_frame(), self.form_data(name))

        self.assertEqual(str(ctx.exception), config["expected"]["error"])

    def test_the_same_width_is_accepted_as_a_single_column(self):
        """Fixture 07's note claims the width is fine, only the column
        explosion is refused."""
        form_data = self.form_data("text_embedding_test_07_too_many_columns.form.json")
        form_data["output_mode"] = "vector"

        out, stats = apply_text_embedding(self.source_frame(), form_data)

        self.assertEqual(stats["dimensions"], 3072)
        self.assertIn("embedding", out.columns)

    def test_the_missing_model_message_reads_the_way_fixture_08_quotes_it(self):
        """Checkable on every machine, installed pipelines or not, because the
        model it names does not exist anywhere."""
        name = "text_embedding_test_08_model_not_installed.form.json"
        config = self.fixture(name)

        with self.assertRaises(TextEmbeddingError) as ctx:
            apply_text_embedding(self.source_frame(), self.form_data(name))

        self.assertEqual(str(ctx.exception), config["expected"]["error"])


class ClusteringFixtureTests(TextEmbeddingFixtureTestCase):
    NAME = "text_embedding_test_03_spacy_for_clustering.form.json"

    def test_the_column_count_it_promises_is_within_the_limit(self):
        config = self.fixture(self.NAME)

        self.assertEqual(config["dimensions"], config["expected"]["columns_added"])
        self.assertEqual(config["output_mode"], "columns")

    def test_the_same_settings_really_do_produce_that_many_columns(self):
        """Checked with the local provider so no model is needed — the column
        assembly is provider-independent."""
        config = self.fixture(self.NAME)
        form_data = {**self.form_data(self.NAME), "provider": "tfidf"}
        before = len(self.source_frame().columns)

        out, _ = apply_text_embedding(self.source_frame(), form_data)

        self.assertEqual(len(out.columns) - before, config["expected"]["columns_added"])
        self.assertIn("embedding_0", out.columns)
        self.assertIn(f"embedding_{config['dimensions'] - 1}", out.columns)

    @needs_real_model
    def test_the_reduction_it_documents_really_happens(self):
        config = self.fixture(self.NAME)

        _, stats = apply_text_embedding(self.source_frame(), self.form_data(self.NAME))

        for key, value in config["expected"]["embedding_stats"].items():
            self.assertEqual(stats[key], value, f"embedding_stats.{key}")

    @needs_real_model
    def test_most_of_the_promised_columns_are_honest_padding(self):
        """The note admits it: eight rows cannot support 64 SVD components, so
        57 of the 64 columns are zeros. A reader who believed otherwise would
        draw conclusions from noise."""
        out, _ = apply_text_embedding(self.source_frame(), self.form_data(self.NAME))

        empty = [
            column for column in out.columns
            if column.startswith("embedding_") and (out[column] == 0).all()
        ]
        self.assertEqual(len(empty), 57)
