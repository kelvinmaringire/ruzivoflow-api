"""
The Sentiment Analysis test-data fixtures shipped with the frontend.

ruzivoflow-web/src/test-data/text-ai/sentiment_analysis holds product_reviews.json and a set of
.form.json files. Every row carries the sentiment a person would give it, so
these fixtures publish accuracies, and the accuracies are what the node's
calibration is justified by: 15 of 16 on the defaults, 16 with one domain word,
13 with the band widened, 14 with it narrowed.

Those four numbers are the argument that the default neutral band is the right
one. A change to the lexicon, the squash constant or the negation scale that
moved them would make the fixture notes, the panel copy and the node's
documentation wrong together — so they are measured here rather than described.

Everything runs against the real spaCy pipeline, so the tests skip rather than
fail on a machine without it. Nothing here needs a network or an API key.
"""
import json
from pathlib import Path
from unittest import skipUnless

import pandas as pd
from django.test import SimpleTestCase

import node_editor
from node_editor.utils.text_ai.sentiment_analysis import (
    DEFAULT_SPACY_MODEL,
    FIVE_LABELS,
    SCALES,
    THREE_LABELS,
    SentimentAnalysisError,
    _MODEL_CACHE,
    apply_sentiment_analysis,
)

_API_ROOT = Path(node_editor.__file__).resolve().parent.parent
FIXTURE_DIR = (
    _API_ROOT.parent / "ruzivoflow-web" / "src" / "test-data" / "text-ai"
    / "sentiment_analysis"
)

SOURCE_FILE = "product_reviews.json"


def _model_installed() -> bool:
    try:
        import spacy.util

        return DEFAULT_SPACY_MODEL in spacy.util.get_installed_models()
    except Exception:  # pragma: no cover - spacy absent entirely
        return False


needs_model = skipUnless(
    _model_installed(), f"{DEFAULT_SPACY_MODEL} is not installed on this machine",
)


class SentimentFixtureTestCase(SimpleTestCase):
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

    def run_fixture(self, name):
        return apply_sentiment_analysis(self.source_frame(), self.form_data(name))

    def score(self, out, stats):
        """Rows agreeing with expected_sentiment.

        On the five-point scale "Very Positive" counts as agreeing with a
        person's "Positive": the extra labels split the same opinions more
        finely, they do not contradict the three-point ones.
        """
        df = self.source_frame()
        column = stats["output_column"]
        hits = 0
        for position in range(len(df)):
            expected = df["expected_sentiment"].iloc[position]
            got = out[column].iloc[position]
            hits += got == expected or (got.startswith("Very") and got.endswith(expected))
        return hits

    def assertStats(self, name):
        out, stats = self.run_fixture(name)
        expected = self.fixture(name)["expected"]
        for key, value in (expected.get("sentiment_stats") or {}).items():
            self.assertEqual(stats[key], value, f"{name}: sentiment_stats.{key}")
        for column in expected.get("columns_added", []):
            self.assertIn(column, out.columns, f"{name}: {column}")
        return out, stats

    def assertPublishedAccuracy(self, name):
        out, stats = self.assertStats(name)
        published = self.fixture(name)["expected"]["accuracy_against_expected_sentiment"]
        hits, total = (int(part) for part in published.split("/"))

        self.assertEqual(len(self.source_frame()), total, f"{name}: row count")
        self.assertEqual(self.score(out, stats), hits, f"{name}: accuracy")
        return out, stats

    def label_of(self, out, stats, review_id):
        df = self.source_frame()
        position = int(df.index[df["review_id"] == review_id][0])
        return out[stats["output_column"]].iloc[position]


class SourceDataTests(SentimentFixtureTestCase):
    def test_the_source_file_is_present_and_shaped_as_documented(self):
        df = self.source_frame()

        self.assertEqual(len(df), 16)
        self.assertEqual(
            list(df.columns), ["review_id", "expected_sentiment", "feature", "text"],
        )

    def test_the_text_column_is_the_documented_size(self):
        self.assertEqual(int(self.source_frame()["text"].str.len().sum()), 508)

    def test_every_expected_sentiment_is_a_real_three_point_label(self):
        for value in self.source_frame()["expected_sentiment"]:
            self.assertIn(value, THREE_LABELS)

    def test_all_three_sentiments_are_represented(self):
        self.assertEqual(set(self.source_frame()["expected_sentiment"]), set(THREE_LABELS))

    def test_every_rule_the_engine_has_is_exercised_by_some_row(self):
        """The features list is a promise about coverage. If a rule were added
        without a row for it, this is where that shows up."""
        features = set(self.source_frame()["feature"])

        for required in (
            "negation", "double negation", "lexical negator", "negation at distance",
            "intensifier", "diminisher", "contrast", "shouting", "exclamation",
            "no sentiment words", "domain slang", "lukewarm",
        ):
            self.assertIn(required, features)

    def test_the_contrast_rows_point_in_opposite_directions(self):
        """One of each, so a node that ignored 'but' cannot pass by guessing."""
        df = self.source_frame()
        contrast = df[df["feature"] == "contrast"]

        self.assertEqual(len(contrast), 2)
        self.assertEqual(set(contrast["expected_sentiment"]), {"Positive", "Negative"})

    def test_the_emphasis_rows_still_carry_their_emphasis(self):
        """Rows 12 and 13 depend on capitals and exclamation marks surviving in
        the data. A well-meaning tidy-up of the source would silently disarm
        them."""
        df = self.source_frame()
        shouting = df[df["feature"] == "shouting"]["text"].iloc[0]
        exclaiming = df[df["feature"] == "exclamation"]["text"].iloc[0]

        self.assertTrue(any(word.isupper() and len(word) > 2 for word in shouting.split()))
        self.assertIn("!", exclaiming)


class FormFixtureTests(SentimentFixtureTestCase):
    def test_every_form_fixture_is_valid_and_names_real_settings(self):
        forms = sorted(FIXTURE_DIR.glob("sentiment_analysis_test_*.form.json"))
        self.assertTrue(forms, "no Sentiment Analysis form fixtures found")

        for path in forms:
            config = self.fixture(path.name)
            self.assertIn("description", config, path.name)
            self.assertIn("node_item_id", config, path.name)
            self.assertIn("expected", config, path.name)
            # The one deliberate exception is the fixture whose point is a
            # scale the node does not have.
            if "unknown_scale" not in path.name:
                self.assertIn(config["scale"], SCALES, path.name)

    def test_the_full_pipeline_file_lists_every_form_fixture(self):
        pipeline = self.fixture("sentiment_analysis_test_00_full_pipeline.json")
        listed = set(pipeline["form_files"].values())
        on_disk = {
            p.name for p in FIXTURE_DIR.glob("sentiment_analysis_test_*.form.json")
        }

        self.assertEqual(listed, on_disk)

    def test_the_full_pipeline_file_points_at_the_real_source(self):
        pipeline = self.fixture("sentiment_analysis_test_00_full_pipeline.json")

        self.assertEqual(pipeline["source_file"], SOURCE_FILE)
        self.assertTrue((FIXTURE_DIR / pipeline["source_file"]).exists())

    def test_both_scales_have_a_fixture(self):
        scales = {
            self.fixture(p.name).get("scale")
            for p in FIXTURE_DIR.glob("sentiment_analysis_test_*.form.json")
        }

        self.assertTrue(set(SCALES).issubset(scales), f"covered: {scales}")


@needs_model
class ThreePointFixtureTests(SentimentFixtureTestCase):
    NAME = "sentiment_analysis_test_01_three_point.form.json"

    def test_the_published_accuracy_is_real(self):
        self.assertPublishedAccuracy(self.NAME)

    def test_the_documented_miss_is_still_the_miss(self):
        miss = self.fixture(self.NAME)["expected"]["the_one_miss"]
        out, stats = self.run_fixture(self.NAME)
        df = self.source_frame()

        position = int(df.index[df["review_id"] == miss["review_id"]][0])
        self.assertEqual(df["text"].iloc[position], miss["text"])
        self.assertEqual(df["expected_sentiment"].iloc[position], miss["expected"])
        self.assertEqual(out[stats["output_column"]].iloc[position], miss["got"])

    def test_every_grammar_row_lands_correctly(self):
        """The claim in the note: negation both ways, both contrasts, the
        intensifier, the diminisher, shouting and exclamation marks all work.
        Checked row by row so a regression names the rule that broke."""
        out, stats = self.run_fixture(self.NAME)
        df = self.source_frame()

        for position in range(len(df)):
            feature = df["feature"].iloc[position]
            if feature in ("domain slang",):
                continue
            self.assertEqual(
                out[stats["output_column"]].iloc[position],
                df["expected_sentiment"].iloc[position],
                f'row {df["review_id"].iloc[position]} ({feature}) '
                f'— "{df["text"].iloc[position]}"',
            )

    def test_the_unmatched_count_is_what_makes_the_gap_findable(self):
        """Two rows have no sentiment word: one genuinely has no opinion, the
        other is the slang. That is how a user finds a lexicon gap without
        reading every row."""
        _, stats = self.run_fixture(self.NAME)

        self.assertEqual(stats["rows_without_sentiment_words"], 2)


@needs_model
class FivePointFixtureTests(SentimentFixtureTestCase):
    NAME = "sentiment_analysis_test_02_five_point.form.json"

    def test_the_published_accuracy_is_real(self):
        self.assertPublishedAccuracy(self.NAME)

    def test_all_five_labels_are_used(self):
        _, stats = self.run_fixture(self.NAME)

        self.assertEqual(set(stats["label_counts"]), set(FIVE_LABELS))
        self.assertTrue(all(count > 0 for count in stats["label_counts"].values()))

    def test_the_distinction_the_fixture_claims_actually_holds(self):
        """A plain complaint stays Negative while an intensified one becomes
        Very Negative. Without this the extra two labels are decoration."""
        claim = self.fixture(self.NAME)["expected"]["the_distinction_it_adds"]
        out, stats = self.run_fixture(self.NAME)

        self.assertEqual(self.label_of(out, stats, 2), claim["review_id_2"]["got"])
        self.assertEqual(self.label_of(out, stats, 8), claim["review_id_8"]["got"])

    def test_it_agrees_with_the_three_point_run_wherever_both_have_an_opinion(self):
        """The five-point scale splits the same opinions more finely; it must
        not disagree about direction."""
        three_out, three_stats = self.run_fixture(
            "sentiment_analysis_test_01_three_point.form.json",
        )
        five_out, five_stats = self.run_fixture(self.NAME)
        df = self.source_frame()

        for position in range(len(df)):
            three = three_out[three_stats["output_column"]].iloc[position]
            five = five_out[five_stats["output_column"]].iloc[position]
            self.assertTrue(
                five == three or five == f"Very {three}",
                f'row {df["review_id"].iloc[position]}: {three} vs {five}',
            )


@needs_model
class DomainLexiconFixtureTests(SentimentFixtureTestCase):
    NAME = "sentiment_analysis_test_03_domain_lexicon.form.json"

    def test_the_published_accuracy_is_real(self):
        self.assertPublishedAccuracy(self.NAME)

    def test_one_domain_word_closes_the_only_gap(self):
        """The escape hatch, measured: 15 of 16 becomes 16 of 16."""
        claim = self.fixture(self.NAME)["expected"]["the_row_it_fixes"]

        before_out, before_stats = self.run_fixture(
            "sentiment_analysis_test_01_three_point.form.json",
        )
        after_out, after_stats = self.run_fixture(self.NAME)

        self.assertEqual(
            self.label_of(before_out, before_stats, claim["review_id"]), claim["before"],
        )
        self.assertEqual(
            self.label_of(after_out, after_stats, claim["review_id"]), claim["after"],
        )
        self.assertEqual(
            self.score(after_out, after_stats) - self.score(before_out, before_stats), 1,
        )

    def test_the_unmatched_count_drops_by_exactly_one(self):
        """The note's claim about the workflow for adapting the lexicon."""
        _, before = self.run_fixture("sentiment_analysis_test_01_three_point.form.json")
        _, after = self.run_fixture(self.NAME)

        self.assertEqual(
            before["rows_without_sentiment_words"]
            - after["rows_without_sentiment_words"],
            1,
        )

    def test_it_changes_nothing_else(self):
        """A domain word must not quietly move rows it has nothing to do with."""
        before_out, before_stats = self.run_fixture(
            "sentiment_analysis_test_01_three_point.form.json",
        )
        after_out, after_stats = self.run_fixture(self.NAME)
        df = self.source_frame()

        for position in range(len(df)):
            if int(df["review_id"].iloc[position]) == 15:
                continue
            self.assertEqual(
                before_out[before_stats["output_column"]].iloc[position],
                after_out[after_stats["output_column"]].iloc[position],
                f'row {df["review_id"].iloc[position]} moved',
            )


@needs_model
class NeutralBandFixtureTests(SentimentFixtureTestCase):
    WIDE = "sentiment_analysis_test_04_wide_neutral_band.form.json"
    NARROW = "sentiment_analysis_test_05_narrow_neutral_band.form.json"
    DEFAULT = "sentiment_analysis_test_01_three_point.form.json"

    def test_the_wide_band_accuracy_is_real(self):
        self.assertPublishedAccuracy(self.WIDE)

    def test_the_narrow_band_accuracy_is_real(self):
        self.assertPublishedAccuracy(self.NARROW)

    def test_the_default_band_beats_both_of_them(self):
        """The fixtures' shared conclusion, and the justification for the
        default the node ships with."""
        default_out, default_stats = self.run_fixture(self.DEFAULT)
        wide_out, wide_stats = self.run_fixture(self.WIDE)
        narrow_out, narrow_stats = self.run_fixture(self.NARROW)

        default_score = self.score(default_out, default_stats)
        self.assertGreater(default_score, self.score(wide_out, wide_stats))
        self.assertGreater(default_score, self.score(narrow_out, narrow_stats))

    def test_the_rows_the_wide_band_loses_are_the_ones_it_names(self):
        expected = self.fixture(self.WIDE)["expected"]["newly_neutral"]
        out, stats = self.run_fixture(self.WIDE)

        for review_id in expected:
            self.assertEqual(self.label_of(out, stats, review_id), "Neutral")

    def test_the_row_the_narrow_band_forces_off_the_fence_is_the_one_it_names(self):
        expected = self.fixture(self.NARROW)["expected"]["newly_positive"]
        out, stats = self.run_fixture(self.NARROW)

        for review_id in expected:
            self.assertEqual(self.label_of(out, stats, review_id), "Positive")

    def test_a_wider_band_never_produces_fewer_neutrals(self):
        _, wide = self.run_fixture(self.WIDE)
        _, default = self.run_fixture(self.DEFAULT)
        _, narrow = self.run_fixture(self.NARROW)

        self.assertGreaterEqual(
            wide["label_counts"]["Neutral"], default["label_counts"]["Neutral"],
        )
        self.assertGreaterEqual(
            default["label_counts"]["Neutral"], narrow["label_counts"]["Neutral"],
        )


@needs_model
class RenamedOutputFixtureTests(SentimentFixtureTestCase):
    def test_the_renamed_columns_appear(self):
        self.assertStats("sentiment_analysis_test_06_renamed_output.form.json")


class RefusalFixtureTests(SentimentFixtureTestCase):
    """No model needed: all three fail before the pipeline is loaded."""

    def assertRefused(self, name):
        expected = self.fixture(name)["expected"]["error"]

        with self.assertRaises(SentimentAnalysisError) as ctx:
            self.run_fixture(name)

        self.assertEqual(str(ctx.exception), expected)

    def test_an_unknown_scale_is_refused_as_fixture_07_quotes_it(self):
        self.assertRefused("sentiment_analysis_test_07_unknown_scale.form.json")

    def test_a_broken_lexicon_is_refused_as_fixture_08_quotes_it(self):
        self.assertRefused("sentiment_analysis_test_08_broken_lexicon.form.json")

    def test_a_missing_model_is_refused_as_fixture_09_quotes_it(self):
        self.assertRefused("sentiment_analysis_test_09_missing_model.form.json")

    def test_the_missing_model_fixture_names_a_well_formed_model(self):
        """Otherwise it would fail the name check instead and never reach the
        install message it exists to document."""
        from node_editor.utils.text_ai.sentiment_analysis import resolve_spacy_model

        config = self.fixture("sentiment_analysis_test_09_missing_model.form.json")

        self.assertEqual(resolve_spacy_model(config), config["spacy_model"])


@needs_model
class DeterminismTests(SentimentFixtureTestCase):
    def test_the_same_reviews_always_score_the_same(self):
        """Sentiment tracked over months is only meaningful if last quarter's
        rows would score identically today."""
        name = "sentiment_analysis_test_01_three_point.form.json"
        first, stats = self.run_fixture(name)
        second, _ = self.run_fixture(name)

        column = stats["output_column"]
        self.assertEqual(list(first[column]), list(second[column]))
        self.assertEqual(
            list(first[f"{column}_polarity"]), list(second[f"{column}_polarity"]),
        )
