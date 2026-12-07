"""
The Text Cleaner test-data fixtures shipped with the frontend.

ruzivoflow-web/src/test-data/text-ai/text_cleaner holds messy_reviews.json and a set of
.form.json files publishing exact character counts and cleaned row values for
each preset. Those are what somebody checks their screen against while testing
the node or taking documentation screenshots, so a change to any operation that
quietly moves them turns the fixture set into a liar — and this node's output
is precisely the kind nobody re-reads once it looks plausible.

Skips rather than fails when the frontend checkout is not present, same guard
as the connection-rules sync test.
"""
import json
from pathlib import Path

import pandas as pd
from django.test import SimpleTestCase

import node_editor
from node_editor.utils.text_ai.text_cleaner import (
    EXECUTION_ORDER,
    TextCleanerError,
    apply_text_cleaner,
)

_API_ROOT = Path(node_editor.__file__).resolve().parent.parent
FIXTURE_DIR = (
    _API_ROOT.parent / "ruzivoflow-web" / "src" / "test-data" / "text-ai"
    / "text_cleaner"
)

SOURCE_FILE = "messy_reviews.json"


class TextCleanerFixtureTestCase(SimpleTestCase):
    """Pure-pandas, so no database is needed to check the published numbers."""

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

    def run_fixture(self, name):
        """Run the node exactly as the fixture configures it."""
        config = self.fixture(name)
        form_data = {
            key: value for key, value in config.items()
            if key not in ("description", "expected", "node_item_id")
        }
        return apply_text_cleaner(self.source_frame(), form_data), config["expected"]

    def assertMatches(self, name):
        (out, stats), expected = self.run_fixture(name)

        for key, value in (expected.get("clean_stats") or {}).items():
            self.assertEqual(stats[key], value, f"{name}: clean_stats.{key}")

        columns = expected.get("stats") or {}
        if "columns" in columns:
            self.assertEqual(len(out.columns), columns["columns"], f"{name}: column count")

        target = (stats.get("output_columns") or stats["columns_cleaned"])[-1]
        for key, value in expected.items():
            if not key.startswith("row_"):
                continue
            position = int(key.split("_")[1]) - 1
            self.assertEqual(out[target].iloc[position], value, f"{name}: {key}")
        return out, stats


class SourceDataTests(TextCleanerFixtureTestCase):
    def test_the_source_file_is_present_and_shaped_as_documented(self):
        df = self.source_frame()

        self.assertEqual(len(df), 8)
        self.assertEqual(
            list(df.columns), ["review_id", "customer", "rating", "review"],
        )

    def test_the_review_column_is_the_documented_size(self):
        """Every fixture's character counts are quoted against this."""
        df = self.source_frame()

        self.assertEqual(int(df["review"].str.len().sum()), 683)

    def test_each_row_carries_the_feature_it_is_there_to_exercise(self):
        reviews = list(self.source_frame()["review"])

        self.assertIn("<script>", reviews[0])
        self.assertIn("https://", reviews[1])
        self.assertIn("@", reviews[1])
        self.assertIn("\U0001f60d", reviews[2])
        self.assertIn("café", reviews[3].lower())
        self.assertIn("’", reviews[4])
        self.assertIn("©", reviews[5])
        self.assertIn("\t", reviews[7])


class FormFixtureTests(TextCleanerFixtureTestCase):
    def test_every_form_fixture_is_valid_and_names_real_operations(self):
        forms = sorted(FIXTURE_DIR.glob("text_cleaner_test_*.form.json"))
        self.assertTrue(forms, "no Text Cleaner form fixtures found")

        for path in forms:
            with open(path, encoding="utf-8") as f:
                config = json.load(f)
            self.assertIn("description", config, path.name)
            self.assertIn("node_item_id", config, path.name)
            self.assertIn("operations", config, path.name)
            # The one deliberate exception is the fixture whose whole point is
            # a misspelled name.
            if "unknown_operation" in path.name:
                continue
            for name in config["operations"]:
                self.assertIn(name, EXECUTION_ORDER, f"{path.name}: {name}")

    def test_the_full_pipeline_file_lists_every_form_fixture(self):
        pipeline = self.fixture("text_cleaner_test_00_full_pipeline.json")
        listed = set(pipeline["form_files"].values())
        on_disk = {p.name for p in FIXTURE_DIR.glob("text_cleaner_test_*.form.json")}

        self.assertEqual(listed, on_disk)

    def test_the_full_pipeline_file_points_at_the_real_source(self):
        pipeline = self.fixture("text_cleaner_test_00_full_pipeline.json")

        self.assertEqual(pipeline["source_file"], SOURCE_FILE)
        self.assertTrue((FIXTURE_DIR / pipeline["source_file"]).exists())


class PresetFixtureTests(TextCleanerFixtureTestCase):
    def test_basic_tidy_matches_fixture_01(self):
        self.assertMatches("text_cleaner_test_01_basic_tidy.form.json")

    def test_nlp_ready_matches_fixture_02(self):
        self.assertMatches("text_cleaner_test_02_nlp_ready.form.json")

    def test_letters_only_matches_fixture_03(self):
        self.assertMatches("text_cleaner_test_03_letters_only.form.json")

    def test_everything_on_matches_fixture_04(self):
        self.assertMatches("text_cleaner_test_04_everything_on.form.json")

    def test_new_column_matches_fixture_05(self):
        out, stats = self.assertMatches("text_cleaner_test_05_new_column.form.json")

        self.assertIn("review_clean", out.columns)
        self.assertIn("<p>", out["review"].iloc[0])

    def test_all_text_columns_matches_fixture_06(self):
        out, _ = self.assertMatches("text_cleaner_test_06_all_text_columns.form.json")

        self.assertEqual(out["customer"].iloc[0], "moyo")
        self.assertEqual(list(out["rating"]), [5, 2, 5, 4, 3, 4, 5, 1])

    def test_extra_stopwords_matches_fixture_07(self):
        self.assertMatches("text_cleaner_test_07_extra_stopwords.form.json")

    def test_nothing_enabled_matches_fixture_08(self):
        out, _ = self.assertMatches("text_cleaner_test_08_nothing_enabled.form.json")

        self.assertTrue(out["review"].equals(self.source_frame()["review"]))

    def test_the_unknown_operation_message_reads_the_way_fixture_09_quotes_it(self):
        config = self.fixture("text_cleaner_test_09_unknown_operation.form.json")

        with self.assertRaises(TextCleanerError) as ctx:
            apply_text_cleaner(self.source_frame(), {
                "operations": config["operations"],
                "text_columns": config["text_columns"],
            })

        self.assertEqual(str(ctx.exception), config["expected"]["error"])


class CrossFixtureTests(TextCleanerFixtureTestCase):
    """Claims the fixture notes make by comparing one preset against another."""

    def characters_after(self, name):
        (_, stats), _ = self.run_fixture(name)
        return stats["characters_after"]

    def test_the_presets_get_progressively_shorter_as_documented(self):
        basic = self.characters_after("text_cleaner_test_01_basic_tidy.form.json")
        letters = self.characters_after("text_cleaner_test_03_letters_only.form.json")
        nlp = self.characters_after("text_cleaner_test_02_nlp_ready.form.json")
        everything = self.characters_after("text_cleaner_test_04_everything_on.form.json")

        self.assertGreater(basic, letters)
        self.assertGreater(letters, nlp)
        self.assertGreater(nlp, everything)

    def test_extra_stopwords_removes_more_than_the_preset_alone(self):
        plain = self.characters_after("text_cleaner_test_02_nlp_ready.form.json")
        extra = self.characters_after("text_cleaner_test_07_extra_stopwords.form.json")

        self.assertEqual(plain - extra, 27, "fixture 07 quotes a 27-character difference")

    def test_nlp_ready_keeps_the_accents_and_symbols_letters_only_removes(self):
        """The distinction both fixtures' notes rest on."""
        (nlp_out, nlp_stats), _ = self.run_fixture("text_cleaner_test_02_nlp_ready.form.json")
        (letters_out, _), _ = self.run_fixture("text_cleaner_test_03_letters_only.form.json")

        self.assertIn("café", nlp_out["review"].iloc[3])
        self.assertIn("cafe", letters_out["review"].iloc[3])
        self.assertIn("$", nlp_out["review"].iloc[5])
        self.assertNotIn("$", letters_out["review"].iloc[5])

    def test_a_percent_sign_counts_as_punctuation_not_a_symbol(self):
        """Fixture 02's note claims this, and it is the distinction people get
        wrong when choosing between the two checkboxes."""
        (nlp_out, _), _ = self.run_fixture("text_cleaner_test_02_nlp_ready.form.json")

        self.assertNotIn("%", nlp_out["review"].iloc[5])
        self.assertIn("$", nlp_out["review"].iloc[5])
