"""
The Tokenizer test-data fixtures shipped with the frontend.

ruzivoflow-web/src/test-data/text-ai/tokenizer holds tokenizer_samples.json and a set of
.form.json files publishing exact token counts and quoted token lists for each
mode. Those numbers are what someone checks their screen against, and this
node's output is long enough that nobody re-reads it once it looks plausible —
so a change that quietly moves them has to fail here instead.

Subword gets extra attention: its merge table is learned from the data, so the
published row-11 segmentation is only reproducible while the BPE stays
deterministic. That is the property most at risk from an innocent refactor.

Skips rather than fails when the frontend checkout is not present, same guard
as the connection-rules sync test.
"""
import json
from pathlib import Path

import pandas as pd
from django.test import SimpleTestCase

import node_editor
from node_editor.utils.text_ai.tokenizer import (
    MODES,
    TokenizerError,
    apply_tokenizer,
)

_API_ROOT = Path(node_editor.__file__).resolve().parent.parent
FIXTURE_DIR = (
    _API_ROOT.parent / "ruzivoflow-web" / "src" / "test-data" / "text-ai"
    / "tokenizer"
)

SOURCE_FILE = "tokenizer_samples.json"


class TokenizerFixtureTestCase(SimpleTestCase):
    """Pure pandas, so no database is needed to check the published numbers."""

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
        config = self.fixture(name)
        form_data = {
            key: value for key, value in config.items()
            if key not in ("description", "expected", "node_item_id")
        }
        return apply_tokenizer(self.source_frame(), form_data), config["expected"]

    def assertMatches(self, name):
        """Compare a run against every number and token list the fixture quotes."""
        (out, stats), expected = self.run_fixture(name)

        for key, value in (expected.get("token_stats") or {}).items():
            self.assertEqual(stats[key], value, f"{name}: token_stats.{key}")

        if "columns" in expected:
            self.assertEqual(list(out.columns), expected["columns"], f"{name}: columns")

        if "most_frequent_token" in expected:
            self.assertEqual(
                stats["top_tokens"][0]["token"], expected["most_frequent_token"],
                f"{name}: most frequent token",
            )

        token_column = "tokens" if "tokens" in out.columns else None
        for key, value in expected.items():
            if not key.startswith("row_"):
                continue
            self.assertIsNotNone(token_column, f"{name}: {key} needs a tokens column")
            sample_id = int(key.split("_")[1])
            position = out.index[out["sample_id"] == sample_id][0]
            self.assertEqual(
                json.loads(out[token_column].iloc[position]), value, f"{name}: {key}",
            )
        return out, stats


class SourceDataTests(TokenizerFixtureTestCase):
    def test_the_source_file_is_present_and_shaped_as_documented(self):
        df = self.source_frame()

        self.assertEqual(len(df), 14)
        self.assertEqual(list(df.columns), ["sample_id", "kind", "text"])

    def test_the_text_column_is_the_documented_size(self):
        """Fixture 07's 372-token claim is quoted against this."""
        self.assertEqual(int(self.source_frame()["text"].str.len().sum()), 372)

    def test_every_row_declares_which_mode_it_exercises(self):
        kinds = set(self.source_frame()["kind"])

        self.assertEqual(kinds, set(MODES) - {"subword"} | {"subword"})

    def test_the_sentence_rows_carry_the_traps_they_are_there_for(self):
        rows = {
            int(r.sample_id): r.text for r in self.source_frame().itertuples()
        }

        self.assertIn("Dr.", rows[5])
        self.assertIn("J. R.", rows[6])
        self.assertIn("3.5", rows[7])
        self.assertIn('."', rows[8])

    def test_the_subword_rows_share_stems_so_bpe_has_something_to_learn(self):
        rows = {
            int(r.sample_id): r.text for r in self.source_frame().itertuples()
        }

        self.assertIn("tokenize", rows[11])
        self.assertIn("tokenization", rows[11])


class FormFixtureTests(TokenizerFixtureTestCase):
    def test_every_form_fixture_is_valid_and_names_a_real_mode(self):
        forms = sorted(FIXTURE_DIR.glob("tokenizer_test_*.form.json"))
        self.assertTrue(forms, "no Tokenizer form fixtures found")

        for path in forms:
            config = self.fixture(path.name)
            self.assertIn("description", config, path.name)
            self.assertIn("node_item_id", config, path.name)
            self.assertIn("mode", config, path.name)
            # The one deliberate exception is the fixture whose point is a mode
            # the node does not have.
            if "unknown_mode" in path.name:
                continue
            self.assertIn(config["mode"], MODES, path.name)

    def test_the_full_pipeline_file_lists_every_form_fixture(self):
        pipeline = self.fixture("tokenizer_test_00_full_pipeline.json")
        listed = set(pipeline["form_files"].values())
        on_disk = {p.name for p in FIXTURE_DIR.glob("tokenizer_test_*.form.json")}

        self.assertEqual(listed, on_disk)

    def test_the_full_pipeline_file_points_at_the_real_source(self):
        pipeline = self.fixture("tokenizer_test_00_full_pipeline.json")

        self.assertEqual(pipeline["source_file"], SOURCE_FILE)
        self.assertTrue((FIXTURE_DIR / pipeline["source_file"]).exists())

    def test_every_mode_the_node_supports_has_a_fixture(self):
        modes = {
            self.fixture(p.name).get("mode")
            for p in FIXTURE_DIR.glob("tokenizer_test_*.form.json")
        }

        self.assertTrue(set(MODES).issubset(modes), f"modes covered: {modes}")


class ModeFixtureTests(TokenizerFixtureTestCase):
    def test_word_matches_fixture_01(self):
        self.assertMatches("tokenizer_test_01_word.form.json")

    def test_word_with_punctuation_matches_fixture_02(self):
        self.assertMatches("tokenizer_test_02_word_with_punctuation.form.json")

    def test_sentence_matches_fixture_03(self):
        self.assertMatches("tokenizer_test_03_sentence.form.json")

    def test_subword_matches_fixture_04(self):
        self.assertMatches("tokenizer_test_04_subword.form.json")

    def test_subword_with_more_merges_matches_fixture_05(self):
        self.assertMatches("tokenizer_test_05_subword_more_merges.form.json")

    def test_character_matches_fixture_06(self):
        self.assertMatches("tokenizer_test_06_character.form.json")

    def test_character_with_spaces_matches_fixture_07(self):
        self.assertMatches("tokenizer_test_07_character_with_spaces.form.json")

    def test_named_column_matches_fixture_09(self):
        self.assertMatches("tokenizer_test_09_named_column.form.json")

    def test_rows_output_matches_fixture_08(self):
        (out, stats), expected = self.run_fixture("tokenizer_test_08_rows_output.form.json")

        for key, value in expected["token_stats"].items():
            self.assertEqual(stats[key], value, f"token_stats.{key}")
        self.assertEqual(list(out.columns), expected["columns"])
        self.assertEqual(list(out["token"][:3]), expected["first_tokens"])
        self.assertEqual(list(out["token_index"][:3]), expected["first_token_indexes"])

    def test_the_unknown_mode_message_reads_the_way_fixture_10_quotes_it(self):
        config = self.fixture("tokenizer_test_10_unknown_mode.form.json")

        with self.assertRaises(TokenizerError) as ctx:
            apply_tokenizer(self.source_frame(), {"mode": config["mode"]})

        self.assertEqual(str(ctx.exception), config["expected"]["error"])


class CrossFixtureTests(TokenizerFixtureTestCase):
    """Claims the fixture notes make by comparing one run against another."""

    def stats_for(self, name):
        (_, stats), _ = self.run_fixture(name)
        return stats

    def test_keeping_punctuation_adds_the_21_tokens_fixture_02_quotes(self):
        plain = self.stats_for("tokenizer_test_01_word.form.json")
        with_punct = self.stats_for("tokenizer_test_02_word_with_punctuation.form.json")

        self.assertEqual(with_punct["total_tokens"] - plain["total_tokens"], 21)

    def test_more_merges_give_fewer_but_more_specific_tokens(self):
        """Fixture 05's note: the stream shortens while the vocabulary grows."""
        few = self.stats_for("tokenizer_test_04_subword.form.json")
        many = self.stats_for("tokenizer_test_05_subword_more_merges.form.json")

        self.assertLess(many["total_tokens"], few["total_tokens"])
        self.assertGreater(many["unique_tokens"], few["unique_tokens"])

    def test_keeping_spaces_accounts_for_every_character_in_the_column(self):
        """Fixture 07's note: 372 tokens is the column's exact character count."""
        with_spaces = self.stats_for("tokenizer_test_07_character_with_spaces.form.json")

        self.assertEqual(
            with_spaces["total_tokens"],
            int(self.source_frame()["text"].str.len().sum()),
        )

    def test_the_space_is_the_only_token_keeping_whitespace_adds(self):
        without = self.stats_for("tokenizer_test_06_character.form.json")
        with_spaces = self.stats_for("tokenizer_test_07_character_with_spaces.form.json")

        self.assertEqual(with_spaces["unique_tokens"] - without["unique_tokens"], 1)

    def test_one_row_per_token_produces_exactly_the_word_mode_token_count(self):
        """No sample is empty, so nothing drops out — fixture 08's note."""
        column = self.stats_for("tokenizer_test_01_word.form.json")
        rows = self.stats_for("tokenizer_test_08_rows_output.form.json")

        self.assertEqual(rows["rows_out"], column["total_tokens"])

    def test_the_subword_segmentation_fixture_04_quotes_is_reproducible(self):
        """Run twice: the merge table is learned, so identical output is a
        property of the tie-breaking, not a given."""
        first, _ = self.run_fixture("tokenizer_test_04_subword.form.json")
        second, _ = self.run_fixture("tokenizer_test_04_subword.form.json")

        self.assertEqual(list(first[0]["tokens"]), list(second[0]["tokens"]))

    def test_the_quoted_subword_pieces_rebuild_their_original_words(self):
        """Segmentation is lossless — the note in fixture 04 says so."""
        expected = self.fixture("tokenizer_test_04_subword.form.json")["expected"]

        rebuilt = "".join(piece.removeprefix("##") for piece in expected["row_11"])

        self.assertEqual(rebuilt, "tokenizetokenizertokenizingtokenization")
