"""
The Text Classification test-data fixtures shipped with the frontend.

ruzivoflow-web/src/test-data/text-ai/text_classification holds support_messages.json and a set of
.form.json files. Because every row carries the label it should get, these
fixtures publish something stronger than output samples: an accuracy. "Keywords
scores 13 of 14, examples scores 12, and they fail on different rows" is the
claim the node's documentation rests on, so it is measured here rather than
asserted.

The most fragile claim is the one about min_confidence — that no threshold
separates the in-scope rows from the out-of-scope ones on this data. It follows
from a confidence overlap that a change to the vectoriser or the estimator
could easily remove, and if it does, the fixture note and the node's docs both
become wrong. That is exactly what a tripwire is for.

Nothing here needs a network or an API key.
"""
import json
from pathlib import Path

import pandas as pd
from django.test import SimpleTestCase

import node_editor
from node_editor.utils.text_ai.text_classification import (
    CLASSIFICATION_TYPES,
    METHODS,
    TextClassificationError,
    apply_text_classification,
)

_API_ROOT = Path(node_editor.__file__).resolve().parent.parent
FIXTURE_DIR = (
    _API_ROOT.parent / "ruzivoflow-web" / "src" / "test-data" / "text-ai"
    / "text_classification"
)

SOURCE_FILE = "support_messages.json"

#: Rows whose expected_label is this belong to no label at all.
OUT_OF_SCOPE = "none"


class TextClassificationFixtureTestCase(SimpleTestCase):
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
        config = self.fixture(name)
        return {
            key: value for key, value in config.items()
            if key not in ("description", "expected", "node_item_id")
        }

    def run_fixture(self, name):
        return apply_text_classification(self.source_frame(), self.form_data(name))

    def score(self, out, stats):
        """Rows matching expected_label. An out-of-scope row counts as correct
        only when the node declined to classify it."""
        df = self.source_frame()
        column = stats["output_column"]
        fallback = stats["fallback_label"]
        hits = 0
        for position in range(len(df)):
            expected = df["expected_label"].iloc[position]
            got = out[column].iloc[position]
            hits += (got == fallback) if expected == OUT_OF_SCOPE else (got == expected)
        return hits

    def assertStats(self, name):
        out, stats = self.run_fixture(name)
        expected = self.fixture(name)["expected"]
        for key, value in (expected.get("classification_stats") or {}).items():
            self.assertEqual(stats[key], value, f"{name}: classification_stats.{key}")
        return out, stats

    def assertPublishedAccuracy(self, name):
        out, stats = self.assertStats(name)
        published = self.fixture(name)["expected"]["accuracy_against_expected_label"]
        hits, total = (int(part) for part in published.split("/"))

        self.assertEqual(len(self.source_frame()), total, f"{name}: row count")
        self.assertEqual(self.score(out, stats), hits, f"{name}: accuracy")
        return out, stats


class SourceDataTests(TextClassificationFixtureTestCase):
    def test_the_source_file_is_present_and_shaped_as_documented(self):
        df = self.source_frame()

        self.assertEqual(len(df), 14)
        self.assertEqual(list(df.columns), ["message_id", "expected_label", "text"])

    def test_the_text_column_is_the_documented_size(self):
        self.assertEqual(int(self.source_frame()["text"].str.len().sum()), 355)

    def test_there_are_three_messages_for_each_of_four_labels(self):
        counts = self.source_frame()["expected_label"].value_counts()

        self.assertEqual(counts[OUT_OF_SCOPE], 2)
        for label in ("Payment", "Account", "Delivery", "Refund"):
            self.assertEqual(counts[label], 3, label)

    def test_the_out_of_scope_rows_really_match_no_label(self):
        """They are what separates a method that can decline from one that
        cannot, so they must not accidentally contain a keyword."""
        keywords = {
            keyword
            for label in self.fixture(
                "text_classification_test_01_keywords.form.json"
            )["labels"]
            for keyword in label["keywords"]
        }
        df = self.source_frame()

        for position in range(len(df)):
            if df["expected_label"].iloc[position] != OUT_OF_SCOPE:
                continue
            text = df["text"].iloc[position].lower()
            hits = [keyword for keyword in keywords if keyword in text]
            self.assertEqual(hits, [], f'row {position + 1} matches {hits}')

    def test_the_ambiguous_row_really_is_ambiguous(self):
        """Row 3's whole job is to carry one keyword from each of two labels."""
        labels = {
            label["name"]: label["keywords"]
            for label in self.fixture(
                "text_classification_test_01_keywords.form.json"
            )["labels"]
        }
        text = self.source_frame()["text"].iloc[2].lower()

        self.assertTrue(any(k in text for k in labels["Payment"]), text)
        self.assertTrue(any(k in text for k in labels["Delivery"]), text)

    def test_no_example_text_is_one_of_the_messages(self):
        """Otherwise the examples method would be scored on memorising the
        answers rather than on generalising to them."""
        messages = {text.lower() for text in self.source_frame()["text"]}
        examples = {
            example.lower()
            for label in self.fixture(
                "text_classification_test_02_examples.form.json"
            )["labels"]
            for example in label["examples"]
        }

        self.assertEqual(messages & examples, set())


class FormFixtureTests(TextClassificationFixtureTestCase):
    def test_every_form_fixture_is_valid_and_names_real_settings(self):
        forms = sorted(FIXTURE_DIR.glob("text_classification_test_*.form.json"))
        self.assertTrue(forms, "no Text Classification form fixtures found")

        for path in forms:
            config = self.fixture(path.name)
            self.assertIn("description", config, path.name)
            self.assertIn("node_item_id", config, path.name)
            self.assertIn("labels", config, path.name)
            self.assertIn("expected", config, path.name)
            self.assertIn(config["classification_type"], CLASSIFICATION_TYPES, path.name)
            # The one deliberate exception is the fixture whose point is a
            # method the node does not have.
            if "unknown_method" not in path.name:
                self.assertIn(config["method"], METHODS, path.name)

    def test_the_full_pipeline_file_lists_every_form_fixture(self):
        pipeline = self.fixture("text_classification_test_00_full_pipeline.json")
        listed = set(pipeline["form_files"].values())
        on_disk = {
            p.name for p in FIXTURE_DIR.glob("text_classification_test_*.form.json")
        }

        self.assertEqual(listed, on_disk)

    def test_the_full_pipeline_file_points_at_the_real_source(self):
        pipeline = self.fixture("text_classification_test_00_full_pipeline.json")

        self.assertEqual(pipeline["source_file"], SOURCE_FILE)
        self.assertTrue((FIXTURE_DIR / pipeline["source_file"]).exists())

    def test_both_methods_and_every_type_have_a_fixture(self):
        configs = [
            self.fixture(p.name)
            for p in FIXTURE_DIR.glob("text_classification_test_*.form.json")
        ]

        self.assertTrue(set(METHODS).issubset({c["method"] for c in configs}))
        self.assertTrue(
            set(CLASSIFICATION_TYPES).issubset({c["classification_type"] for c in configs}),
        )


class KeywordFixtureTests(TextClassificationFixtureTestCase):
    NAME = "text_classification_test_01_keywords.form.json"

    def test_the_published_accuracy_is_real(self):
        self.assertPublishedAccuracy(self.NAME)

    def test_the_documented_miss_is_still_the_miss(self):
        """The note explains row 3 in detail. If the tie-break or the scoring
        changed, that explanation would be fiction."""
        miss = self.fixture(self.NAME)["expected"]["the_one_miss"]
        out, stats = self.run_fixture(self.NAME)
        df = self.source_frame()

        position = int(df.index[df["message_id"] == miss["message_id"]][0])
        self.assertEqual(df["text"].iloc[position], miss["text"])
        self.assertEqual(df["expected_label"].iloc[position], miss["expected"])
        self.assertEqual(out[stats["output_column"]].iloc[position], miss["got"])

    def test_both_out_of_scope_rows_are_declined(self):
        """The capability the examples method does not have."""
        out, stats = self.run_fixture(self.NAME)
        df = self.source_frame()

        for position in range(len(df)):
            if df["expected_label"].iloc[position] == OUT_OF_SCOPE:
                self.assertEqual(
                    out[stats["output_column"]].iloc[position], stats["fallback_label"],
                )

    def test_adding_the_suggested_keyword_fixes_the_miss(self):
        """The note tells the reader to add 'charged twice' to Payment. That
        advice has to actually work."""
        form_data = self.form_data(self.NAME)
        labels = [dict(label) for label in form_data["labels"]]
        for label in labels:
            if label["name"] == "Payment":
                label["keywords"] = [*label["keywords"], "charged twice"]
        form_data["labels"] = labels

        out, stats = apply_text_classification(self.source_frame(), form_data)

        self.assertEqual(out[stats["output_column"]].iloc[2], "Payment")


class ExampleFixtureTests(TextClassificationFixtureTestCase):
    NAME = "text_classification_test_02_examples.form.json"

    def test_the_published_accuracy_is_real(self):
        self.assertPublishedAccuracy(self.NAME)

    def test_it_generalises_to_the_row_keywords_missed(self):
        claim = self.fixture(self.NAME)["expected"]["gets_right_that_keywords_missed"]
        out, stats = self.run_fixture(self.NAME)
        df = self.source_frame()

        position = int(df.index[df["message_id"] == claim["message_id"]][0])
        self.assertEqual(out[stats["output_column"]].iloc[position], claim["got"])

    def test_it_cannot_decline_the_out_of_scope_rows(self):
        claim = self.fixture(self.NAME)["expected"]["the_two_misses"]
        out, stats = self.run_fixture(self.NAME)
        df = self.source_frame()

        self.assertEqual(stats["unclassified"], 0)
        for message_id in claim["message_ids"]:
            position = int(df.index[df["message_id"] == message_id][0])
            self.assertEqual(out[stats["output_column"]].iloc[position], claim["got"])

    def test_the_two_methods_fail_on_different_rows(self):
        """The comparison the whole fixture set exists to make."""
        keyword_out, keyword_stats = self.run_fixture(
            "text_classification_test_01_keywords.form.json",
        )
        example_out, example_stats = self.run_fixture(self.NAME)
        df = self.source_frame()

        def wrong(out, stats):
            column, fallback = stats["output_column"], stats["fallback_label"]
            return {
                int(df["message_id"].iloc[position])
                for position in range(len(df))
                if (out[column].iloc[position] != fallback)
                if df["expected_label"].iloc[position] == OUT_OF_SCOPE
                or out[column].iloc[position] != df["expected_label"].iloc[position]
            }

        self.assertNotEqual(wrong(keyword_out, keyword_stats),
                            wrong(example_out, example_stats))


class MinConfidenceFixtureTests(TextClassificationFixtureTestCase):
    NAME = "text_classification_test_03_examples_min_confidence.form.json"

    def test_the_published_accuracy_is_real(self):
        self.assertPublishedAccuracy(self.NAME)

    def test_it_rejects_both_out_of_scope_rows_as_claimed(self):
        out, stats = self.run_fixture(self.NAME)
        df = self.source_frame()

        rejected = sum(
            1 for position in range(len(df))
            if df["expected_label"].iloc[position] == OUT_OF_SCOPE
            and out[stats["output_column"]].iloc[position] == stats["fallback_label"]
        )
        self.assertEqual(f"{rejected}/2", self.fixture(self.NAME)["expected"][
            "out_of_scope_rows_rejected"
        ])

    def test_it_loses_the_number_of_genuine_rows_the_note_admits_to(self):
        expected = self.fixture(self.NAME)["expected"]["genuine_rows_lost"]
        out, stats = self.run_fixture(self.NAME)
        df = self.source_frame()

        lost = sum(
            1 for position in range(len(df))
            if df["expected_label"].iloc[position] != OUT_OF_SCOPE
            and out[stats["output_column"]].iloc[position] == stats["fallback_label"]
        )
        self.assertEqual(lost, expected)

    def test_the_confidences_really_do_overlap(self):
        """The note's central claim: no threshold separates in-scope from
        out-of-scope on this data, so min_confidence cannot be tuned to only
        reject the right rows. If a change to the vectoriser ever separates
        them, the note and the node's docs both need rewriting."""
        form_data = self.form_data(self.NAME)
        form_data.pop("min_confidence", None)
        out, stats = apply_text_classification(self.source_frame(), form_data)
        df = self.source_frame()

        confidence = out[f'{stats["output_column"]}_confidence']
        in_scope = [
            confidence.iloc[position] for position in range(len(df))
            if df["expected_label"].iloc[position] != OUT_OF_SCOPE
        ]
        out_of_scope = [
            confidence.iloc[position] for position in range(len(df))
            if df["expected_label"].iloc[position] == OUT_OF_SCOPE
        ]

        self.assertLess(
            min(in_scope), max(out_of_scope),
            "the confidence ranges no longer overlap — fixture 03's note and the "
            "node's documentation both claim they do",
        )


class TypeFixtureTests(TextClassificationFixtureTestCase):
    def test_binary_matches_fixture_04(self):
        self.assertStats("text_classification_test_04_binary.form.json")

    def test_binary_resolves_the_ambiguous_row_once_delivery_is_gone(self):
        """Fixture 04's note claims row 3 lands on Payment here because the tie
        it lost in fixture 01 no longer exists."""
        out, stats = self.run_fixture("text_classification_test_04_binary.form.json")

        self.assertEqual(out[stats["output_column"]].iloc[2], "Payment")

    def test_multilabel_matches_fixture_05(self):
        name = "text_classification_test_05_multilabel.form.json"
        out, stats = self.assertStats(name)
        expected = self.fixture(name)["expected"]

        column = stats["output_column"]
        self.assertEqual(json.loads(out[column].iloc[2]), expected["row_3"])
        self.assertEqual(json.loads(out[column].iloc[12]), expected["row_13"])

    def test_multilabel_gives_the_ambiguous_row_both_of_its_labels(self):
        """The argument for multilabel, in one row."""
        out, stats = self.run_fixture("text_classification_test_05_multilabel.form.json")

        self.assertEqual(
            sorted(json.loads(out[stats["output_column"]].iloc[2])),
            ["Delivery", "Payment"],
        )

    def test_renamed_output_matches_fixture_06(self):
        name = "text_classification_test_06_renamed_output.form.json"
        out, _ = self.assertStats(name)

        for column in self.fixture(name)["expected"]["columns_added"]:
            self.assertIn(column, out.columns)


class RefusalFixtureTests(TextClassificationFixtureTestCase):
    def assertRefused(self, name):
        expected = self.fixture(name)["expected"]["error"]

        with self.assertRaises(TextClassificationError) as ctx:
            self.run_fixture(name)

        self.assertEqual(str(ctx.exception), expected)

    def test_labels_without_keywords_is_refused_as_fixture_07_quotes_it(self):
        self.assertRefused("text_classification_test_07_labels_without_keywords.form.json")

    def test_binary_with_too_many_labels_is_refused_as_fixture_08_quotes_it(self):
        self.assertRefused("text_classification_test_08_binary_too_many_labels.form.json")

    def test_an_unknown_method_is_refused_as_fixture_09_quotes_it(self):
        self.assertRefused("text_classification_test_09_unknown_method.form.json")


class DeterminismTests(TextClassificationFixtureTestCase):
    def test_both_methods_give_the_same_answer_twice(self):
        """A classifier that drifted between runs would invalidate every count
        taken downstream — and every number in this fixture set."""
        for name in (
            "text_classification_test_01_keywords.form.json",
            "text_classification_test_02_examples.form.json",
        ):
            first, stats = self.run_fixture(name)
            second, _ = self.run_fixture(name)
            self.assertEqual(
                list(first[stats["output_column"]]),
                list(second[stats["output_column"]]),
                name,
            )
