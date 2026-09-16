"""
The Entity Recognition test-data fixtures shipped with the frontend.

ruzivoflow-web/src/test-data/text-ai/ner holds news_snippets.json and a set of
.form.json files, and those files publish numbers: 24 of 33 entities on the
defaults, 28 with five custom phrases, 6 once a Text Cleaner has lowercased the
corpus. They also publish, by name, every one of the nine misses.

Those numbers are the argument the fixtures make — that the shape of the misses
tells you which lever to reach for, and that lowercasing upstream costs far
more than the entity count suggests. A fixture that documents a model's limits
is only useful while it is still true about them, so every claim is measured
here rather than described.

Fixture 09 is the one worth protecting most. If a future pipeline started
getting "Strive Masiyiwa" right, the fixture telling people they need custom
phrases for local names would be the thing that is now wrong, and this file is
what notices.

Everything runs against the real spaCy pipeline, so the tests skip rather than
fail on a machine without it. Nothing here needs a network or an API key.
"""
import json
from pathlib import Path
from unittest import skipUnless

import pandas as pd
from django.test import SimpleTestCase

import node_editor
from node_editor.utils.text_ai.ner import (
    DEFAULT_ENTITY_TYPES,
    DEFAULT_SPACY_MODEL,
    ENTITY_TYPES,
    OUTPUT_MODES,
    _MODEL_CACHE,
    NERError,
    apply_ner,
)

_API_ROOT = Path(node_editor.__file__).resolve().parent.parent
FIXTURE_DIR = (
    _API_ROOT.parent / "ruzivoflow-web" / "src" / "test-data" / "text-ai"
    / "ner"
)

SOURCE_FILE = "news_snippets.json"
PIPELINE_FILE = "ner_test_00_full_pipeline.json"

DEFAULTS = "ner_test_01_defaults.form.json"
CUSTOM = "ner_test_02_custom_phrases.form.json"
LOWERCASED = "ner_test_10_lowercased_upstream.form.json"


def _model_installed() -> bool:
    try:
        import spacy.util

        return DEFAULT_SPACY_MODEL in spacy.util.get_installed_models()
    except Exception:  # pragma: no cover - spacy absent entirely
        return False


needs_model = skipUnless(
    _model_installed(), f"{DEFAULT_SPACY_MODEL} is not installed on this machine",
)


class NERFixtureTestCase(SimpleTestCase):
    def setUp(self):
        if not FIXTURE_DIR.exists():
            self.skipTest(
                "ruzivoflow-web checkout not present alongside ruzivoflow-api; "
                "skipping test-data fixture check."
            )

    def source_rows(self):
        with open(FIXTURE_DIR / SOURCE_FILE, encoding="utf-8") as f:
            return json.load(f)

    def source_frame(self):
        """Exactly what a Read JSON node would hand over — the answer key
        column included, because that is what the fixtures describe. The node
        ignores it: resolve_text_column prefers the column called text."""
        return pd.DataFrame(self.source_rows())

    def fixture(self, name):
        with open(FIXTURE_DIR / name, encoding="utf-8") as f:
            return json.load(f)

    def form_data(self, name):
        """The fixture's settings, minus the keys that document it.

        ``upstream_text_cleaner`` describes the node in front of this one, so
        it is fixture metadata rather than a field on this form.
        """
        config = self.fixture(name)
        return {
            key: value for key, value in config.items()
            if key not in (
                "description", "expected", "node_item_id", "upstream_text_cleaner",
            )
        }

    def run_fixture(self, name, frame=None):
        frame = self.source_frame() if frame is None else frame
        return apply_ner(frame, self.form_data(name))

    def assertStats(self, name, stats=None):
        """Every key published under expected.ner_stats, measured."""
        if stats is None:
            _, stats = self.run_fixture(name)
        for key, value in (self.fixture(name)["expected"].get("ner_stats") or {}).items():
            self.assertEqual(stats[key], value, f"{name}: ner_stats.{key}")
        return stats

    def found_by_row(self, out):
        found = {}
        for _, row in out.iterrows():
            found.setdefault(int(row["article_id"]), []).append(
                (row["entity"], row["entity_type"]),
            )
        return found

    def agreement(self, out):
        """Exact (text, type) matches against the ground truth, plus what was
        missed and what came back that nobody marked."""
        found = self.found_by_row(out)
        exact = missed = extra = 0
        perfect = []
        for row in self.source_rows():
            expected = [(e["text"], e["type"]) for e in row["expected_entities"]]
            remaining = list(found.get(row["article_id"], []))
            hits = 0
            for entity in expected:
                if entity in remaining:
                    remaining.remove(entity)
                    hits += 1
            exact += hits
            missed += len(expected) - hits
            extra += len(remaining)
            if hits == len(expected) and not remaining:
                perfect.append(row["article_id"])
        return {"exact": exact, "missed": missed, "extra": extra, "perfect": perfect}

    def assertPublishedAgreement(self, name, out):
        published = self.fixture(name)["expected"]["against_expected_entities"]
        measured = self.agreement(out)

        self.assertEqual(measured["exact"], published["exact"], f"{name}: exact")
        self.assertEqual(measured["missed"], published["missed"], f"{name}: missed")
        self.assertEqual(measured["extra"], published["extra"], f"{name}: extra")
        self.assertEqual(
            published["of"],
            sum(len(row["expected_entities"]) for row in self.source_rows()),
            f"{name}: the published total is the corpus total",
        )
        if "rows_entirely_right" in published:
            self.assertEqual(
                measured["perfect"], published["rows_entirely_right"],
                f"{name}: rows entirely right",
            )
        return measured

    def assertRefused(self, name):
        with self.assertRaises(NERError) as caught:
            self.run_fixture(name)
        self.assertEqual(str(caught.exception), self.fixture(name)["expected"]["error"])


class SourceDataTests(NERFixtureTestCase):
    def test_the_source_file_is_present_and_shaped_as_documented(self):
        df = pd.DataFrame(self.source_rows())

        self.assertEqual(len(df), 16)
        self.assertEqual(
            list(df.columns), ["article_id", "feature", "expected_entities", "text"],
        )

    def test_the_article_ids_are_the_ones_the_fixtures_cite(self):
        self.assertEqual(
            [row["article_id"] for row in self.source_rows()], list(range(1, 17)),
        )

    def test_the_corpus_marks_the_documented_number_of_entities(self):
        total = sum(len(row["expected_entities"]) for row in self.source_rows())

        self.assertEqual(total, 33)

    def test_every_expected_type_is_one_the_node_can_report(self):
        """Otherwise a row could be marked with something the node has no way
        to return, and the accuracy numbers would be unreachable by design."""
        for row in self.source_rows():
            for entity in row["expected_entities"]:
                self.assertIn(entity["type"], ENTITY_TYPES, row["feature"])

    def test_every_marked_entity_really_appears_in_its_row(self):
        """A typo in the answer key would show up as a permanent miss and be
        blamed on the model."""
        for row in self.source_rows():
            for entity in row["expected_entities"]:
                self.assertIn(entity["text"], row["text"], row["feature"])

    def test_all_nine_default_types_are_exercised(self):
        marked = {
            entity["type"] for row in self.source_rows()
            for entity in row["expected_entities"]
        }

        for entity_type in DEFAULT_ENTITY_TYPES:
            self.assertIn(entity_type, marked, entity_type)

    def test_the_two_worked_examples_are_still_the_documented_sentences(self):
        rows = {row["article_id"]: row["text"] for row in self.source_rows()}

        self.assertEqual(
            rows[1], "President Emmerson Mnangagwa visited Harare on Monday.",
        )
        self.assertEqual(rows[2], "Microsoft opened an office in Johannesburg.")

    def test_two_rows_expect_nothing_at_all(self):
        empty = [
            row["article_id"] for row in self.source_rows()
            if not row["expected_entities"]
        ]

        self.assertEqual(empty, [14, 16])

    def test_the_repeated_mention_row_really_repeats(self):
        """Row 12 is what fixtures 03, 04 and 09 all point at. If it stopped
        naming Harare twice, three fixtures would be describing nothing."""
        row = next(r for r in self.source_rows() if r["article_id"] == 12)

        self.assertEqual(row["text"].count("Harare"), 2)
        self.assertEqual(len(row["expected_entities"]), 2)


@needs_model
class DefaultsFixtureTests(NERFixtureTestCase):
    def setUp(self):
        super().setUp()
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def test_01_the_defaults_produce_the_published_stats(self):
        self.assertStats(DEFAULTS)

    def test_01_the_published_accuracy_is_the_measured_one(self):
        out, _ = self.run_fixture(DEFAULTS)

        self.assertPublishedAgreement(DEFAULTS, out)

    def test_01_the_worked_examples_still_come_out_as_documented(self):
        out, _ = self.run_fixture(DEFAULTS)
        found = self.found_by_row(out)

        self.assertEqual(
            found[1],
            [("Emmerson Mnangagwa", "PERSON"), ("Harare", "LOCATION"),
             ("Monday", "DATE")],
        )
        self.assertEqual(
            found[2], [("Microsoft", "ORGANIZATION"), ("Johannesburg", "LOCATION")],
        )

    def test_01_the_added_columns_are_the_published_ones(self):
        out, _ = self.run_fixture(DEFAULTS)

        for column in self.fixture(DEFAULTS)["expected"]["columns_added"]:
            self.assertIn(column, out.columns)


@needs_model
class CustomPhraseFixtureTests(NERFixtureTestCase):
    def setUp(self):
        super().setUp()
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)
        self.out, self.stats = self.run_fixture(CUSTOM)

    def test_02_five_phrases_produce_the_published_stats(self):
        self.assertStats(CUSTOM, self.stats)

    def test_02_five_phrases_produce_the_published_accuracy(self):
        self.assertPublishedAgreement(CUSTOM, self.out)

    def test_02_the_phrases_beat_the_defaults_by_the_published_margin(self):
        published = self.fixture(CUSTOM)["expected"]["against_expected_entities"]
        baseline = self.fixture(DEFAULTS)["expected"]["against_expected_entities"]

        self.assertGreater(published["exact"], baseline["exact"])
        self.assertEqual(published["exact"] - baseline["exact"], 4)

    def test_02_one_phrase_can_earn_several_matches(self):
        """Five patterns, seven matches — the fixture explains the difference,
        so both numbers have to keep meaning what it says."""
        self.assertEqual(self.stats["custom_patterns"], 5)
        self.assertEqual(self.stats["custom_matches"], 7)

    def test_02_each_named_correction_really_lands(self):
        found = self.found_by_row(self.out)

        self.assertIn(("Tendai Mabhena", "PERSON"), found[7])
        self.assertIn(("ZWL 3,000", "MONEY"), found[8])
        self.assertIn(("Econet Wireless", "ORGANIZATION"), found[9])
        self.assertIn(("Rainbow Towers", "LOCATION"), found[4])

    def test_02_the_correction_replaces_the_model_rather_than_joining_it(self):
        """Row 7 has to return one entity for those words, not a PERSON and an
        ORGANIZATION arguing with each other."""
        found = self.found_by_row(self.out)
        mabhena = [
            entity for entity in found[7] if "Mabhena" in entity[0]
        ]

        self.assertEqual(mabhena, [("Tendai Mabhena", "PERSON")])


@needs_model
class OutputShapeFixtureTests(NERFixtureTestCase):
    def setUp(self):
        super().setUp()
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def test_03_the_column_shape_matches_what_is_published(self):
        name = "ner_test_03_columns.form.json"
        out, stats = self.run_fixture(name)
        self.assertStats(name, stats)

        self.assertEqual(list(out.columns), self.fixture(name)["expected"]["columns"])

    def test_03_row_12_is_the_published_oddity(self):
        name = "ner_test_03_columns.form.json"
        published = self.fixture(name)["expected"]["row_12"]
        out, _ = self.run_fixture(name)
        row = out[out["article_id"] == 12].iloc[0]

        self.assertEqual(int(row["entity_count"]), published["entity_count"])
        self.assertEqual(row["entity_location"], published["entity_location"])

    def test_04_the_annotated_rows_are_the_published_ones(self):
        name = "ner_test_04_annotated.form.json"
        out, stats = self.run_fixture(name)
        self.assertStats(name, stats)
        published = self.fixture(name)["expected"]
        annotated = out.set_index("article_id")["annotated_text"]

        self.assertEqual(annotated.loc[1], published["row_1"])
        self.assertEqual(annotated.loc[12], published["row_12"])

    def test_05_keeping_the_empty_rows_adds_the_published_two(self):
        name = "ner_test_05_keep_empty_rows.form.json"
        out, stats = self.run_fixture(name)
        self.assertStats(name, stats)
        published = self.fixture(name)["expected"]
        blank = out[out["entity"] == ""]

        self.assertEqual(
            sorted(int(value) for value in blank["article_id"]),
            published["two_extra_rows"],
        )
        self.assertEqual(int(blank["start_char"].iloc[0]), -1)

    def test_05_the_two_extra_rows_are_the_difference_from_the_defaults(self):
        kept, _ = self.run_fixture("ner_test_05_keep_empty_rows.form.json")
        dropped, _ = self.run_fixture(DEFAULTS)

        self.assertEqual(len(kept) - len(dropped), 2)

    def test_every_shape_reads_the_same_entities(self):
        counts = {
            mode: apply_ner(self.source_frame(), {"output_mode": mode})[1][
                "entities_found"
            ]
            for mode in OUTPUT_MODES
        }

        self.assertEqual(set(counts.values()), {32})


@needs_model
class TypeFilterFixtureTests(NERFixtureTestCase):
    def setUp(self):
        super().setUp()
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def test_06_narrowing_to_two_types_gives_the_published_count(self):
        self.assertStats("ner_test_06_people_and_companies.form.json")

    def test_07_everything_on_gives_the_published_count(self):
        self.assertStats("ner_test_07_everything_on.form.json")

    def test_07_row_14_goes_from_correctly_empty_to_the_published_noise(self):
        """The whole argument for NUMBER and ORDINAL being off by default."""
        name = "ner_test_07_everything_on.form.json"
        published = self.fixture(name)["expected"]["row_14_wakes_up"]
        out, _ = self.run_fixture(name)
        found = self.found_by_row(out)

        self.assertEqual(
            found[14], [(entry["entity"], entry["type"]) for entry in published],
        )
        self.assertNotIn(14, self.found_by_row(self.run_fixture(DEFAULTS)[0]))

    def test_08_spacy_labels_rename_without_changing_the_entities(self):
        name = "ner_test_08_spacy_labels.form.json"
        stats = self.assertStats(name)
        default_stats = self.fixture(DEFAULTS)["expected"]["ner_stats"]

        self.assertEqual(stats["entities_found"], default_stats["entities_found"])

    def test_08_every_location_on_this_data_really_is_a_gpe(self):
        """The fixture says so, and it is the reason no FAC or LOC appears."""
        spacy_stats = self.assertStats("ner_test_08_spacy_labels.form.json")
        default_stats = self.fixture(DEFAULTS)["expected"]["ner_stats"]

        self.assertEqual(
            spacy_stats["type_counts"]["GPE"],
            default_stats["type_counts"]["LOCATION"],
        )


@needs_model
class DocumentedLimitTests(NERFixtureTestCase):
    """Fixture 09 names every miss. Each group is checked separately, because
    each one recommends a different fix."""

    NAME = "ner_test_09_the_limits.form.json"

    def setUp(self):
        super().setUp()
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)
        self.found = self.found_by_row(self.run_fixture(DEFAULTS)[0])

    def expected_case(self, group, article_id):
        cases = self.fixture(self.NAME)["expected"][group]["cases"]
        return next(case for case in cases if case["article_id"] == article_id)

    def assertGroupSize(self, group):
        published = self.fixture(self.NAME)["expected"][group]

        self.assertEqual(len(published["cases"]), published["count"], group)

    def test_09_runs_and_matches_its_own_stats(self):
        self.assertStats(self.NAME)

    def test_09_every_group_counts_the_cases_it_lists(self):
        for group in (
            "not_in_the_training_data", "right_thing_wrong_type",
            "span_boundaries", "extras_that_are_not_really_wrong",
        ):
            self.assertGroupSize(group)

    def test_09_the_groups_account_for_every_miss(self):
        published = self.fixture(self.NAME)["expected"]
        misses = (
            published["not_in_the_training_data"]["count"]
            + published["right_thing_wrong_type"]["count"]
            + published["span_boundaries"]["count"]
        )

        self.assertEqual(
            misses,
            self.fixture(DEFAULTS)["expected"]["against_expected_entities"]["missed"],
        )

    def test_09_the_local_name_is_still_typed_as_an_organisation(self):
        self.assertIn(("Tendai Mabhena", "ORGANIZATION"), self.found[7])
        self.assertNotIn(("Tendai Mabhena", "PERSON"), self.found[7])

    def test_09_the_local_currency_is_still_invisible(self):
        self.assertEqual(
            [entity for entity in self.found[8] if "ZWL" in entity[0]], [],
        )

    def test_09_one_local_company_is_still_found_and_the_other_missed(self):
        """The sharpest illustration in the corpus: the same sentence, the same
        model, one hit and one miss."""
        entities = [entity for entity, _ in self.found[9]]

        self.assertIn("Delta Corporation", entities)
        self.assertNotIn("Econet Wireless", entities)

    def test_09_the_founder_is_still_missed_entirely(self):
        self.assertEqual(
            [entity for entity in self.found[10] if "Masiyiwa" in entity[0]], [],
        )

    def test_09_the_two_harares_are_still_typed_differently(self):
        """A dictionary could not produce this, and that is the point of the
        row: NER reads context."""
        harares = [entity for entity in self.found[12] if entity[0] == "Harare"]

        self.assertEqual(len(harares), 2)
        self.assertEqual({entity[1] for entity in harares}, {"LOCATION", "ORGANIZATION"})

    def test_09_the_span_boundary_cases_are_still_wrong_in_the_published_way(self):
        self.assertIn(
            ("15 in", "DATE"), self.found[5],
            "fixture 09 publishes this exact junk span",
        )
        self.assertEqual([e for e in self.found[5] if e[1] == "PRODUCT"], [])
        self.assertIn(("January to March each year", "DATE"), self.found[13])

    def test_09_the_event_is_still_read_as_an_organisation(self):
        self.assertIn(("the World Economic Forum", "ORGANIZATION"), self.found[6])
        self.assertEqual([e for e in self.found[6] if e[1] == "EVENT"], [])

    def test_09_the_model_still_gets_the_control_row_entirely_right(self):
        """Two equally unfamiliar Zimbabwean names, both correct. Without this
        the local-data story would be "it cannot see African names", which is
        not what the other rows show."""
        self.assertEqual(
            self.found[11],
            [("Ann Ncube", "PERSON"), ("Bob Moyo", "PERSON"),
             ("Bulawayo", "LOCATION")],
        )

    def test_09_the_type_filter_really_removes_the_harmless_extras(self):
        """The fix this group recommends, measured."""
        narrowed = self.fixture(
            "ner_test_06_people_and_companies.form.json",
        )["expected"]["ner_stats"]["entities_found"]

        self.assertEqual(narrowed, 12)
        self.assertLess(
            narrowed, self.fixture(DEFAULTS)["expected"]["ner_stats"]["entities_found"],
        )


@needs_model
class LowercasedUpstreamTests(NERFixtureTestCase):
    """Fixture 10, which is the reason the documentation tells people not to
    lowercase before this node."""

    def setUp(self):
        super().setUp()
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)
        frame = self.source_frame()
        frame["text"] = frame["text"].str.lower()
        self.out, self.stats = self.run_fixture(LOWERCASED, frame)

    def test_10_lowercasing_produces_the_published_stats(self):
        self.assertStats(LOWERCASED, self.stats)

    def test_10_lowercasing_costs_the_published_accuracy(self):
        self.assertPublishedAgreement(LOWERCASED, self.out)

    def test_10_the_damage_is_far_larger_than_the_entity_count_suggests(self):
        """The fixture's actual claim: nothing looks broken, and almost
        everything is wrong."""
        lowered = self.fixture(LOWERCASED)["expected"]
        normal = self.fixture(DEFAULTS)["expected"]
        count_drop = (
            normal["ner_stats"]["entities_found"] - lowered["ner_stats"]["entities_found"]
        )
        accuracy_drop = (
            normal["against_expected_entities"]["exact"]
            - lowered["against_expected_entities"]["exact"]
        )

        self.assertEqual(count_drop, 6)
        self.assertEqual(accuracy_drop, 18)

    def test_10_the_worked_example_degrades_in_the_published_way(self):
        published = self.fixture(LOWERCASED)["expected"][
            "what_happens_to_the_worked_example"
        ]["after"]
        found = self.found_by_row(self.out)

        for entity, entity_type in found[1]:
            self.assertIn(f"{entity} → {entity_type}", published)
        self.assertIn(("harare", "ORGANIZATION"), found[1])


@needs_model
class RefusalFixtureTests(NERFixtureTestCase):
    def setUp(self):
        super().setUp()
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def test_11_an_unknown_output_shape_is_refused_in_the_published_words(self):
        self.assertRefused("ner_test_11_unknown_shape.form.json")

    def test_12_a_spacy_label_as_a_type_is_refused_in_the_published_words(self):
        self.assertRefused("ner_test_12_spacy_label_as_a_type.form.json")

    def test_13_a_phrase_without_a_type_is_refused_in_the_published_words(self):
        self.assertRefused("ner_test_13_phrase_without_a_type.form.json")


class FormFixtureTests(NERFixtureTestCase):
    def test_every_form_fixture_is_valid_and_names_real_settings(self):
        forms = sorted(FIXTURE_DIR.glob("ner_test_*.form.json"))
        self.assertTrue(forms, "no Entity Recognition form fixtures found")

        for path in forms:
            config = self.fixture(path.name)
            self.assertIn("description", config, path.name)
            self.assertIn("node_item_id", config, path.name)
            self.assertIn("expected", config, path.name)
            # The one deliberate exception is the fixture whose point is a
            # shape the node does not have.
            if "unknown_shape" not in path.name:
                self.assertIn(config["output_mode"], OUTPUT_MODES, path.name)

    def test_every_fixture_either_publishes_stats_or_an_error(self):
        for path in sorted(FIXTURE_DIR.glob("ner_test_*.form.json")):
            expected = self.fixture(path.name)["expected"]
            self.assertTrue(
                ("ner_stats" in expected) != ("error" in expected),
                f"{path.name}: publishes both a result and an error, or neither",
            )

    def test_the_full_pipeline_file_lists_every_form_fixture(self):
        listed = set(self.fixture(PIPELINE_FILE)["form_files"].values())
        on_disk = {path.name for path in FIXTURE_DIR.glob("ner_test_*.form.json")}

        self.assertEqual(listed, on_disk)

    def test_the_full_pipeline_file_points_at_the_real_source(self):
        pipeline = self.fixture(PIPELINE_FILE)

        self.assertEqual(pipeline["source_file"], SOURCE_FILE)
        self.assertTrue((FIXTURE_DIR / pipeline["source_file"]).exists())

    def test_the_fixture_that_needs_an_upstream_cleaner_says_so(self):
        """Fixture 10 is unrunnable as written — the change it measures happens
        in the node in front of it, and a reader has to know that."""
        self.assertIn("upstream_text_cleaner", self.fixture(LOWERCASED))
