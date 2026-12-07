"""
Named Entity Recognition node.

Two things are worth testing hard here, and neither is the model.

The first is the layout. The same entities have to come out as one row each,
as one column per type, or marked up in place, and the row count means
something different in each. A node that silently dropped the rows where
nothing was found — which the entity table does on purpose — would be a data
loss bug in one mode and correct behaviour in another.

The second is the escape hatch. The model was trained on English news text and
is unreliable on names that do not look like it: "Tendai Mabhena" comes back as
an ORGANIZATION called "Mabhena". Custom phrases exist to correct that, so they
have to actually win over the model's own answer for the same words rather than
sitting alongside it.

The recognition itself is checked against the node's own worked examples, the
two sentences in its documentation. Those run against the real spaCy pipeline,
so they skip rather than fail on a machine without it.
"""
import io
import tempfile
from unittest import skipUnless

import pandas as pd
from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.test import SimpleTestCase, TestCase, override_settings
from wagtail.documents.models import Document

from node_editor.dispatcher import get_reader_function
from node_editor.models import Connection, Node, NodeCategory, NodeItem, Workflow
from node_editor.utils.parquet_io import (
    dataframe_to_parquet_buffer,
    get_parquet_collection,
)
from node_editor.utils.text_ai.ner import (
    COUNT_COLUMN,
    DEFAULT_ENTITY_TYPES,
    DEFAULT_SPACY_MODEL,
    ENTITY_TYPES,
    LABEL_NAMES,
    OUTPUT_MODES,
    _MODEL_CACHE,
    NERError,
    annotate,
    apply_ner,
    canonical_type,
    ner,
    resolve_entity_types,
    resolve_extra_entities,
    resolve_output_mode,
    resolve_spacy_model,
    resolve_text_column,
    text_like_columns,
)

MEDIA_ROOT = tempfile.mkdtemp()

#: The node's own worked examples, from its documentation.
MNANGAGWA = "President Emmerson Mnangagwa visited Harare on Monday."
MICROSOFT = "Microsoft opened an office in Johannesburg."

#: A sentence the model gets wrong, which is why custom phrases exist.
LOCAL = "Tendai Mabhena bought an iPhone 15 for ZWL 3,000 last Friday."


def documents():
    return pd.DataFrame({
        "doc_id": [1, 2, 3],
        "text": [MNANGAGWA, MICROSOFT, "Nothing to see here."],
    })


def _model_installed() -> bool:
    try:
        import spacy.util

        return DEFAULT_SPACY_MODEL in spacy.util.get_installed_models()
    except Exception:  # pragma: no cover - spacy absent entirely
        return False


needs_model = skipUnless(
    _model_installed(), f"{DEFAULT_SPACY_MODEL} is not installed on this machine",
)


class ResolveTests(SimpleTestCase):
    def test_the_output_mode_defaults_to_the_structured_table(self):
        self.assertEqual(resolve_output_mode({}), "entities")

    def test_every_named_output_mode_is_one_the_node_has(self):
        for mode in OUTPUT_MODES:
            self.assertEqual(resolve_output_mode({"output_mode": mode}), mode)

    def test_an_unknown_output_mode_is_named_not_ignored(self):
        with self.assertRaises(NERError) as caught:
            resolve_output_mode({"output_mode": "highlighted"})
        self.assertIn("highlighted", str(caught.exception))
        self.assertIn("entities, columns, annotated", str(caught.exception))

    def test_the_default_types_are_the_ones_people_mean_by_entities(self):
        self.assertEqual(resolve_entity_types({}), DEFAULT_ENTITY_TYPES)
        self.assertNotIn("NUMBER", DEFAULT_ENTITY_TYPES)
        self.assertNotIn("ORDINAL", DEFAULT_ENTITY_TYPES)

    def test_types_can_be_narrowed(self):
        self.assertEqual(
            resolve_entity_types({"entity_types": ["PERSON", "LOCATION"]}),
            ("PERSON", "LOCATION"),
        )

    def test_types_are_case_insensitive_and_deduplicated(self):
        self.assertEqual(
            resolve_entity_types({"entity_types": ["person", "PERSON", " person "]}),
            ("PERSON",),
        )

    def test_a_comma_separated_string_is_accepted(self):
        self.assertEqual(
            resolve_entity_types({"entity_types": "PERSON, ORGANIZATION"}),
            ("PERSON", "ORGANIZATION"),
        )

    def test_an_empty_list_falls_back_to_the_defaults(self):
        """A node configured to find nothing at all is never what anyone meant,
        and an empty result table would look like the model failing."""
        self.assertEqual(resolve_entity_types({"entity_types": []}), DEFAULT_ENTITY_TYPES)

    def test_a_type_the_node_does_not_have_is_named(self):
        with self.assertRaises(NERError) as caught:
            resolve_entity_types({"entity_types": ["PERSON", "GPE"]})
        self.assertIn('"GPE"', str(caught.exception))

    def test_spacys_own_label_is_the_likeliest_mistake_and_says_so(self):
        """GPE is what spaCy calls a city. This node calls it LOCATION, and
        someone reading spaCy's docs will reach for GPE first."""
        with self.assertRaises(NERError) as caught:
            resolve_entity_types({"entity_types": ["GPE"]})
        self.assertIn("reports spaCy's GPE as LOCATION", str(caught.exception))

    def test_a_type_list_of_the_wrong_shape_is_refused(self):
        with self.assertRaises(NERError):
            resolve_entity_types({"entity_types": 7})

    def test_custom_entities_default_to_none(self):
        self.assertEqual(resolve_extra_entities({}), ())

    def test_custom_entities_take_the_documented_shape(self):
        self.assertEqual(
            resolve_extra_entities({"extra_entities": [
                {"text": "Econet Wireless", "type": "ORGANIZATION"},
            ]}),
            (("Econet Wireless", "ORGANIZATION"),),
        )

    def test_custom_entities_also_take_the_shorthand(self):
        self.assertEqual(
            resolve_extra_entities({"extra_entities": {"Harare": "location"}}),
            (("Harare", "LOCATION"),),
        )

    def test_a_custom_type_need_not_be_one_the_node_knows(self):
        """Someone tagging their own product range wants PRODUCT_LINE, and
        refusing it would send them to a Python node to do this node's job."""
        self.assertEqual(
            resolve_extra_entities({"extra_entities": [
                {"text": "Buddie", "type": "PRODUCT_LINE"},
            ]}),
            (("Buddie", "PRODUCT_LINE"),),
        )

    def test_a_custom_phrase_without_a_type_is_refused(self):
        with self.assertRaises(NERError) as caught:
            resolve_extra_entities({"extra_entities": [{"text": "Buddie"}]})
        self.assertIn("Buddie", str(caught.exception))

    def test_repeated_custom_phrases_are_kept_once(self):
        self.assertEqual(
            len(resolve_extra_entities({"extra_entities": [
                {"text": "Harare", "type": "LOCATION"},
                {"text": "harare", "type": "LOCATION"},
            ]})),
            1,
        )

    def test_a_custom_entity_list_of_the_wrong_shape_is_refused(self):
        with self.assertRaises(NERError):
            resolve_extra_entities({"extra_entities": ["Harare"]})

    def test_the_model_name_has_to_look_like_one(self):
        self.assertEqual(resolve_spacy_model({}), DEFAULT_SPACY_MODEL)
        self.assertEqual(
            resolve_spacy_model({"spacy_model": "en_core_web_sm"}), "en_core_web_sm",
        )
        with self.assertRaises(NERError):
            resolve_spacy_model({"spacy_model": "not a model"})

    def test_the_text_column_prefers_one_called_text(self):
        df = pd.DataFrame({"body": ["a"], "text": ["b"]})

        self.assertEqual(resolve_text_column(df, {}), "text")

    def test_a_named_column_has_to_exist(self):
        with self.assertRaises(NERError) as caught:
            resolve_text_column(documents(), {"text_column": "body"})
        self.assertIn('"body"', str(caught.exception))

    def test_a_table_with_no_text_at_all_says_so(self):
        with self.assertRaises(NERError) as caught:
            resolve_text_column(pd.DataFrame({"n": [1, 2]}), {})
        self.assertIn("no text column", str(caught.exception))

    def test_text_like_columns_finds_the_prose(self):
        df = pd.DataFrame({"n": [1], "text": ["a"], "f": [1.5]})

        self.assertEqual(text_like_columns(df), ["text"])


class LabelNameTests(SimpleTestCase):
    def test_the_three_place_labels_all_become_location(self):
        """GPE, LOC and FAC are different things to a linguist and the same
        thing to someone asking "where"."""
        for label in ("GPE", "LOC", "FAC"):
            self.assertEqual(canonical_type(label), "LOCATION")

    def test_org_becomes_organization(self):
        self.assertEqual(canonical_type("ORG"), "ORGANIZATION")

    def test_the_types_the_spec_asks_for_all_exist(self):
        for name in (
            "PERSON", "ORGANIZATION", "LOCATION", "DATE", "TIME",
            "MONEY", "PERCENT", "PRODUCT", "EVENT",
        ):
            self.assertIn(name, ENTITY_TYPES)

    def test_every_mapped_name_is_a_type_the_node_offers(self):
        """Otherwise an entity could be found and then filtered out by a type
        list that has no way to name it."""
        for name in LABEL_NAMES.values():
            self.assertIn(name, ENTITY_TYPES)

    def test_an_unknown_label_passes_through(self):
        """A custom or non-English pipeline should still report something."""
        self.assertEqual(canonical_type("MEDICATION"), "MEDICATION")


class AnnotateTests(SimpleTestCase):
    def test_one_entity_is_marked_in_place(self):
        entities = [{"entity": "Harare", "entity_type": "LOCATION",
                     "start_char": 0, "end_char": 6}]

        self.assertEqual(annotate("Harare is warm", entities), "[Harare](LOCATION) is warm")

    def test_several_entities_do_not_move_each_other(self):
        """Written back to front, so an insertion cannot shift the offsets of
        the entities not yet done. Marking front to back would corrupt every
        entity after the first."""
        text = "Ann met Bob"
        entities = [
            {"entity": "Ann", "entity_type": "PERSON", "start_char": 0, "end_char": 3},
            {"entity": "Bob", "entity_type": "PERSON", "start_char": 8, "end_char": 11},
        ]

        self.assertEqual(annotate(text, entities), "[Ann](PERSON) met [Bob](PERSON)")

    def test_no_entities_leaves_the_text_alone(self):
        self.assertEqual(annotate("nothing here", []), "nothing here")


class EmptyInputTests(SimpleTestCase):
    def test_an_empty_table_says_it_is_empty(self):
        """Checked before the column is resolved: an empty frame's columns come
        back as float64 whatever they held, so resolving first would report
        "no text column" for a table whose real problem is that it is empty."""
        with self.assertRaises(NERError) as caught:
            apply_ner(pd.DataFrame({"text": []}), {})
        self.assertIn("empty", str(caught.exception))


@needs_model
class RecognitionTests(SimpleTestCase):
    """The node's own worked examples, run against the real pipeline."""

    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def found(self, text, **form):
        out, _ = apply_ner(pd.DataFrame({"text": [text]}), form)
        return list(zip(out["entity"], out["entity_type"]))

    def test_the_first_worked_example_comes_out_as_documented(self):
        self.assertEqual(
            self.found(MNANGAGWA),
            [("Emmerson Mnangagwa", "PERSON"), ("Harare", "LOCATION"),
             ("Monday", "DATE")],
        )

    def test_the_second_worked_example_comes_out_as_documented(self):
        self.assertEqual(
            self.found(MICROSOFT),
            [("Microsoft", "ORGANIZATION"), ("Johannesburg", "LOCATION")],
        )

    def test_spacys_own_labels_can_be_asked_for_instead(self):
        self.assertEqual(
            self.found(MICROSOFT, use_spacy_labels=True),
            [("Microsoft", "ORG"), ("Johannesburg", "GPE")],
        )

    def test_narrowing_the_types_drops_the_rest(self):
        self.assertEqual(
            self.found(MNANGAGWA, entity_types=["PERSON"]),
            [("Emmerson Mnangagwa", "PERSON")],
        )

    def test_the_type_filter_still_uses_this_nodes_names_with_spacy_labels_on(self):
        """Otherwise turning on spaCy labels would silently empty the result:
        the filter would be looking for LOCATION in a list of GPEs."""
        self.assertEqual(
            self.found(MICROSOFT, entity_types=["LOCATION"], use_spacy_labels=True),
            [("Johannesburg", "GPE")],
        )

    def test_entities_are_returned_in_the_order_they_appear(self):
        starts = apply_ner(pd.DataFrame({"text": [MNANGAGWA]}), {})[0]["start_char"]

        self.assertEqual(list(starts), sorted(starts))

    def test_a_row_with_no_entities_contributes_none(self):
        self.assertEqual(self.found("Nothing to see here."), [])


@needs_model
class CustomEntityTests(SimpleTestCase):
    """The escape hatch, and the reason it exists."""

    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def found(self, text, **form):
        out, stats = apply_ner(pd.DataFrame({"text": [text]}), form)
        return list(zip(out["entity"], out["entity_type"])), stats

    def test_the_model_really_does_get_the_local_name_wrong(self):
        """The premise of the whole feature, measured rather than asserted. If
        a future model got this right, the docs telling people they need custom
        phrases for local names would be the thing that is now wrong."""
        found, _ = self.found(LOCAL)

        self.assertNotIn(("Tendai Mabhena", "PERSON"), found)
        self.assertNotIn(("ZWL 3,000", "MONEY"), found)

    def test_a_custom_phrase_corrects_it(self):
        found, stats = self.found(LOCAL, extra_entities=[
            {"text": "Tendai Mabhena", "type": "PERSON"},
            {"text": "ZWL 3,000", "type": "MONEY"},
        ])

        self.assertIn(("Tendai Mabhena", "PERSON"), found)
        self.assertIn(("ZWL 3,000", "MONEY"), found)
        self.assertEqual(stats["custom_matches"], 2)

    def test_a_custom_phrase_beats_the_model_on_the_same_words(self):
        """Not just added alongside. The model finds an ORGANIZATION called
        "Mabhena" inside "Tendai Mabhena"; a correction that left it there
        would leave the table saying both things at once."""
        found, _ = self.found(LOCAL, extra_entities=[
            {"text": "Tendai Mabhena", "type": "PERSON"},
        ])
        overlapping = [entity for entity, _ in found if entity == "Mabhena"]

        self.assertEqual(overlapping, [])

    def test_custom_phrases_ignore_case_by_default(self):
        found, _ = self.found(
            "econet wireless opened an office.",
            extra_entities=[{"text": "Econet Wireless", "type": "ORGANIZATION"}],
        )

        self.assertIn(("econet wireless", "ORGANIZATION"), found)

    def test_exact_case_can_be_asked_for(self):
        found, _ = self.found(
            "econet wireless opened an office.",
            extra_entities=[{"text": "Econet Wireless", "type": "ORGANIZATION"}],
            case_sensitive=True,
        )

        self.assertNotIn(("econet wireless", "ORGANIZATION"), found)

    def test_a_custom_type_survives_the_type_filter(self):
        """Naming a phrase is a stronger statement than any type checkbox, so
        the filter does not get to remove it."""
        found, _ = self.found(
            "The Buddie bundle sold out.",
            entity_types=["PERSON"],
            extra_entities=[{"text": "Buddie", "type": "PRODUCT_LINE"}],
        )

        self.assertEqual(found, [("Buddie", "PRODUCT_LINE")])


@needs_model
class OutputShapeTests(SimpleTestCase):
    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def test_entities_mode_gives_one_row_per_entity(self):
        out, stats = apply_ner(documents(), {"output_mode": "entities"})

        self.assertEqual(len(out), 5)
        self.assertEqual(stats["entities_found"], 5)
        self.assertEqual(
            list(out.columns),
            ["doc_id", "text", "entity", "entity_type", "start_char", "end_char"],
        )

    def test_entities_mode_carries_the_whole_source_row_along(self):
        """The ids and metadata have to survive, or the entities cannot be
        joined back to what they came from."""
        out, _ = apply_ner(documents(), {"output_mode": "entities"})

        self.assertEqual(list(out["doc_id"]), [1, 1, 1, 2, 2])

    def test_entities_mode_drops_rows_that_had_none(self):
        out, stats = apply_ner(documents(), {"output_mode": "entities"})

        self.assertNotIn(3, list(out["doc_id"]))
        self.assertEqual(stats["rows_without_entities"], 1)

    def test_those_rows_can_be_kept_instead(self):
        out, _ = apply_ner(
            documents(),
            {"output_mode": "entities", "keep_rows_without_entities": True},
        )
        empty = out[out["doc_id"] == 3]

        self.assertEqual(len(empty), 1)
        self.assertEqual(empty["entity"].iloc[0], "")
        self.assertEqual(empty["start_char"].iloc[0], -1)

    def test_columns_mode_keeps_the_row_count(self):
        out, stats = apply_ner(documents(), {"output_mode": "columns"})

        self.assertEqual(len(out), 3)
        self.assertEqual(stats["output_rows"], 3)

    def test_columns_mode_names_a_column_per_type_found(self):
        out, _ = apply_ner(documents(), {"output_mode": "columns"})

        for column in (
            "entity_person", "entity_location", "entity_organization", "entity_date",
        ):
            self.assertIn(column, out.columns)
        self.assertEqual(out["entity_person"].iloc[0], "Emmerson Mnangagwa")
        self.assertEqual(out["entity_person"].iloc[2], "")

    def test_columns_mode_only_adds_columns_for_types_actually_found(self):
        """A column per available type would be sixteen mostly-empty columns."""
        out, _ = apply_ner(documents(), {"output_mode": "columns"})

        self.assertNotIn("entity_percent", out.columns)

    def test_columns_mode_counts_the_entities_per_row(self):
        out, _ = apply_ner(documents(), {"output_mode": "columns"})

        self.assertEqual(list(out[COUNT_COLUMN]), [3, 2, 0])

    def test_columns_mode_joins_several_of_one_type(self):
        out, _ = apply_ner(
            pd.DataFrame({"text": ["Ann met Bob in Harare."]}),
            {"output_mode": "columns"},
        )

        self.assertEqual(out["entity_person"].iloc[0], "Ann; Bob")

    def test_the_column_prefix_can_be_changed(self):
        out, stats = apply_ner(
            documents(), {"output_mode": "columns", "column_prefix": "found_"},
        )

        self.assertIn("found_person", out.columns)
        self.assertEqual(stats["column_prefix"], "found_")

    def test_annotated_mode_marks_the_entities_in_place(self):
        out, stats = apply_ner(documents(), {"output_mode": "annotated"})

        self.assertEqual(len(out), 3)
        self.assertEqual(
            out["annotated_text"].iloc[1],
            "[Microsoft](ORGANIZATION) opened an office in [Johannesburg](LOCATION).",
        )
        self.assertEqual(stats["output_column"], "annotated_text")

    def test_annotated_mode_leaves_the_original_text_untouched(self):
        out, _ = apply_ner(documents(), {"output_mode": "annotated"})

        self.assertEqual(list(out["text"]), list(documents()["text"]))

    def test_the_annotated_column_can_be_renamed(self):
        out, _ = apply_ner(
            documents(), {"output_mode": "annotated", "output_column": "marked"},
        )

        self.assertIn("marked", out.columns)

    def test_every_mode_reads_the_same_entities(self):
        counts = {
            mode: apply_ner(documents(), {"output_mode": mode})[1]["entities_found"]
            for mode in OUTPUT_MODES
        }

        self.assertEqual(set(counts.values()), {5})


@needs_model
class StatsTests(SimpleTestCase):
    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)
        _, self.stats = apply_ner(documents(), {})

    def test_it_reports_what_it_read_and_what_answered(self):
        self.assertEqual(self.stats["rows"], 3)
        self.assertEqual(self.stats["text_column"], "text")
        self.assertEqual(self.stats["model"], DEFAULT_SPACY_MODEL)
        self.assertEqual(self.stats["labels"], "canonical")

    def test_it_tallies_the_types(self):
        self.assertEqual(
            self.stats["type_counts"],
            {"LOCATION": 2, "PERSON": 1, "DATE": 1, "ORGANIZATION": 1},
        )

    def test_the_tally_is_ordered_by_how_often_each_type_appeared(self):
        self.assertEqual(list(self.stats["type_counts"])[0], "LOCATION")

    def test_it_separates_rows_with_entities_from_rows_without(self):
        self.assertEqual(self.stats["rows_with_entities"], 2)
        self.assertEqual(self.stats["rows_without_entities"], 1)

    def test_it_counts_unique_entities_as_well_as_mentions(self):
        _, stats = apply_ner(
            pd.DataFrame({"text": ["Harare is warm.", "Harare is busy."]}), {},
        )

        self.assertEqual(stats["entities_found"], 2)
        self.assertEqual(stats["unique_entities"], 1)

    def test_it_lists_the_entities_it_saw_most(self):
        entities = {entry["entity"] for entry in self.stats["top_entities"]}

        self.assertIn("Emmerson Mnangagwa", entities)
        self.assertTrue(all("count" in entry for entry in self.stats["top_entities"]))

    def test_it_samples_rows_with_their_entities_marked(self):
        """Reading one marked-up row tells you more about a run than any tally,
        so the panel gets one whatever output mode was chosen."""
        self.assertTrue(self.stats["samples"])
        self.assertIn("[Harare](LOCATION)", self.stats["samples"][0]["text"])

    def test_it_only_samples_rows_that_found_something(self):
        for sample in self.stats["samples"]:
            self.assertTrue(sample["entities"])


@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class NERNodeTestCase(TestCase):
    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)
        self.user = User.objects.create_user(username="reader", password="pass12345")
        self.category = NodeCategory.objects.create(
            name="Text AI", icon="text_format", header_class="bg-blue-grey-9",
        )
        self.source_node = Node.objects.create(
            name="Text Loader", category=self.category, html_id="text_loader",
            type="sourceAnchor", order=1,
        )
        self.ner_node = Node.objects.create(
            name="Entity Recognition", category=self.category,
            html_id="ner", type="sourceTargetAnchor", order=8,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")
        self.parent = NodeItem.objects.create(
            workflow=self.workflow, node=self.source_node,
            original_name="Text Loader", original_id="text_loader",
            name="Text Loader", html_id="loader1", type="sourceAnchor",
        )
        self.node_item = NodeItem.objects.create(
            workflow=self.workflow, node=self.ner_node,
            original_name="Entity Recognition", original_id="ner",
            name="Entity Recognition", html_id="ner1", type="sourceTargetAnchor",
        )

    def give_parent_data(self, df):
        buffer = dataframe_to_parquet_buffer(df)
        doc = Document.objects.create(
            title=self.parent.html_id,
            file=ContentFile(buffer.read(), name=f"{self.parent.html_id}.parquet"),
            collection=get_parquet_collection(),
        )
        self.parent.response_data = {"parquet_file_id": doc.id}
        self.parent.save(update_fields=["response_data"])
        return doc

    def connect(self):
        Connection.objects.create(
            workflow=self.workflow, sourceId=self.parent.html_id,
            targetId=self.node_item.html_id,
        )
        self.node_item.refresh_from_db()

    def output_frame(self, result):
        doc = Document.objects.get(id=result["parquet_file_id"])
        with doc.file.open("rb") as handle:
            return pd.read_parquet(io.BytesIO(handle.read()))


@needs_model
class NodeExecutionTests(NERNodeTestCase):
    def setUp(self):
        super().setUp()
        self.give_parent_data(documents())
        self.connect()

    def test_the_node_reads_its_parents_text(self):
        out = self.output_frame(ner({"node_item_id": self.node_item.id}))

        self.assertEqual(len(out), 5)
        self.assertIn("Emmerson Mnangagwa", list(out["entity"]))

    def test_the_node_reports_its_stats_for_the_panel(self):
        result = ner({"node_item_id": self.node_item.id})

        self.assertEqual(result["ner_stats"]["entities_found"], 5)
        self.assertEqual(result["text_columns_available"], ["text"])

    def test_the_node_writes_a_parquet_the_next_node_can_read(self):
        result = ner({"node_item_id": self.node_item.id})

        self.assertIn("parquet_file_id", result)
        self.assertEqual(result["stats"]["rows"], 5)

    def test_a_bad_configuration_reaches_the_user_by_name(self):
        with self.assertRaises(NERError) as caught:
            ner({"node_item_id": self.node_item.id, "output_mode": "highlighted"})
        self.assertIn("highlighted", str(caught.exception))


class NodeWiringTests(NERNodeTestCase):
    def test_the_dispatcher_knows_every_alias(self):
        for alias in ("ner", "named_entity_recognition", "extract_entities"):
            self.assertIs(get_reader_function(alias), ner)

    def test_connecting_a_parent_copies_its_columns_through(self):
        """So the panel can offer real column names before the node has run."""
        self.give_parent_data(documents())
        self.connect()

        self.assertEqual(
            self.node_item.response_data["text_columns_available"], ["text"],
        )
        self.assertEqual(self.node_item.response_data["stats"]["rows"], 3)

    def test_a_node_with_no_parent_says_so_rather_than_failing(self):
        with self.assertRaises(NERError) as caught:
            ner({"node_item_id": self.node_item.id})
        self.assertIn("Connect this node", str(caught.exception))

    def test_a_parent_that_has_not_run_says_so(self):
        self.connect()

        with self.assertRaises(NERError) as caught:
            ner({"node_item_id": self.node_item.id})
        self.assertIn("Run the parent node first", str(caught.exception))

    def test_an_unknown_node_item_is_named(self):
        with self.assertRaises(NERError) as caught:
            ner({"node_item_id": 999999})
        self.assertIn("999999", str(caught.exception))

    @needs_model
    def test_the_runner_executes_it_against_its_parents_output(self):
        """Run Workflow, not just the panel. Nothing opts this node in, because
        it costs nothing to run — unlike Text Embedding, it has no API bill
        behind it."""
        from node_editor.run_workflow.runner import run_workflow as run

        self.give_parent_data(documents())
        self.connect()
        self.node_item.formData = {"output_mode": "columns"}
        self.node_item.save(update_fields=["formData"])

        workflow_run = run(self.workflow.id, start_node_html_id=self.node_item.html_id)

        self.assertEqual(workflow_run.status, "success")
        self.node_item.refresh_from_db()
        out = self.output_frame(self.node_item.response_data)
        self.assertEqual(len(out), 3)
        self.assertEqual(out["entity_person"].iloc[0], "Emmerson Mnangagwa")
