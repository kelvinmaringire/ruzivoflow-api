"""
Text Classification node.

The node's job is to sort text into named boxes, and the interesting risk is
the quiet failure: a configuration that looks complete, runs without error, and
labels the whole table "unclassified". Most of resolve_labels exists to catch
those before the run, so most of the validation tests are about them.

The two methods are tested against the same worked example — the customer
support table from the node's own documentation — so the difference between
them is visible rather than asserted.
"""
import io
import json
import tempfile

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
from node_editor.utils.text_ai.text_classification import (
    MIN_EXAMPLES_PER_LABEL,
    TextClassificationError,
    apply_text_classification,
    assign_from_scores,
    build_keyword_matcher,
    resolve_classification_type,
    resolve_labels,
    resolve_method,
    resolve_text_column,
    resolve_threshold,
    score_with_keywords,
    text_classification,
    text_like_columns,
)

MEDIA_ROOT = tempfile.mkdtemp()

#: The table from the node's documentation, plus rows that stress it.
MESSAGES = [
    "My payment failed",
    "I cannot log in",
    "Where is my order?",
    "I want a refund",
    "The card was declined again",
    "Reset my password please",
    "Parcel still has not arrived",
    "Please return my money",
    "I like the packaging",
]

KEYWORD_LABELS = [
    {"name": "Payment", "keywords": ["payment", "card", "billing", "declined", "charge"]},
    {"name": "Account", "keywords": ["log in", "login", "password", "account", "sign in"]},
    {"name": "Delivery", "keywords": ["order", "delivery", "parcel", "shipping", "arrived"]},
    {"name": "Refund", "keywords": ["refund", "money back", "return my money", "reimburse"]},
]

EXAMPLE_LABELS = [
    {"name": "Payment", "examples": [
        "My payment failed", "The card was declined", "Billing went wrong",
        "Could not charge my card",
    ]},
    {"name": "Account", "examples": [
        "I cannot log in", "Reset my password", "My account is locked",
        "Sign in does not work",
    ]},
    {"name": "Delivery", "examples": [
        "Where is my order", "The parcel has not arrived", "Shipping is late",
        "Delivery never came",
    ]},
    {"name": "Refund", "examples": [
        "I want a refund", "Please return my money", "Give me my money back",
        "I need reimbursement",
    ]},
]


def frame():
    return pd.DataFrame({"text": MESSAGES})


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

class ResolveTests(SimpleTestCase):
    def test_the_default_method_is_keywords(self):
        self.assertEqual(resolve_method({}), "keywords")

    def test_both_methods_are_accepted(self):
        self.assertEqual(resolve_method({"method": "examples"}), "examples")
        self.assertEqual(resolve_method({"method": "KEYWORDS"}), "keywords")

    def test_an_unknown_method_is_rejected_by_name(self):
        with self.assertRaises(TextClassificationError) as ctx:
            resolve_method({"method": "magic"})

        self.assertIn("magic", str(ctx.exception))

    def test_the_default_type_is_multiclass(self):
        self.assertEqual(resolve_classification_type({}), "multiclass")

    def test_an_unknown_type_is_rejected(self):
        with self.assertRaises(TextClassificationError):
            resolve_classification_type({"classification_type": "fuzzy"})

    def test_the_threshold_is_clamped_to_a_probability(self):
        self.assertEqual(resolve_threshold({"multilabel_threshold": 5}), 1.0)
        self.assertEqual(resolve_threshold({"multilabel_threshold": -1}), 0.0)

    def test_a_column_called_text_is_preferred(self):
        df = pd.DataFrame({"source": ["a"], "text": ["b"]})

        self.assertEqual(resolve_text_column(df, {}), "text")

    def test_a_column_that_does_not_exist_is_an_error(self):
        with self.assertRaises(TextClassificationError) as ctx:
            resolve_text_column(pd.DataFrame({"text": ["a"]}), {"text_column": "body"})

        self.assertIn("body", str(ctx.exception))

    def test_text_like_columns_ignores_numeric_ones(self):
        self.assertEqual(text_like_columns(pd.DataFrame({"a": ["x"], "n": [1]})), ["a"])


class ResolveLabelTests(SimpleTestCase):
    """Every check here prevents a run that would silently label nothing."""

    def test_no_labels_at_all_is_an_error(self):
        with self.assertRaises(TextClassificationError) as ctx:
            resolve_labels({}, "keywords", "multiclass")

        self.assertIn("at least two labels", str(ctx.exception))

    def test_one_label_is_an_error(self):
        with self.assertRaises(TextClassificationError) as ctx:
            resolve_labels(
                {"labels": [{"name": "A", "keywords": ["x"]}]}, "keywords", "multiclass",
            )

        self.assertIn("at least two labels", str(ctx.exception))

    def test_a_label_with_no_name_is_an_error(self):
        with self.assertRaises(TextClassificationError) as ctx:
            resolve_labels(
                {"labels": [{"keywords": ["x"]}, {"name": "B", "keywords": ["y"]}]},
                "keywords", "multiclass",
            )

        self.assertIn("needs a name", str(ctx.exception))

    def test_duplicate_names_are_an_error(self):
        with self.assertRaises(TextClassificationError) as ctx:
            resolve_labels(
                {"labels": [
                    {"name": "A", "keywords": ["x"]}, {"name": "A", "keywords": ["y"]},
                ]},
                "keywords", "multiclass",
            )

        self.assertIn("Duplicate", str(ctx.exception))

    def test_a_label_with_no_keywords_is_named_in_the_error(self):
        """The quiet failure this whole function exists to prevent."""
        with self.assertRaises(TextClassificationError) as ctx:
            resolve_labels(
                {"labels": [{"name": "A", "keywords": ["x"]}, {"name": "B"}]},
                "keywords", "multiclass",
            )

        self.assertIn("B", str(ctx.exception))
        self.assertIn("keywords", str(ctx.exception))

    def test_binary_with_more_than_two_labels_says_how_to_fix_it(self):
        with self.assertRaises(TextClassificationError) as ctx:
            resolve_labels({"labels": KEYWORD_LABELS}, "keywords", "binary")

        self.assertIn("exactly two", str(ctx.exception))
        self.assertIn("multiclass", str(ctx.exception))

    def test_binary_with_exactly_two_labels_passes(self):
        labels = resolve_labels({"labels": KEYWORD_LABELS[:2]}, "keywords", "binary")

        self.assertEqual([label["name"] for label in labels], ["Payment", "Account"])

    def test_the_examples_method_needs_more_than_one_example(self):
        """One example fits a classifier that has memorised one sentence."""
        with self.assertRaises(TextClassificationError) as ctx:
            resolve_labels(
                {"labels": [
                    {"name": "A", "examples": ["one"]}, {"name": "B", "examples": ["two"]},
                ]},
                "examples", "multiclass",
            )

        self.assertIn(str(MIN_EXAMPLES_PER_LABEL), str(ctx.exception))
        self.assertIn("A (1)", str(ctx.exception))

    def test_keywords_are_not_required_by_the_examples_method(self):
        labels = resolve_labels({"labels": EXAMPLE_LABELS}, "examples", "multiclass")

        self.assertEqual(len(labels), 4)

    def test_a_plain_string_is_read_as_a_label_name(self):
        """An AI-written node sends the shorthand. Names alone are still not
        enough for the keywords method, but the failure has to be "these labels
        have no keywords" rather than "malformed label" — the first names the
        fix, the second sends the reader looking for a structural problem that
        is not there."""
        with self.assertRaises(TextClassificationError) as ctx:
            resolve_labels({"labels": ["Payment", "Refund"]}, "keywords", "multiclass")

        self.assertIn("no keywords", str(ctx.exception))
        self.assertIn("Payment", str(ctx.exception))

    def test_plain_string_names_are_enough_for_the_examples_method_shape_check(self):
        """Same shorthand, and the error still names the real gap."""
        with self.assertRaises(TextClassificationError) as ctx:
            resolve_labels({"labels": ["Payment", "Refund"]}, "examples", "multiclass")

        self.assertIn("no examples", str(ctx.exception))

    def test_keywords_accept_a_comma_separated_string(self):
        labels = resolve_labels(
            {"labels": [
                {"name": "A", "keywords": "x, y"}, {"name": "B", "keywords": ["z"]},
            ]},
            "keywords", "multiclass",
        )

        self.assertEqual(labels[0]["keywords"], ["x", "y"])


# --------------------------------------------------------------------------- #
# Keyword matching
# --------------------------------------------------------------------------- #

class KeywordMatchingTests(SimpleTestCase):
    def matcher(self, labels=None):
        labels = resolve_labels(
            {"labels": labels or KEYWORD_LABELS}, "keywords", "multiclass",
        )
        nlp, matcher = build_keyword_matcher(labels)
        return nlp, matcher, labels

    def test_a_multi_word_phrase_matches_as_a_phrase(self):
        """The reason spaCy is here rather than a bag of regexes."""
        nlp, matcher, labels = self.matcher()

        scores, matched = score_with_keywords("I cannot log in", nlp, matcher, labels)

        self.assertIn("log in", matched["Account"])
        self.assertGreater(scores["Account"], 0)

    def test_matching_ignores_case(self):
        nlp, matcher, labels = self.matcher()

        _, matched = score_with_keywords("I cannot LOG IN", nlp, matcher, labels)

        self.assertIn("log in", matched["Account"])

    def test_punctuation_against_a_word_does_not_hide_it(self):
        """'order?' has to match the keyword 'order'."""
        nlp, matcher, labels = self.matcher()

        scores, _ = score_with_keywords("Where is my order?", nlp, matcher, labels)

        self.assertGreater(scores["Delivery"], 0)

    def test_the_score_is_the_share_of_that_labels_keywords_found(self):
        nlp, matcher, labels = self.matcher()

        scores, _ = score_with_keywords(
            "The card was declined again", nlp, matcher, labels,
        )

        # 2 of Payment's 5 keywords: card, declined.
        self.assertAlmostEqual(scores["Payment"], 0.4)

    def test_a_label_with_one_precise_keyword_is_not_drowned_out(self):
        """Scoring by raw count would let a label with twenty vague keywords
        beat one with a single exact match."""
        nlp, matcher, labels = self.matcher([
            {"name": "Precise", "keywords": ["chargeback"]},
            {"name": "Vague", "keywords": [f"word{n}" for n in range(20)] + ["the"]},
        ])

        scores, _ = score_with_keywords(
            "the chargeback the the", nlp, matcher, labels,
        )

        self.assertGreater(scores["Precise"], scores["Vague"])

    def test_text_with_no_match_scores_zero_everywhere(self):
        nlp, matcher, labels = self.matcher()

        scores, _ = score_with_keywords("I like the packaging", nlp, matcher, labels)

        self.assertEqual(set(scores.values()), {0.0})

    def test_empty_text_scores_zero_without_running_the_matcher(self):
        nlp, matcher, labels = self.matcher()

        scores, matched = score_with_keywords("   ", nlp, matcher, labels)

        self.assertEqual(set(scores.values()), {0.0})
        self.assertEqual(matched["Payment"], [])

    def test_a_repeated_keyword_counts_once(self):
        """Otherwise a row that says "refund refund refund" would outrank a row
        that genuinely matches several distinct signals."""
        nlp, matcher, labels = self.matcher()

        once, _ = score_with_keywords("refund", nlp, matcher, labels)
        thrice, _ = score_with_keywords("refund refund refund", nlp, matcher, labels)

        self.assertEqual(once["Refund"], thrice["Refund"])


class AssignTests(SimpleTestCase):
    def test_the_highest_score_wins(self):
        assigned, confidence = assign_from_scores(
            {"A": 0.2, "B": 0.6},
            classification_type="multiclass", threshold=0.5,
            min_confidence=0.0, fallback_label="none",
        )

        self.assertEqual((assigned, confidence), ("B", 0.6))

    def test_all_zero_scores_get_the_fallback(self):
        """Picking the alphabetically first label off a row of zeros would look
        like a classification and be noise."""
        assigned, _ = assign_from_scores(
            {"A": 0.0, "B": 0.0},
            classification_type="multiclass", threshold=0.5,
            min_confidence=0.0, fallback_label="none",
        )

        self.assertEqual(assigned, "none")

    def test_a_score_below_the_minimum_confidence_gets_the_fallback(self):
        assigned, _ = assign_from_scores(
            {"A": 0.3, "B": 0.1},
            classification_type="multiclass", threshold=0.5,
            min_confidence=0.5, fallback_label="none",
        )

        self.assertEqual(assigned, "none")

    def test_ties_are_broken_on_the_label_name_so_runs_agree(self):
        first, _ = assign_from_scores(
            {"B": 0.5, "A": 0.5},
            classification_type="multiclass", threshold=0.5,
            min_confidence=0.0, fallback_label="none",
        )
        second, _ = assign_from_scores(
            {"A": 0.5, "B": 0.5},
            classification_type="multiclass", threshold=0.5,
            min_confidence=0.0, fallback_label="none",
        )

        self.assertEqual(first, second)

    def test_multilabel_returns_every_label_above_the_threshold(self):
        assigned, _ = assign_from_scores(
            {"A": 0.6, "B": 0.7, "C": 0.2},
            classification_type="multilabel", threshold=0.5,
            min_confidence=0.0, fallback_label="none",
        )

        self.assertEqual(assigned, ["B", "A"])

    def test_multilabel_returns_an_empty_list_rather_than_the_fallback(self):
        assigned, _ = assign_from_scores(
            {"A": 0.1},
            classification_type="multilabel", threshold=0.5,
            min_confidence=0.0, fallback_label="none",
        )

        self.assertEqual(assigned, [])


# --------------------------------------------------------------------------- #
# Applying it to a frame
# --------------------------------------------------------------------------- #

class KeywordMethodTests(SimpleTestCase):
    def run_it(self, **extra):
        return apply_text_classification(
            frame(), {"method": "keywords", "labels": KEYWORD_LABELS, **extra},
        )

    def test_the_documented_example_table_classifies_correctly(self):
        out, _ = self.run_it()

        self.assertEqual(list(out["label"][:4]), ["Payment", "Account", "Delivery", "Refund"])

    def test_a_row_matching_nothing_gets_the_fallback(self):
        out, stats = self.run_it()

        self.assertEqual(out["label"].iloc[8], "unclassified")
        self.assertEqual(stats["unclassified"], 1)

    def test_a_confidence_column_is_added_by_default(self):
        out, _ = self.run_it()

        self.assertIn("label_confidence", out.columns)
        self.assertEqual(out["label_confidence"].iloc[8], 0.0)

    def test_the_confidence_column_can_be_turned_off(self):
        out, _ = self.run_it(include_confidence=False)

        self.assertNotIn("label_confidence", out.columns)

    def test_the_output_column_can_be_renamed(self):
        out, _ = self.run_it(output_column="category")

        self.assertIn("category", out.columns)
        self.assertIn("category_confidence", out.columns)

    def test_the_fallback_label_can_be_renamed(self):
        out, stats = self.run_it(fallback_label="other")

        self.assertEqual(out["label"].iloc[8], "other")
        self.assertEqual(stats["fallback_label"], "other")

    def test_the_stats_count_every_label(self):
        _, stats = self.run_it()

        self.assertEqual(stats["label_counts"]["Payment"], 2)
        self.assertEqual(stats["rows"], 9)
        self.assertEqual(stats["method"], "keywords")

    def test_the_sample_shows_which_keywords_fired(self):
        """The difference between "it said Payment" and knowing why."""
        _, stats = self.run_it()

        self.assertEqual(stats["sample"]["label"], "Payment")
        self.assertIn("payment", stats["sample"]["matched_keywords"])

    def test_the_same_input_always_gives_the_same_answer(self):
        first, _ = self.run_it()
        second, _ = self.run_it()

        self.assertEqual(list(first["label"]), list(second["label"]))

    def test_the_input_column_is_left_alone(self):
        out, _ = self.run_it()

        self.assertEqual(list(out["text"]), MESSAGES)


class ExampleMethodTests(SimpleTestCase):
    def run_it(self, **extra):
        return apply_text_classification(
            frame(), {"method": "examples", "labels": EXAMPLE_LABELS, **extra},
        )

    def test_the_documented_example_table_classifies_correctly(self):
        out, _ = self.run_it()

        self.assertEqual(list(out["label"][:4]), ["Payment", "Account", "Delivery", "Refund"])

    def test_it_generalises_past_the_exact_training_wording(self):
        """'Parcel still has not arrived' is not one of the examples."""
        out, _ = self.run_it()

        self.assertEqual(out["label"].iloc[6], "Delivery")

    def test_it_reports_how_many_examples_it_trained_on(self):
        _, stats = self.run_it()

        self.assertEqual(stats["training_examples"], 16)

    def test_it_always_picks_something_unless_told_otherwise(self):
        """The documented trade-off against the keywords method: an unrelated
        row still gets a label."""
        out, stats = self.run_it()

        self.assertNotEqual(out["label"].iloc[8], "unclassified")
        self.assertEqual(stats["unclassified"], 0)

    def test_a_minimum_confidence_gives_it_a_way_to_say_it_does_not_know(self):
        out, stats = self.run_it(min_confidence=0.4)

        self.assertEqual(out["label"].iloc[8], "unclassified")
        self.assertGreaterEqual(stats["unclassified"], 1)

    def test_the_same_input_always_gives_the_same_answer(self):
        first, _ = self.run_it()
        second, _ = self.run_it()

        self.assertEqual(list(first["label"]), list(second["label"]))


class ClassificationTypeTests(SimpleTestCase):
    def test_binary_uses_exactly_two_labels(self):
        out, stats = apply_text_classification(frame(), {
            "method": "keywords",
            "classification_type": "binary",
            "labels": KEYWORD_LABELS[:2],
        })

        self.assertEqual(stats["labels"], ["Payment", "Account"])
        self.assertEqual(set(out["label"]) - {"unclassified"}, {"Payment", "Account"})

    def test_multilabel_writes_a_json_list_and_a_score_map(self):
        out, stats = apply_text_classification(frame(), {
            "method": "keywords",
            "classification_type": "multilabel",
            "labels": KEYWORD_LABELS,
            "multilabel_threshold": 0.2,
        })

        self.assertEqual(json.loads(out["label"].iloc[0]), ["Payment"])
        self.assertIn("label_scores", out.columns)
        self.assertIn("Payment", json.loads(out["label_scores"].iloc[0]))
        self.assertEqual(stats["multilabel_threshold"], 0.2)

    def test_multilabel_gives_an_empty_list_when_nothing_matches(self):
        out, _ = apply_text_classification(frame(), {
            "method": "keywords",
            "classification_type": "multilabel",
            "labels": KEYWORD_LABELS,
            "multilabel_threshold": 0.2,
        })

        self.assertEqual(json.loads(out["label"].iloc[8]), [])

    def test_a_lower_threshold_assigns_more_labels(self):
        def total(threshold):
            out, _ = apply_text_classification(frame(), {
                "method": "keywords",
                "classification_type": "multilabel",
                "labels": KEYWORD_LABELS,
                "multilabel_threshold": threshold,
            })
            return sum(len(json.loads(value)) for value in out["label"])

        self.assertGreaterEqual(total(0.1), total(0.5))


class MlIntegrationTests(SimpleTestCase):
    def test_the_label_column_is_the_shape_train_wants_as_a_target(self):
        """The documented integration: classify to create labels, then train a
        real model on them. Train reads a plain column of class names."""
        out, stats = apply_text_classification(
            frame(), {"method": "keywords", "labels": KEYWORD_LABELS},
        )

        target = out[stats["output_column"]]
        self.assertTrue(pd.api.types.is_object_dtype(target) or
                        pd.api.types.is_string_dtype(target))
        self.assertFalse(target.isna().any(), "Train cannot use a target with nulls")
        self.assertGreater(target.nunique(), 1, "a target needs more than one class")


# --------------------------------------------------------------------------- #
# The node
# --------------------------------------------------------------------------- #

@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class TextClassificationNodeTestCase(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="classify", password="pass12345")
        self.category = NodeCategory.objects.create(
            name="Text AI", icon="text_format", header_class="bg-blue-grey-9",
        )
        self.source_node = Node.objects.create(
            name="Text Loader", category=self.category, html_id="text_loader",
            type="sourceAnchor", order=1,
        )
        self.classify_node = Node.objects.create(
            name="Text Classification", category=self.category,
            html_id="text_classification", type="sourceTargetAnchor", order=5,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")
        self.parent = NodeItem.objects.create(
            workflow=self.workflow, node=self.source_node,
            original_name="Text Loader", original_id="text_loader",
            name="Text Loader", html_id="loader1", type="sourceAnchor",
        )
        self.node_item = NodeItem.objects.create(
            workflow=self.workflow, node=self.classify_node,
            original_name="Text Classification", original_id="text_classification",
            name="Text Classification", html_id="classify1", type="sourceTargetAnchor",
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

    def form_data(self, **extra):
        return {"node_item_id": self.node_item.id, **extra}

    def output_frame(self, result):
        doc = Document.objects.get(id=result["parquet_file_id"])
        with doc.file.open("rb") as handle:
            return pd.read_parquet(io.BytesIO(handle.read()))


class NodeExecutionTests(TextClassificationNodeTestCase):
    def setUp(self):
        super().setUp()
        self.give_parent_data(frame())
        self.connect()

    def run_node(self, **extra):
        return text_classification(
            self.form_data(method="keywords", labels=KEYWORD_LABELS, **extra),
        )

    def test_the_node_classifies_its_parents_text(self):
        out = self.output_frame(self.run_node())

        self.assertEqual(list(out["label"][:4]), ["Payment", "Account", "Delivery", "Refund"])

    def test_the_result_reports_the_label_counts(self):
        result = self.run_node()

        self.assertEqual(result["classification_stats"]["rows"], 9)
        self.assertEqual(result["classification_stats"]["unclassified"], 1)

    def test_a_worked_example_comes_back_for_the_panel(self):
        result = self.run_node()

        self.assertEqual(result["sample"]["label"], "Payment")
        self.assertIn("payment", result["sample"]["matched_keywords"])

    def test_the_sample_is_not_left_duplicated_inside_the_stats(self):
        """It is lifted out so the panel reads it from one place."""
        result = self.run_node()

        self.assertNotIn("sample", result["classification_stats"])

    def test_the_available_text_columns_are_reported_for_the_picker(self):
        self.assertEqual(self.run_node()["text_columns_available"], ["text"])

    def test_a_parquet_is_written_for_the_next_node(self):
        result = self.run_node()

        doc = Document.objects.get(id=result["parquet_file_id"])
        self.assertEqual(doc.title, self.node_item.html_id)
        self.assertEqual(doc.collection.name, "Parquet")

    def test_re_running_reuses_the_same_document(self):
        first = self.run_node()
        second = self.run_node()

        self.assertEqual(first["parquet_file_id"], second["parquet_file_id"])

    def test_the_input_data_is_never_modified(self):
        self.run_node()

        parent_doc = Document.objects.get(id=self.parent.response_data["parquet_file_id"])
        with parent_doc.file.open("rb") as handle:
            original = pd.read_parquet(io.BytesIO(handle.read()))
        self.assertNotIn("label", original.columns)

    def test_an_unusable_label_set_fails_the_node_with_a_readable_message(self):
        with self.assertRaises(TextClassificationError) as ctx:
            text_classification(self.form_data(
                method="keywords",
                labels=[{"name": "A", "keywords": ["x"]}, {"name": "B"}],
            ))

        self.assertIn("no keywords", str(ctx.exception))


class NodeWiringTests(TextClassificationNodeTestCase):
    def test_a_node_with_no_parent_says_so(self):
        with self.assertRaises(TextClassificationError) as ctx:
            text_classification(self.form_data(method="keywords", labels=KEYWORD_LABELS))

        self.assertIn("Connect this node", str(ctx.exception))

    def test_a_parent_that_has_not_run_says_so(self):
        self.connect()

        with self.assertRaises(TextClassificationError) as ctx:
            text_classification(self.form_data(method="keywords", labels=KEYWORD_LABELS))

        self.assertIn("Run the parent node first", str(ctx.exception))

    def test_connecting_copies_the_parent_frame_through(self):
        self.give_parent_data(pd.DataFrame({"text": ["Hello"], "score": [1]}))

        self.connect()

        response = self.node_item.response_data
        self.assertEqual(response["stats"]["column_names"], ["text", "score"])
        self.assertEqual(response["text_columns_available"], ["text"])

    def test_the_node_is_registered_in_the_dispatcher(self):
        self.assertIs(get_reader_function("text_classification"), text_classification)

    def test_the_runner_executes_it_against_its_parents_output(self):
        from node_editor.run_workflow.runner import run_workflow as run

        self.give_parent_data(frame())
        self.connect()
        self.node_item.formData = {"method": "keywords", "labels": KEYWORD_LABELS}
        self.node_item.save(update_fields=["formData"])

        workflow_run = run(self.workflow.id, start_node_html_id=self.node_item.html_id)

        self.assertEqual(workflow_run.status, "success")
        self.node_item.refresh_from_db()
        out = self.output_frame(self.node_item.response_data)
        self.assertEqual(out["label"].iloc[0], "Payment")
