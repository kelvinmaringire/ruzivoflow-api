"""
Sentiment Analysis node.

A lexicon scorer is easy to write and easy to get subtly wrong, and the wrong
version still produces plausible-looking labels — which is why the grammar
cases get most of the attention here. "Not great" must not score like "great";
"absolutely terrible" must outrank "terrible"; and a contrastive "but" must let
the second clause carry the sentence.

The calibration constants are tested through their consequences rather than by
value. Asserting _SQUASH_ALPHA == 0.75 would pass forever and mean nothing;
asserting that "the service was terrible" comes back Negative is the property
that was actually broken when the constant was wrong.

Everything runs against the real spaCy pipeline, so the tests skip rather than
fail on a machine without it — the same guard the embedding node uses.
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
from node_editor.utils.text_ai.sentiment_analysis import (
    DEFAULT_NEUTRAL_BAND,
    DEFAULT_SPACY_MODEL,
    FIVE_LABELS,
    SENTIMENT_LEXICON,
    THREE_LABELS,
    SentimentAnalysisError,
    _MODEL_CACHE,
    apply_sentiment_analysis,
    confidence_for,
    label_for,
    resolve_band,
    resolve_lexicon,
    resolve_scale,
    resolve_spacy_model,
    resolve_text_column,
    sentiment_analysis,
    squash,
    text_like_columns,
)

MEDIA_ROOT = tempfile.mkdtemp()


def _model_installed() -> bool:
    try:
        import spacy.util

        return DEFAULT_SPACY_MODEL in spacy.util.get_installed_models()
    except Exception:  # pragma: no cover - spacy absent entirely
        return False


needs_model = skipUnless(
    _model_installed(), f"{DEFAULT_SPACY_MODEL} is not installed on this machine",
)


def score(text, **form_data):
    """The label, confidence and polarity for one string."""
    out, _ = apply_sentiment_analysis(pd.DataFrame({"text": [text]}), form_data)
    return (
        out["sentiment"].iloc[0],
        out["sentiment_score"].iloc[0],
        out["sentiment_polarity"].iloc[0],
    )


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

class ResolveTests(SimpleTestCase):
    def test_the_default_scale_is_three_point(self):
        self.assertEqual(resolve_scale({}), "three")

    def test_both_scales_are_accepted(self):
        self.assertEqual(resolve_scale({"scale": "five"}), "five")
        self.assertEqual(resolve_scale({"scale": "THREE"}), "three")

    def test_an_unknown_scale_is_rejected_by_name(self):
        with self.assertRaises(SentimentAnalysisError) as ctx:
            resolve_scale({"scale": "seven"})

        self.assertIn("seven", str(ctx.exception))

    def test_bands_are_clamped_to_a_polarity(self):
        self.assertEqual(resolve_band({"neutral_band": 5}, "neutral_band", 0.25), 1.0)
        self.assertEqual(resolve_band({"neutral_band": -1}, "neutral_band", 0.25), 0.0)

    def test_a_non_numeric_band_falls_back_to_the_default(self):
        self.assertEqual(
            resolve_band({"neutral_band": "wide"}, "neutral_band", 0.25), 0.25,
        )

    def test_something_that_is_not_a_model_name_is_rejected(self):
        with self.assertRaises(SentimentAnalysisError) as ctx:
            resolve_spacy_model({"spacy_model": "the medium english one"})

        self.assertIn("the medium english one", str(ctx.exception))

    def test_a_column_called_text_is_preferred(self):
        df = pd.DataFrame({"source": ["a"], "text": ["b"]})

        self.assertEqual(resolve_text_column(df, {}), "text")

    def test_a_column_that_does_not_exist_is_an_error(self):
        with self.assertRaises(SentimentAnalysisError) as ctx:
            resolve_text_column(pd.DataFrame({"text": ["a"]}), {"text_column": "body"})

        self.assertIn("body", str(ctx.exception))

    def test_a_frame_with_no_text_is_an_error(self):
        with self.assertRaises(SentimentAnalysisError):
            resolve_text_column(pd.DataFrame({"n": [1]}), {})

    def test_text_like_columns_ignores_numeric_ones(self):
        self.assertEqual(text_like_columns(pd.DataFrame({"a": ["x"], "n": [1]})), ["a"])


class LexiconTests(SimpleTestCase):
    def test_the_builtin_lexicon_is_returned_when_nothing_is_added(self):
        self.assertEqual(resolve_lexicon({}), dict(SENTIMENT_LEXICON))

    def test_every_builtin_valence_is_a_real_polarity(self):
        for word, valence in SENTIMENT_LEXICON.items():
            self.assertGreaterEqual(valence, -1.0, word)
            self.assertLessEqual(valence, 1.0, word)
            self.assertNotEqual(valence, 0.0, f'{word} carries no sentiment')

    def test_the_builtin_lexicon_has_both_directions(self):
        self.assertTrue(any(v > 0 for v in SENTIMENT_LEXICON.values()))
        self.assertTrue(any(v < 0 for v in SENTIMENT_LEXICON.values()))

    def test_a_domain_word_can_be_added(self):
        lexicon = resolve_lexicon({"extra_lexicon": {"chargeback": -0.8}})

        self.assertEqual(lexicon["chargeback"], -0.8)

    def test_a_domain_word_overrides_the_builtin_one(self):
        """"sick" is praise in some registers. Merging rather than replacing
        would make that impossible to express."""
        lexicon = resolve_lexicon({"extra_lexicon": {"terrible": 0.9}})

        self.assertEqual(lexicon["terrible"], 0.9)

    def test_added_scores_are_clamped(self):
        lexicon = resolve_lexicon({"extra_lexicon": {"amazing": 40}})

        self.assertEqual(lexicon["amazing"], 1.0)

    def test_a_non_numeric_score_is_rejected_by_name(self):
        with self.assertRaises(SentimentAnalysisError) as ctx:
            resolve_lexicon({"extra_lexicon": {"wicked": "very good"}})

        self.assertIn("wicked", str(ctx.exception))

    def test_a_lexicon_that_is_not_a_map_is_rejected(self):
        with self.assertRaises(SentimentAnalysisError):
            resolve_lexicon({"extra_lexicon": ["good", "bad"]})


class LabelAndConfidenceTests(SimpleTestCase):
    def test_the_neutral_band_decides_neutral(self):
        self.assertEqual(label_for(0.1, "three", 0.25, 0.72), "Neutral")
        self.assertEqual(label_for(0.3, "three", 0.25, 0.72), "Positive")
        self.assertEqual(label_for(-0.3, "three", 0.25, 0.72), "Negative")

    def test_the_three_point_scale_never_returns_a_very_label(self):
        for polarity in (-1.0, -0.5, 0.0, 0.5, 1.0):
            self.assertIn(label_for(polarity, "three", 0.25, 0.72), THREE_LABELS)

    def test_the_five_point_scale_adds_the_very_labels(self):
        self.assertEqual(label_for(0.9, "five", 0.25, 0.72), "Very Positive")
        self.assertEqual(label_for(-0.9, "five", 0.25, 0.72), "Very Negative")
        self.assertEqual(label_for(0.5, "five", 0.25, 0.72), "Positive")

    def test_every_five_point_label_is_reachable(self):
        produced = {
            label_for(polarity, "five", 0.25, 0.72)
            for polarity in (-0.9, -0.4, 0.0, 0.4, 0.9)
        }

        self.assertEqual(produced, set(FIVE_LABELS))

    def test_squashing_keeps_polarity_inside_the_scale(self):
        for total in (-50.0, -1.0, 0.0, 1.0, 50.0):
            self.assertGreaterEqual(squash(total), -1.0)
            self.assertLessEqual(squash(total), 1.0)

    def test_squashing_preserves_direction_and_order(self):
        self.assertLess(squash(0.5), squash(1.5))
        self.assertGreater(squash(-0.5), squash(-1.5))
        self.assertEqual(squash(0.0), 0.0)

    def test_confidence_is_highest_for_a_perfectly_neutral_row(self):
        self.assertEqual(confidence_for(0.0, "Neutral", 0.25), 1.0)

    def test_confidence_never_leaves_the_half_to_one_range(self):
        for polarity in (-1.0, -0.3, 0.0, 0.3, 1.0):
            for label in ("Neutral", "Positive", "Negative"):
                value = confidence_for(polarity, label, 0.25)
                self.assertGreaterEqual(value, 0.5)
                self.assertLessEqual(value, 1.0)

    def test_a_stronger_polarity_is_more_confident(self):
        self.assertGreater(
            confidence_for(0.9, "Positive", 0.25), confidence_for(0.3, "Positive", 0.25),
        )


# --------------------------------------------------------------------------- #
# Scoring, against the real pipeline
# --------------------------------------------------------------------------- #

@needs_model
class WorkedExampleTests(SimpleTestCase):
    """The examples from the node's own specification."""

    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def test_i_absolutely_love_this_product_is_positive(self):
        self.assertEqual(score("I absolutely love this product")[0], "Positive")

    def test_the_service_was_terrible_is_negative(self):
        """The case that broke when the squash constant was carried over from
        VADER, whose lexicon runs on a four times wider scale. It came back
        Neutral, which is exactly the kind of plausible-looking wrong answer a
        sentiment node must not give."""
        self.assertEqual(score("The service was terrible")[0], "Negative")

    def test_excellent_service_is_positive(self):
        self.assertEqual(score("Excellent service")[0], "Positive")

    def test_it_was_okay_is_neutral(self):
        """The canonical lukewarm review. If this reads Positive the whole
        neutral band is mis-set."""
        self.assertEqual(score("It was okay")[0], "Neutral")

    def test_terrible_experience_is_negative(self):
        self.assertEqual(score("Terrible experience")[0], "Negative")


@needs_model
class NegationTests(SimpleTestCase):
    """Why the parser is here rather than a word window."""

    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def test_not_flips_the_word_it_attaches_to(self):
        plain = score("I love this product")
        negated = score("I do not love this product")

        self.assertEqual(plain[0], "Positive")
        self.assertEqual(negated[0], "Negative")

    def test_a_negated_positive_is_milder_than_the_bare_negative(self):
        """"not great" is a lukewarm complaint, not the mirror of "great"."""
        negated = score("This is not great")
        outright = score("This is terrible")

        self.assertLess(abs(negated[2]), abs(outright[2]))

    def test_a_double_negative_reads_positive(self):
        self.assertEqual(score("This is not bad at all")[0], "Positive")

    def test_a_lexical_negator_works_as_well_as_the_parsed_one(self):
        """"no problem" carries no dep_="neg" tag — the negator is a
        determiner, so it has to be caught by word as well as by tag."""
        self.assertEqual(score("No problem at all")[0], "Positive")

    def test_negation_reaches_a_verb_it_is_not_adjacent_to(self):
        self.assertEqual(score("I would not recommend this")[0], "Negative")


@needs_model
class IntensifierTests(SimpleTestCase):
    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def test_an_intensifier_amplifies(self):
        self.assertGreater(abs(score("absolutely terrible")[2]),
                           abs(score("terrible")[2]))

    def test_a_diminisher_damps(self):
        self.assertLess(abs(score("slightly annoying")[2]), abs(score("annoying")[2]))

    def test_very_good_outranks_good(self):
        self.assertGreater(score("very good")[2], score("good")[2])


@needs_model
class EmphasisTests(SimpleTestCase):
    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def test_shouting_amplifies(self):
        self.assertGreater(score("GOOD")[2], score("good")[2])

    def test_exclamation_marks_amplify(self):
        self.assertGreater(score("good!!!")[2], score("good")[2])

    def test_exclamation_marks_make_a_complaint_angrier_not_happier(self):
        """The boost scales what is already there rather than adding a
        direction of its own."""
        self.assertLess(score("terrible!!!")[2], score("terrible")[2])


@needs_model
class ContrastTests(SimpleTestCase):
    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def test_the_clause_after_but_carries_the_sentence(self):
        self.assertEqual(
            score("The food was great but the service was appalling")[0], "Negative",
        )

    def test_and_it_works_in_the_other_direction(self):
        self.assertEqual(
            score("The delivery was slow but the product is excellent")[0], "Positive",
        )


@needs_model
class ScaleTests(SimpleTestCase):
    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def test_one_strong_word_is_negative_not_very_negative(self):
        """The five-point scale is only worth having if "Very" means
        something. A band low enough to catch every ordinary complaint would
        make it a relabelled three-point scale."""
        self.assertEqual(score("The service was terrible", scale="five")[0], "Negative")

    def test_an_intensified_complaint_is_very_negative(self):
        self.assertEqual(score("absolutely terrible", scale="five")[0], "Very Negative")

    def test_an_intensified_compliment_is_very_positive(self):
        self.assertEqual(
            score("I absolutely love this product", scale="five")[0], "Very Positive",
        )

    def test_raising_the_neutral_band_puts_more_rows_on_the_fence(self):
        self.assertEqual(score("good")[0], "Positive")
        self.assertEqual(score("good", neutral_band=0.9)[0], "Neutral")


@needs_model
class ApplyTests(SimpleTestCase):
    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def frame(self):
        return pd.DataFrame({
            "text": [
                "Excellent service", "It was okay", "Terrible experience",
                "The package arrived on Tuesday", "",
            ],
            "rating": [5, 3, 1, 3, 3],
        })

    def test_the_three_output_columns_are_added(self):
        out, _ = apply_sentiment_analysis(self.frame(), {})

        for column in ("sentiment", "sentiment_score", "sentiment_polarity"):
            self.assertIn(column, out.columns)

    def test_the_score_and_polarity_columns_can_be_turned_off(self):
        out, _ = apply_sentiment_analysis(
            self.frame(), {"include_score": False, "include_polarity": False},
        )

        self.assertIn("sentiment", out.columns)
        self.assertNotIn("sentiment_score", out.columns)
        self.assertNotIn("sentiment_polarity", out.columns)

    def test_the_output_column_can_be_renamed(self):
        out, _ = apply_sentiment_analysis(self.frame(), {"output_column": "mood"})

        self.assertIn("mood", out.columns)
        self.assertIn("mood_score", out.columns)
        self.assertIn("mood_polarity", out.columns)

    def test_the_stats_count_every_label_on_the_scale(self):
        _, stats = apply_sentiment_analysis(self.frame(), {})

        self.assertEqual(set(stats["label_counts"]), set(THREE_LABELS))
        self.assertEqual(stats["rows"], 5)

    def test_the_five_point_stats_count_all_five(self):
        _, stats = apply_sentiment_analysis(self.frame(), {"scale": "five"})

        self.assertEqual(set(stats["label_counts"]), set(FIVE_LABELS))

    def test_rows_with_no_sentiment_word_are_counted(self):
        """Those rows are Neutral by default rather than by measurement, and a
        table full of them means the lexicon does not cover this vocabulary."""
        _, stats = apply_sentiment_analysis(self.frame(), {})

        self.assertEqual(stats["rows_without_sentiment_words"], 2)

    def test_an_empty_row_is_neutral_rather_than_an_error(self):
        out, _ = apply_sentiment_analysis(self.frame(), {})

        self.assertEqual(out["sentiment"].iloc[4], "Neutral")

    def test_a_null_cell_is_handled(self):
        out, _ = apply_sentiment_analysis(pd.DataFrame({"text": ["good", None]}), {})

        self.assertEqual(out["sentiment"].iloc[1], "Neutral")

    def test_the_mean_polarity_is_reported_for_charting(self):
        _, stats = apply_sentiment_analysis(self.frame(), {})

        self.assertIsInstance(stats["mean_polarity"], float)

    def test_the_sample_names_the_words_that_drove_the_score(self):
        _, stats = apply_sentiment_analysis(self.frame(), {})

        terms = [term["lemma"] for term in stats["sample"]["terms"]]
        self.assertIn("excellent", terms)

    def test_the_most_common_sentiment_words_are_reported(self):
        _, stats = apply_sentiment_analysis(self.frame(), {})

        self.assertTrue(stats["top_terms"])

    def test_a_domain_word_changes_the_answer(self):
        df = pd.DataFrame({"text": ["That trick was sick"]})

        plain, _ = apply_sentiment_analysis(df, {})
        tuned, _ = apply_sentiment_analysis(df, {"extra_lexicon": {"sick": 0.8}})

        self.assertEqual(plain["sentiment"].iloc[0], "Neutral")
        self.assertEqual(tuned["sentiment"].iloc[0], "Positive")

    def test_the_input_column_is_left_alone(self):
        original = list(self.frame()["text"])

        out, _ = apply_sentiment_analysis(self.frame(), {})

        self.assertEqual(list(out["text"]), original)

    def test_the_same_input_always_gives_the_same_answer(self):
        first, _ = apply_sentiment_analysis(self.frame(), {})
        second, _ = apply_sentiment_analysis(self.frame(), {})

        self.assertEqual(list(first["sentiment"]), list(second["sentiment"]))


class MissingModelTests(SimpleTestCase):
    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def test_an_uninstalled_model_names_the_install_command(self):
        """The node's one failure a user cannot fix from the panel, so it has
        to say what an administrator should run."""
        with self.assertRaises(SentimentAnalysisError) as ctx:
            apply_sentiment_analysis(
                pd.DataFrame({"text": ["good"]}),
                {"spacy_model": "en_core_web_trf_nonexistent"},
            )

        message = str(ctx.exception)
        self.assertIn("python -m spacy download", message)
        self.assertIn("en_core_web_trf_nonexistent", message)


# --------------------------------------------------------------------------- #
# The node
# --------------------------------------------------------------------------- #

@needs_model
@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class SentimentNodeTestCase(TestCase):
    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)
        self.user = User.objects.create_user(username="mood", password="pass12345")
        self.category = NodeCategory.objects.create(
            name="Text AI", icon="text_format", header_class="bg-blue-grey-9",
        )
        self.source_node = Node.objects.create(
            name="Text Loader", category=self.category, html_id="text_loader",
            type="sourceAnchor", order=1,
        )
        self.sentiment_node = Node.objects.create(
            name="Sentiment Analysis", category=self.category,
            html_id="sentiment_analysis", type="sourceTargetAnchor", order=6,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")
        self.parent = NodeItem.objects.create(
            workflow=self.workflow, node=self.source_node,
            original_name="Text Loader", original_id="text_loader",
            name="Text Loader", html_id="loader1", type="sourceAnchor",
        )
        self.node_item = NodeItem.objects.create(
            workflow=self.workflow, node=self.sentiment_node,
            original_name="Sentiment Analysis", original_id="sentiment_analysis",
            name="Sentiment Analysis", html_id="mood1", type="sourceTargetAnchor",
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


class NodeExecutionTests(SentimentNodeTestCase):
    def setUp(self):
        super().setUp()
        self.give_parent_data(pd.DataFrame({
            "text": ["Excellent service", "Terrible experience", "It was okay"],
        }))
        self.connect()

    def test_the_node_scores_its_parents_text(self):
        out = self.output_frame(sentiment_analysis(self.form_data()))

        self.assertEqual(
            list(out["sentiment"]), ["Positive", "Negative", "Neutral"],
        )

    def test_the_result_reports_the_distribution(self):
        result = sentiment_analysis(self.form_data())

        stats = result["sentiment_stats"]
        self.assertEqual(stats["rows"], 3)
        self.assertEqual(stats["label_counts"]["Positive"], 1)
        self.assertEqual(stats["label_counts"]["Negative"], 1)

    def test_a_worked_example_comes_back_for_the_panel(self):
        result = sentiment_analysis(self.form_data())

        self.assertEqual(result["sample"]["label"], "Positive")
        self.assertTrue(result["sample"]["terms"])

    def test_the_sample_is_not_left_duplicated_inside_the_stats(self):
        result = sentiment_analysis(self.form_data())

        self.assertNotIn("sample", result["sentiment_stats"])

    def test_the_available_text_columns_are_reported_for_the_picker(self):
        self.assertEqual(
            sentiment_analysis(self.form_data())["text_columns_available"], ["text"],
        )

    def test_a_parquet_is_written_for_the_next_node(self):
        result = sentiment_analysis(self.form_data())

        doc = Document.objects.get(id=result["parquet_file_id"])
        self.assertEqual(doc.title, self.node_item.html_id)
        self.assertEqual(doc.collection.name, "Parquet")

    def test_re_running_reuses_the_same_document(self):
        first = sentiment_analysis(self.form_data())
        second = sentiment_analysis(self.form_data())

        self.assertEqual(first["parquet_file_id"], second["parquet_file_id"])

    def test_the_input_data_is_never_modified(self):
        sentiment_analysis(self.form_data())

        parent_doc = Document.objects.get(id=self.parent.response_data["parquet_file_id"])
        with parent_doc.file.open("rb") as handle:
            original = pd.read_parquet(io.BytesIO(handle.read()))
        self.assertNotIn("sentiment", original.columns)

    def test_an_unknown_scale_fails_the_node_with_a_readable_message(self):
        with self.assertRaises(SentimentAnalysisError) as ctx:
            sentiment_analysis(self.form_data(scale="seven"))

        self.assertIn("Unknown sentiment scale", str(ctx.exception))


class NodeWiringTests(SentimentNodeTestCase):
    def test_a_node_with_no_parent_says_so(self):
        with self.assertRaises(SentimentAnalysisError) as ctx:
            sentiment_analysis(self.form_data())

        self.assertIn("Connect this node", str(ctx.exception))

    def test_a_parent_that_has_not_run_says_so(self):
        self.connect()

        with self.assertRaises(SentimentAnalysisError) as ctx:
            sentiment_analysis(self.form_data())

        self.assertIn("Run the parent node first", str(ctx.exception))

    def test_connecting_copies_the_parent_frame_through(self):
        self.give_parent_data(pd.DataFrame({"text": ["Hello"], "score": [1]}))

        self.connect()

        response = self.node_item.response_data
        self.assertEqual(response["stats"]["column_names"], ["text", "score"])
        self.assertEqual(response["text_columns_available"], ["text"])

    def test_the_node_is_registered_in_the_dispatcher(self):
        self.assertIs(get_reader_function("sentiment_analysis"), sentiment_analysis)

    def test_the_runner_executes_it_against_its_parents_output(self):
        from node_editor.run_workflow.runner import run_workflow as run

        self.give_parent_data(pd.DataFrame({"text": ["Excellent service"]}))
        self.connect()
        self.node_item.formData = {"scale": "three"}
        self.node_item.save(update_fields=["formData"])

        workflow_run = run(self.workflow.id, start_node_html_id=self.node_item.html_id)

        self.assertEqual(workflow_run.status, "success")
        self.node_item.refresh_from_db()
        out = self.output_frame(self.node_item.response_data)
        self.assertEqual(out["sentiment"].iloc[0], "Positive")
