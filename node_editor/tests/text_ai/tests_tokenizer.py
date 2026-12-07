"""
Tokenizer node.

Word, sentence and character modes are rules, and the tests pin the cases that
actually break naive implementations — contractions, abbreviations, initials,
decimals. Subword is byte-pair encoding trained on the input itself, so the
properties worth guarding there are different: that it really segments (rather
than handing whole words back), that it can rebuild a word it never saw during
training, and above all that it is deterministic. A tokenizer that segmented
the same corpus differently between two runs would silently invalidate every
downstream count.
"""
import io
import json
import tempfile
from collections import Counter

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
from node_editor.utils.text_ai.tokenizer import (
    DEFAULT_NUM_MERGES,
    MAX_NUM_MERGES,
    MIN_NUM_MERGES,
    TokenizerError,
    apply_bpe,
    apply_tokenizer,
    build_sample,
    build_tokenizer,
    learn_bpe,
    resolve_mode,
    resolve_num_merges,
    resolve_output_mode,
    resolve_text_column,
    text_like_columns,
    tokenize_characters,
    tokenize_sentences,
    tokenize_words,
    tokenizer,
    train_subword_model,
)

MEDIA_ROOT = tempfile.mkdtemp()

#: Repetitive on purpose: BPE needs a pair to appear at least twice to learn it.
TRAINING_CORPUS = [
    "the tokenizer tokenizes tokens quickly",
    "tokenizing tokenization tokenized",
    "runner running runs runny",
    "quick quickly quicker quickest",
    "model modelling modelled models",
    "happy happier happiest happily",
] * 4


# --------------------------------------------------------------------------- #
# Word mode
# --------------------------------------------------------------------------- #

class WordTokenTests(SimpleTestCase):
    def test_the_worked_example_from_the_docs(self):
        self.assertEqual(tokenize_words("I love RuzivoFlow"), ["I", "love", "RuzivoFlow"])

    def test_a_contraction_stays_one_token(self):
        """Splitting it would leave a meaningless one-letter "t"."""
        self.assertEqual(tokenize_words("It's fine"), ["It's", "fine"])

    def test_a_curly_apostrophe_works_the_same(self):
        self.assertEqual(tokenize_words("It’s fine"), ["It’s", "fine"])

    def test_punctuation_is_dropped_by_default(self):
        self.assertEqual(tokenize_words("Stop! Now, please."), ["Stop", "Now", "please"])

    def test_punctuation_can_be_kept_as_its_own_token(self):
        self.assertEqual(
            tokenize_words("Stop!", include_punctuation=True), ["Stop", "!"],
        )

    def test_a_hyphenated_word_splits_into_its_parts(self):
        self.assertEqual(tokenize_words("well-known"), ["well", "known"])

    def test_digits_are_tokens(self):
        self.assertEqual(tokenize_words("bought 3 items"), ["bought", "3", "items"])

    def test_empty_text_gives_no_tokens(self):
        self.assertEqual(tokenize_words("   "), [])


# --------------------------------------------------------------------------- #
# Sentence mode
# --------------------------------------------------------------------------- #

class SentenceTokenTests(SimpleTestCase):
    def test_each_terminator_ends_a_sentence(self):
        self.assertEqual(
            tokenize_sentences("One. Two! Three? Four."),
            ["One.", "Two!", "Three?", "Four."],
        )

    def test_an_abbreviation_does_not_end_a_sentence(self):
        self.assertEqual(
            tokenize_sentences("Dr. Moyo arrived. He was late."),
            ["Dr. Moyo arrived.", "He was late."],
        )

    def test_initials_do_not_end_a_sentence(self):
        self.assertEqual(
            tokenize_sentences("J. R. Tolkien wrote it. Everyone knows."),
            ["J. R. Tolkien wrote it.", "Everyone knows."],
        )

    def test_a_decimal_number_does_not_end_a_sentence(self):
        self.assertEqual(
            tokenize_sentences("Cost 3.5 million. That is a lot."),
            ["Cost 3.5 million.", "That is a lot."],
        )

    def test_a_closing_quote_stays_with_its_sentence(self):
        """Matching the quote as part of the separator would delete it —
        re.split drops what it matches."""
        self.assertEqual(
            tokenize_sentences('She said "stop." Then she left.'),
            ['She said "stop."', "Then she left."],
        )

    def test_an_ellipsis_ends_a_sentence(self):
        self.assertEqual(tokenize_sentences("Wait... really?"), ["Wait...", "really?"])

    def test_text_with_no_terminator_is_one_sentence(self):
        self.assertEqual(tokenize_sentences("no full stop here"), ["no full stop here"])

    def test_empty_text_gives_no_sentences(self):
        self.assertEqual(tokenize_sentences("  \n "), [])


# --------------------------------------------------------------------------- #
# Character mode
# --------------------------------------------------------------------------- #

class CharacterTokenTests(SimpleTestCase):
    def test_whitespace_is_dropped_by_default(self):
        self.assertEqual(tokenize_characters("ab c"), ["a", "b", "c"])

    def test_whitespace_can_be_kept(self):
        self.assertEqual(
            tokenize_characters("ab c", include_whitespace=True), ["a", "b", " ", "c"],
        )

    def test_non_latin_characters_are_tokens_too(self):
        self.assertEqual(tokenize_characters("中文"), ["中", "文"])


# --------------------------------------------------------------------------- #
# Subword mode (BPE)
# --------------------------------------------------------------------------- #

class BpeTests(SimpleTestCase):
    def test_a_merge_table_is_learned_from_the_corpus(self):
        ranks = train_subword_model(TRAINING_CORPUS, 30)

        self.assertEqual(len(ranks), 30)

    def test_common_affixes_are_split_off(self):
        ranks = train_subword_model(TRAINING_CORPUS, 30)

        pieces = apply_bpe("tokenizing", ranks)
        self.assertGreater(len(pieces), 1)
        self.assertTrue(
            any(piece.startswith("##") for piece in pieces),
            f"expected a continuation piece, got {pieces}",
        )

    def test_continuations_are_marked_and_the_first_piece_is_not(self):
        ranks = train_subword_model(TRAINING_CORPUS, 30)

        pieces = apply_bpe("tokenizing", ranks)
        self.assertFalse(pieces[0].startswith("##"))
        self.assertTrue(all(p.startswith("##") for p in pieces[1:]))

    def test_stripping_the_marks_rebuilds_the_original_word(self):
        """Segmentation must be lossless — otherwise the tokens do not describe
        the text they came from."""
        ranks = train_subword_model(TRAINING_CORPUS, 60)

        for word in ("tokenizing", "quickest", "happily", "runner", "models"):
            pieces = apply_bpe(word, ranks)
            rebuilt = "".join(piece.removeprefix("##") for piece in pieces)
            self.assertEqual(rebuilt, word)

    def test_a_word_never_seen_in_training_still_segments(self):
        """The whole point of subword tokenizing: no out-of-vocabulary hole."""
        ranks = train_subword_model(TRAINING_CORPUS, 30)

        pieces = apply_bpe("unseenword", ranks)
        self.assertTrue(pieces)
        self.assertEqual(
            "".join(p.removeprefix("##") for p in pieces), "unseenword",
        )

    def test_the_same_corpus_always_learns_the_same_table(self):
        """Ties are broken on the pair, not on dict order. Without that, two
        runs of one workflow could segment differently."""
        first = train_subword_model(TRAINING_CORPUS, 40)
        second = train_subword_model(list(TRAINING_CORPUS), 40)

        self.assertEqual(first, second)

    def test_more_merges_produce_longer_pieces(self):
        few = apply_bpe("quickest", train_subword_model(TRAINING_CORPUS, 20))
        many = apply_bpe("quickest", train_subword_model(TRAINING_CORPUS, 200))

        self.assertGreaterEqual(len(few), len(many))

    def test_learning_stops_when_no_pair_repeats(self):
        """A pair seen once is a spelling, not a pattern — asking for 500
        merges from one short word must not invent 500 of them."""
        merges = learn_bpe(Counter({"abcdef": 1}), 500)

        self.assertEqual(merges, [])

    def test_an_empty_word_segments_to_nothing(self):
        self.assertEqual(apply_bpe("", {}), [])


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

class ResolveTests(SimpleTestCase):
    def test_the_default_mode_is_word(self):
        self.assertEqual(resolve_mode({}), "word")

    def test_every_documented_mode_is_accepted(self):
        for mode in ("word", "sentence", "subword", "character"):
            self.assertEqual(resolve_mode({"mode": mode}), mode)

    def test_mode_is_case_insensitive(self):
        self.assertEqual(resolve_mode({"mode": "Sentence"}), "sentence")

    def test_an_unknown_mode_is_rejected_by_name(self):
        with self.assertRaises(TokenizerError) as ctx:
            resolve_mode({"mode": "syllable"})

        self.assertIn("syllable", str(ctx.exception))

    def test_the_default_output_mode_is_a_column(self):
        self.assertEqual(resolve_output_mode({}), "column")

    def test_an_unknown_output_mode_falls_back_to_column(self):
        self.assertEqual(resolve_output_mode({"output_mode": "sideways"}), "column")

    def test_merges_are_clamped(self):
        self.assertEqual(resolve_num_merges({"num_merges": 1}), MIN_NUM_MERGES)
        self.assertEqual(resolve_num_merges({"num_merges": 10 ** 6}), MAX_NUM_MERGES)

    def test_a_non_numeric_merge_count_falls_back_to_the_default(self):
        self.assertEqual(resolve_num_merges({"num_merges": "lots"}), DEFAULT_NUM_MERGES)


class TextColumnTests(SimpleTestCase):
    def test_a_column_called_text_is_preferred(self):
        df = pd.DataFrame({"source": ["a"], "text": ["b"]})

        self.assertEqual(resolve_text_column(df, {}), "text")

    def test_otherwise_the_first_text_column_is_used(self):
        df = pd.DataFrame({"n": [1], "body": ["a"], "note": ["b"]})

        self.assertEqual(resolve_text_column(df, {}), "body")

    def test_an_explicit_column_is_honoured(self):
        df = pd.DataFrame({"text": ["a"], "body": ["b"]})

        self.assertEqual(resolve_text_column(df, {"text_column": "body"}), "body")

    def test_a_column_that_does_not_exist_is_an_error(self):
        df = pd.DataFrame({"text": ["a"]})

        with self.assertRaises(TokenizerError) as ctx:
            resolve_text_column(df, {"text_column": "body"})

        self.assertIn("body", str(ctx.exception))

    def test_a_frame_with_no_text_at_all_is_an_error(self):
        with self.assertRaises(TokenizerError):
            resolve_text_column(pd.DataFrame({"n": [1], "m": [2.5]}), {})

    def test_text_like_columns_ignores_the_numeric_ones(self):
        df = pd.DataFrame({"a": ["x"], "n": [1]})

        self.assertEqual(text_like_columns(df), ["a"])


# --------------------------------------------------------------------------- #
# Applying it to a frame
# --------------------------------------------------------------------------- #

class ApplyTokenizerTests(SimpleTestCase):
    def frame(self):
        return pd.DataFrame({
            "text": ["I love RuzivoFlow", "Tokenize this text please", ""],
            "rating": [5, 4, 3],
        })

    def test_column_mode_adds_the_tokens_and_a_count(self):
        out, stats = apply_tokenizer(self.frame(), {"mode": "word"})

        self.assertEqual(list(out.columns), ["text", "rating", "tokens", "tokens_count"])
        self.assertEqual(json.loads(out["tokens"].iloc[0]), ["I", "love", "RuzivoFlow"])
        self.assertEqual(list(out["tokens_count"]), [3, 4, 0])

    def test_the_tokens_column_is_json_text_matching_the_documented_shape(self):
        out, _ = apply_tokenizer(self.frame(), {"mode": "word"})

        self.assertEqual(out["tokens"].iloc[0], '["I", "love", "RuzivoFlow"]')

    def test_column_mode_keeps_one_row_per_input_row(self):
        out, stats = apply_tokenizer(self.frame(), {"mode": "word"})

        self.assertEqual(len(out), 3)
        self.assertEqual(stats["rows_in"], 3)
        self.assertEqual(stats["rows_out"], 3)

    def test_rows_mode_gives_one_row_per_token(self):
        out, stats = apply_tokenizer(self.frame(), {"mode": "word", "output_mode": "rows"})

        self.assertEqual(len(out), 7)
        self.assertEqual(list(out["token"][:3]), ["I", "love", "RuzivoFlow"])
        self.assertEqual(list(out["token_index"][:3]), [0, 1, 2])

    def test_rows_mode_carries_the_other_columns_along(self):
        out, _ = apply_tokenizer(self.frame(), {"mode": "word", "output_mode": "rows"})

        self.assertEqual(list(out["rating"][:3]), [5, 5, 5])

    def test_rows_mode_drops_rows_that_tokenized_to_nothing(self):
        """A null token would corrupt any count taken downstream."""
        out, _ = apply_tokenizer(self.frame(), {"mode": "word", "output_mode": "rows"})

        self.assertFalse(out["token"].isna().any())
        self.assertNotIn("", list(out["token"]))

    def test_the_token_column_can_be_renamed(self):
        out, _ = apply_tokenizer(
            self.frame(), {"mode": "word", "output_column": "word"},
        )

        self.assertIn("word", out.columns)
        self.assertIn("word_count", out.columns)

    def test_the_stats_describe_the_vocabulary(self):
        _, stats = apply_tokenizer(self.frame(), {"mode": "word"})

        self.assertEqual(stats["mode"], "word")
        self.assertEqual(stats["text_column"], "text")
        self.assertEqual(stats["total_tokens"], 7)
        self.assertEqual(stats["unique_tokens"], 7)
        self.assertEqual(stats["mean_tokens_per_row"], round(7 / 3, 2))

    def test_the_most_frequent_tokens_are_reported(self):
        df = pd.DataFrame({"text": ["a a a b b c"]})

        _, stats = apply_tokenizer(df, {"mode": "word"})

        self.assertEqual(stats["top_tokens"][0], {"token": "a", "count": 3})

    def test_a_null_cell_tokenizes_to_nothing_rather_than_crashing(self):
        df = pd.DataFrame({"text": ["hello", None]})

        out, _ = apply_tokenizer(df, {"mode": "word"})

        self.assertEqual(out["tokens_count"].iloc[1], 0)

    def test_sentence_mode_through_the_frame(self):
        df = pd.DataFrame({"text": ["One. Two!"]})

        out, stats = apply_tokenizer(df, {"mode": "sentence"})

        self.assertEqual(json.loads(out["tokens"].iloc[0]), ["One.", "Two!"])
        self.assertEqual(stats["mode"], "sentence")

    def test_subword_mode_records_the_merge_count_it_used(self):
        df = pd.DataFrame({"text": TRAINING_CORPUS})

        _, stats = apply_tokenizer(df, {"mode": "subword", "num_merges": 40})

        self.assertEqual(stats["num_merges"], 40)
        self.assertEqual(stats["mode"], "subword")

    def test_subword_mode_produces_continuation_pieces(self):
        df = pd.DataFrame({"text": TRAINING_CORPUS})

        out, _ = apply_tokenizer(df, {"mode": "subword", "num_merges": 30})

        every_token = [t for row in out["tokens"] for t in json.loads(row)]
        self.assertTrue(any(token.startswith("##") for token in every_token))

    def test_an_unknown_mode_fails_before_anything_is_written(self):
        with self.assertRaises(TokenizerError):
            apply_tokenizer(self.frame(), {"mode": "syllable"})


class SampleTests(SimpleTestCase):
    def test_the_sample_pairs_text_with_its_tokens(self):
        df = pd.DataFrame({"text": ["I love RuzivoFlow"]})
        tokenize = build_tokenizer(df, "text", {"mode": "word"})

        sample = build_sample(df, "text", tokenize)

        self.assertEqual(sample["text"], "I love RuzivoFlow")
        self.assertEqual(sample["tokens"], ["I", "love", "RuzivoFlow"])
        self.assertEqual(sample["token_count"], 3)
        self.assertFalse(sample["truncated"])

    def test_the_sample_skips_blank_rows(self):
        df = pd.DataFrame({"text": ["", "   ", "real text here"]})
        tokenize = build_tokenizer(df, "text", {"mode": "word"})

        self.assertEqual(build_sample(df, "text", tokenize)["text"], "real text here")

    def test_a_long_token_list_is_truncated_but_the_count_is_not(self):
        df = pd.DataFrame({"text": [" ".join(str(n) for n in range(200))]})
        tokenize = build_tokenizer(df, "text", {"mode": "word"})

        sample = build_sample(df, "text", tokenize)

        self.assertEqual(sample["token_count"], 200)
        self.assertLess(len(sample["tokens"]), 200)
        self.assertTrue(sample["truncated"])

    def test_there_is_no_sample_when_the_column_is_gone(self):
        df = pd.DataFrame({"text": ["a"]})
        tokenize = build_tokenizer(df, "text", {"mode": "word"})

        self.assertIsNone(build_sample(df, "missing", tokenize))


# --------------------------------------------------------------------------- #
# The node
# --------------------------------------------------------------------------- #

@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class TokenizerNodeTestCase(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="tok", password="pass12345")
        self.category = NodeCategory.objects.create(
            name="Text AI", icon="text_format", header_class="bg-blue-grey-9",
        )
        self.source_node = Node.objects.create(
            name="Text Loader", category=self.category, html_id="text_loader",
            type="sourceAnchor", order=1,
        )
        self.tokenizer_node = Node.objects.create(
            name="Tokenizer", category=self.category, html_id="tokenizer",
            type="sourceTargetAnchor", order=3,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")
        self.parent = NodeItem.objects.create(
            workflow=self.workflow, node=self.source_node,
            original_name="Text Loader", original_id="text_loader",
            name="Text Loader", html_id="loader1", type="sourceAnchor",
        )
        self.node_item = NodeItem.objects.create(
            workflow=self.workflow, node=self.tokenizer_node,
            original_name="Tokenizer", original_id="tokenizer",
            name="Tokenizer", html_id="tok1", type="sourceTargetAnchor",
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


class NodeExecutionTests(TokenizerNodeTestCase):
    def setUp(self):
        super().setUp()
        self.give_parent_data(pd.DataFrame({
            "text": ["I love RuzivoFlow", "Tokenize this please"],
        }))
        self.connect()

    def test_the_node_tokenizes_its_parents_text(self):
        result = tokenizer(self.form_data(mode="word"))

        frame = self.output_frame(result)
        self.assertEqual(json.loads(frame["tokens"].iloc[0]), ["I", "love", "RuzivoFlow"])

    def test_the_result_reports_the_vocabulary(self):
        result = tokenizer(self.form_data(mode="word"))

        self.assertEqual(result["token_stats"]["total_tokens"], 6)
        self.assertEqual(result["token_stats"]["text_column"], "text")

    def test_an_example_comes_back_for_the_panel(self):
        result = tokenizer(self.form_data(mode="word"))

        self.assertEqual(result["sample"]["tokens"], ["I", "love", "RuzivoFlow"])

    def test_rows_mode_writes_the_long_table(self):
        result = tokenizer(self.form_data(mode="word", output_mode="rows"))

        frame = self.output_frame(result)
        self.assertEqual(len(frame), 6)
        self.assertIn("token", frame.columns)

    def test_the_available_text_columns_are_reported_for_the_picker(self):
        result = tokenizer(self.form_data(mode="word"))

        self.assertEqual(result["text_columns_available"], ["text"])

    def test_a_parquet_is_written_for_the_next_node(self):
        result = tokenizer(self.form_data(mode="word"))

        doc = Document.objects.get(id=result["parquet_file_id"])
        self.assertEqual(doc.title, self.node_item.html_id)
        self.assertEqual(doc.collection.name, "Parquet")

    def test_re_running_reuses_the_same_document(self):
        first = tokenizer(self.form_data(mode="word"))
        second = tokenizer(self.form_data(mode="word"))

        self.assertEqual(first["parquet_file_id"], second["parquet_file_id"])

    def test_the_input_data_is_never_modified(self):
        tokenizer(self.form_data(mode="character"))

        parent_doc = Document.objects.get(id=self.parent.response_data["parquet_file_id"])
        with parent_doc.file.open("rb") as handle:
            original = pd.read_parquet(io.BytesIO(handle.read()))
        self.assertEqual(original["text"].iloc[0], "I love RuzivoFlow")
        self.assertNotIn("tokens", original.columns)

    def test_an_unknown_mode_fails_the_node_with_a_readable_message(self):
        with self.assertRaises(TokenizerError) as ctx:
            tokenizer(self.form_data(mode="syllable"))

        self.assertIn("Unknown tokenization mode", str(ctx.exception))


class NodeWiringTests(TokenizerNodeTestCase):
    def test_a_node_with_no_parent_says_so(self):
        with self.assertRaises(TokenizerError) as ctx:
            tokenizer(self.form_data(mode="word"))

        self.assertIn("Connect this node", str(ctx.exception))

    def test_a_parent_that_has_not_run_says_so(self):
        self.connect()

        with self.assertRaises(TokenizerError) as ctx:
            tokenizer(self.form_data(mode="word"))

        self.assertIn("Run the parent node first", str(ctx.exception))

    def test_connecting_copies_the_parent_frame_through(self):
        self.give_parent_data(pd.DataFrame({"text": ["Hello"], "score": [1]}))

        self.connect()

        response = self.node_item.response_data
        self.assertEqual(response["stats"]["column_names"], ["text", "score"])
        self.assertEqual(response["text_columns_available"], ["text"])

    def test_the_node_is_registered_in_the_dispatcher(self):
        self.assertIs(get_reader_function("tokenizer"), tokenizer)

    def test_the_runner_executes_it_against_its_parents_output(self):
        """Started at the tokenizer, so the run exercises this node rather than
        the unconfigured Text Loader above it."""
        from node_editor.run_workflow.runner import run_workflow as run

        self.give_parent_data(pd.DataFrame({"text": ["one two three"]}))
        self.connect()
        self.node_item.formData = {"mode": "word"}
        self.node_item.save(update_fields=["formData"])

        workflow_run = run(self.workflow.id, start_node_html_id=self.node_item.html_id)

        self.assertEqual(workflow_run.status, "success")
        self.node_item.refresh_from_db()
        frame = self.output_frame(self.node_item.response_data)
        self.assertEqual(json.loads(frame["tokens"].iloc[0]), ["one", "two", "three"])
