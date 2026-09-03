"""
Text Embedding node.

Two things carry the risk here. The first is the semantic/lexical split — a
lexical vector silently substituted for a semantic one produces a workflow that
runs perfectly and answers the wrong question, so the provider's own report of
what it is gets pinned. The second is the missing-model path: it is the only
way this node fails on a correctly configured workflow, the fix belongs to an
administrator rather than the user, and the message is the only place that is
said.

The spaCy path is exercised twice over. Most of it runs against a stub
pipeline, so the plumbing this module is actually responsible for — which row
got which vector, what pooling drops, what the widths do — is checked on every
machine with no model installed. A smaller set of tests loads the real
en_core_web_md and skips when it is absent; those pin the things only a real
pipeline can show, chiefly that the same input gives the same vectors every
time, which is the whole point of moving off a hosted model.

Nothing here needs a network or an API key.
"""
import io
import json
import tempfile
from unittest import skipUnless
from unittest.mock import patch

import numpy as np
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
from node_editor.utils.text_ai.text_embedding import (
    DEFAULT_DIMENSIONS,
    DEFAULT_POOLING,
    DEFAULT_SPACY_MODEL,
    MAX_DIMENSIONS,
    MAX_DIMENSION_COLUMNS,
    MIN_DIMENSIONS,
    TextEmbeddingError,
    _MODEL_CACHE,
    apply_text_embedding,
    embed_with_spacy,
    embed_with_tfidf,
    l2_normalize,
    load_spacy_model,
    most_similar_pairs,
    resize_matrix,
    resolve_dimensions,
    resolve_output_mode,
    resolve_pooling,
    resolve_provider,
    resolve_spacy_model,
    resolve_text_column,
    text_embedding,
    text_like_columns,
)

MEDIA_ROOT = tempfile.mkdtemp()

REVIEWS = [
    "I love this phone",
    "This smartphone is great",
    "The battery life is terrible",
    "Battery drains far too quickly",
    "I enjoy cooking pasta",
]

REAL_MODEL = "en_core_web_md"


def _real_model_installed() -> bool:
    try:
        import spacy.util

        return REAL_MODEL in spacy.util.get_installed_models()
    except Exception:  # pragma: no cover - spacy absent entirely
        return False


HAS_REAL_MODEL = _real_model_installed()
needs_real_model = skipUnless(
    HAS_REAL_MODEL, f"{REAL_MODEL} is not installed on this machine",
)


# --------------------------------------------------------------------------- #
# A stand-in pipeline
# --------------------------------------------------------------------------- #

#: Wider than MIN_DIMENSIONS so a reduction is actually expressible against
#: the stub — asking for less than 8 would only be clamped back up to it.
FAKE_WIDTH = 16

#: Which slot each word's vector puts its 1.0 in. Words meant to be synonyms
#: share a slot, so "did rows that mean the same thing end up close" has an
#: answer that depends only on this module's own pooling and reduction code
#: rather than on how good somebody's word vectors are.
FAKE_VOCAB = {
    "love": 0, "great": 0,
    "phone": 1, "smartphone": 1,
    "battery": 2, "charge": 2,
    "cooking": 4, "pasta": 4,
}
#: Every stopword points the same way, which is exactly why averaging them in
#: is destructive: it adds the same direction to every row.
FAKE_STOP_SLOT = 15
FAKE_STOPWORDS = {"i", "this", "is", "the", "a", "far", "too"}
FAKE_PUNCT = {".", ",", "!"}


def _fake_word_vector(word: str) -> np.ndarray:
    vector = np.zeros(FAKE_WIDTH, dtype=float)
    if word in FAKE_STOPWORDS:
        vector[FAKE_STOP_SLOT] = 1.0
    else:
        vector[FAKE_VOCAB.get(word, 3)] = 1.0
    return vector


class FakeToken:
    def __init__(self, text):
        self.text = text
        self.is_stop = text in FAKE_STOPWORDS
        self.is_punct = text in FAKE_PUNCT
        self.is_space = not text.strip()
        self.vector = _fake_word_vector(text)


class FakeDoc:
    """Enough Doc for the node: length, iteration and an averaged vector."""

    def __init__(self, text, width=FAKE_WIDTH):
        self._tokens = [FakeToken(w) for w in text.lower().split()]
        self._width = width

    def __len__(self):
        return len(self._tokens)

    def __iter__(self):
        return iter(self._tokens)

    @property
    def vector(self):
        if not self._tokens:
            # What a real pipeline returns for an empty doc: zeros as wide as
            # the vocabulary's vectors.
            return np.zeros(self._width, dtype=float)
        return np.mean([token.vector for token in self._tokens], axis=0)


class FakeVectors:
    def __init__(self, rows):
        self.shape = (rows, FAKE_WIDTH)


class FakeVocab:
    def __init__(self, rows):
        self.vectors = FakeVectors(rows)
        self.vectors_length = FAKE_WIDTH if rows else 0


class FakeNLP:
    """A stub pipeline that records how it was called."""

    def __init__(self, *, vector_rows=500, width=FAKE_WIDTH):
        self.pipe_names = ["tok2vec", "tagger", "parser", "ner", "lemmatizer"]
        self.vocab = FakeVocab(vector_rows)
        self.width = width
        self.calls = []

    def pipe(self, texts, batch_size=None, disable=None):
        texts = list(texts)
        self.calls.append({
            "texts": texts, "batch_size": batch_size, "disable": list(disable or []),
        })
        for text in texts:
            yield FakeDoc(text, width=self.width)


def fake_spacy(**kwargs):
    """Patch spacy.load itself.

    The node does ``import spacy`` inside the function, so the name is resolved
    from the real package at call time — patching a module attribute on
    text_embedding, or sys.modules, would leave the real loader in place and a
    test would quietly load (or fail to find) a real model.
    """
    nlp = FakeNLP(**kwargs)
    return nlp, patch("spacy.load", return_value=nlp)


class CachelessTestCase(SimpleTestCase):
    """The pipeline cache is module state; a stub left in it would leak into
    every later test in the process."""

    def setUp(self):
        super().setUp()
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

class ResolveTests(SimpleTestCase):
    def test_the_default_provider_is_the_semantic_one(self):
        self.assertEqual(resolve_provider({}), "spacy")

    def test_both_providers_are_accepted(self):
        self.assertEqual(resolve_provider({"provider": "tfidf"}), "tfidf")
        self.assertEqual(resolve_provider({"provider": "SPACY"}), "spacy")

    def test_an_unknown_provider_is_rejected_by_name(self):
        with self.assertRaises(TextEmbeddingError) as ctx:
            resolve_provider({"provider": "nomic"})

        self.assertIn("nomic", str(ctx.exception))

    def test_the_default_model_is_the_one_the_server_ships(self):
        self.assertEqual(resolve_spacy_model({}), DEFAULT_SPACY_MODEL)

    def test_a_model_the_panel_does_not_list_is_still_allowed(self):
        """A server with a German pipeline installed should be able to use it;
        whether it exists is load_spacy_model's business, not the form's."""
        self.assertEqual(
            resolve_spacy_model({"spacy_model": "de_core_news_md"}), "de_core_news_md",
        )

    def test_something_that_is_not_a_model_name_is_rejected_early(self):
        with self.assertRaises(TextEmbeddingError) as ctx:
            resolve_spacy_model({"spacy_model": "the big english one"})

        self.assertIn("the big english one", str(ctx.exception))

    def test_the_default_pooling_drops_function_words(self):
        self.assertEqual(resolve_pooling({}), DEFAULT_POOLING)
        self.assertEqual(DEFAULT_POOLING, "content")

    def test_an_unknown_pooling_is_rejected_by_name(self):
        with self.assertRaises(TextEmbeddingError) as ctx:
            resolve_pooling({"pooling": "vibes"})

        self.assertIn("vibes", str(ctx.exception))

    def test_dimensions_are_clamped(self):
        self.assertEqual(resolve_dimensions({"dimensions": 1}), MIN_DIMENSIONS)
        self.assertEqual(resolve_dimensions({"dimensions": 99999}), MAX_DIMENSIONS)

    def test_a_non_numeric_dimension_falls_back_to_the_default(self):
        self.assertEqual(resolve_dimensions({"dimensions": "wide"}), DEFAULT_DIMENSIONS)

    def test_an_unknown_output_mode_falls_back_to_a_single_column(self):
        self.assertEqual(resolve_output_mode({"output_mode": "sideways"}), "vector")

    def test_a_column_called_text_is_preferred(self):
        df = pd.DataFrame({"source": ["a"], "text": ["b"]})

        self.assertEqual(resolve_text_column(df, {}), "text")

    def test_a_column_that_does_not_exist_is_an_error(self):
        with self.assertRaises(TextEmbeddingError) as ctx:
            resolve_text_column(pd.DataFrame({"text": ["a"]}), {"text_column": "body"})

        self.assertIn("body", str(ctx.exception))

    def test_a_frame_with_no_text_is_an_error(self):
        with self.assertRaises(TextEmbeddingError):
            resolve_text_column(pd.DataFrame({"n": [1]}), {})

    def test_text_like_columns_ignores_numeric_ones(self):
        self.assertEqual(text_like_columns(pd.DataFrame({"a": ["x"], "n": [1]})), ["a"])


# --------------------------------------------------------------------------- #
# Vector maths
# --------------------------------------------------------------------------- #

class NormalizeTests(SimpleTestCase):
    def test_every_row_becomes_unit_length(self):
        matrix = l2_normalize(np.array([[3.0, 4.0], [1.0, 0.0]]))

        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), [1.0, 1.0])

    def test_a_zero_row_survives_instead_of_becoming_nan(self):
        """An empty text row embeds to zeros; dividing by its norm would poison
        every similarity it takes part in."""
        matrix = l2_normalize(np.array([[0.0, 0.0], [3.0, 4.0]]))

        self.assertFalse(np.isnan(matrix).any())
        np.testing.assert_allclose(matrix[0], [0.0, 0.0])


class ResizeTests(SimpleTestCase):
    def test_the_same_width_is_returned_untouched(self):
        matrix = np.random.RandomState(0).rand(5, 4)

        self.assertIs(resize_matrix(matrix, 4), matrix)

    def test_a_narrower_request_reduces_rather_than_truncates(self):
        """Dropping columns would throw away real information — the axes of a
        vector space are not individually meaningful."""
        matrix = np.random.RandomState(0).rand(20, 16)

        reduced = resize_matrix(matrix, 4)

        self.assertEqual(reduced.shape, (20, 4))
        self.assertFalse(np.allclose(reduced, matrix[:, :4]))

    def test_a_wider_request_is_padded_so_the_width_is_always_what_was_asked(self):
        """Downstream nodes expect a fixed width."""
        padded = resize_matrix(np.random.RandomState(0).rand(5, 4), 10)

        self.assertEqual(padded.shape, (5, 10))
        self.assertTrue((padded[:, 4:] == 0).all())

    def test_a_corpus_too_small_to_reduce_is_still_the_right_width(self):
        """SVD needs strictly fewer components than rows; two rows cannot give
        four, and the node must not fail over it."""
        resized = resize_matrix(np.random.RandomState(0).rand(2, 16), 4)

        self.assertEqual(resized.shape, (2, 4))


class SimilarPairTests(SimpleTestCase):
    def test_the_closest_pair_comes_first(self):
        matrix = l2_normalize(np.array([
            [1.0, 0.0], [0.99, 0.01], [0.0, 1.0],
        ]))

        pairs = most_similar_pairs(matrix, ["a", "b", "c"])

        self.assertEqual((pairs[0]["row_a"], pairs[0]["row_b"]), (0, 1))
        self.assertGreater(pairs[0]["similarity"], pairs[-1]["similarity"])

    def test_a_row_is_never_paired_with_itself(self):
        matrix = l2_normalize(np.array([[1.0, 0.0], [0.0, 1.0]]))

        for pair in most_similar_pairs(matrix, ["a", "b"]):
            self.assertNotEqual(pair["row_a"], pair["row_b"])

    def test_each_pair_appears_once_rather_than_in_both_orders(self):
        matrix = l2_normalize(np.random.RandomState(0).rand(6, 4))

        pairs = most_similar_pairs(matrix, [str(i) for i in range(6)])

        seen = {frozenset((p["row_a"], p["row_b"])) for p in pairs}
        self.assertEqual(len(seen), len(pairs))

    def test_a_single_row_has_no_pairs(self):
        self.assertEqual(most_similar_pairs(np.array([[1.0, 0.0]]), ["a"]), [])

    def test_the_pair_carries_both_texts_for_the_panel(self):
        matrix = l2_normalize(np.array([[1.0, 0.0], [0.9, 0.1]]))

        pair = most_similar_pairs(matrix, ["first text", "second text"])[0]

        self.assertEqual(pair["text_a"], "first text")
        self.assertEqual(pair["text_b"], "second text")


# --------------------------------------------------------------------------- #
# The lexical provider
# --------------------------------------------------------------------------- #

class TfidfProviderTests(SimpleTestCase):
    def test_it_returns_the_requested_width(self):
        matrix = embed_with_tfidf(REVIEWS, 16)

        self.assertEqual(matrix.shape, (5, 16))

    def test_a_corpus_with_no_vocabulary_gives_zero_vectors_not_an_error(self):
        """A column of blanks is a data problem, not a reason to fail the node."""
        matrix = embed_with_tfidf(["", "   "], 8)

        self.assertEqual(matrix.shape, (2, 8))
        self.assertTrue((matrix == 0).all())

    def test_a_single_row_still_produces_a_vector(self):
        self.assertEqual(embed_with_tfidf(["hello world"], 8).shape, (1, 8))

    def test_a_corpus_too_small_for_the_requested_width_is_padded_out(self):
        """Downstream nodes expect a fixed width; SVD cannot always supply it."""
        matrix = embed_with_tfidf(REVIEWS, 300)

        self.assertEqual(matrix.shape, (5, 300))

    def test_non_string_cells_are_treated_as_empty(self):
        matrix = embed_with_tfidf(["hello world", None, 5], 8)

        self.assertEqual(matrix.shape, (3, 8))


# --------------------------------------------------------------------------- #
# The semantic provider, against a stub pipeline
# --------------------------------------------------------------------------- #

class LoadModelTests(CachelessTestCase):
    def test_a_missing_model_names_it_and_the_command_that_installs_it(self):
        """The node's one failure a user cannot fix from the panel, so the
        message has to carry the whole fix."""
        with patch("spacy.load", side_effect=OSError("[E050] Can't find model")):
            with self.assertRaises(TextEmbeddingError) as ctx:
                load_spacy_model("en_core_web_md")

        message = str(ctx.exception)
        self.assertIn("en_core_web_md", message)
        self.assertIn("python -m spacy download en_core_web_md", message)
        self.assertIn("TF-IDF", message)

    def test_a_missing_model_never_quietly_becomes_the_lexical_provider(self):
        """Falling back would hand the user lexical vectors while the stats
        still said semantic — the exact failure the whole node is arranged
        against."""
        with patch("spacy.load", side_effect=OSError("nope")):
            with self.assertRaises(TextEmbeddingError):
                apply_text_embedding(pd.DataFrame({"text": REVIEWS}), {"provider": "spacy"})

    def test_the_pipeline_is_loaded_once_and_reused(self):
        """spacy.load re-reads the model from disk; paying that per call would
        dominate the runtime of a workflow with two embedding nodes."""
        nlp, patcher = fake_spacy()

        with patcher as loader:
            load_spacy_model("en_core_web_md")
            load_spacy_model("en_core_web_md")

        self.assertEqual(loader.call_count, 1)

    def test_a_different_model_is_loaded_separately(self):
        nlp, patcher = fake_spacy()

        with patcher as loader:
            load_spacy_model("en_core_web_md")
            load_spacy_model("en_core_web_sm")

        self.assertEqual(loader.call_count, 2)


class SpacyProviderTests(CachelessTestCase):
    def test_the_vectors_are_written_in_row_order(self):
        """Misaligned vectors would pair every row with the wrong text while
        looking perfectly well-formed."""
        nlp, patcher = fake_spacy()
        texts = ["love", "phone", "battery", "cooking"]

        with patcher:
            matrix, _ = embed_with_spacy(texts, "en_core_web_md", "content")

        self.assertEqual(matrix.shape, (4, FAKE_WIDTH))
        for index, slot in enumerate([0, 1, 2, 4]):
            self.assertEqual(int(np.argmax(matrix[index])), slot)

    def test_only_the_component_that_makes_vectors_is_run(self):
        """The parser, tagger and NER cost time and change nothing here."""
        nlp, patcher = fake_spacy()

        with patcher:
            embed_with_spacy(["hello"], "en_core_web_md", "content")

        disabled = nlp.calls[0]["disable"]
        self.assertNotIn("tok2vec", disabled)
        for component in ("parser", "ner", "tagger", "lemmatizer"):
            self.assertIn(component, disabled)

    def test_content_pooling_leaves_the_function_words_out(self):
        """Every stopword points the same way, so averaging them in drags every
        row toward the same place."""
        nlp, patcher = fake_spacy()

        with patcher:
            content, _ = embed_with_spacy(["the phone is"], "en_core_web_md", "content")
            mean, _ = embed_with_spacy(["the phone is"], "en_core_web_md", "mean")

        np.testing.assert_allclose(content[0][FAKE_STOP_SLOT], 0.0)
        self.assertGreater(mean[0][FAKE_STOP_SLOT], 0.0)

    def test_a_row_of_nothing_but_function_words_still_gets_a_vector(self):
        """Dropping every token would make it indistinguishable from a blank
        row, which it is not."""
        nlp, patcher = fake_spacy()

        with patcher:
            matrix, _ = embed_with_spacy(["this is the"], "en_core_web_md", "content")

        self.assertGreater(float(np.linalg.norm(matrix[0])), 0.0)

    def test_an_empty_row_becomes_a_zero_vector_of_the_right_width(self):
        nlp, patcher = fake_spacy()

        with patcher:
            matrix, info = embed_with_spacy(["phone", ""], "en_core_web_md", "content")

        self.assertEqual(matrix.shape, (2, FAKE_WIDTH))
        np.testing.assert_allclose(matrix[1], np.zeros(FAKE_WIDTH))
        self.assertEqual(info["native_dimensions"], FAKE_WIDTH)

    def test_rows_are_sent_through_in_batches(self):
        nlp, patcher = fake_spacy()

        with patcher:
            embed_with_spacy(["phone"] * 250, "en_core_web_md", "content")

        self.assertEqual(nlp.calls[0]["batch_size"], 100)

    def test_a_very_long_row_is_truncated_rather_than_raising(self):
        """spaCy refuses documents past its own max_length; a single overlong
        cell must not fail the whole table."""
        nlp, patcher = fake_spacy()

        with patcher:
            embed_with_spacy(["word " * 40000], "en_core_web_md", "content")

        self.assertLessEqual(len(nlp.calls[0]["texts"][0]), 100_000)

    def test_a_pipeline_without_word_vectors_says_so(self):
        """en_core_web_sm produces contextual tensors instead — real, but
        weaker, and the panel reports the difference."""
        nlp, patcher = fake_spacy(vector_rows=0)

        with patcher:
            _, info = embed_with_spacy(["phone"], "en_core_web_sm", "content")

        self.assertEqual(info["vector_source"], "contextual")

    def test_a_pipeline_with_word_vectors_says_so(self):
        nlp, patcher = fake_spacy()

        with patcher:
            _, info = embed_with_spacy(["phone"], "en_core_web_md", "content")

        self.assertEqual(info["vector_source"], "static")


# --------------------------------------------------------------------------- #
# Applying it to a frame
# --------------------------------------------------------------------------- #

class ApplyTests(SimpleTestCase):
    def frame(self):
        return pd.DataFrame({"text": REVIEWS, "rating": [5, 5, 1, 2, 4]})

    def test_vector_mode_adds_one_json_column(self):
        out, _ = apply_text_embedding(
            self.frame(), {"provider": "tfidf", "dimensions": 8},
        )

        self.assertEqual(list(out.columns), ["text", "rating", "embedding"])
        self.assertEqual(len(json.loads(out["embedding"].iloc[0])), 8)

    def test_columns_mode_spreads_the_vector_across_numeric_columns(self):
        out, _ = apply_text_embedding(
            self.frame(),
            {"provider": "tfidf", "dimensions": 4, "output_mode": "columns"},
        )

        self.assertIn("embedding_0", out.columns)
        self.assertIn("embedding_3", out.columns)
        self.assertTrue(pd.api.types.is_numeric_dtype(out["embedding_0"]))

    def test_the_column_can_be_renamed(self):
        out, _ = apply_text_embedding(
            self.frame(),
            {"provider": "tfidf", "dimensions": 4, "output_column": "vec"},
        )

        self.assertIn("vec", out.columns)

    def test_too_many_dimensions_for_columns_mode_is_refused_with_advice(self):
        with self.assertRaises(TextEmbeddingError) as ctx:
            apply_text_embedding(
                self.frame(),
                {
                    "provider": "tfidf",
                    "dimensions": MAX_DIMENSION_COLUMNS + 10,
                    "output_mode": "columns",
                },
            )

        self.assertIn(str(MAX_DIMENSION_COLUMNS), str(ctx.exception))

    def test_vectors_are_unit_length_by_default(self):
        out, _ = apply_text_embedding(
            self.frame(), {"provider": "tfidf", "dimensions": 8},
        )

        vector = json.loads(out["embedding"].iloc[0])
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=4)

    def test_normalizing_can_be_turned_off(self):
        _, stats = apply_text_embedding(
            self.frame(),
            {"provider": "tfidf", "dimensions": 8, "normalize": False},
        )

        self.assertFalse(stats["normalized"])

    def test_the_stats_say_plainly_whether_the_vectors_are_semantic(self):
        """The distinction the whole node turns on."""
        _, stats = apply_text_embedding(
            self.frame(), {"provider": "tfidf", "dimensions": 8},
        )

        self.assertFalse(stats["semantic"])
        self.assertEqual(stats["provider"], "tfidf")
        self.assertEqual(stats["model"], "tfidf+svd")

    def test_empty_rows_are_counted_and_do_not_fail_the_node(self):
        df = pd.DataFrame({"text": ["hello world", "", "   "]})

        out, stats = apply_text_embedding(df, {"provider": "tfidf", "dimensions": 8})

        self.assertEqual(stats["empty_rows"], 2)
        self.assertEqual(len(out), 3)

    def test_similar_pairs_come_back_for_the_panel(self):
        _, stats = apply_text_embedding(
            self.frame(), {"provider": "tfidf", "dimensions": 8},
        )

        self.assertTrue(stats["similar_pairs"])
        self.assertIn("similarity", stats["similar_pairs"][0])

    def test_similar_pairs_are_computed_even_when_normalizing_is_off(self):
        """Cosine similarity needs unit vectors; the pair search normalizes for
        itself rather than reporting dot products of unnormalized vectors."""
        _, stats = apply_text_embedding(
            self.frame(),
            {"provider": "tfidf", "dimensions": 8, "normalize": False},
        )

        for pair in stats["similar_pairs"]:
            self.assertLessEqual(pair["similarity"], 1.0001)


class ApplyWithSpacyTests(CachelessTestCase):
    def frame(self):
        return pd.DataFrame({"text": REVIEWS})

    def test_the_stats_report_it_as_semantic_and_name_the_model(self):
        nlp, patcher = fake_spacy()

        with patcher:
            _, stats = apply_text_embedding(self.frame(), {"provider": "spacy"})

        self.assertTrue(stats["semantic"])
        self.assertEqual(stats["model"], "en_core_web_md")
        self.assertEqual(stats["pooling"], "content")

    def test_asking_for_more_than_the_model_has_gives_the_model_s_width(self):
        """Padding out to a larger number would buy columns and no information,
        and would make two runs at different settings look incomparable when
        they are identical."""
        nlp, patcher = fake_spacy()

        with patcher:
            _, stats = apply_text_embedding(
                self.frame(), {"provider": "spacy", "dimensions": 3000},
            )

        self.assertEqual(stats["dimensions"], FAKE_WIDTH)
        self.assertEqual(stats["requested_dimensions"], 3000)
        self.assertEqual(stats["native_dimensions"], FAKE_WIDTH)
        self.assertFalse(stats["reduced"])

    def test_asking_for_less_reduces_and_says_it_reduced(self):
        nlp, patcher = fake_spacy()

        with patcher:
            out, stats = apply_text_embedding(
                self.frame(), {"provider": "spacy", "dimensions": 8},
            )

        self.assertEqual(stats["dimensions"], 8)
        self.assertTrue(stats["reduced"])
        self.assertEqual(len(json.loads(out["embedding"].iloc[0])), 8)

    def test_pooling_reaches_the_provider_rather_than_being_ignored(self):
        nlp, patcher = fake_spacy()

        with patcher:
            content, _ = apply_text_embedding(
                self.frame(), {"provider": "spacy", "pooling": "content"},
            )
            mean, _ = apply_text_embedding(
                self.frame(), {"provider": "spacy", "pooling": "mean"},
            )

        self.assertNotEqual(
            content["embedding"].iloc[0], mean["embedding"].iloc[0],
        )

    def test_an_unusable_pooling_fails_before_the_model_is_loaded(self):
        nlp, patcher = fake_spacy()

        with patcher as loader:
            with self.assertRaises(TextEmbeddingError):
                apply_text_embedding(
                    self.frame(), {"provider": "spacy", "pooling": "vibes"},
                )

        self.assertEqual(loader.call_count, 0)


@needs_real_model
class RealPipelineTests(CachelessTestCase):
    """The real en_core_web_md. Skipped where it is not installed."""

    def frame(self):
        return pd.DataFrame({"text": REVIEWS})

    def test_the_native_width_is_the_documented_three_hundred(self):
        _, stats = apply_text_embedding(self.frame(), {"provider": "spacy"})

        self.assertEqual(stats["native_dimensions"], 300)
        self.assertEqual(stats["dimensions"], 300)
        self.assertEqual(stats["vector_source"], "static")

    def test_the_same_input_gives_the_same_vectors_every_time(self):
        """The whole reason for running a local model: a saved workflow's
        similarity numbers cannot move under it."""
        first, _ = apply_text_embedding(self.frame(), {"provider": "spacy"})
        second, _ = apply_text_embedding(self.frame(), {"provider": "spacy"})

        self.assertEqual(list(first["embedding"]), list(second["embedding"]))

    def test_the_width_is_capped_at_the_model_s_own(self):
        _, stats = apply_text_embedding(
            self.frame(), {"provider": "spacy", "dimensions": 3072},
        )

        self.assertEqual(stats["dimensions"], 300)

    def test_a_blank_row_embeds_to_zeros_rather_than_failing(self):
        df = pd.DataFrame({"text": ["I love this phone", ""]})

        out, stats = apply_text_embedding(df, {"provider": "spacy"})

        self.assertEqual(stats["empty_rows"], 1)
        self.assertEqual(sum(abs(v) for v in json.loads(out["embedding"].iloc[1])), 0)

    def test_two_rows_about_the_same_thing_beat_an_unrelated_one(self):
        """A weak claim on purpose. Averaged word vectors are unreliable on
        four-word paraphrases (see the fixture suite, where they find 1 twin in
        8); what they do manage is keeping an obviously unrelated row further
        away than a related one when the topic words overlap in kind."""
        df = pd.DataFrame({"text": [
            "The battery dies within hours",
            "This battery runs flat quickly",
            "The chef prepared a wonderful dinner",
        ]})

        out, _ = apply_text_embedding(df, {"provider": "spacy"})
        vectors = np.array([json.loads(v) for v in out["embedding"]])

        self.assertGreater(
            float(vectors[0] @ vectors[1]), float(vectors[0] @ vectors[2]),
        )


# --------------------------------------------------------------------------- #
# The node
# --------------------------------------------------------------------------- #

@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class TextEmbeddingNodeTestCase(TestCase):
    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)
        self.user = User.objects.create_user(username="embed", password="pass12345")
        self.category = NodeCategory.objects.create(
            name="Text AI", icon="text_format", header_class="bg-blue-grey-9",
        )
        self.source_node = Node.objects.create(
            name="Text Loader", category=self.category, html_id="text_loader",
            type="sourceAnchor", order=1,
        )
        self.embed_node = Node.objects.create(
            name="Text Embedding", category=self.category, html_id="text_embedding",
            type="sourceTargetAnchor", order=4,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")
        self.parent = NodeItem.objects.create(
            workflow=self.workflow, node=self.source_node,
            original_name="Text Loader", original_id="text_loader",
            name="Text Loader", html_id="loader1", type="sourceAnchor",
        )
        self.node_item = NodeItem.objects.create(
            workflow=self.workflow, node=self.embed_node,
            original_name="Text Embedding", original_id="text_embedding",
            name="Text Embedding", html_id="embed1", type="sourceTargetAnchor",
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


class OptInTests(TextEmbeddingNodeTestCase):
    """The guard that stops a panel save from re-embedding the whole table."""

    def setUp(self):
        super().setUp()
        self.give_parent_data(pd.DataFrame({"text": REVIEWS}))
        self.connect()

    def test_a_save_without_the_flag_embeds_nothing(self):
        result = text_embedding(self.form_data(provider="tfidf", dimensions=8))

        self.assertNotIn("embedding_stats", result)
        self.assertIn("Press Embed", result["message"])

    def test_a_save_without_the_flag_keeps_the_previous_output(self):
        """Otherwise editing a setting would wipe the vectors already produced."""
        result = text_embedding(self.form_data(provider="tfidf", dimensions=8))

        self.assertTrue(result["preserve_previous_output"])

    def test_a_save_without_the_flag_never_loads_a_pipeline(self):
        nlp, patcher = fake_spacy()

        with patcher as loader:
            text_embedding(self.form_data(provider="spacy"))

        self.assertEqual(loader.call_count, 0)

    def test_the_flag_makes_it_run(self):
        result = text_embedding(
            self.form_data(provider="tfidf", dimensions=8, execute_embedding=True),
        )

        self.assertIn("embedding_stats", result)
        self.assertEqual(result["embedding_stats"]["rows_embedded"], 5)

    def test_the_runner_sets_the_flag_so_a_workflow_run_does_embed(self):
        from node_editor.run_workflow.runner import run_workflow as run

        self.node_item.formData = {"provider": "tfidf", "dimensions": 8}
        self.node_item.save(update_fields=["formData"])

        workflow_run = run(self.workflow.id, start_node_html_id=self.node_item.html_id)

        self.assertEqual(workflow_run.status, "success")
        self.node_item.refresh_from_db()
        self.assertIn("embedding_stats", self.node_item.response_data)

    def test_a_workflow_run_embeds_with_the_semantic_provider_too(self):
        """The runner's flag has to reach the spaCy path, not just the local
        one — a scheduled run that quietly produced nothing is the failure this
        guards."""
        from node_editor.run_workflow.runner import run_workflow as run

        nlp, patcher = fake_spacy()
        self.node_item.formData = {"provider": "spacy", "dimensions": 8}
        self.node_item.save(update_fields=["formData"])

        with patcher:
            workflow_run = run(self.workflow.id, start_node_html_id=self.node_item.html_id)

        self.assertEqual(workflow_run.status, "success")
        self.node_item.refresh_from_db()
        stats = self.node_item.response_data["embedding_stats"]
        self.assertTrue(stats["semantic"])
        self.assertEqual(stats["rows_embedded"], 5)


class NodeExecutionTests(TextEmbeddingNodeTestCase):
    def setUp(self):
        super().setUp()
        self.give_parent_data(pd.DataFrame({"text": REVIEWS}))
        self.connect()

    def run_node(self, **extra):
        return text_embedding(
            self.form_data(provider="tfidf", dimensions=8, execute_embedding=True, **extra),
        )

    def test_the_vectors_reach_the_parquet(self):
        frame = self.output_frame(self.run_node())

        self.assertEqual(len(json.loads(frame["embedding"].iloc[0])), 8)

    def test_the_available_text_columns_are_reported_for_the_picker(self):
        self.assertEqual(self.run_node()["text_columns_available"], ["text"])

    def test_re_running_reuses_the_same_document(self):
        first = self.run_node()
        second = self.run_node()

        self.assertEqual(first["parquet_file_id"], second["parquet_file_id"])

    def test_the_input_data_is_never_modified(self):
        self.run_node()

        parent_doc = Document.objects.get(id=self.parent.response_data["parquet_file_id"])
        with parent_doc.file.open("rb") as handle:
            original = pd.read_parquet(io.BytesIO(handle.read()))
        self.assertNotIn("embedding", original.columns)

    def test_nothing_is_metered_because_nothing_is_billed(self):
        """No hosted model means no usage ledger entry to make."""
        self.assertNotIn("_usage", self.run_node())

    def test_the_semantic_provider_is_not_metered_either(self):
        nlp, patcher = fake_spacy()

        with patcher:
            result = text_embedding(
                self.form_data(provider="spacy", execute_embedding=True),
            )

        self.assertNotIn("_usage", result)
        self.assertTrue(result["embedding_stats"]["semantic"])

    def test_an_unknown_provider_fails_the_node_with_a_readable_message(self):
        with self.assertRaises(TextEmbeddingError) as ctx:
            text_embedding(self.form_data(provider="nomic", execute_embedding=True))

        self.assertIn("Unknown embedding provider", str(ctx.exception))

    def test_a_missing_model_fails_the_node_with_the_install_command(self):
        with patch("spacy.load", side_effect=OSError("nope")):
            with self.assertRaises(TextEmbeddingError) as ctx:
                text_embedding(self.form_data(provider="spacy", execute_embedding=True))

        self.assertIn("python -m spacy download", str(ctx.exception))


class NodeWiringTests(TextEmbeddingNodeTestCase):
    def test_a_node_with_no_parent_says_so(self):
        with self.assertRaises(TextEmbeddingError) as ctx:
            text_embedding(self.form_data(provider="tfidf", execute_embedding=True))

        self.assertIn("Connect this node", str(ctx.exception))

    def test_a_parent_that_has_not_run_says_so(self):
        self.connect()

        with self.assertRaises(TextEmbeddingError) as ctx:
            text_embedding(self.form_data(provider="tfidf", execute_embedding=True))

        self.assertIn("Run the parent node first", str(ctx.exception))

    def test_connecting_copies_the_frame_through_without_embedding_anything(self):
        """Every other transform previews on connection; this one would load a
        pipeline and walk the table to do it, before a provider has even been
        chosen."""
        nlp, patcher = fake_spacy()
        self.give_parent_data(pd.DataFrame({"text": ["Hello"], "score": [1]}))

        with patcher as loader:
            self.connect()

        response = self.node_item.response_data
        self.assertEqual(response["stats"]["column_names"], ["text", "score"])
        self.assertEqual(response["text_columns_available"], ["text"])
        self.assertNotIn("embedding_stats", response)
        self.assertEqual(loader.call_count, 0)

    def test_the_node_is_registered_in_the_dispatcher(self):
        self.assertIs(get_reader_function("text_embedding"), text_embedding)
