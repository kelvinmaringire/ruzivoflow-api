"""
Similarity Search node.

The risk that matters here is not a crash — it is a confident wrong answer. A
similarity score between two vectors built by different means has the right
shape, sorts convincingly, and is meaningless. So the tests concentrate on
comparability: that reusing an upstream Text Embedding node's vectors gives the
same ranking as embedding here, and that vectors a query cannot be projected
into are refused rather than scored.

The retrieval quality itself is checked against the node's own worked example —
a password query that has to find two differently-worded password documents and
rank an unrelated one below them.

Everything runs against the real spaCy pipeline, so the tests skip rather than
fail on a machine without it.
"""
import io
import json
import tempfile
from unittest import skipUnless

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
from node_editor.utils.text_ai.similarity_search import (
    DEFAULT_TOP_K,
    MAX_TOP_K,
    METRICS,
    SimilaritySearchError,
    apply_similarity_search,
    assert_vectors_are_comparable,
    parse_vector_column,
    resolve_metric,
    resolve_min_similarity,
    resolve_query,
    resolve_text_column,
    resolve_top_k,
    score_against,
    similarity_search,
    text_like_columns,
    vector_like_columns,
)
from node_editor.utils.text_ai.text_embedding import (
    DEFAULT_SPACY_MODEL,
    _MODEL_CACHE,
    apply_text_embedding,
)

MEDIA_ROOT = tempfile.mkdtemp()

#: The node's own worked example, plus unrelated rows to rank below it.
DOCUMENTS = [
    "Where do I change my password?",
    "I forgot my login password",
    "Help me recover my account",
    "How do I change my username?",
    "What are your opening hours?",
    "The delivery arrived damaged",
    "Can I get a refund for my order?",
    "My card was declined at checkout",
]
QUERY = "How can I reset my password?"

#: The two documents that are genuinely about the query.
PASSWORD_DOCUMENTS = {
    "Where do I change my password?",
    "I forgot my login password",
}


def _model_installed() -> bool:
    try:
        import spacy.util

        return DEFAULT_SPACY_MODEL in spacy.util.get_installed_models()
    except Exception:  # pragma: no cover - spacy absent entirely
        return False


needs_model = skipUnless(
    _model_installed(), f"{DEFAULT_SPACY_MODEL} is not installed on this machine",
)


def corpus():
    return pd.DataFrame({"text": DOCUMENTS, "doc_id": list(range(1, len(DOCUMENTS) + 1))})


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

class ResolveTests(SimpleTestCase):
    def test_a_query_is_required(self):
        with self.assertRaises(SimilaritySearchError) as ctx:
            resolve_query({})

        self.assertIn("Enter a query", str(ctx.exception))

    def test_a_whitespace_query_is_no_query(self):
        with self.assertRaises(SimilaritySearchError):
            resolve_query({"query": "   "})

    def test_the_query_is_trimmed(self):
        self.assertEqual(resolve_query({"query": "  hello  "}), "hello")

    def test_the_default_metric_is_cosine(self):
        self.assertEqual(resolve_metric({}), "cosine")

    def test_every_documented_metric_is_accepted(self):
        for metric in METRICS:
            self.assertEqual(resolve_metric({"metric": metric}), metric)

    def test_an_unknown_metric_is_rejected_by_name(self):
        with self.assertRaises(SimilaritySearchError) as ctx:
            resolve_metric({"metric": "jaccard"})

        self.assertIn("jaccard", str(ctx.exception))

    def test_top_k_is_clamped(self):
        self.assertEqual(resolve_top_k({"top_k": -5}), 0)
        self.assertEqual(resolve_top_k({"top_k": 10 ** 9}), MAX_TOP_K)

    def test_a_non_numeric_top_k_falls_back_to_the_default(self):
        self.assertEqual(resolve_top_k({"top_k": "lots"}), DEFAULT_TOP_K)

    def test_an_unset_minimum_stays_unset(self):
        """Coercing it to 0 would silently drop every negative cosine score,
        which is a different search from "no cut-off"."""
        self.assertIsNone(resolve_min_similarity({}))
        self.assertIsNone(resolve_min_similarity({"min_similarity": None}))
        self.assertIsNone(resolve_min_similarity({"min_similarity": ""}))

    def test_a_real_minimum_is_read(self):
        self.assertEqual(resolve_min_similarity({"min_similarity": 0.5}), 0.5)
        self.assertEqual(resolve_min_similarity({"min_similarity": 0}), 0.0)

    def test_a_column_called_text_is_preferred(self):
        df = pd.DataFrame({"source": ["a"], "text": ["b"]})

        self.assertEqual(resolve_text_column(df, {}), "text")

    def test_a_column_that_does_not_exist_is_an_error(self):
        with self.assertRaises(SimilaritySearchError) as ctx:
            resolve_text_column(pd.DataFrame({"text": ["a"]}), {"text_column": "body"})

        self.assertIn("body", str(ctx.exception))

    def test_text_like_columns_ignores_numeric_ones(self):
        self.assertEqual(text_like_columns(pd.DataFrame({"a": ["x"], "n": [1]})), ["a"])


class ComparabilityGuardTests(SimpleTestCase):
    """The guard against confident nonsense."""

    def test_spacy_vectors_are_allowed(self):
        assert_vectors_are_comparable("spacy")

    def test_an_unknown_provenance_is_allowed(self):
        """Absent provenance means the vectors did not come from a Text
        Embedding node this workflow can see. Refusing would block legitimate
        pipelines to prevent a mistake that may not exist."""
        assert_vectors_are_comparable(None)

    def test_tfidf_vectors_are_refused_with_the_reason_and_the_fix(self):
        with self.assertRaises(SimilaritySearchError) as ctx:
            assert_vectors_are_comparable("tfidf")

        message = str(ctx.exception)
        self.assertIn("tfidf", message)
        self.assertIn("fitted on the corpus", message)
        self.assertIn("spaCy", message)


class ParseVectorColumnTests(SimpleTestCase):
    def test_a_json_column_is_read_into_a_matrix(self):
        series = pd.Series(["[1.0, 2.0]", "[3.0, 4.0]"])

        matrix = parse_vector_column(series)

        np.testing.assert_allclose(matrix, [[1.0, 2.0], [3.0, 4.0]])

    def test_a_list_column_is_read_too(self):
        series = pd.Series([[1.0, 2.0], [3.0, 4.0]])

        np.testing.assert_allclose(
            parse_vector_column(series), [[1.0, 2.0], [3.0, 4.0]],
        )

    def test_a_short_row_is_padded_rather_than_breaking_the_matrix(self):
        """A truncated write should score near zero, not raise."""
        matrix = parse_vector_column(pd.Series(["[1.0, 2.0]", "[3.0]"]))

        self.assertEqual(matrix.shape, (2, 2))
        self.assertEqual(matrix[1][1], 0.0)

    def test_a_column_with_no_vectors_at_all_is_an_error(self):
        with self.assertRaises(SimilaritySearchError) as ctx:
            parse_vector_column(pd.Series(["not json", "also not"]))

        self.assertIn("no usable vectors", str(ctx.exception))

    def test_vector_columns_are_detected_for_the_picker(self):
        df = pd.DataFrame({
            "text": ["a", "b"],
            "embedding": ["[1.0, 2.0]", "[3.0, 4.0]"],
            "note": ["[not numbers]", "[also]"],
        })

        self.assertEqual(vector_like_columns(df), ["embedding"])


class ScoreAgainstTests(SimpleTestCase):
    def test_cosine_ignores_length(self):
        matrix = np.array([[1.0, 0.0], [10.0, 0.0]])

        scores = score_against(matrix, np.array([1.0, 0.0]), "cosine")

        np.testing.assert_allclose(scores, [1.0, 1.0])

    def test_dot_product_rewards_length(self):
        matrix = np.array([[1.0, 0.0], [10.0, 0.0]])

        scores = score_against(matrix, np.array([1.0, 0.0]), "dot")

        self.assertLess(scores[0], scores[1])

    def test_euclidean_is_turned_into_a_similarity(self):
        """Reported as a distance, the best match would sort to the bottom of a
        column called "similarity"."""
        matrix = np.array([[1.0, 0.0], [5.0, 0.0]])

        scores = score_against(matrix, np.array([1.0, 0.0]), "euclidean")

        self.assertEqual(scores[0], 1.0)
        self.assertLess(scores[1], scores[0])
        self.assertGreater(scores[1], 0.0)

    def test_every_metric_ranks_an_exact_match_first(self):
        matrix = np.array([[1.0, 0.0], [0.0, 1.0]])

        for metric in METRICS:
            scores = score_against(matrix, np.array([1.0, 0.0]), metric)
            self.assertEqual(int(np.argmax(scores)), 0, metric)


# --------------------------------------------------------------------------- #
# Retrieval, against the real pipeline
# --------------------------------------------------------------------------- #

@needs_model
class RetrievalTests(SimpleTestCase):
    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def search(self, **extra):
        return apply_similarity_search(corpus(), {"query": QUERY, **extra})

    def test_the_worked_example_finds_both_password_documents_first(self):
        """Neither shares more than a word with the query. This is the whole
        claim the node makes."""
        out, _ = self.search(top_k=2)

        self.assertEqual(set(out["text"]), PASSWORD_DOCUMENTS)

    def test_an_unrelated_document_ranks_below_them(self):
        out, _ = self.search(top_k=0)

        ranks = {text: rank for text, rank in zip(out["text"], out["rank"])}
        for document in PASSWORD_DOCUMENTS:
            self.assertLess(ranks[document], ranks["What are your opening hours?"])

    def test_results_come_back_sorted_best_first(self):
        out, stats = self.search(top_k=0)

        scores = list(out[stats["output_column"]])
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_the_rank_column_starts_at_one(self):
        out, _ = self.search(top_k=3)

        self.assertEqual(list(out["rank"]), [1, 2, 3])

    def test_the_rank_column_can_be_turned_off(self):
        out, _ = self.search(top_k=3, include_rank=False)

        self.assertNotIn("rank", out.columns)

    def test_top_k_limits_the_results(self):
        out, stats = self.search(top_k=3)

        self.assertEqual(len(out), 3)
        self.assertEqual(stats["returned_rows"], 3)
        self.assertEqual(stats["corpus_rows"], len(DOCUMENTS))

    def test_top_k_zero_returns_everything_still_ranked(self):
        out, _ = self.search(top_k=0)

        self.assertEqual(len(out), len(DOCUMENTS))
        self.assertEqual(out["rank"].iloc[0], 1)

    def test_a_minimum_score_drops_the_weak_matches(self):
        loose, _ = self.search(top_k=0)
        strict, _ = self.search(top_k=0, min_similarity=0.7)

        self.assertLess(len(strict), len(loose))
        self.assertTrue(all(score >= 0.7 for score in strict["similarity"]))

    def test_a_minimum_that_nothing_reaches_returns_an_empty_result(self):
        out, stats = self.search(top_k=0, min_similarity=0.999)

        self.assertEqual(len(out), 0)
        self.assertEqual(stats["returned_rows"], 0)
        self.assertIsNone(stats["best_similarity"])

    def test_the_rest_of_the_row_travels_with_each_match(self):
        """Ids and metadata have to survive or the results cannot be joined
        back to anything."""
        out, _ = self.search(top_k=3)

        self.assertIn("doc_id", out.columns)
        self.assertTrue(set(out["doc_id"]).issubset(set(range(1, len(DOCUMENTS) + 1))))

    def test_the_score_column_can_be_renamed(self):
        out, stats = self.search(top_k=2, output_column="score")

        self.assertIn("score", out.columns)
        self.assertEqual(stats["output_column"], "score")

    def test_every_metric_finds_the_same_two_documents(self):
        """The metrics disagree about the numbers, not about the answer."""
        for metric in METRICS:
            out, _ = self.search(top_k=2, metric=metric)
            self.assertEqual(set(out["text"]), PASSWORD_DOCUMENTS, metric)

    def test_the_stats_describe_the_search(self):
        _, stats = self.search(top_k=3, metric="cosine")

        self.assertEqual(stats["query"], QUERY)
        self.assertEqual(stats["metric"], "cosine")
        self.assertEqual(stats["vectors"], "embedded here")
        self.assertEqual(stats["dimensions"], 300)

    def test_the_top_matches_come_back_for_the_panel(self):
        _, stats = self.search(top_k=3)

        self.assertEqual(len(stats["matches"]), 3)
        self.assertEqual(stats["matches"][0]["rank"], 1)
        self.assertIn(stats["matches"][0]["text"], PASSWORD_DOCUMENTS)

    def test_the_same_query_always_returns_the_same_ranking(self):
        first, _ = self.search(top_k=0)
        second, _ = self.search(top_k=0)

        self.assertEqual(list(first["text"]), list(second["text"]))

    def test_an_empty_table_says_so_rather_than_blaming_the_columns(self):
        """An empty frame's columns come back float64 whatever they held, so
        resolving columns first would report the wrong problem."""
        with self.assertRaises(SimilaritySearchError) as ctx:
            apply_similarity_search(pd.DataFrame({"text": []}), {"query": QUERY})

        self.assertIn("nothing to search", str(ctx.exception))


@needs_model
class PrecomputedVectorTests(SimpleTestCase):
    """Text Loader → Text Embedding → Similarity Search, the sketched pipeline."""

    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)

    def embedded(self):
        out, _ = apply_text_embedding(corpus(), {"provider": "spacy"})
        return out

    def test_reusing_upstream_vectors_gives_the_same_ranking(self):
        """The claim that justifies importing Text Embedding's own functions
        rather than writing a second copy. If these ever diverge, one of the
        two paths is scoring against a space its corpus is not in."""
        fresh, _ = apply_similarity_search(corpus(), {"query": QUERY, "top_k": 0})
        reused, _ = apply_similarity_search(
            self.embedded(), {"query": QUERY, "vector_column": "embedding", "top_k": 0},
        )

        self.assertEqual(list(fresh["text"]), list(reused["text"]))

    def test_and_the_same_scores_to_the_stored_precision(self):
        fresh, _ = apply_similarity_search(corpus(), {"query": QUERY, "top_k": 0})
        reused, _ = apply_similarity_search(
            self.embedded(), {"query": QUERY, "vector_column": "embedding", "top_k": 0},
        )

        for left, right in zip(fresh["similarity"], reused["similarity"]):
            self.assertAlmostEqual(left, right, places=4)

    def test_the_stats_say_where_the_vectors_came_from(self):
        _, stats = apply_similarity_search(
            self.embedded(), {"query": QUERY, "vector_column": "embedding"},
        )

        self.assertEqual(stats["vectors"], "column embedding")

    def test_a_vector_column_that_does_not_exist_is_an_error(self):
        with self.assertRaises(SimilaritySearchError) as ctx:
            apply_similarity_search(
                corpus(), {"query": QUERY, "vector_column": "nope"},
            )

        self.assertIn("nope", str(ctx.exception))

    def test_vectors_of_the_wrong_width_are_refused_rather_than_scored(self):
        df = corpus()
        df["embedding"] = ["[1.0, 2.0, 3.0]"] * len(df)

        with self.assertRaises(SimilaritySearchError) as ctx:
            apply_similarity_search(
                df, {"query": QUERY, "vector_column": "embedding"},
            )

        self.assertIn("dimensional", str(ctx.exception))

    def test_a_dimension_reduced_corpus_is_refused_rather_than_re_projected(self):
        """The subtlest way to get this node wrong. Text Embedding narrows with
        an SVD fitted on the whole corpus; putting a single query row through
        the same call is degenerate and silently drops columns instead. Two
        different projections produce scores that sort convincingly and mean
        nothing, so a reduced corpus has to be refused outright."""
        reduced, embedding_stats = apply_text_embedding(
            corpus(), {"provider": "spacy", "dimensions": 64},
        )
        self.assertEqual(embedding_stats["dimensions"], 64)

        with self.assertRaises(SimilaritySearchError) as ctx:
            apply_similarity_search(
                reduced, {"query": QUERY, "vector_column": "embedding"},
            )

        message = str(ctx.exception)
        self.assertIn("64-dimensional", message)
        self.assertIn("fitted on that corpus", message)
        self.assertIn("300", message)

    def test_a_full_width_corpus_is_accepted(self):
        """The other side of that rule: no reduction, so no projection to
        reproduce, so the vectors are directly comparable."""
        full, embedding_stats = apply_text_embedding(
            corpus(), {"provider": "spacy", "dimensions": 300},
        )
        self.assertEqual(embedding_stats["dimensions"], 300)

        out, stats = apply_similarity_search(
            full, {"query": QUERY, "vector_column": "embedding", "top_k": 2},
        )

        self.assertEqual(set(out["text"]), PASSWORD_DOCUMENTS)
        self.assertEqual(stats["dimensions"], 300)


# --------------------------------------------------------------------------- #
# The node
# --------------------------------------------------------------------------- #

@needs_model
@override_settings(MEDIA_ROOT=MEDIA_ROOT)
class SimilarityNodeTestCase(TestCase):
    def setUp(self):
        _MODEL_CACHE.clear()
        self.addCleanup(_MODEL_CACHE.clear)
        self.user = User.objects.create_user(username="finder", password="pass12345")
        self.category = NodeCategory.objects.create(
            name="Text AI", icon="text_format", header_class="bg-blue-grey-9",
        )
        self.source_node = Node.objects.create(
            name="Text Loader", category=self.category, html_id="text_loader",
            type="sourceAnchor", order=1,
        )
        self.search_node = Node.objects.create(
            name="Similarity Search", category=self.category,
            html_id="similarity_search", type="sourceTargetAnchor", order=7,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="WF")
        self.parent = NodeItem.objects.create(
            workflow=self.workflow, node=self.source_node,
            original_name="Text Loader", original_id="text_loader",
            name="Text Loader", html_id="loader1", type="sourceAnchor",
        )
        self.node_item = NodeItem.objects.create(
            workflow=self.workflow, node=self.search_node,
            original_name="Similarity Search", original_id="similarity_search",
            name="Similarity Search", html_id="search1", type="sourceTargetAnchor",
        )

    def give_parent_data(self, df, response_extra=None):
        buffer = dataframe_to_parquet_buffer(df)
        doc = Document.objects.create(
            title=self.parent.html_id,
            file=ContentFile(buffer.read(), name=f"{self.parent.html_id}.parquet"),
            collection=get_parquet_collection(),
        )
        self.parent.response_data = {
            "parquet_file_id": doc.id, **(response_extra or {}),
        }
        self.parent.save(update_fields=["response_data"])
        return doc

    def connect(self):
        Connection.objects.create(
            workflow=self.workflow, sourceId=self.parent.html_id,
            targetId=self.node_item.html_id,
        )
        self.node_item.refresh_from_db()

    def form_data(self, **extra):
        return {"node_item_id": self.node_item.id, "query": QUERY, **extra}

    def output_frame(self, result):
        doc = Document.objects.get(id=result["parquet_file_id"])
        with doc.file.open("rb") as handle:
            return pd.read_parquet(io.BytesIO(handle.read()))


class NodeExecutionTests(SimilarityNodeTestCase):
    def setUp(self):
        super().setUp()
        self.give_parent_data(corpus())
        self.connect()

    def test_the_node_searches_its_parents_documents(self):
        out = self.output_frame(similarity_search(self.form_data(top_k=2)))

        self.assertEqual(set(out["text"]), PASSWORD_DOCUMENTS)

    def test_the_result_reports_the_search(self):
        result = similarity_search(self.form_data(top_k=3))

        stats = result["search_stats"]
        self.assertEqual(stats["query"], QUERY)
        self.assertEqual(stats["corpus_rows"], len(DOCUMENTS))
        self.assertEqual(stats["returned_rows"], 3)

    def test_the_top_matches_come_back_for_the_panel(self):
        result = similarity_search(self.form_data(top_k=3))

        self.assertEqual(len(result["search_stats"]["matches"]), 3)

    def test_the_column_pickers_are_populated(self):
        result = similarity_search(self.form_data(top_k=2))

        self.assertIn("text", result["text_columns_available"])
        self.assertEqual(result["vector_columns_available"], [])

    def test_a_parquet_is_written_for_the_next_node(self):
        result = similarity_search(self.form_data(top_k=2))

        doc = Document.objects.get(id=result["parquet_file_id"])
        self.assertEqual(doc.title, self.node_item.html_id)
        self.assertEqual(doc.collection.name, "Parquet")

    def test_re_running_reuses_the_same_document(self):
        first = similarity_search(self.form_data(top_k=2))
        second = similarity_search(self.form_data(top_k=2))

        self.assertEqual(first["parquet_file_id"], second["parquet_file_id"])

    def test_the_input_data_is_never_modified(self):
        similarity_search(self.form_data(top_k=2))

        parent_doc = Document.objects.get(id=self.parent.response_data["parquet_file_id"])
        with parent_doc.file.open("rb") as handle:
            original = pd.read_parquet(io.BytesIO(handle.read()))
        self.assertEqual(len(original), len(DOCUMENTS))
        self.assertNotIn("similarity", original.columns)

    def test_a_missing_query_fails_the_node_with_a_readable_message(self):
        with self.assertRaises(SimilaritySearchError) as ctx:
            similarity_search({"node_item_id": self.node_item.id})

        self.assertIn("Enter a query", str(ctx.exception))


class ProvenanceGuardTests(SimilarityNodeTestCase):
    """The guard needs the parent's response_data, so it lives in the node."""

    def embedded_corpus(self, provider):
        df = corpus()
        df["embedding"] = [json.dumps([0.1] * 300)] * len(df)
        return df, {"embedding_stats": {"provider": provider, "dimensions": 300}}

    def test_tfidf_vectors_are_refused_before_anything_is_scored(self):
        df, response = self.embedded_corpus("tfidf")
        self.give_parent_data(df, response)
        self.connect()

        with self.assertRaises(SimilaritySearchError) as ctx:
            similarity_search(self.form_data(vector_column="embedding"))

        self.assertIn("tfidf", str(ctx.exception))

    def test_spacy_vectors_are_accepted(self):
        df, response = self.embedded_corpus("spacy")
        self.give_parent_data(df, response)
        self.connect()

        result = similarity_search(self.form_data(vector_column="embedding", top_k=2))

        self.assertEqual(result["search_stats"]["vectors"], "column embedding")

    def test_the_guard_does_not_fire_when_no_vector_column_is_used(self):
        """A tfidf node upstream is irrelevant if this node embeds the text
        itself — refusing then would block a legitimate pipeline."""
        df, response = self.embedded_corpus("tfidf")
        self.give_parent_data(df, response)
        self.connect()

        result = similarity_search(self.form_data(top_k=2))

        self.assertEqual(result["search_stats"]["vectors"], "embedded here")

    def test_the_provider_is_reported_on_connection_for_the_panel(self):
        df, response = self.embedded_corpus("tfidf")
        self.give_parent_data(df, response)

        self.connect()

        self.assertEqual(
            self.node_item.response_data["upstream_embedding_provider"], "tfidf",
        )


class NodeWiringTests(SimilarityNodeTestCase):
    def test_a_node_with_no_parent_says_so(self):
        with self.assertRaises(SimilaritySearchError) as ctx:
            similarity_search(self.form_data())

        self.assertIn("Connect this node", str(ctx.exception))

    def test_a_parent_that_has_not_run_says_so(self):
        self.connect()

        with self.assertRaises(SimilaritySearchError) as ctx:
            similarity_search(self.form_data())

        self.assertIn("Run the parent node first", str(ctx.exception))

    def test_connecting_copies_the_parent_frame_through(self):
        self.give_parent_data(corpus())

        self.connect()

        response = self.node_item.response_data
        self.assertIn("text", response["stats"]["column_names"])
        self.assertIn("text", response["text_columns_available"])

    def test_connecting_detects_a_vector_column_for_the_picker(self):
        df, response = corpus(), None
        df["embedding"] = [json.dumps([0.1] * 4)] * len(df)
        self.give_parent_data(df, response)

        self.connect()

        self.assertEqual(
            self.node_item.response_data["vector_columns_available"], ["embedding"],
        )

    def test_the_node_is_registered_in_the_dispatcher(self):
        self.assertIs(get_reader_function("similarity_search"), similarity_search)

    def test_the_runner_executes_it_against_its_parents_output(self):
        from node_editor.run_workflow.runner import run_workflow as run

        self.give_parent_data(corpus())
        self.connect()
        self.node_item.formData = {"query": QUERY, "top_k": 2}
        self.node_item.save(update_fields=["formData"])

        workflow_run = run(self.workflow.id, start_node_html_id=self.node_item.html_id)

        self.assertEqual(workflow_run.status, "success")
        self.node_item.refresh_from_db()
        out = self.output_frame(self.node_item.response_data)
        self.assertEqual(set(out["text"]), PASSWORD_DOCUMENTS)
