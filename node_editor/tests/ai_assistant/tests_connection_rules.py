import json
import os
from pathlib import Path

from django.test import SimpleTestCase

import node_editor
from node_editor.ai_assistant.connection_rules import (
    evaluate_connection,
)

# Anchored on the package rather than counted back from this file, so moving
# this test between test subpackages cannot silently break the lookup.
_NODE_EDITOR_DIR = Path(node_editor.__file__).resolve().parent
_API_ROOT = _NODE_EDITOR_DIR.parent

_BACKEND_RULES_FILE = str(_NODE_EDITOR_DIR / "ai_assistant" / "node_connection_rules.json")
# ruzivoflow-web lives alongside ruzivoflow-api in the monorepo checkout, but the two
# apps are deployed/tested independently — this file may not exist in every environment
# (e.g. a CI job that only checks out the backend), so this test skips rather than fails
# when it can't find the frontend copy to compare against.
_FRONTEND_RULES_FILE = str(
    _API_ROOT.parent / "ruzivoflow-web" / "src" / "utils" / "nodeConnectionRules.json"
)


class ConnectionRulesSyncTestCase(SimpleTestCase):
    """
    connection_rules.py in the backend is a hand-maintained duplicate of
    ruzivoflow-web/src/utils/nodeConnectionRules.json (no shared build step between
    the two apps). This test is the tripwire: if someone edits node ports/rules on
    one side and forgets the other, this fails instead of the drift going unnoticed
    until an AI-generated connection is wrongly accepted or rejected.
    """

    def test_backend_copy_matches_frontend_source_of_truth(self):
        if not os.path.exists(_FRONTEND_RULES_FILE):
            self.skipTest("ruzivoflow-web checkout not present alongside ruzivoflow-api; skipping sync check.")

        with open(_BACKEND_RULES_FILE, encoding="utf-8") as f:
            backend_rules = json.load(f)
        with open(_FRONTEND_RULES_FILE, encoding="utf-8") as f:
            frontend_rules = json.load(f)

        self.assertEqual(
            backend_rules,
            frontend_rules,
            "node_connection_rules.json (backend) has drifted from "
            "ruzivoflow-web/src/utils/nodeConnectionRules.json (frontend). "
            "Update both files together.",
        )


class EvaluateConnectionTestCase(SimpleTestCase):
    def test_simple_table_to_table_allowed(self):
        allowed, reason = evaluate_connection("read_csv", "filter")
        self.assertTrue(allowed)
        self.assertIsNone(reason)

    def test_model_output_into_visualization_denied(self):
        allowed, reason = evaluate_connection("train", "bar_chart")
        self.assertFalse(allowed)
        self.assertIn("incompatible", reason)

    def test_merge_accepts_two_table_inputs(self):
        allowed, _ = evaluate_connection("read_excel", "merge", ["read_csv"])
        self.assertTrue(allowed)

    def test_merge_rejects_third_input(self):
        allowed, reason = evaluate_connection("read_json", "merge", ["read_csv", "read_excel"])
        self.assertFalse(allowed)
        self.assertIn("already has all", reason)

    def test_predict_accepts_model_and_data_ports(self):
        model_allowed, _ = evaluate_connection("train", "predict")
        data_allowed, _ = evaluate_connection("read_csv", "predict", ["train"])
        self.assertTrue(model_allowed)
        self.assertTrue(data_allowed)

    def test_send_mail_accepts_either_a_table_or_a_document(self):
        """
        Its one input port is typed "attachment", which both "table" and
        "document" widen into — so a Report and an Aggregation are equally
        valid sources for it.
        """
        table_allowed, _ = evaluate_connection("aggregation", "send_mail")
        document_allowed, _ = evaluate_connection("report", "send_mail")
        self.assertTrue(table_allowed)
        self.assertTrue(document_allowed)

    def test_send_mail_rejects_a_second_input(self):
        """
        One port, so one source. This is the case that caught the port
        accounting comparing raw output types against the slot without the
        same widening the acceptance check uses: a connected table did not
        register as occupying an "attachment" slot, and a Report got in too.
        """
        allowed, reason = evaluate_connection("report", "send_mail", ["aggregation"])
        self.assertFalse(allowed)
        self.assertIn("only one incoming connection", reason)

    def test_send_mail_passes_its_table_onward(self):
        allowed, _ = evaluate_connection("send_mail", "save_file")
        self.assertTrue(allowed)

    def test_text_loader_feeds_the_table_nodes(self):
        """It is a source node that emits a table, so it wires up like a reader."""
        allowed, reason = evaluate_connection("text_loader", "filter")
        self.assertTrue(allowed)
        self.assertIsNone(reason)

    def test_nothing_connects_into_text_loader(self):
        allowed, reason = evaluate_connection("read_csv", "text_loader")
        self.assertFalse(allowed)
        self.assertIn("does not accept incoming", reason)

    def test_text_loader_feeds_text_cleaner(self):
        """The headline Text AI pairing."""
        allowed, reason = evaluate_connection("text_loader", "text_cleaner")
        self.assertTrue(allowed)
        self.assertIsNone(reason)

    def test_text_cleaner_passes_its_table_onward(self):
        allowed, _ = evaluate_connection("text_cleaner", "aggregation")
        self.assertTrue(allowed)

    def test_any_table_source_can_feed_text_cleaner(self):
        """It is not restricted to Text Loader — a CSV of reviews is the other
        obvious input."""
        allowed, _ = evaluate_connection("read_csv", "text_cleaner")
        self.assertTrue(allowed)

    def test_text_cleaner_takes_only_one_input(self):
        allowed, reason = evaluate_connection("read_csv", "text_cleaner", ["text_loader"])
        self.assertFalse(allowed)
        self.assertIn("only one incoming connection", reason)

    def test_the_text_ai_chain_wires_up_end_to_end(self):
        """Text Loader → Text Cleaner → Tokenizer → Aggregation, the pipeline
        the Text AI nodes are meant to form."""
        for source, target in (
            ("text_loader", "text_cleaner"),
            ("text_cleaner", "tokenizer"),
            ("tokenizer", "aggregation"),
        ):
            allowed, reason = evaluate_connection(source, target)
            self.assertTrue(allowed, f"{source} -> {target}: {reason}")

    def test_a_tokenizer_can_follow_any_table_source(self):
        allowed, _ = evaluate_connection("read_csv", "tokenizer")
        self.assertTrue(allowed)

    def test_tokenizer_takes_only_one_input(self):
        allowed, reason = evaluate_connection("read_csv", "tokenizer", ["text_cleaner"])
        self.assertFalse(allowed)
        self.assertIn("only one incoming connection", reason)

    def test_the_embedding_chain_wires_up_end_to_end(self):
        """Text Loader → Text Cleaner → Text Embedding → Clustering, the
        pipeline the embedding node exists to enable."""
        for source, target in (
            ("text_cleaner", "text_embedding"),
            ("text_embedding", "clustering"),
            ("text_loader", "text_embedding"),
        ):
            allowed, reason = evaluate_connection(source, target)
            self.assertTrue(allowed, f"{source} -> {target}: {reason}")

    def test_text_embedding_takes_only_one_input(self):
        allowed, reason = evaluate_connection("read_csv", "text_embedding", ["text_cleaner"])
        self.assertFalse(allowed)
        self.assertIn("only one incoming connection", reason)

    def test_classification_wires_into_the_ml_nodes(self):
        """The documented integration: classify to create a target column, then
        train a real model on it."""
        for source, target in (
            ("text_cleaner", "text_classification"),
            ("text_classification", "feature_select"),
            ("text_classification", "aggregation"),
        ):
            allowed, reason = evaluate_connection(source, target)
            self.assertTrue(allowed, f"{source} -> {target}: {reason}")

    def test_text_classification_takes_only_one_input(self):
        allowed, reason = evaluate_connection(
            "read_csv", "text_classification", ["text_cleaner"],
        )
        self.assertFalse(allowed)
        self.assertIn("only one incoming connection", reason)

    def test_sentiment_wires_into_the_text_ai_chain(self):
        for source, target in (
            ("text_loader", "sentiment_analysis"),
            ("text_cleaner", "sentiment_analysis"),
            ("sentiment_analysis", "aggregation"),
            ("sentiment_analysis", "bar_chart"),
        ):
            allowed, reason = evaluate_connection(source, target)
            self.assertTrue(allowed, f"{source} -> {target}: {reason}")

    def test_sentiment_analysis_takes_only_one_input(self):
        allowed, reason = evaluate_connection(
            "read_csv", "sentiment_analysis", ["text_cleaner"],
        )
        self.assertFalse(allowed)
        self.assertIn("only one incoming connection", reason)

    def test_the_retrieval_chain_wires_up_end_to_end(self):
        """Text Loader → Text Cleaner → Text Embedding → Similarity Search, the
        pipeline from the node's own design sketch."""
        for source, target in (
            ("text_cleaner", "text_embedding"),
            ("text_embedding", "similarity_search"),
            ("text_loader", "similarity_search"),
            ("similarity_search", "save_file"),
        ):
            allowed, reason = evaluate_connection(source, target)
            self.assertTrue(allowed, f"{source} -> {target}: {reason}")

    def test_similarity_search_takes_only_one_input(self):
        """The query is configuration, not a second input port — so a second
        table cannot be wired in expecting it to be searched for."""
        allowed, reason = evaluate_connection(
            "read_csv", "similarity_search", ["text_embedding"],
        )
        self.assertFalse(allowed)
        self.assertIn("only one incoming connection", reason)

    def test_the_entity_chain_wires_up_end_to_end(self):
        """Text Loader → Text Cleaner → Entity Recognition → Aggregation, the
        pipeline this node exists for: prose in, counted names out."""
        for source, target in (
            ("text_loader", "ner"),
            ("text_cleaner", "ner"),
            ("ner", "aggregation"),
            ("ner", "bar_chart"),
            ("ner", "save_file"),
        ):
            allowed, reason = evaluate_connection(source, target)
            self.assertTrue(allowed, f"{source} -> {target}: {reason}")

    def test_entity_recognition_takes_only_one_input(self):
        allowed, reason = evaluate_connection("read_csv", "ner", ["text_cleaner"])
        self.assertFalse(allowed)
        self.assertIn("only one incoming connection", reason)

    def test_entity_recognition_feeds_the_other_text_ai_nodes(self):
        """Its output is still a table of text, so the rest of the category can
        read it — annotated text into Text Cleaner, entity rows into a search."""
        for target in ("text_cleaner", "sentiment_analysis", "similarity_search"):
            allowed, reason = evaluate_connection("ner", target)
            self.assertTrue(allowed, f"ner -> {target}: {reason}")

    def test_the_document_chain_wires_up_end_to_end(self):
        """Text Loader → Text Cleaner → Save Document, the round trip this node
        exists to close."""
        for source, target in (
            ("text_loader", "save_document"),
            ("text_cleaner", "save_document"),
            ("ner", "save_document"),
            ("read_csv", "save_document"),
        ):
            allowed, reason = evaluate_connection(source, target)
            self.assertTrue(allowed, f"{source} -> {target}: {reason}")

    def test_nothing_comes_out_of_save_document(self):
        """It is a terminal node — it writes a file, not a table."""
        allowed, reason = evaluate_connection("save_document", "text_cleaner")
        self.assertFalse(allowed)
        self.assertIn("no output", reason)

    def test_save_document_takes_only_one_input(self):
        allowed, reason = evaluate_connection(
            "read_csv", "save_document", ["text_cleaner"],
        )
        self.assertFalse(allowed)
        self.assertIn("only one incoming connection", reason)

    def test_self_connection_rejected(self):
        allowed, reason = evaluate_connection("filter", "filter")
        self.assertFalse(allowed)
        self.assertEqual(reason, "A node cannot connect to itself.")

    def test_unknown_node_type_rejected(self):
        allowed, reason = evaluate_connection("save_code", "filter")
        self.assertFalse(allowed)
        self.assertEqual(reason, "This node type is not connectable.")
