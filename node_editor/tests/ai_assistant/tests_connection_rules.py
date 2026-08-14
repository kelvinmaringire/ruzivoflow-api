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

    def test_self_connection_rejected(self):
        allowed, reason = evaluate_connection("filter", "filter")
        self.assertFalse(allowed)
        self.assertEqual(reason, "A node cannot connect to itself.")

    def test_unknown_node_type_rejected(self):
        allowed, reason = evaluate_connection("save_code", "filter")
        self.assertFalse(allowed)
        self.assertEqual(reason, "This node type is not connectable.")
