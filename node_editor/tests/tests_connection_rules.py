import json
import os

from django.test import SimpleTestCase

from node_editor.utils.miscellaneous.ai_assistant.connection_rules import (
    evaluate_connection,
)

_BACKEND_RULES_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "utils", "miscellaneous", "ai_assistant", "node_connection_rules.json",
)
# ruzivoflow-web lives alongside ruzivoflow-api in the monorepo checkout, but the two
# apps are deployed/tested independently — this file may not exist in every environment
# (e.g. a CI job that only checks out the backend), so this test skips rather than fails
# when it can't find the frontend copy to compare against.
_FRONTEND_RULES_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "..", "ruzivoflow-web", "src", "utils", "nodeConnectionRules.json",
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

    def test_self_connection_rejected(self):
        allowed, reason = evaluate_connection("filter", "filter")
        self.assertFalse(allowed)
        self.assertEqual(reason, "A node cannot connect to itself.")

    def test_unknown_node_type_rejected(self):
        allowed, reason = evaluate_connection("save_code", "filter")
        self.assertFalse(allowed)
        self.assertEqual(reason, "This node type is not connectable.")
