from types import SimpleNamespace
from unittest.mock import patch

from django.test import SimpleTestCase

from node_editor.ai_assistant.assistant import (
    _build_correction_prompt,
    find_invalid_edges,
)


def _fake_template(node_html_id):
    """Stand-in for resolve_node_template() that needs no DB — html_id round-trips."""
    return SimpleNamespace(html_id=node_html_id)


class FindInvalidEdgesTestCase(SimpleTestCase):
    """
    find_invalid_edges is the DB-free pre-flight check run_assistant uses to decide
    whether to send a proposed graph back to Gemini for self-correction before ever
    calling materialize_graph. It must catch exactly what materialize_graph would
    reject (same _validate_edges core), since a spec that passes here is expected
    to keep every edge it proposed once persisted.
    """

    def test_detects_second_wire_into_single_input_node(self):
        # Reported live: Gemini fanned two sources into one single-input Bar Chart.
        spec = {
            "nodes": [
                {"ref": "n1", "node_html_id": "read_csv"},
                {"ref": "n2", "node_html_id": "read_excel"},
                {"ref": "n3", "node_html_id": "bar_chart"},
            ],
            "edges": [
                {"from": "n1", "to": "n3"},
                {"from": "n2", "to": "n3"},
            ],
        }
        snapshot = {"nodes": [], "edges": []}
        with patch(
            "node_editor.ai_assistant.assistant.resolve_node_template",
            side_effect=_fake_template,
        ):
            invalid = find_invalid_edges(spec, snapshot)

        self.assertEqual(len(invalid), 1)
        self.assertEqual(invalid[0]["from"], "n2")
        self.assertEqual(invalid[0]["to"], "n3")
        self.assertIn("only one incoming connection", invalid[0]["reason"])

    def test_corrected_spec_with_one_wire_passes(self):
        spec = {
            "nodes": [
                {"ref": "n1", "node_html_id": "read_csv"},
                {"ref": "n3", "node_html_id": "bar_chart"},
            ],
            "edges": [{"from": "n1", "to": "n3"}],
        }
        snapshot = {"nodes": [], "edges": []}
        with patch(
            "node_editor.ai_assistant.assistant.resolve_node_template",
            side_effect=_fake_template,
        ):
            self.assertEqual(find_invalid_edges(spec, snapshot), [])

    def test_accounts_for_existing_workflow_connections(self):
        # A new edge into an existing node that already has its one input filled.
        spec = {
            "nodes": [{"ref": "n1", "node_html_id": "read_csv"}],
            "edges": [{"from": "n1", "to": "existing_chart"}],
        }
        snapshot = {
            "nodes": [
                {"html_id": "existing_chart", "original_id": "bar_chart"},
                {"html_id": "existing_reader", "original_id": "read_csv"},
            ],
            "edges": [{"sourceId": "existing_reader", "targetId": "existing_chart"}],
        }
        with patch(
            "node_editor.ai_assistant.assistant.resolve_node_template",
            side_effect=_fake_template,
        ):
            invalid = find_invalid_edges(spec, snapshot)

        self.assertEqual(len(invalid), 1)
        self.assertEqual(invalid[0]["to"], "existing_chart")


class BuildCorrectionPromptTestCase(SimpleTestCase):
    def test_includes_original_prompt_reasons_and_prior_spec(self):
        prior_spec = {"nodes": [], "edges": [{"from": "n2", "to": "n3"}]}
        invalid_edges = [
            {"from": "n2", "to": "n3", "reason": "Target accepts only one incoming connection."}
        ]
        prompt = _build_correction_prompt("Build a signup dashboard", prior_spec, invalid_edges)

        self.assertIn("Build a signup dashboard", prompt)
        self.assertIn("n2 -> n3", prompt)
        self.assertIn("accepts only one incoming connection", prompt)
        self.assertIn('"n2"', prompt)  # prior spec JSON is included verbatim
