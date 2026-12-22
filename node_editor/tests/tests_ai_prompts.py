"""The AI assistant's prompt templates (node_editor/ai_assistant/prompts). No API calls."""
import re

from django.test import SimpleTestCase

from node_editor.ai_assistant.prompts.generate import BUILD_PROMPT, extra_rules_for
from node_editor.ai_assistant.prompts.grader import GRADER_PROMPT
from node_editor.ai_assistant.prompts.router import NODE_CATALOG, ROUTER_PROMPT
from node_editor.ai_assistant.prompts.system import SYSTEM_RULES
from node_editor.utils.node_schemas import NODE_SCHEMAS

PROMPTS = {
    "router": (ROUTER_PROMPT, {"files", "workflow", "likely_nodes", "message"}),
    "generate": (BUILD_PROMPT, {"node_schemas", "extra_rules", "files", "workflow", "message"}),
    "grader": (GRADER_PROMPT, {"message", "context", "result"}),
}


class PromptTemplateTests(SimpleTestCase):
    def test_inputs_and_version(self):
        for name, (prompt, inputs) in PROMPTS.items():
            with self.subTest(prompt=name):
                self.assertEqual(set(prompt.input_variables), inputs)
                self.assertEqual(prompt.metadata["prompt"], name)
                self.assertTrue(prompt.metadata["prompt_version"])

    def test_json_and_braces_in_the_inputs_are_kept_as_they_are(self):
        for name, (prompt, inputs) in PROMPTS.items():
            with self.subTest(prompt=name):
                system, human = prompt.invoke({key: f'{{"{key}": "{{x}}"}}' for key in inputs}).to_messages()
                for key in inputs:
                    self.assertIn(f'{{"{key}": "{{x}}"}}', human.content)
                    # Fixed text only, so the provider can cache it.
                    self.assertNotIn(f'"{key}"', system.content)

    def test_the_build_prompt_starts_with_the_shared_rules(self):
        self.assertTrue(BUILD_PROMPT.messages[0].prompt.template.startswith(SYSTEM_RULES))

    def test_catalog_lists_every_node_type(self):
        words = set(re.findall(r"[a-z_]+", NODE_CATALOG))
        self.assertEqual({node["id"] for node in NODE_SCHEMAS} - words, set())

    def test_extra_rules_only_for_the_nodes_in_use(self):
        self.assertEqual(extra_rules_for(["merge", "bar_chart"]), "")
        rules = extra_rules_for(["python_code", "send_mail"])
        self.assertIn("output_df", rules)
        self.assertIn("execute_send false", rules)
        self.assertNotIn("feature_select", rules)
