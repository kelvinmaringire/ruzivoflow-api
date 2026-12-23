"""
POST /api/node_editor/ai_assistant/ and the service / LLM factory behind it.

The chat model is faked, so no test calls Gemini.
"""
import io
import json
import shutil
import tempfile
from unittest import mock

from django.contrib.auth import get_user_model
import pandas as pd
from django.core.cache import cache
from django.core.files.base import ContentFile
from django.test import SimpleTestCase, TestCase, override_settings
from google.genai import errors as genai_errors
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.messages import AIMessage
from rest_framework.test import APIClient

from wagtail.documents.models import Document

from node_editor.ai_assistant.chains.file_context import describe_file
from node_editor.ai_assistant.config import Settings
from node_editor.ai_assistant.llm import LLMNotConfiguredError, get_llm
from node_editor.ai_assistant.schemas import BuildResult, ProposedChange
from node_editor.models import Node, NodeItem, Workflow
from node_editor.utils.text_ai import text_loader
from pricing.models import Plan

URL = "/api/node_editor/ai_assistant/"
GET_LLM = "node_editor.ai_assistant.graphs.nodes.get_llm"
GET_SETTINGS = "node_editor.ai_assistant.llm.get_settings"
BUILD_WORKFLOW = "node_editor.ai_assistant.graphs.nodes.build_workflow"


class AIAssistantEndpointTests(TestCase):
    def setUp(self):
        cache.clear()  # throttle history
        users = get_user_model().objects
        self.user = users.create_user(username="prouser", password="pass12345")
        self.user.profile.plan = Plan.objects.get(slug="pro")
        self.user.profile.save(update_fields=["plan"])
        self.client = APIClient()
        self.client.force_authenticate(self.user)

        patcher = mock.patch(GET_LLM)
        self.get_llm = patcher.start()
        self.addCleanup(patcher.stop)
        self.invoke = self.get_llm.return_value.invoke
        self.invoke.return_value = AIMessage("A workflow is a set of nodes.")

    def post(self, message="What is a workflow?"):
        return self.client.post(URL, {"message": message}, format="json")

    def test_returns_the_model_answer(self):
        response = self.post("  What is a workflow?  ")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], "A workflow is a set of nodes.")
        self.assertEqual(set(body), {"answer", "run_id"})  # run_id: see tests_ai_observability
        system, human = self.invoke.call_args.args[0]
        self.assertIn("Ruzivoflow assistant", system.content)
        self.assertEqual(human.content, "What is a workflow?")

    def test_requires_authentication(self):
        response = APIClient().post(URL, {"message": "hi"}, format="json")
        self.assertEqual(response.status_code, 401)
        self.invoke.assert_not_called()

    def test_requires_a_plan_with_the_assistant(self):
        starter = get_user_model().objects.create_user(username="starter", password="pass12345")
        self.client.force_authenticate(starter)
        self.assertEqual(self.post().status_code, 403)
        self.invoke.assert_not_called()

    def test_message_is_validated(self):
        for message in ("", "   ", "x" * 2001):
            with self.subTest(length=len(message)):
                response = self.post(message)
                self.assertEqual(response.status_code, 400)
                self.assertIn("message", response.json())
        self.invoke.assert_not_called()

    def test_is_rate_limited(self):
        for _ in range(20):
            self.assertEqual(self.post().status_code, 200)
        self.assertEqual(self.post().status_code, 429)

    def test_missing_key_maps_to_503(self):
        self.get_llm.side_effect = LLMNotConfiguredError("GEMINI_API_KEY is not configured on the server.")
        response = self.post()
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("GEMINI_API_KEY", response.json()["detail"])

    def test_busy_provider_maps_to_503(self):
        overloaded = genai_errors.ServerError(503, {"error": {"message": "overloaded", "status": "UNAVAILABLE"}})
        for error in (ModelRateLimitError("quota"), overloaded):
            with self.subTest(error=type(error).__name__):
                self.invoke.side_effect = error
                self.assertEqual(self.post().status_code, 503)

    def test_other_failures_map_to_502_without_leaking_details(self):
        self.invoke.side_effect = RuntimeError("secret detail")
        response = self.post()
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("secret detail", response.json()["detail"])

    def test_empty_answer_maps_to_502(self):
        self.invoke.return_value = AIMessage("")
        self.assertEqual(self.post().status_code, 502)


class AIAssistantFileRequestTests(TestCase):
    """A message with files goes to the build chains, which are faked here."""

    def setUp(self):
        cache.clear()
        media = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, media, ignore_errors=True)
        media_settings = override_settings(MEDIA_ROOT=media)
        media_settings.enable()
        self.addCleanup(media_settings.disable)

        users = get_user_model().objects
        self.user = users.create_user(username="prouser", password="pass12345")
        self.user.profile.plan = Plan.objects.get(slug="pro")
        self.user.profile.save(update_fields=["plan"])
        self.stranger = users.create_user(username="stranger", password="pass12345")
        self.client = APIClient()
        self.client.force_authenticate(self.user)

        self.csv = self.upload("people.csv", b"name,age\nAnn,31\nBen,17\n")

        patcher = mock.patch(BUILD_WORKFLOW)
        self.build = patcher.start()
        self.addCleanup(patcher.stop)
        change = ProposedChange.model_validate({"explanation": "Keeps adults.", "edits": [
            {"action": "create_node", "ref": "new_1", "node_type": "filter", "settings": {}},
        ]})
        self.build.return_value = BuildResult(status="workflow", message="Keeps adults.", change=change)

    def upload(self, name, content, user=None):
        return Document.objects.create(
            title=name, file=ContentFile(content, name=name), uploaded_by_user=user or self.user
        )

    def add_node(self, workflow, html_id, original_id, form_data=None):
        node = Node.objects.create(name=original_id, html_id=original_id, type="data", order=1)
        return NodeItem.objects.create(
            workflow=workflow, node=node, original_name=original_id, original_id=original_id,
            name=original_id, html_id=html_id, type="data", formData=form_data or {},
        )

    def post(self, **body):
        return self.client.post(URL, {"message": "Keep only adults", **body}, format="json")

    def test_returns_the_proposed_nodes(self):
        response = self.post(file_ids=[self.csv.id])
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], "Keeps adults.")
        self.assertEqual(body["result"]["status"], "workflow")
        self.assertEqual(body["result"]["change"]["edits"][0]["node_type"], "filter")

        message, files, workflow = self.build.call_args.args
        self.assertEqual(message, "Keep only adults")
        self.assertEqual(files, [{
            "file_id": self.csv.id, "title": "people.csv", "read_with": "read_csv", "node_id": None,
            "columns": [{"name": "name", "dtype": "object"}, {"name": "age", "dtype": "int64"}],
        }])
        self.assertEqual(workflow.nodes, [])

    def test_sends_the_open_workflow_without_hidden_nodes(self):
        workflow = Workflow.objects.create(user=self.user, name="Flow")
        self.add_node(workflow, "read_csv1", "read_csv", {"file_id": str(self.csv.id)})
        self.add_node(workflow, "ai_assistant1", "ai_assistant")

        self.assertEqual(self.post(file_ids=[self.csv.id], workflow_id=workflow.id).status_code, 200)
        _, files, snapshot = self.build.call_args.args
        self.assertEqual([node.id for node in snapshot.nodes], ["read_csv1"])
        self.assertEqual(files[0]["node_id"], "read_csv1")  # so no second read node is added

    def test_uses_the_files_the_canvas_already_reads_without_attachments(self):
        workflow = Workflow.objects.create(user=self.user, name="Flow")
        self.add_node(workflow, "read_csv1", "read_csv", {"file_id": str(self.csv.id)})
        self.add_node(workflow, "read_csv2", "read_csv", {})  # no file picked yet
        self.add_node(workflow, "filter1", "filter", {"file_id": "999"})  # not a source node

        response = self.post(workflow_id=workflow.id)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["result"]["status"], "workflow")
        _, files, _ = self.build.call_args.args
        self.assertEqual([(f["file_id"], f["node_id"]) for f in files], [(self.csv.id, "read_csv1")])

    def test_attached_and_canvas_files_are_merged_without_repeats(self):
        other = self.upload("orders.csv", b"id,total\n1,9.5\n")
        workflow = Workflow.objects.create(user=self.user, name="Flow")
        self.add_node(workflow, "read_csv1", "read_csv", {"file_id": self.csv.id})
        self.add_node(workflow, "read_csv2", "read_csv", {"file_id": str(other.id)})

        self.assertEqual(self.post(file_ids=[other.id], workflow_id=workflow.id).status_code, 200)
        _, files, _ = self.build.call_args.args
        self.assertEqual([f["file_id"] for f in files], [other.id, self.csv.id])
        self.assertEqual([f["node_id"] for f in files], ["read_csv2", "read_csv1"])

    def test_skips_canvas_files_that_cannot_be_used(self):
        theirs = self.upload("theirs.csv", b"a\n1\n", user=self.stranger)
        workflow = Workflow.objects.create(user=self.user, name="Flow")
        self.add_node(workflow, "read_csv1", "read_csv", {"file_id": theirs.id})
        self.add_node(workflow, "read_csv2", "read_csv", {"file_id": self.csv.id})

        self.assertEqual(self.post(workflow_id=workflow.id).status_code, 200)
        _, files, _ = self.build.call_args.args
        self.assertEqual([f["file_id"] for f in files], [self.csv.id])

    def test_a_workflow_without_source_data_still_gets_a_chat_reply(self):
        workflow = Workflow.objects.create(user=self.user, name="Flow")
        self.add_node(workflow, "read_csv1", "read_csv", {})
        with mock.patch(GET_LLM) as get_llm:
            get_llm.return_value.invoke.return_value = AIMessage(content="Attach a file first.")
            response = self.post(workflow_id=workflow.id)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("result", response.json())
        self.build.assert_not_called()

    def test_uses_the_table_a_source_node_without_a_file_has_loaded(self):
        workflow = Workflow.objects.create(user=self.user, name="Flow")
        buffer = io.BytesIO()
        pd.DataFrame({"name": ["Ann"], "age": [31]}).to_parquet(buffer, index=False)
        table = self.upload("read_sql1", buffer.getvalue())
        for html_id, response_data in (
            ("read_sql1", {"parquet_file_id": table.id}),
            ("read_sql2", {"parquet_file_id": table.id}),  # not that node's table
            ("read_sql3", {"pipeline_status": "error", "error": "no such table"}),
        ):
            node = self.add_node(workflow, html_id, "read_sql")
            node.type, node.response_data = "sourceAnchor", response_data
            node.save()

        self.assertEqual(self.post(workflow_id=workflow.id).status_code, 200)
        _, files, _ = self.build.call_args.args
        self.assertEqual(files, [{
            "title": "read_sql", "read_with": "read_sql", "node_id": "read_sql1",
            "columns": [{"name": "name", "dtype": "object"}, {"name": "age", "dtype": "int64"}],
        }])

    def test_refuses_another_users_file_or_workflow(self):
        theirs = self.upload("theirs.csv", b"a\n1\n", user=self.stranger)
        their_workflow = Workflow.objects.create(user=self.stranger, name="Theirs")
        for body in ({"file_ids": [theirs.id]}, {"file_ids": [self.csv.id], "workflow_id": their_workflow.id}):
            with self.subTest(body=body):
                self.assertEqual(self.post(**body).status_code, 400)
        self.build.assert_not_called()

    def test_refuses_files_no_source_node_reads(self):
        for name, content in (
            ("tool.exe", b"MZ"), ("empty.csv", b""), ("broken.xlsx", b"not a zip"), ("broken.json", b"{"),
        ):
            with self.subTest(name=name):
                response = self.post(file_ids=[self.upload(name, content).id])
                self.assertEqual(response.status_code, 400)
                self.assertIn(name, response.json()["detail"])
        self.build.assert_not_called()

    def test_file_ids_are_validated(self):
        for file_ids in ([0], ["x"], [1, 2, 3, 4]):
            with self.subTest(file_ids=file_ids):
                self.assertEqual(self.post(file_ids=file_ids).status_code, 400)

    def test_chain_failures_map_to_502_without_leaking_details(self):
        self.build.side_effect = RuntimeError("secret detail")
        response = self.post(file_ids=[self.csv.id])
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("secret detail", response.json()["detail"])

    def test_busy_provider_maps_to_503(self):
        self.build.side_effect = ModelRateLimitError("quota")
        self.assertEqual(self.post(file_ids=[self.csv.id]).status_code, 503)

    def test_describe_file_reads_only_a_sample(self):
        rows = b"n\n" + b"".join(b"%d\n" % i for i in range(500))
        file = describe_file(self.upload("big.csv", rows).id, self.user)
        self.assertEqual(file["columns"], [{"name": "n", "dtype": "int64"}])

    def columns(self, file):
        return {column["name"]: column["dtype"] for column in file["columns"]}

    def test_describe_file_excel(self):
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer) as writer:
            pd.DataFrame({"name": ["Ann"], "age": [31]}).to_excel(writer, sheet_name="People", index=False)
            pd.DataFrame({"city": ["Harare"]}).to_excel(writer, sheet_name="Places", index=False)
        file = describe_file(self.upload("people.xlsx", buffer.getvalue()).id, self.user)
        self.assertEqual(file["read_with"], "read_excel")
        # The first sheet, with its real types.
        self.assertEqual(self.columns(file), {"name": "object", "age": "int64"})
        self.assertEqual(file["sheets"], ["People", "Places"])

    def test_describe_file_json(self):
        content = json.dumps([{"name": "Ann", "address": {"city": "Harare"}}]).encode()
        file = describe_file(self.upload("people.json", content).id, self.user)
        self.assertEqual(file["read_with"], "read_json")
        self.assertEqual(list(self.columns(file)), ["name", "address"])

    def test_describe_file_text_documents(self):
        for name in ("notes.txt", "notes.md", "report.pdf", "letter.docx"):
            with self.subTest(name=name):
                # Not opened, so the content does not have to be a real PDF or Word file.
                file = describe_file(self.upload(name, b"hello").id, self.user)
                self.assertEqual(file["read_with"], "text_loader")
                self.assertEqual(list(self.columns(file)), list(text_loader.OUTPUT_COLUMNS))
                self.assertEqual(self.columns(file)["page"], "Int64")


class GetLLMTests(SimpleTestCase):
    def settings_with(self, **values):
        return mock.patch(GET_SETTINGS, return_value=Settings(_env_file=None, **values))

    def test_role_selects_the_model_and_settings_are_applied(self):
        with self.settings_with(
            gemini_api_key="test-key", gemini_model="chat-model", gemini_fast_model="fast-model",
            ai_timeout=12, ai_max_retries=3,
        ):
            chat, fast = get_llm(), get_llm("fast")
        self.assertIn("chat-model", chat.model)
        self.assertIn("fast-model", fast.model)
        self.assertEqual((chat.timeout, chat.max_retries), (12, 3))

    def test_unknown_role(self):
        with self.settings_with(gemini_api_key="test-key"), self.assertRaisesMessage(ValueError, "Unknown LLM role"):
            get_llm("poet")

    def test_missing_key(self):
        with self.settings_with(gemini_api_key=""), self.assertRaises(LLMNotConfiguredError):
            get_llm()
