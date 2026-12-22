"""The assistant's LangGraph graph and its per-workflow memory (ai_assistant/graphs/).

The chat model and the build chains are faked, so no test calls Gemini. Graph
tests use LangGraph's InMemorySaver; the endpoint and deletion tests use the
real PostgresSaver tables in the test database (migration 0016).
"""
import tempfile
import uuid
from unittest import mock

from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.core.files.base import ContentFile
from django.db import transaction
from django.test import SimpleTestCase, TestCase, override_settings
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from rest_framework.test import APIClient
from wagtail.documents.models import Document

from node_editor.ai_assistant.graphs import AssistantContext, build_graph, open_checkpointer, thread_id_for
from node_editor.ai_assistant.graphs.checkpointer import delete_workflow_memory
from node_editor.ai_assistant.graphs.history import summarize_edits, turns_from_messages
from node_editor.ai_assistant.graphs.nodes import MAX_HISTORY_MESSAGES, EmptyReplyError, recent_history
from node_editor.ai_assistant.schemas import BuildResult, ProposedChange, WorkflowSnapshot
from node_editor.models import Workflow
from pricing.models import Plan

URL = "/api/node_editor/ai_assistant/"
GET_LLM = "node_editor.ai_assistant.graphs.nodes.get_llm"
BUILD_WORKFLOW = "node_editor.ai_assistant.graphs.nodes.build_workflow"
DELETE_MEMORY = "node_editor.ai_assistant.graphs.delete_workflow_memory"


def prompt_of(invoke, call=-1):
    """The messages sent to the faked chat model, as (type, text) pairs."""
    return [(m.type, m.content) for m in invoke.call_args_list[call].args[0]]


class GraphTests(SimpleTestCase):
    def setUp(self):
        patcher = mock.patch(GET_LLM)
        self.invoke = patcher.start().return_value.invoke
        self.addCleanup(patcher.stop)
        self.invoke.side_effect = lambda messages, config=None: AIMessage(f"re: {messages[-1].content}")

        patcher = mock.patch(BUILD_WORKFLOW)
        self.build = patcher.start()
        self.addCleanup(patcher.stop)
        self.build.return_value = BuildResult(status="workflow", message="Keeps adults.")

        self.memory = InMemorySaver()

    def ask(self, message, thread="workflow:1", mode="chat", checkpointer=True):
        graph = build_graph(self.memory if checkpointer else None)
        config = {"configurable": {"thread_id": thread}} if checkpointer else {}
        return graph.invoke(
            {"messages": []}, config=config, context=AssistantContext(message=message, mode=mode),
        )

    def test_chat_mode_calls_the_chat_model(self):
        state = self.ask("Hi")
        self.assertEqual(state["answer"], "re: Hi")
        self.assertIsNone(state["result"])
        self.build.assert_not_called()

    def test_build_mode_runs_the_build_chains(self):
        state = self.ask("Keep adults", mode="build")
        self.assertEqual(state["answer"], "Keeps adults.")
        self.assertEqual(state["result"]["status"], "workflow")
        self.invoke.assert_not_called()

    def test_the_next_message_sees_the_conversation(self):
        self.ask("Keep adults", mode="build")
        self.ask("Why?")
        self.assertEqual(prompt_of(self.invoke)[1:], [
            ("human", "Keep adults"), ("ai", "Keeps adults."), ("human", "Why?"),
        ])

    def test_threads_do_not_share_memory(self):
        self.ask("First", thread="workflow:1")
        self.ask("Second", thread="workflow:2")
        self.assertEqual(prompt_of(self.invoke)[1:], [("human", "Second")])

    def test_without_a_checkpointer_nothing_is_remembered(self):
        self.ask("First", checkpointer=False)
        self.ask("Second", checkpointer=False)
        self.assertEqual(prompt_of(self.invoke)[1:], [("human", "Second")])

    def test_a_failed_reply_saves_nothing(self):
        self.ask("First")
        self.invoke.side_effect = [AIMessage(""), AIMessage("ok")]
        with self.assertRaises(EmptyReplyError):
            self.ask("Lost")
        self.ask("Again")
        self.assertEqual(prompt_of(self.invoke)[1:], [
            ("human", "First"), ("ai", "re: First"), ("human", "Again"),
        ])

    def test_only_recent_history_reaches_the_model(self):
        messages = []
        for i in range(15):
            messages += [HumanMessage(f"q{i}"), AIMessage(f"a{i}")]
        recent = recent_history(messages)
        self.assertLessEqual(len(recent), MAX_HISTORY_MESSAGES)
        self.assertEqual(recent[0].type, "human")
        self.assertEqual(recent[-1].content, "a14")
        self.assertEqual(recent_history([]), [])


class AssistantMemoryEndpointTests(TestCase):
    """POST /ai_assistant/ remembers per workflow, in PostgresSaver."""

    def setUp(self):
        cache.clear()
        users = get_user_model().objects
        self.user = users.create_user(username="prouser", password="pass12345")
        self.user.profile.plan = Plan.objects.get(slug="pro")
        self.user.profile.save(update_fields=["plan"])
        self.stranger = users.create_user(username="stranger", password="pass12345")
        self.client = APIClient()
        self.client.force_authenticate(self.user)

        patcher = mock.patch(GET_LLM)
        self.invoke = patcher.start().return_value.invoke
        self.addCleanup(patcher.stop)
        self.invoke.side_effect = lambda messages, config=None: AIMessage(f"re: {messages[-1].content}")

        self.workflow = Workflow.objects.create(user=self.user, name="Flow")
        self.addCleanup(delete_workflow_memory, self.workflow.id)

    def post(self, message, **body):
        response = self.client.post(URL, {"message": message, **body}, format="json")
        self.assertEqual(response.status_code, 200, response.content)
        return response.json()

    def test_a_workflow_remembers_the_conversation(self):
        self.post("First", workflow_id=self.workflow.id)
        body = self.post("Second", workflow_id=self.workflow.id)
        self.assertEqual(body["answer"], "re: Second")
        self.assertEqual(set(body), {"answer", "run_id"})
        self.assertEqual(prompt_of(self.invoke)[1:], [
            ("human", "First"), ("ai", "re: First"), ("human", "Second"),
        ])

    def test_no_workflow_no_memory(self):
        self.post("First")
        self.post("Second")
        self.assertEqual(prompt_of(self.invoke)[1:], [("human", "Second")])

    def test_another_users_workflow_gets_no_memory(self):
        theirs = Workflow.objects.create(user=self.stranger, name="Theirs")
        self.addCleanup(delete_workflow_memory, theirs.id)
        self.post("First", workflow_id=theirs.id)
        self.post("Second", workflow_id=theirs.id)
        self.assertEqual(prompt_of(self.invoke)[1:], [("human", "Second")])
        with open_checkpointer() as checkpointer:
            self.assertIsNone(checkpointer.get_tuple({"configurable": {"thread_id": thread_id_for(theirs.id)}}))


class DeleteWorkflowMemoryTests(TestCase):
    """Deleting a workflow, in any way, deletes its memory thread after commit."""

    def setUp(self):
        self.user = get_user_model().objects.create_user(username="owner", password="pass12345")
        self.workflow = Workflow.objects.create(user=self.user, name="Flow")
        patcher = mock.patch(DELETE_MEMORY)
        self.delete_memory = patcher.start()
        self.addCleanup(patcher.stop)

    def test_workflow_delete(self):
        workflow_id = self.workflow.id
        with self.captureOnCommitCallbacks(execute=True):
            self.workflow.delete()
        self.delete_memory.assert_called_once_with(workflow_id)

    def test_bulk_delete_endpoint(self):
        client = APIClient()
        client.force_authenticate(self.user)
        workflow_id = self.workflow.id
        with self.captureOnCommitCallbacks(execute=True):
            response = client.post("/api/node_editor/bulk_delete/", {"ids": [workflow_id]}, format="json")
        self.assertEqual(response.status_code, 200, response.content)
        self.delete_memory.assert_called_once_with(workflow_id)

    def test_deleting_the_user_cascades(self):
        workflow_id = self.workflow.id
        with self.captureOnCommitCallbacks(execute=True):
            self.user.delete()
        self.delete_memory.assert_called_once_with(workflow_id)

    def test_a_rolled_back_delete_keeps_the_memory(self):
        with self.captureOnCommitCallbacks(execute=True):
            try:
                with transaction.atomic():
                    self.workflow.delete()
                    raise RuntimeError("roll back")
            except RuntimeError:
                pass
        self.delete_memory.assert_not_called()


class PostgresCheckpointerTests(TestCase):
    """PostgresSaver round trip on the migrated tables."""

    def test_saves_reloads_and_deletes_a_thread(self):
        workflow_id = f"test-{uuid.uuid4()}"
        config = {"configurable": {"thread_id": thread_id_for(workflow_id)}}
        with mock.patch(GET_LLM) as get_llm:
            get_llm.return_value.invoke.return_value = AIMessage("Hello")
            with open_checkpointer() as checkpointer:
                build_graph(checkpointer).invoke(
                    {"messages": []}, config=config, context=AssistantContext(message="Hi"),
                )

        with open_checkpointer() as checkpointer:  # a new connection, as the next request would use
            messages = build_graph(checkpointer).get_state(config).values["messages"]
        self.assertEqual([(m.type, m.content) for m in messages], [("human", "Hi"), ("ai", "Hello")])

        delete_workflow_memory(workflow_id)
        with open_checkpointer() as checkpointer:
            self.assertIsNone(checkpointer.get_tuple(config))


class HistoryFormatTests(SimpleTestCase):
    """graphs/history.py: messages to readable turns."""

    def test_turns_saved_without_details_still_show(self):
        turns = turns_from_messages([HumanMessage("Hi"), AIMessage("Hello"), HumanMessage("Unanswered")])
        self.assertEqual(turns, [{
            "question": "Hi", "asked_at": None, "files": [], "answer": "Hello", "answered_at": None,
            "kind": None, "status": None, "warning": None, "edits": [],
        }])

    def test_edits_are_described_by_node_type_and_name(self):
        workflow = WorkflowSnapshot.model_validate({"nodes": [
            {"id": "read_csv1", "type": "read_csv", "name": "Read CSV", "position": {"x": 0, "y": 0}},
            {"id": "bar1", "type": "bar_chart", "name": "Old chart"},
        ]})
        change = ProposedChange.model_validate({"explanation": "x", "edits": [
            {"action": "create_node", "ref": "new_1", "node_type": "filter", "settings": {}},
            {"action": "connect_nodes", "source": "read_csv1", "target": "new_1"},
            {"action": "delete_node", "node_id": "bar1"},
        ]})
        result = BuildResult(status="workflow", message="x", change=change, graph=workflow.apply(change))
        edits = summarize_edits(result, workflow)
        self.assertEqual(edits[0], {"action": "create_node", "node": {"type": "filter", "name": "Filter"}})
        self.assertEqual(edits[1]["source"], {"type": "read_csv", "name": "Read CSV"})
        self.assertEqual(edits[2], {"action": "delete_node", "node": {"type": "bar_chart", "name": "Old chart"}})
        self.assertEqual(summarize_edits(BuildResult(status="clarify", message="Which column?"), workflow), [])


@override_settings(MEDIA_ROOT=tempfile.mkdtemp())
class AssistantHistoryEndpointTests(TestCase):
    """GET / DELETE /ai_assistant/history/, on the real PostgresSaver tables."""

    URL = "/api/node_editor/ai_assistant/history/"

    def setUp(self):
        cache.clear()
        users = get_user_model().objects
        self.user = users.create_user(username="prouser", password="pass12345")
        self.user.profile.plan = Plan.objects.get(slug="pro")
        self.user.profile.save(update_fields=["plan"])
        self.stranger = users.create_user(username="stranger", password="pass12345")
        self.client = APIClient()
        self.client.force_authenticate(self.user)
        self.workflow = Workflow.objects.create(user=self.user, name="Flow")
        self.addCleanup(delete_workflow_memory, self.workflow.id)

        for target, attr in ((GET_LLM, "get_llm"), (BUILD_WORKFLOW, "build")):
            patcher = mock.patch(target)
            setattr(self, attr, patcher.start())
            self.addCleanup(patcher.stop)
        self.get_llm.return_value.invoke.return_value = AIMessage("A workflow is a set of nodes.")
        change = ProposedChange.model_validate({"explanation": "Keeps adults.", "edits": [
            {"action": "create_node", "ref": "new_1", "node_type": "filter", "settings": {}},
        ]})
        self.build.return_value = BuildResult(
            status="workflow", message="Keeps adults.", change=change, graph=WorkflowSnapshot().apply(change),
        )
        self.csv = Document.objects.create(
            title="people.csv", file=ContentFile(b"name,age\nAnn,31\n", name="people.csv"),
            uploaded_by_user=self.user,
        )

    def history(self, workflow_id=None, method="get"):
        url = f"{self.URL}?workflow_id={workflow_id or self.workflow.id}"
        return getattr(self.client, method)(url)

    def ask(self, message, **body):
        response = self.client.post(URL, {"message": message, "workflow_id": self.workflow.id, **body}, format="json")
        self.assertEqual(response.status_code, 200, response.content)

    def test_an_empty_workflow_has_no_turns(self):
        response = self.history()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"turns": []})

    def test_returns_each_turn_in_order_with_its_output(self):
        self.ask("What is a workflow?")
        self.ask("Keep only adults", file_ids=[self.csv.id])
        chat, build = self.history().json()["turns"]

        self.assertEqual(chat["question"], "What is a workflow?")
        self.assertEqual(chat["answer"], "A workflow is a set of nodes.")
        self.assertEqual((chat["kind"], chat["status"], chat["files"], chat["edits"]), ("chat", None, [], []))
        self.assertIsNotNone(chat["asked_at"])

        self.assertEqual((build["kind"], build["status"], build["files"]), ("build", "workflow", ["people.csv"]))
        self.assertEqual(build["edits"], [{"action": "create_node", "node": {"type": "filter", "name": "Filter"}}])

    def test_delete_clears_the_conversation(self):
        self.ask("What is a workflow?")
        self.assertEqual(self.history(method="delete").status_code, 204)
        self.assertEqual(self.history().json(), {"turns": []})

    def test_only_the_owner_can_read_or_clear(self):
        theirs = Workflow.objects.create(user=self.stranger, name="Theirs")
        for method in ("get", "delete"):
            with self.subTest(method=method):
                self.assertEqual(self.history(theirs.id, method).status_code, 404)

    def test_workflow_id_is_required(self):
        self.assertEqual(self.client.get(self.URL).status_code, 400)

    def test_an_unreachable_memory_store_maps_to_503(self):
        with mock.patch("node_editor.ai_assistant.graphs.history.read_history", side_effect=RuntimeError("down")):
            self.assertEqual(self.history().status_code, 503)
