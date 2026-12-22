"""AI assistant observability: tracing, token/cost accounting, feedback, monitoring.

No test talks to LangSmith: the client is a mock. ``manage.py check_langsmith
--trace`` is the live check.
"""
import uuid
from decimal import Decimal
from unittest import mock

from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.test import SimpleTestCase, TestCase
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langsmith import Client
from rest_framework.test import APIClient

from node_editor.ai_assistant.config import Settings
from node_editor.ai_assistant.llm import LLMNotConfiguredError
from node_editor.ai_assistant.observability import cost, feedback, monitoring, tracing
from node_editor.ai_assistant.observability.models import AssistantRun
from node_editor.ai_assistant.observability.tracing import run_config, trace_request
from pricing.models import Plan

URL = "/api/node_editor/ai_assistant/"
FEEDBACK_URL = "/api/node_editor/ai_assistant/feedback/"
GET_LLM = "node_editor.ai_assistant.graphs.nodes.get_llm"


def reply(text="Hi", model="gemini-2.5-flash", tokens=(100, 20)):
    return AIMessage(
        text,
        response_metadata={"model_name": model},
        usage_metadata={"input_tokens": tokens[0], "output_tokens": tokens[1],
                        "total_tokens": sum(tokens)},
    )


def fake_llm(*replies):
    return GenericFakeChatModel(messages=iter(replies))


def settings(**overrides):
    return Settings(_env_file=None, **{"langsmith_tracing": False, **overrides})


class CostTests(SimpleTestCase):
    def setUp(self):
        patcher = mock.patch.object(cost, "get_settings", return_value=settings())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_known_model_is_priced(self):
        # 1M input at $0.30 + 1M output at $2.50
        self.assertEqual(cost.cost_of("gemini-2.5-flash", 1_000_000, 1_000_000), Decimal("2.8"))

    def test_prefixed_and_dated_names_match(self):
        self.assertIsNotNone(cost.price_for("models/gemini-2.5-flash"))
        self.assertIsNotNone(cost.price_for("gemini-2.5-flash-001"))
        self.assertIsNone(cost.price_for("gemini-2.5-flash-lite"))

    def test_unknown_model_counts_tokens_but_not_cost(self):
        usage = cost.summarize({
            "gemini-2.5-flash": {"input_tokens": 10, "output_tokens": 5},
            "mystery-model": {"input_tokens": 7, "output_tokens": 3},
        })
        self.assertEqual((usage.input_tokens, usage.output_tokens), (17, 8))
        self.assertIsNone(usage.cost_usd)
        self.assertIsNone(usage.by_model["mystery-model"]["cost_usd"])

    def test_prices_can_be_overridden_from_settings(self):
        with mock.patch.object(cost, "get_settings",
                               return_value=settings(ai_model_prices={"mystery-model": (1.0, 2.0)})):
            self.assertEqual(cost.cost_of("mystery-model", 1_000_000, 0), Decimal("1"))

    def test_track_usage_counts_every_call_in_the_block_including_chains(self):
        prompt = ChatPromptTemplate.from_messages([("human", "{q}")])
        with cost.track_usage() as tracker:
            fake_llm(reply(tokens=(100, 20))).invoke("one")
            (prompt | fake_llm(reply(tokens=(50, 10)))).invoke({"q": "two"})
        fake_llm(reply(tokens=(999, 999))).invoke("outside the block")

        usage = tracker.result()
        self.assertEqual((usage.input_tokens, usage.output_tokens), (150, 30))
        self.assertEqual(usage.cost_usd, Decimal("0.000120"))  # 150*0.30/1M + 30*2.50/1M


class TracingTests(SimpleTestCase):
    """Tracing on, with a mock client: what would be sent to LangSmith."""

    def setUp(self):
        self.client = mock.MagicMock(spec=Client)
        on = settings(langsmith_tracing=True, langsmith_api_key="lsv2_sk_test", langsmith_project="test-proj")
        for patcher in (
            mock.patch.object(tracing, "get_settings", return_value=on),
            mock.patch.object(tracing, "get_client", return_value=self.client),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def sent_runs(self):
        """Every run the client was asked to create, as dicts."""
        runs = [c.kwargs or {"_args": c.args} for c in self.client.create_run.call_args_list]
        for call in self.client.batch_ingest_runs.call_args_list + self.client.multipart_ingest.call_args_list:
            runs += list(call.kwargs.get("create") or [])
        return runs

    def test_one_root_trace_with_child_llm_span(self):
        user = mock.Mock(pk=42)
        run_id = uuid.uuid4()
        with trace_request("chat", user=user, inputs={"message": "hi"}, run_id=run_id,
                           metadata={"workflow_id": 3}) as root:
            fake_llm(reply()).invoke("hi", config=run_config("chat_reply"))
            root.end(outputs={"answer": "Hi"})

        self.assertEqual(root.name, "ai_assistant.chat")
        self.assertEqual(root.id, run_id)
        self.assertEqual(root.session_name, "test-proj")
        self.assertEqual(root.tags[:2], ["ai_assistant", "chat"])
        self.assertEqual(root.metadata["user_id"], 42)
        self.assertEqual(root.metadata["workflow_id"], 3)
        self.assertNotIn("username", root.metadata)

        names = [run.get("name") for run in self.sent_runs()]
        self.assertIn("ai_assistant.chat", names)
        self.assertIn("chat_reply", names)
        child = next(run for run in self.sent_runs() if run.get("name") == "chat_reply")
        self.assertEqual(str(child.get("trace_id")), str(run_id))
        self.assertEqual(str(child.get("parent_run_id")), str(run_id))

    def test_tracing_off_sends_nothing(self):
        with mock.patch.object(tracing, "get_settings", return_value=settings()):
            with trace_request("chat", inputs={"message": "hi"}) as root:
                fake_llm(reply()).invoke("hi")
                root.end(outputs={})
        self.assertEqual(self.sent_runs(), [])


class ObservedEndpointTests(TestCase):
    def setUp(self):
        cache.clear()
        self.user = get_user_model().objects.create_user(username="pro", password="pass12345")
        self.user.profile.plan = Plan.objects.get(slug="pro")
        self.user.profile.save(update_fields=["plan"])
        self.api = APIClient()
        self.api.force_authenticate(self.user)
        patcher = mock.patch(GET_LLM)
        self.get_llm = patcher.start()
        self.addCleanup(patcher.stop)
        # A fresh model per request: a fake model's replies run out.
        self.get_llm.side_effect = lambda role="chat": fake_llm(reply("A workflow is a set of nodes.", tokens=(200, 40)))

    def ask(self, **body):
        return self.api.post(URL, {"message": "What is a workflow?", **body}, format="json")

    def test_success_records_a_row_with_tokens_and_cost(self):
        response = self.ask()
        self.assertEqual(response.status_code, 200)
        run = AssistantRun.objects.get(pk=response.json()["run_id"])
        self.assertEqual((run.user, run.kind, run.status), (self.user, "chat", "ok"))
        self.assertEqual((run.input_tokens, run.output_tokens), (200, 40))
        self.assertEqual(run.cost_usd, Decimal("0.00016"))  # 200*0.30/1M + 40*2.50/1M
        self.assertIn("gemini-2.5-flash", run.models_used)

    def test_each_failure_kind_is_recorded(self):
        self.get_llm.side_effect = LLMNotConfiguredError("no key")
        self.assertEqual(self.ask().status_code, 503)
        self.assertEqual(AssistantRun.objects.get().status, "unavailable")
        self.assertEqual(AssistantRun.objects.get().error_type, "AssistantUnavailableError")

        AssistantRun.objects.all().delete()
        self.assertEqual(self.ask(file_ids=[1], workflow_id=999999).status_code, 400)
        self.assertEqual(AssistantRun.objects.get().status, "input_error")

    def test_a_recording_failure_does_not_break_the_request(self):
        with mock.patch.object(AssistantRun.objects, "create", side_effect=RuntimeError("db down")):
            with self.assertLogs("node_editor.ai_assistant.monitoring", "ERROR"):
                self.assertEqual(self.ask().status_code, 200)

    def test_usage_summary_per_user(self):
        self.ask()
        self.ask()
        self.get_llm.side_effect = LLMNotConfiguredError("no key")
        self.ask()
        summary = monitoring.usage_summary(self.user)
        self.assertEqual(summary["requests"], 3)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["input_tokens"], 400)
        other = get_user_model().objects.create_user(username="other", password="pass12345")
        self.assertEqual(monitoring.usage_summary(other)["requests"], 0)


class FeedbackTests(TestCase):
    def setUp(self):
        cache.clear()
        users = get_user_model().objects
        self.user = users.create_user(username="pro", password="pass12345")
        self.other = users.create_user(username="other", password="pass12345")
        self.run = AssistantRun.objects.create(user=self.user, kind="chat", status="ok", latency_ms=5)
        self.api = APIClient()
        self.api.force_authenticate(self.user)

    def rate(self, score, comment="", run_id=None):
        return self.api.post(FEEDBACK_URL, {"run_id": str(run_id or self.run.pk), "score": score,
                                            "comment": comment}, format="json")

    def test_rating_is_saved(self):
        self.assertEqual(self.rate(1, "great").status_code, 200)
        self.run.refresh_from_db()
        self.assertEqual((self.run.feedback_score, self.run.feedback_comment), (1, "great"))

    def test_only_the_owner_can_rate(self):
        self.api.force_authenticate(self.other)
        self.assertEqual(self.rate(1).status_code, 404)
        self.assertEqual(self.rate(1, run_id=uuid.uuid4()).status_code, 404)
        self.run.refresh_from_db()
        self.assertIsNone(self.run.feedback_score)

    def test_score_is_validated(self):
        self.assertEqual(self.rate(5).status_code, 400)
        self.assertEqual(APIClient().post(FEEDBACK_URL, {}, format="json").status_code, 401)

    def test_sent_to_langsmith_then_updated_on_second_click(self):
        client = mock.MagicMock(spec=Client)
        with mock.patch.object(feedback, "tracing_enabled", return_value=True), \
                mock.patch.object(feedback, "get_client", return_value=client):
            self.rate(1, "good")
            self.rate(0, "actually wrong")

        fid = feedback.feedback_id_for(self.run.pk)
        client.create_feedback.assert_called_once()
        args, kwargs = client.create_feedback.call_args
        self.assertEqual(args, (self.run.pk, "user_score"))
        self.assertEqual((kwargs["score"], kwargs["feedback_id"]), (1, fid))
        client.update_feedback.assert_called_once_with(fid, score=0, comment="actually wrong")

    def test_langsmith_failure_keeps_the_local_rating(self):
        client = mock.MagicMock(spec=Client)
        client.create_feedback.side_effect = RuntimeError("LangSmith down")
        with mock.patch.object(feedback, "tracing_enabled", return_value=True), \
                mock.patch.object(feedback, "get_client", return_value=client):
            self.assertEqual(self.rate(1).status_code, 200)
        self.run.refresh_from_db()
        self.assertEqual(self.run.feedback_score, 1)
