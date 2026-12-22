"""The AI assistant's Pydantic contracts (node_editor/ai_assistant/schemas). No API calls."""
from django.test import SimpleTestCase
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import TypeAdapter, ValidationError

from node_editor.ai_assistant.schemas import (
    ChatChunk,
    ChatRequest,
    ChatResponse,
    GradeResult,
    ProposedChange,
    RouteDecision,
    WorkflowPlan,
    WorkflowSnapshot,
)
from node_editor.ai_assistant.schemas import tools
from node_editor.utils.node_schemas import NODE_SCHEMAS

TOOL_ARGS = [
    tools.SearchDocsArgs, tools.GetNodeSchemaArgs, tools.GetWorkflowArgs, tools.InspectFileArgs,
    tools.CreateNodeArgs, tools.UpdateNodeArgs, tools.DeleteNodeArgs,
    tools.ConnectNodesArgs, tools.DisconnectNodesArgs,
]


class ChatRequestTests(SimpleTestCase):
    def test_accepts_a_file_with_or_without_its_node(self):
        request = ChatRequest.model_validate({
            "message": "  Chart revenue  ",
            "workflow_id": 7,
            "sources": [{"node_id": "read_csv1718000000000", "file_id": 42}, {"file_id": 43}],
        })
        self.assertEqual(request.message, "Chart revenue")
        self.assertEqual(
            [(s.node_id, s.file_id) for s in request.sources], [("read_csv1718000000000", 42), (None, 43)]
        )

    def test_only_the_message_is_required(self):
        request = ChatRequest(message="x" * 2000)
        self.assertIsNone(request.workflow_id)
        self.assertEqual(request.sources, [])

    def test_rejects_invalid_requests(self):
        for fields in (
            {"message": "   "},
            {"message": "x" * 2001},
            {"message": 5},
            {"workflow_id": "7"},
            {"workflow_id": 0},
            {"sources": [{"node_id": "read_csv1"}]},
            {"sources": [{"file_id": True}]},
            {"sources": [{"file_id": i} for i in range(1, 5)]},
            {"prompt": "unknown field"},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValidationError):
                ChatRequest.model_validate({"message": "hi", **fields})


class ChatChunkTests(SimpleTestCase):
    def test_event_selects_the_model_and_round_trips(self):
        adapter = TypeAdapter(ChatChunk)
        change = {"explanation": "Remove it", "edits": [{"action": "delete_node", "node_id": "filter1"}]}
        citation = {"title": "Filter", "heading": "Filter > Settings", "url": "https://example.com/filter"}
        for chunk in (
            {"event": "token", "text": "Hi"},
            {"event": "tool_start", "tool": "search_docs"},
            {"event": "tool_end", "tool": "search_docs", "ok": True},
            {"event": "citation", "citation": citation},
            {"event": "proposed_change", "proposed_change": change},
            {"event": "error", "detail": "Busy"},
            {"event": "done", "response": {
                "answer": "Hi", "citations": [citation], "proposed_change": change}},
        ):
            with self.subTest(event=chunk["event"]):
                parsed = adapter.validate_python(chunk)
                self.assertEqual(parsed.event, chunk["event"])
                self.assertEqual(adapter.validate_json(adapter.dump_json(parsed)), parsed)

    def test_rejects_unknown_events_and_wrong_payloads(self):
        for chunk in ({"event": "other"}, {"event": "token", "detail": "x"}, {"text": "x"}):
            with self.subTest(chunk=chunk), self.assertRaises(ValidationError):
                TypeAdapter(ChatChunk).validate_python(chunk)

    def test_response_defaults(self):
        self.assertEqual(
            ChatResponse(answer="Hi").model_dump(), {"answer": "Hi", "citations": [], "proposed_change": None}
        )


class ProposedChangeTests(SimpleTestCase):
    CREATE = {"action": "create_node", "ref": "new_1", "node_type": "read_csv", "settings": {"file_id": 42}}
    CONNECT = {"action": "connect_nodes", "source": "new_1", "target": "filter1718000000000"}

    def propose(self, *edits):
        return ProposedChange.model_validate({"explanation": "Because", "edits": list(edits)})

    def test_new_nodes_can_be_connected_to_existing_ones(self):
        change = self.propose(self.CREATE, self.CONNECT)
        self.assertEqual([e.action for e in change.edits], ["create_node", "connect_nodes"])

    def test_rejects_invalid_edits(self):
        for name, edits in {
            "empty": [],
            "duplicate ref": [self.CREATE, self.CREATE],
            "undefined ref": [self.CONNECT],
            "ref used before creation": [self.CONNECT, self.CREATE],
            "malformed ref": [{**self.CREATE, "ref": "csv"}],
            "self connection": [{"action": "connect_nodes", "source": "a", "target": "a"}],
            "empty update": [{"action": "update_node", "node_id": "a", "settings": {}}],
            "unknown action": [{"action": "explode", "node_id": "a"}],
            "missing action": [{"node_id": "a"}],
            "another action's field": [{"action": "delete_node", "node_id": "a", "settings": {}}],
        }.items():
            with self.subTest(name), self.assertRaises(ValidationError):
                self.propose(*edits)


class WorkflowPlanTests(SimpleTestCase):
    def test_becomes_a_proposed_change_with_nodes_created_before_they_are_used(self):
        plan = WorkflowPlan(
            explanation="Filter the rows instead of charting them.",
            connect=[{"source": "read_csv1", "target": "new_1"}],
            create_nodes=[{"ref": "new_1", "node_type": "cleaning", "settings": '{"a": [{"config": {"b": 1}}]}'}],
            delete_nodes=[{"node_id": "pie_chart1"}],
        )
        change = plan.to_change()
        self.assertEqual([e.action for e in change.edits], ["create_node", "connect_nodes", "delete_node"])
        self.assertEqual(change.edits[0].settings, {"a": [{"config": {"b": 1}}]})
        self.assertEqual(change.explanation, plan.explanation)

    def test_code_moves_into_the_python_node_settings(self):
        code = "output_df = input_df.rename(columns={'a': \"b\"})"
        plan = WorkflowPlan(explanation="x", create_nodes=[
            {"ref": "new_1", "node_type": "python_code", "code": code},
            {"ref": "new_2", "node_type": "filter", "code": code},
        ])
        self.assertEqual([e.settings for e in plan.to_change().edits], [{"code": code}, {}])

    def test_a_long_label_is_shortened(self):
        plan = WorkflowPlan(explanation="x", create_nodes=[
            {"ref": "new_1", "node_type": "bar_chart", "name": "Average Score by Department"}
        ])
        self.assertEqual(plan.to_change().edits[0].name, "Average Score by Dep")

    def test_settings_must_be_a_json_object(self):
        for settings in ("mode", "[1]", '{"a": '):
            with self.subTest(settings=settings), self.assertRaises(ValidationError):
                WorkflowPlan(explanation="x", create_nodes=[
                    {"ref": "new_1", "node_type": "filter", "settings": settings}
                ])

    def test_the_model_must_always_write_the_connections(self):
        self.assertIn("connect", WorkflowPlan.model_json_schema()["required"])
        self.assertEqual(WorkflowPlan.model_config["extra"], "forbid")

    def test_a_plan_without_edits_is_not_a_change(self):
        with self.assertRaises(ValidationError):
            WorkflowPlan(explanation="Nothing to do.").to_change()


class SecretMaskingTests(SimpleTestCase):
    def snapshot_settings(self, form_data):
        # Same shape as build_graph_payload().
        payload = {
            "nodes": [{
                "id": "n1", "type": "rest_api", "name": "API", "position": {"x": 0, "y": 0},
                "node_id": 1, "node_type": "x", "formData": form_data,
            }],
            "edges": [],
        }
        return WorkflowSnapshot.model_validate(payload).nodes[0].settings

    def test_credentials_are_hidden_and_the_rest_kept(self):
        form_data = {
            "url": "https://bob:s3cret@example.com/x",
            "password": "s3cret",
            "auth": {
                "type": "bearer", "username": "bob", "bearerToken": "s3cret", "oauthToken": "",
                "refreshToken": "s3cret", "clientSecret": "s3cret",
                "apiKey": {"key": "X-Key", "value": "s3cret", "location": "header"},
            },
            "headers": [{"key": "Authorization", "value": "s3cret"}],
            "queryParams": [{"key": "token", "value": "s3cret"}],
            "conditions": [{"column": "age", "value": 18}],
        }
        settings = self.snapshot_settings(form_data)
        self.assertNotIn("s3cret", str(settings))
        self.assertEqual(settings["url"], "https://[hidden]@example.com/x")
        self.assertEqual(settings["auth"]["username"], "bob")
        self.assertEqual(settings["auth"]["oauthToken"], "")
        self.assertEqual(settings["auth"]["apiKey"]["key"], "X-Key")
        self.assertEqual(settings["conditions"], [{"column": "age", "value": 18}])
        self.assertEqual(form_data["password"], "s3cret")  # the caller's data is untouched

    def test_every_credential_field_in_node_schemas_is_hidden(self):
        def fill(schema):
            if "properties" in schema:
                return {key: fill(prop) for key, prop in schema["properties"].items()}
            return "s3cret" if schema.get("type") == "string" else None

        def leaks(value, path=""):
            if isinstance(value, dict):
                return [p for key, item in value.items() for p in leaks(item, f"{path}.{key}")]
            secret_name = any(w in path.rsplit(".", 1)[-1].lower() for w in ("password", "token", "secret"))
            return [path] if value == "s3cret" and secret_name else []

        for node in NODE_SCHEMAS:
            with self.subTest(node=node["id"]):
                found = [p for p in leaks(self.snapshot_settings(fill(node["arguments"])))
                         if not p.endswith("tokenUrl")]
                self.assertEqual(found, [])

    def test_hidden_values_cannot_be_written_back(self):
        for settings in ({"password": "[hidden]"}, {"headers": [{"key": "a", "value": "[hidden]"}]}):
            with self.subTest(settings=settings), self.assertRaises(ValidationError):
                tools.UpdateNodeArgs(node_id="n1", settings=settings)

    def test_errors_do_not_repeat_the_input(self):
        with self.assertRaises(ValidationError) as caught:
            tools.UpdateNodeArgs(node_id="n1", settings={"password": "s3cret", "x": "[hidden]"})
        self.assertNotIn("s3cret", str(caught.exception))


class ModelFacingSchemaTests(SimpleTestCase):
    def test_gemini_keeps_every_tool_argument(self):
        """The converter drops what it cannot express without raising, so compare with our schema."""
        llm = ChatGoogleGenerativeAI(model="test", api_key="test")
        for args in TOOL_ARGS:
            with self.subTest(args=args.__name__):
                request = llm._prepare_request([HumanMessage("x")], **llm.bind_tools([args]).kwargs)
                declaration = request["config"].tools[0].function_declarations[0]
                converted = declaration.parameters.properties or {} if declaration.parameters else {}
                expected = args.model_json_schema().get("properties", {})
                self.assertTrue(declaration.description)
                self.assertEqual(set(converted), set(expected))
                for name, prop in expected.items():
                    types = {prop.get("type"), *(o["type"] for o in prop.get("anyOf", []))} - {None, "null"}
                    actual = converted[name]
                    actual_types = {actual.type, *(o.type for o in actual.any_of or [])} - {None}
                    self.assertTrue(
                        types <= {t.value.lower() for t in actual_types}, f"{name}: {types} became {actual_types}"
                    )
                    self.assertTrue(actual.description, name)

    def test_structured_outputs(self):
        self.assertEqual(RouteDecision(reason="Vague", route="clarify").route, "clarify")
        self.assertTrue(GradeResult(reason="Does what was asked", passed=True).passed)
        with self.assertRaises(ValidationError):
            RouteDecision(reason="x", route="docs")

    def test_node_schemas_fit_the_tool_result(self):
        for node in NODE_SCHEMAS:
            with self.subTest(node=node["id"]):
                tools.GetNodeSchemaResult(
                    node_type=node["id"], name=node["name"], inputs=node["inputs"],
                    outputs=node["outputs"], arguments=node["arguments"],
                )
