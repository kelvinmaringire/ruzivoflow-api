"""
Workflow runner.

This drives every automated execution, so the tests concentrate on the
decisions that change what the user's data ends up as: the order handlers are
called in, what counts as a failure, whether a failure stops the rest of the
run, and which nodes a condition router silences. The node handlers themselves
are stubbed — what is under test is the orchestration around them, not pandas.
"""
from unittest.mock import MagicMock, patch

from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase

from node_editor.models import Connection, Node, NodeCategory, NodeItem, Workflow, WorkflowRun
from node_editor.run_workflow.events import (
    WS_NODE_DONE,
    WS_NODE_FAILED,
    WS_NODE_SKIPPED,
    WS_NODE_STARTED,
    WS_RUN_COMPLETED,
    WS_RUN_PAUSED,
    WS_RUN_STARTED,
)
from node_editor.run_workflow.runner import (
    _is_node_failure,
    _prepare_form_data,
    inactive_branch_skip_ids,
    run_workflow,
)

MODULE = 'node_editor.run_workflow.runner'


def _graph(node_ids, edges):
    return {
        "nodes": [{"id": nid} for nid in node_ids],
        "edges": [{"source": s, "target": t} for s, t in edges],
    }


class IsNodeFailureTestCase(SimpleTestCase):
    def test_an_ordinary_result_is_not_a_failure(self):
        self.assertFalse(_is_node_failure({'stats': {'rows': 3}}))
        self.assertFalse(_is_node_failure({'status': 'success'}))
        self.assertFalse(_is_node_failure({}))

    def test_every_way_a_node_reports_trouble_counts(self):
        self.assertTrue(_is_node_failure({'pipeline_status': 'error'}))
        self.assertTrue(_is_node_failure({'status': 'error'}))
        self.assertTrue(_is_node_failure({'status': 'failed'}))
        self.assertTrue(_is_node_failure({'error': 'boom'}))

    def test_an_empty_error_string_is_not_a_failure(self):
        """Nodes routinely return error='' on success; that must not stop a run."""
        self.assertFalse(_is_node_failure({'error': ''}))

    def test_a_skipped_node_is_not_a_failure(self):
        self.assertFalse(_is_node_failure({'status': 'skipped'}))

    def test_a_non_dict_result_is_not_a_failure(self):
        self.assertFalse(_is_node_failure(None))
        self.assertFalse(_is_node_failure('error'))


class InactiveBranchSkipIdsTestCase(SimpleTestCase):
    def test_the_inactive_branch_and_its_descendants_are_skipped(self):
        graph = _graph(
            ["cond", "save", "tune", "notify"],
            [("cond", "save"), ("cond", "tune"), ("tune", "notify")],
        )
        skip = inactive_branch_skip_ids(graph, {
            "active_branch_html_ids": ["save"],
            "inactive_branch_html_ids": ["tune"],
        })
        self.assertEqual(skip, {"tune", "notify"})

    def test_a_node_shared_with_the_active_branch_still_runs(self):
        """A merge downstream of both branches must not be silenced."""
        graph = _graph(
            ["cond", "save", "tune", "merge"],
            [("cond", "save"), ("cond", "tune"), ("save", "merge"), ("tune", "merge")],
        )
        skip = inactive_branch_skip_ids(graph, {
            "active_branch_html_ids": ["save"],
            "inactive_branch_html_ids": ["tune"],
        })
        self.assertEqual(skip, {"tune"})

    def test_nothing_is_skipped_without_an_inactive_branch(self):
        graph = _graph(["cond", "save"], [("cond", "save")])
        self.assertEqual(inactive_branch_skip_ids(graph, {}), set())
        self.assertEqual(
            inactive_branch_skip_ids(graph, {"inactive_branch_html_ids": []}), set(),
        )

    def test_a_malformed_branch_list_is_ignored(self):
        graph = _graph(["cond"], [])
        self.assertEqual(
            inactive_branch_skip_ids(graph, {"inactive_branch_html_ids": "tune"}), set(),
        )

    def test_blank_branch_entries_are_ignored(self):
        graph = _graph(["cond", "tune"], [("cond", "tune")])
        self.assertEqual(
            inactive_branch_skip_ids(graph, {"inactive_branch_html_ids": [None, ""]}), set(),
        )


class WorkflowRunnerTestCaseBase(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="runner", password="pass")
        self.category = NodeCategory.objects.create(name="Data", icon="fa-table")
        self.node = Node.objects.create(
            name="Generic", category=self.category, html_id="generic",
            type="data", order=1,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="Run WF")
        self.calls = []

        # Keep runs from writing graph snapshots to the Documents collection.
        patcher = patch(f'{MODULE}.persist_workflow_graph_document', return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

        # The plan gate is exercised in its own test; default to everything allowed.
        entitlements = patch(
            'pricing.entitlements.node_disabled_for_user', return_value=False,
        )
        entitlements.start()
        self.addCleanup(entitlements.stop)

    def node_item(self, html_id, original_id="generic", **kwargs):
        defaults = {
            "workflow": self.workflow,
            "node": self.node,
            "original_name": original_id[:20],
            "original_id": original_id[:20],
            "name": html_id[:20],
            "html_id": html_id,
            "type": "data",
            "formData": {},
        }
        defaults.update(kwargs)
        return NodeItem.objects.create(**defaults)

    def connect(self, source, target):
        return Connection.objects.create(
            workflow=self.workflow, sourceId=source, targetId=target,
        )

    def recording_reader(self, result=None, original_id=None):
        """A stub handler that records the form_data it was called with."""
        def _reader(form_data):
            self.calls.append((original_id, form_data))
            return dict(result) if result is not None else {'status': 'success'}
        return _reader

    def execute(self, readers, **kwargs):
        """`readers` maps original_id -> handler (or None for 'not registered')."""
        with patch(f'{MODULE}.get_reader_function', side_effect=readers.get):
            return run_workflow(self.workflow.id, **kwargs)

    def statuses(self, workflow_run):
        return [(log['html_id'], log['status']) for log in workflow_run.node_logs]


class RunOrderTestCase(WorkflowRunnerTestCaseBase):
    def test_handlers_are_called_in_dependency_order(self):
        self.node_item("read1", "read_csv")
        self.node_item("filter1", "filter")
        self.node_item("save1", "save_file")
        self.connect("read1", "filter1")
        self.connect("filter1", "save1")

        run = self.execute({
            "read_csv": self.recording_reader(original_id="read_csv"),
            "filter": self.recording_reader(original_id="filter"),
            "save_file": self.recording_reader(original_id="save_file"),
        })

        self.assertEqual([c[0] for c in self.calls], ["read_csv", "filter", "save_file"])
        self.assertEqual(run.status, "success")

    def test_every_node_is_logged_with_its_outcome(self):
        self.node_item("read2", "read_csv")
        self.node_item("filter2", "filter")
        self.connect("read2", "filter2")

        run = self.execute({
            "read_csv": self.recording_reader(),
            "filter": self.recording_reader(),
        })
        self.assertEqual(self.statuses(run), [("read2", "success"), ("filter2", "success")])

    def test_a_successful_result_is_saved_onto_the_node(self):
        item = self.node_item("read3", "read_csv")
        self.execute({"read_csv": self.recording_reader({'parquet_file_id': 9, 'status': 'ok'})})

        item.refresh_from_db()
        self.assertEqual(item.response_data['parquet_file_id'], 9)

    def test_run_from_here_skips_upstream_nodes(self):
        self.node_item("read4", "read_csv")
        self.node_item("filter4", "filter")
        self.connect("read4", "filter4")

        run = self.execute(
            {"read_csv": self.recording_reader(original_id="read_csv"),
             "filter": self.recording_reader(original_id="filter")},
            start_node_html_id="filter4",
        )

        self.assertEqual([c[0] for c in self.calls], ["filter"])
        self.assertEqual(self.statuses(run), [("filter4", "success")])

    def test_the_run_row_records_start_and_finish(self):
        self.node_item("read5", "read_csv")
        run = self.execute({"read_csv": self.recording_reader()})

        self.assertEqual(run.triggered_by, "manual")
        self.assertIsNotNone(run.started_at)
        self.assertIsNotNone(run.finished_at)
        self.assertEqual(run.current_node_html_id, "")
        self.assertEqual(run.error_message, "")

    def test_an_existing_run_row_is_reused_rather_than_duplicated(self):
        """The transport Play button creates the row first so the UI can subscribe."""
        self.node_item("read6", "read_csv")
        existing = WorkflowRun.objects.create(
            workflow=self.workflow, triggered_by="schedule", status="pending",
        )

        run = self.execute({"read_csv": self.recording_reader()}, workflow_run=existing)

        self.assertEqual(run.id, existing.id)
        self.assertEqual(WorkflowRun.objects.count(), 1)
        self.assertEqual(run.triggered_by, "schedule")

    def test_the_trigger_source_is_recorded(self):
        self.node_item("read7", "read_csv")
        run = self.execute({"read_csv": self.recording_reader()}, triggered_by="schedule")
        self.assertEqual(run.triggered_by, "schedule")


class SkippedNodeTestCase(WorkflowRunnerTestCaseBase):
    def test_toolbar_nodes_are_skipped_without_being_called(self):
        self.node_item("code1", "save_code")
        reader = self.recording_reader()

        run = self.execute({"save_code": reader})

        self.assertEqual(self.calls, [])
        self.assertEqual(self.statuses(run), [("code1", "skipped")])
        self.assertEqual(run.status, "success")

    def test_scheduler_nodes_are_skipped(self):
        self.node_item("sch1", "scheduler")
        run = self.execute({"scheduler": self.recording_reader()})
        self.assertEqual(self.statuses(run), [("sch1", "skipped")])

    def test_a_node_type_with_no_handler_is_skipped_not_failed(self):
        """An unregistered node type is a gap in the build, not the user's error."""
        self.node_item("mystery1", "mystery")
        run = self.execute({"mystery": None})

        self.assertEqual(self.statuses(run), [("mystery1", "skipped")])
        self.assertEqual(run.status, "success")
        self.assertIn("No handler", run.node_logs[0]["message"])

    def test_an_empty_result_is_logged_as_config_only(self):
        item = self.node_item("cfg1", "python_code", response_data={"keep": "me"})
        run = self.execute({"python_code": self.recording_reader({})})

        self.assertEqual(self.statuses(run), [("cfg1", "skipped")])
        item.refresh_from_db()
        self.assertEqual(item.response_data, {"keep": "me"})

    def test_a_caller_supplied_skip_set_replaces_the_default(self):
        self.node_item("read8", "read_csv")
        run = self.execute({"read_csv": self.recording_reader()}, skip_ids=frozenset({"read_csv"}))
        self.assertEqual(self.statuses(run), [("read8", "skipped")])


class FailureHandlingTestCase(WorkflowRunnerTestCaseBase):
    def _two_node_chain(self):
        self.node_item("read9", "read_csv")
        self.node_item("filter9", "filter")
        self.connect("read9", "filter9")

    def test_a_failing_node_stops_the_run_by_default(self):
        self._two_node_chain()
        run = self.execute({
            "read_csv": self.recording_reader(
                {'error': 'file not found'}, original_id="read_csv",
            ),
            "filter": self.recording_reader(original_id="filter"),
        })

        self.assertEqual(run.status, "failed")
        self.assertEqual(run.error_message, "file not found")
        self.assertEqual(self.statuses(run), [("read9", "failed")])
        self.assertEqual([c[0] for c in self.calls], ["read_csv"])

    def test_on_failure_continue_runs_the_rest_and_reports_partial(self):
        self._two_node_chain()
        run = self.execute(
            {
                "read_csv": self.recording_reader(
                    {'status': 'error'}, original_id="read_csv",
                ),
                "filter": self.recording_reader(original_id="filter"),
            },
            on_failure="continue",
        )

        self.assertEqual(run.status, "partial")
        self.assertEqual(self.statuses(run), [("read9", "failed"), ("filter9", "success")])
        self.assertEqual([c[0] for c in self.calls], ["read_csv", "filter"])

    def test_an_exception_from_a_handler_is_caught_and_reported(self):
        """A crashing node must fail its own step, not the whole worker."""
        self._two_node_chain()

        def _boom(_form_data):
            raise RuntimeError('pandas exploded')

        run = self.execute({"read_csv": _boom, "filter": self.recording_reader()})

        self.assertEqual(run.status, "failed")
        self.assertEqual(run.error_message, "pandas exploded")
        self.assertEqual(self.statuses(run), [("read9", "failed")])

    def test_the_first_failure_is_the_one_reported(self):
        self.node_item("a1", "type_a")
        self.node_item("b1", "type_b")
        self.connect("a1", "b1")

        run = self.execute(
            {
                "type_a": self.recording_reader({'error': 'first problem'}),
                "type_b": self.recording_reader({'error': 'second problem'}),
            },
            on_failure="continue",
        )
        self.assertEqual(run.error_message, "first problem")

    def test_a_node_blocked_by_the_users_plan_fails_with_an_upgrade_message(self):
        self.node_item("ml1", "train_model")

        with patch('pricing.entitlements.node_disabled_for_user', return_value=True):
            run = self.execute({"train_model": self.recording_reader()})

        self.assertEqual(run.status, "failed")
        self.assertEqual(self.calls, [])
        self.assertIn("not available on your plan", run.node_logs[0]["message"])

    def test_the_graph_snapshot_is_not_written_for_a_failed_run(self):
        self._two_node_chain()
        with patch(f'{MODULE}.persist_workflow_graph_document') as persist:
            self.execute({"read_csv": self.recording_reader({'error': 'nope'})})
        persist.assert_not_called()

    def test_the_graph_snapshot_is_written_for_a_successful_run(self):
        self.node_item("read10", "read_csv")
        with patch(f'{MODULE}.persist_workflow_graph_document') as persist:
            self.execute({"read_csv": self.recording_reader()})
        persist.assert_called_once()

    def test_a_failing_snapshot_does_not_fail_the_run(self):
        """The user's data is already written; a snapshot problem is cosmetic."""
        self.node_item("read11", "read_csv")
        with patch(f'{MODULE}.persist_workflow_graph_document',
                   side_effect=OSError('disk full')):
            run = self.execute({"read_csv": self.recording_reader()})
        self.assertEqual(run.status, "success")


class ConditionRouterBranchTestCase(WorkflowRunnerTestCaseBase):
    def test_the_inactive_branch_is_skipped_and_the_active_one_runs(self):
        self.node_item("cond1", "condition_router")
        self.node_item("save1", "type_save")
        self.node_item("tune1", "type_tune")
        self.connect("cond1", "save1")
        self.connect("cond1", "tune1")

        run = self.execute({
            "condition_router": self.recording_reader({
                'status': 'success',
                'route': 'true',
                'active_branch_html_ids': ['save1'],
                'inactive_branch_html_ids': ['tune1'],
            }),
            "type_save": self.recording_reader(original_id="type_save"),
            "type_tune": self.recording_reader(original_id="type_tune"),
        })

        self.assertEqual(dict(self.statuses(run))["save1"], "success")
        self.assertEqual(dict(self.statuses(run))["tune1"], "skipped")
        self.assertNotIn("type_tune", [c[0] for c in self.calls])
        self.assertEqual(run.status, "success")

    def test_a_node_downstream_of_both_branches_still_runs(self):
        self.node_item("cond2", "condition_router")
        self.node_item("save2", "type_save")
        self.node_item("tune2", "type_tune")
        self.node_item("merge2", "type_merge")
        self.connect("cond2", "save2")
        self.connect("cond2", "tune2")
        self.connect("save2", "merge2")
        self.connect("tune2", "merge2")

        run = self.execute({
            "condition_router": self.recording_reader({
                'status': 'success',
                'active_branch_html_ids': ['save2'],
                'inactive_branch_html_ids': ['tune2'],
            }),
            "type_save": self.recording_reader(),
            "type_tune": self.recording_reader(),
            "type_merge": self.recording_reader(),
        })

        outcomes = dict(self.statuses(run))
        self.assertEqual(outcomes["tune2"], "skipped")
        self.assertEqual(outcomes["merge2"], "success")

    def test_branch_results_from_a_normal_node_are_ignored(self):
        """Only condition-router node types may silence a branch."""
        self.node_item("read12", "read_csv")
        self.node_item("next12", "type_next")
        self.connect("read12", "next12")

        run = self.execute({
            "read_csv": self.recording_reader({
                'status': 'success',
                'inactive_branch_html_ids': ['next12'],
            }),
            "type_next": self.recording_reader(),
        })
        self.assertEqual(dict(self.statuses(run))["next12"], "success")


class PauseTestCase(WorkflowRunnerTestCaseBase):
    def test_a_pause_request_stops_before_the_next_node(self):
        self.node_item("read13", "read_csv")
        pending = WorkflowRun.objects.create(
            workflow=self.workflow, triggered_by="manual",
            status="pending", pause_requested=True,
        )

        run = self.execute({"read_csv": self.recording_reader()}, workflow_run=pending)

        self.assertEqual(run.status, "paused")
        self.assertEqual(self.calls, [])
        self.assertIsNone(run.finished_at)

    def test_the_pause_flag_is_cleared_so_the_run_can_resume(self):
        self.node_item("read14", "read_csv")
        pending = WorkflowRun.objects.create(
            workflow=self.workflow, triggered_by="manual",
            status="pending", pause_requested=True,
        )

        run = self.execute({"read_csv": self.recording_reader()}, workflow_run=pending)

        run.refresh_from_db()
        self.assertFalse(run.pause_requested)


class FormDataPreparationTestCase(WorkflowRunnerTestCaseBase):
    def test_the_node_item_id_is_always_injected(self):
        item = self.node_item("read15", "read_csv", formData={"delimiter": ","})
        self.execute({"read_csv": self.recording_reader()})

        form_data = self.calls[0][1]
        self.assertEqual(form_data["node_item_id"], item.id)
        self.assertEqual(form_data["delimiter"], ",")

    def test_the_upstream_parquet_is_handed_to_the_next_node(self):
        """This is how a node reads what the previous one just produced."""
        self.node_item("read16", "read_csv", response_data={"parquet_file_id": 77})
        self.node_item("filter16", "filter")
        self.connect("read16", "filter16")

        self.execute({
            "read_csv": self.recording_reader({'parquet_file_id': 77}),
            "filter": self.recording_reader(original_id="filter"),
        })

        filter_form_data = next(c[1] for c in self.calls if c[0] == "filter")
        self.assertEqual(filter_form_data["input_data"]["parquet_file_id"], 77)

    def test_a_source_node_without_a_parent_gets_no_input_data(self):
        self.node_item("read17", "read_csv")
        self.execute({"read_csv": self.recording_reader()})
        self.assertNotIn("input_data", self.calls[0][1])

    def test_rest_api_nodes_refetch_instead_of_replaying_the_last_snapshot(self):
        self.node_item("api1", "rest_api", formData={"url": "https://example.com/items/"})
        self.execute({"rest_api": self.recording_reader()})
        self.assertTrue(self.calls[0][1]["execute_request"])

    def test_a_rest_api_node_without_a_url_is_left_alone(self):
        self.node_item("api2", "rest_api", formData={})
        self.execute({"rest_api": self.recording_reader()})
        self.assertNotIn("execute_request", self.calls[0][1])

    def test_existing_input_data_is_preserved_when_the_parquet_is_added(self):
        node_item = self.node_item(
            "filter18", "filter", formData={"input_data": {"html_table": ""}},
        )
        parent = self.node_item("read18", "read_csv", response_data={"parquet_file_id": 5})
        graph = _graph(["read18", "filter18"], [("read18", "filter18")])

        form_data = _prepare_form_data(node_item, graph, {"read18": parent})

        self.assertEqual(form_data["input_data"]["parquet_file_id"], 5)
        self.assertEqual(form_data["input_data"]["html_table"], "")


class RunEventTestCase(WorkflowRunnerTestCaseBase):
    def _events(self, readers, **kwargs):
        received = []
        self.execute(readers, on_node_event=lambda e, p: received.append((e, p)), **kwargs)
        return received

    def test_a_successful_run_emits_the_full_lifecycle(self):
        self.node_item("read19", "read_csv")
        events = [e for e, _p in self._events({"read_csv": self.recording_reader()})]
        self.assertEqual(
            events,
            [WS_RUN_STARTED, WS_NODE_STARTED, WS_NODE_DONE, WS_RUN_COMPLETED],
        )

    def test_the_start_event_announces_how_many_nodes_will_run(self):
        self.node_item("read20", "read_csv")
        self.node_item("filter20", "filter")
        self.connect("read20", "filter20")

        events = self._events({
            "read_csv": self.recording_reader(), "filter": self.recording_reader(),
        })
        _event, payload = events[0]
        self.assertEqual(payload["node_count"], 2)
        self.assertEqual(payload["workflow_id"], self.workflow.id)

    def test_a_failure_emits_node_failed_and_a_failed_completion(self):
        self.node_item("read21", "read_csv")
        events = self._events({"read_csv": self.recording_reader({'error': 'boom'})})

        names = [e for e, _p in events]
        self.assertIn(WS_NODE_FAILED, names)
        completion = next(p for e, p in events if e == WS_RUN_COMPLETED)
        self.assertEqual(completion["status"], "failed")
        self.assertEqual(completion["error_message"], "boom")

    def test_a_skipped_node_emits_node_skipped(self):
        self.node_item("code2", "save_code")
        names = [e for e, _p in self._events({"save_code": self.recording_reader()})]
        self.assertIn(WS_NODE_SKIPPED, names)

    def test_pausing_emits_run_paused_and_no_completion(self):
        self.node_item("read22", "read_csv")
        pending = WorkflowRun.objects.create(
            workflow=self.workflow, triggered_by="manual",
            status="pending", pause_requested=True,
        )
        names = [
            e for e, _p in self._events(
                {"read_csv": self.recording_reader()}, workflow_run=pending,
            )
        ]
        self.assertIn(WS_RUN_PAUSED, names)
        self.assertNotIn(WS_RUN_COMPLETED, names)

    def test_a_run_without_a_listener_still_completes(self):
        self.node_item("read23", "read_csv")
        run = self.execute({"read_csv": self.recording_reader()}, on_node_event=None)
        self.assertEqual(run.status, "success")

    def test_the_completion_payload_carries_the_saved_graph_document(self):
        self.node_item("read24", "read_csv")
        doc = MagicMock()
        doc.id = 31
        doc.title = "run_wf_graph.json"

        with patch(f'{MODULE}.persist_workflow_graph_document', return_value=doc):
            events = self._events({"read_csv": self.recording_reader()})

        completion = next(p for e, p in events if e == WS_RUN_COMPLETED)
        self.assertEqual(completion["graph_document"]["document_id"], 31)
