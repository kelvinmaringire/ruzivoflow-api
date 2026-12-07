"""
Scheduler service and its hidden NodeItem.

A workflow's schedule lives on one off-canvas NodeItem rather than its own
table, so these tests pin that storage contract: exactly one node per workflow,
config in formData, status in response_data, and a clear that keeps the row.
The run-outcome recording is the fiddly part — a schedule tick and a finishing
run both write last_run_*, so the guards against a slow finisher stamping over
a newer run are covered explicitly.
"""
from datetime import timedelta

from django.contrib.auth.models import User
from django.test import TestCase
from django.utils import timezone

from node_editor.models import Node, NodeCategory, NodeItem, Workflow, WorkflowRun
from node_editor.scheduler.node_item import (
    clear_scheduler_node_state,
    find_workflow_scheduler_node,
    get_or_create_workflow_scheduler_node,
    persist_scheduler_node_state,
)
from node_editor.scheduler.schedule_utils import isoformat_utc
from node_editor.scheduler.service import (
    clear_workflow_schedule,
    get_workflow_scheduler_state,
    record_scheduled_run_outcome,
    scheduler_noop,
    upsert_workflow_schedule,
)

INTERVAL_FORM = {
    'enabled': True,
    'schedule_type': 'interval',
    'interval_seconds': 900,
    'timezone_name': 'UTC',
}


class SchedulerTestCaseBase(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="scheduler", password="pass")
        self.category = NodeCategory.objects.create(name="Misc", icon="fa-clock")
        self.template = Node.objects.create(
            name="Scheduler", category=self.category, html_id="scheduler",
            type="miscellaneous", order=1,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="Sched WF")

    def scheduler_node(self, **kwargs):
        defaults = {
            "workflow": self.workflow,
            "node": self.template,
            "original_name": "Scheduler",
            "original_id": "scheduler",
            "name": "Scheduler",
            "html_id": f"sch_wf_{self.workflow.id}",
            "type": "miscellaneous",
            "formData": {},
        }
        defaults.update(kwargs)
        return NodeItem.objects.create(**defaults)

    def scheduled_run(self, **kwargs):
        defaults = {"workflow": self.workflow, "triggered_by": "schedule", "status": "success"}
        defaults.update(kwargs)
        return WorkflowRun.objects.create(**defaults)


class FindSchedulerNodeTestCase(SchedulerTestCaseBase):
    def test_none_when_the_workflow_has_never_been_scheduled(self):
        self.assertIsNone(find_workflow_scheduler_node(self.workflow))

    def test_the_hidden_node_is_found(self):
        node = self.scheduler_node()
        self.assertEqual(find_workflow_scheduler_node(self.workflow), node)

    def test_the_capitalised_original_id_is_also_recognised(self):
        node = self.scheduler_node(original_id="Scheduler")
        self.assertEqual(find_workflow_scheduler_node(self.workflow), node)

    def test_another_workflow_schedule_is_not_returned(self):
        other = Workflow.objects.create(user=self.user, name="Other WF")
        self.scheduler_node(workflow=other, html_id="sch_other")
        self.assertIsNone(find_workflow_scheduler_node(self.workflow))

    def test_the_oldest_node_wins_when_duplicates_exist(self):
        """Duplicates would mean two schedules for one workflow; pick one and stay on it."""
        first = self.scheduler_node()
        self.scheduler_node(html_id="sch_wf_dupe")
        self.assertEqual(find_workflow_scheduler_node(self.workflow), first)


class GetOrCreateSchedulerNodeTestCase(SchedulerTestCaseBase):
    def test_an_existing_node_is_reused(self):
        node = self.scheduler_node()
        self.assertEqual(get_or_create_workflow_scheduler_node(self.workflow), node)
        self.assertEqual(NodeItem.objects.count(), 1)

    def test_a_missing_node_is_created_off_canvas(self):
        node = get_or_create_workflow_scheduler_node(self.workflow)

        self.assertEqual(node.workflow, self.workflow)
        self.assertEqual(node.original_id, "scheduler")
        self.assertEqual(node.formData, {})
        self.assertIsNone(node.response_data)
        # Parked off-screen so it never appears on the canvas.
        self.assertEqual(node.style_object["left"], "-9999px")

    def test_calling_twice_does_not_create_a_second_node(self):
        first = get_or_create_workflow_scheduler_node(self.workflow)
        second = get_or_create_workflow_scheduler_node(self.workflow)
        self.assertEqual(first.id, second.id)
        self.assertEqual(NodeItem.objects.count(), 1)

    def test_an_html_id_clash_is_resolved_rather_than_crashing(self):
        """html_id is globally unique, so a collision must not block scheduling."""
        other = Workflow.objects.create(user=self.user, name="Other WF")
        self.scheduler_node(
            workflow=other, original_id="other", html_id=f"sch_wf_{self.workflow.id}",
        )

        node = get_or_create_workflow_scheduler_node(self.workflow)
        self.assertNotEqual(node.html_id, f"sch_wf_{self.workflow.id}")
        self.assertLessEqual(len(node.html_id), 30)

    def test_a_missing_template_is_reported_actionably(self):
        Node.objects.all().delete()
        with self.assertRaises(ValueError) as ctx:
            get_or_create_workflow_scheduler_node(self.workflow)
        self.assertIn("template is missing", str(ctx.exception))


class PersistAndClearNodeStateTestCase(SchedulerTestCaseBase):
    def test_config_and_status_are_written_to_their_own_fields(self):
        node = self.scheduler_node()
        persist_scheduler_node_state(
            node, form_data=dict(INTERVAL_FORM), response_data={'status': 'scheduled'},
        )

        node.refresh_from_db()
        self.assertEqual(node.formData['interval_seconds'], 900)
        self.assertEqual(node.formData['node_item_id'], node.id)
        self.assertEqual(node.response_data, {'status': 'scheduled'})

    def test_clearing_empties_the_config_but_keeps_the_row(self):
        node = self.scheduler_node(formData=dict(INTERVAL_FORM), response_data={'x': 1})
        clear_scheduler_node_state(node)

        node.refresh_from_db()
        self.assertEqual(node.formData, {})
        self.assertIsNone(node.response_data)
        self.assertTrue(NodeItem.objects.filter(id=node.id).exists())


class GetSchedulerStateTestCase(SchedulerTestCaseBase):
    def test_empty_when_the_workflow_has_no_scheduler_node(self):
        state = get_workflow_scheduler_state(self.workflow)
        self.assertEqual(state, {'status': 'empty'})

    def test_empty_but_identified_when_the_node_exists_unconfigured(self):
        node = self.scheduler_node()
        state = get_workflow_scheduler_state(self.workflow)
        self.assertEqual(state, {'status': 'empty', 'node_item_id': node.id})

    def test_a_node_holding_only_its_own_id_still_counts_as_unconfigured(self):
        node = self.scheduler_node(formData={'node_item_id': 1})
        self.assertEqual(
            get_workflow_scheduler_state(self.workflow),
            {'status': 'empty', 'node_item_id': node.id},
        )

    def test_an_enabled_schedule_reports_scheduled_with_a_next_run(self):
        self.scheduler_node(formData=dict(INTERVAL_FORM))
        state = get_workflow_scheduler_state(self.workflow)

        self.assertEqual(state['status'], 'scheduled')
        self.assertTrue(state['enabled'])
        self.assertEqual(state['interval_seconds'], 900)
        self.assertIsNotNone(state['next_run_at'])

    def test_a_disabled_schedule_reports_disabled_with_no_next_run(self):
        self.scheduler_node(formData={**INTERVAL_FORM, 'enabled': False})
        state = get_workflow_scheduler_state(self.workflow)

        self.assertEqual(state['status'], 'disabled')
        self.assertIsNone(state['next_run_at'])

    def test_a_future_next_run_is_kept_rather_than_recomputed(self):
        """Recomputing on every poll would keep pushing the fire time away."""
        stored_next = isoformat_utc(timezone.now() + timedelta(minutes=5))
        self.scheduler_node(
            formData=dict(INTERVAL_FORM), response_data={'next_run_at': stored_next},
        )
        self.assertEqual(get_workflow_scheduler_state(self.workflow)['next_run_at'], stored_next)

    def test_a_past_next_run_is_recomputed(self):
        stale = isoformat_utc(timezone.now() - timedelta(hours=1))
        self.scheduler_node(
            formData=dict(INTERVAL_FORM), response_data={'next_run_at': stale},
        )
        state = get_workflow_scheduler_state(self.workflow)
        self.assertNotEqual(state['next_run_at'], stale)
        self.assertIsNotNone(state['next_run_at'])

    def test_the_form_data_echo_carries_the_node_id_for_later_saves(self):
        node = self.scheduler_node(formData=dict(INTERVAL_FORM))
        state = get_workflow_scheduler_state(self.workflow)
        self.assertEqual(state['form_data']['node_item_id'], node.id)
        self.assertEqual(state['form_data']['schedule_type'], 'interval')

    def test_recent_scheduled_runs_are_listed_newest_first(self):
        self.scheduler_node(formData=dict(INTERVAL_FORM))
        older = self.scheduled_run(status='success')
        newer = self.scheduled_run(status='failed', error_message='boom')

        runs = get_workflow_scheduler_state(self.workflow)['recent_runs']
        self.assertEqual([r['id'] for r in runs][:2], [newer.id, older.id])
        self.assertEqual(runs[0]['error_message'], 'boom')

    def test_manual_runs_are_not_listed_as_scheduled_history(self):
        self.scheduler_node(formData=dict(INTERVAL_FORM))
        WorkflowRun.objects.create(
            workflow=self.workflow, triggered_by='manual', status='success',
        )
        self.assertEqual(get_workflow_scheduler_state(self.workflow)['recent_runs'], [])

    def test_only_five_recent_runs_are_returned(self):
        self.scheduler_node(formData=dict(INTERVAL_FORM))
        for _ in range(7):
            self.scheduled_run()
        self.assertEqual(len(get_workflow_scheduler_state(self.workflow)['recent_runs']), 5)

    def test_a_stale_pending_status_is_reconciled_from_the_run_row(self):
        """
        The worker can finish before the outcome hook lands, leaving the node
        saying 'pending' forever. Reading state repairs it from the run.
        """
        run = self.scheduled_run(status='success', finished_at=timezone.now())
        node = self.scheduler_node(
            formData=dict(INTERVAL_FORM),
            response_data={'last_run_id': run.id, 'last_run_status': 'pending'},
        )

        state = get_workflow_scheduler_state(self.workflow)

        self.assertEqual(state['last_run_status'], 'success')
        node.refresh_from_db()
        self.assertEqual(node.response_data['last_run_status'], 'success')


class UpsertScheduleTestCase(SchedulerTestCaseBase):
    def test_saving_creates_the_hidden_node_and_stores_the_schedule(self):
        result = upsert_workflow_schedule(self.workflow, INTERVAL_FORM)

        node = find_workflow_scheduler_node(self.workflow)
        self.assertIsNotNone(node)
        self.assertEqual(node.formData['interval_seconds'], 900)
        self.assertEqual(result['status'], 'scheduled')
        self.assertIn('enabled', result['message'])

    def test_a_disabled_save_is_stored_without_a_next_run(self):
        result = upsert_workflow_schedule(self.workflow, {**INTERVAL_FORM, 'enabled': False})
        self.assertEqual(result['status'], 'disabled')
        self.assertIsNone(result['next_run_at'])
        self.assertIn('disabled', result['message'])

    def test_saving_a_cron_schedule(self):
        result = upsert_workflow_schedule(self.workflow, {
            'enabled': True, 'schedule_type': 'cron',
            'cron': '0 9 * * *', 'timezone_name': 'Africa/Harare',
        })
        self.assertEqual(result['cron'], '0 9 * * *')
        self.assertEqual(result['timezone_name'], 'Africa/Harare')
        self.assertIsNotNone(result['next_run_at'])

    def test_an_invalid_schedule_is_rejected_before_anything_is_written(self):
        with self.assertRaises(ValueError):
            upsert_workflow_schedule(self.workflow, {'schedule_type': 'cron', 'cron': 'bad'})
        self.assertIsNone(find_workflow_scheduler_node(self.workflow))

    def test_resaving_keeps_the_previous_run_history(self):
        """Editing the schedule must not erase what the last run did."""
        run = self.scheduled_run(status='failed', error_message='boom')
        self.scheduler_node(
            formData=dict(INTERVAL_FORM),
            response_data={
                'last_run_id': run.id,
                'last_run_status': 'failed',
                'last_run_at': isoformat_utc(timezone.now()),
                'last_error_message': 'boom',
            },
        )

        result = upsert_workflow_schedule(self.workflow, {**INTERVAL_FORM, 'interval_seconds': 300})

        self.assertEqual(result['last_run_id'], run.id)
        self.assertEqual(result['last_run_status'], 'failed')
        self.assertEqual(result['last_error_message'], 'boom')
        self.assertEqual(result['interval_seconds'], 300)

    def test_resaving_reuses_the_same_node(self):
        upsert_workflow_schedule(self.workflow, INTERVAL_FORM)
        upsert_workflow_schedule(self.workflow, {**INTERVAL_FORM, 'interval_seconds': 300})
        self.assertEqual(NodeItem.objects.filter(original_id='scheduler').count(), 1)


class ClearScheduleTestCase(SchedulerTestCaseBase):
    def test_clearing_empties_the_config_and_reports_the_node(self):
        node = self.scheduler_node(formData=dict(INTERVAL_FORM), response_data={'x': 1})

        result = clear_workflow_schedule(self.workflow)

        self.assertEqual(result, {'status': 'empty', 'node_item_id': node.id})
        node.refresh_from_db()
        self.assertEqual(node.formData, {})
        self.assertIsNone(node.response_data)

    def test_clearing_an_unscheduled_workflow_is_harmless(self):
        self.assertEqual(clear_workflow_schedule(self.workflow), {'status': 'empty'})


class RecordScheduledRunOutcomeTestCase(SchedulerTestCaseBase):
    def test_a_manual_run_is_ignored(self):
        node = self.scheduler_node(formData=dict(INTERVAL_FORM), response_data={})
        run = WorkflowRun.objects.create(
            workflow=self.workflow, triggered_by='manual', status='success',
        )

        record_scheduled_run_outcome(run)

        node.refresh_from_db()
        self.assertEqual(node.response_data, {})

    def test_a_workflow_without_a_scheduler_node_is_ignored(self):
        run = self.scheduled_run()
        record_scheduled_run_outcome(run)  # must not raise

    def test_the_outcome_is_stamped_onto_the_node(self):
        node = self.scheduler_node(formData=dict(INTERVAL_FORM), response_data={})
        run = self.scheduled_run(
            status='failed', error_message='node blew up', finished_at=timezone.now(),
        )

        record_scheduled_run_outcome(run)

        node.refresh_from_db()
        self.assertEqual(node.response_data['last_run_id'], run.id)
        self.assertEqual(node.response_data['last_run_status'], 'failed')
        self.assertEqual(node.response_data['last_error_message'], 'node blew up')
        self.assertIsNotNone(node.response_data['last_run_at'])

    def test_a_slow_finisher_does_not_stamp_over_a_newer_run(self):
        """Two schedule ticks can overlap; the later run's status must survive."""
        old_run = self.scheduled_run(status='success')
        new_run = self.scheduled_run(status='success')
        node = self.scheduler_node(
            formData=dict(INTERVAL_FORM), response_data={'last_run_id': new_run.id},
        )

        record_scheduled_run_outcome(old_run)

        node.refresh_from_db()
        self.assertEqual(node.response_data['last_run_id'], new_run.id)

    def test_an_in_flight_recorded_run_is_not_overwritten(self):
        running = self.scheduled_run(status='running')
        finished = self.scheduled_run(status='success')
        node = self.scheduler_node(
            formData=dict(INTERVAL_FORM), response_data={'last_run_id': running.id},
        )
        # The recorded run is still active, so the finishing one must stand aside.
        record_scheduled_run_outcome(finished)

        node.refresh_from_db()
        self.assertEqual(node.response_data['last_run_id'], running.id)

    def test_re_recording_the_same_run_updates_it(self):
        run = self.scheduled_run(status='running')
        node = self.scheduler_node(
            formData=dict(INTERVAL_FORM),
            response_data={'last_run_id': run.id, 'last_run_status': 'running'},
        )
        run.status = 'success'
        run.finished_at = timezone.now()
        run.save()

        record_scheduled_run_outcome(run)

        node.refresh_from_db()
        self.assertEqual(node.response_data['last_run_status'], 'success')


class SchedulerNoopTestCase(TestCase):
    def test_a_scheduler_node_never_executes_in_a_graph_run(self):
        result = scheduler_noop({'enabled': True})
        self.assertEqual(result['status'], 'skipped')
        self.assertEqual(result['form_data'], {'enabled': True})

    def test_it_tolerates_no_form_data(self):
        self.assertEqual(scheduler_noop(None)['form_data'], {})
