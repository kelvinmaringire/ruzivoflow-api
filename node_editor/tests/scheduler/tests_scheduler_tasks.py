"""
The beat tick that dispatches due schedules.

This task decides, unattended, whether to start a workflow. The failure modes
worth pinning are the expensive ones: firing a schedule that is not due, firing
one that is disabled, stacking a second run on top of one already going, and —
worst — failing to advance next_run_at so the same schedule fires on every tick
forever.
"""
from datetime import timedelta
from unittest.mock import patch

from django.contrib.auth.models import User
from django.test import TestCase
from django.utils import timezone

from node_editor.models import Node, NodeCategory, NodeItem, Workflow, WorkflowRun
from node_editor.scheduler.schedule_utils import isoformat_utc, parse_iso_datetime
from node_editor.scheduler.tasks import dispatch_due_schedules

INTERVAL_FORM = {
    'enabled': True,
    'schedule_type': 'interval',
    'interval_seconds': 900,
    'timezone_name': 'UTC',
}


class DispatchDueSchedulesTestCase(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="beat", password="pass")
        self.category = NodeCategory.objects.create(name="Misc", icon="fa-clock")
        self.template = Node.objects.create(
            name="Scheduler", category=self.category, html_id="scheduler",
            type="miscellaneous", order=1,
        )
        self.workflow = Workflow.objects.create(user=self.user, name="Beat WF")

    def scheduler_node(self, *, workflow=None, form_data=None, next_run_at=None, **kwargs):
        workflow = workflow or self.workflow
        response_data = kwargs.pop('response_data', None)
        if response_data is None and next_run_at is not None:
            response_data = {'next_run_at': isoformat_utc(next_run_at)}
        defaults = {
            "workflow": workflow,
            "node": self.template,
            "original_name": "Scheduler",
            "original_id": "scheduler",
            "name": "Scheduler",
            "html_id": kwargs.pop('html_id', f"sch_wf_{workflow.id}"),
            "type": "miscellaneous",
            "formData": INTERVAL_FORM if form_data is None else form_data,
            "response_data": response_data,
        }
        defaults.update(kwargs)
        return NodeItem.objects.create(**defaults)

    def dispatch(self):
        with patch('node_editor.tasks.run_workflow_task') as task:
            result = dispatch_due_schedules()
        return result, task

    def test_a_due_schedule_is_enqueued_on_the_normal_runner(self):
        """Schedules reuse the same run row and task as the Play button."""
        node = self.scheduler_node(next_run_at=timezone.now() - timedelta(minutes=1))

        result, task = self.dispatch()

        self.assertEqual(result['enqueued'], 1)
        run = WorkflowRun.objects.get()
        self.assertEqual(run.triggered_by, 'schedule')
        self.assertEqual(run.status, 'pending')
        task.delay.assert_called_once_with(
            self.workflow.id, 'schedule', workflow_run_id=run.id,
        )
        self.assertEqual(node.workflow_id, self.workflow.id)

    def test_a_schedule_that_is_not_due_yet_is_left_alone(self):
        self.scheduler_node(next_run_at=timezone.now() + timedelta(minutes=10))

        result, task = self.dispatch()

        self.assertEqual(result['enqueued'], 0)
        task.delay.assert_not_called()
        self.assertEqual(WorkflowRun.objects.count(), 0)

    def test_a_disabled_schedule_never_fires(self):
        self.scheduler_node(
            form_data={**INTERVAL_FORM, 'enabled': False},
            next_run_at=timezone.now() - timedelta(minutes=1),
        )

        result, task = self.dispatch()

        self.assertEqual(result['enqueued'], 0)
        task.delay.assert_not_called()

    def test_next_run_at_is_advanced_so_the_tick_does_not_refire(self):
        """Without this the same schedule would fire on every beat forever."""
        node = self.scheduler_node(next_run_at=timezone.now() - timedelta(minutes=1))

        self.dispatch()

        node.refresh_from_db()
        next_run = parse_iso_datetime(node.response_data['next_run_at'])
        self.assertGreater(next_run, timezone.now())
        self.assertEqual(node.response_data['status'], 'scheduled')

    def test_the_dispatched_run_is_recorded_as_pending_on_the_node(self):
        node = self.scheduler_node(next_run_at=timezone.now() - timedelta(minutes=1))

        self.dispatch()

        node.refresh_from_db()
        run = WorkflowRun.objects.get()
        self.assertEqual(node.response_data['last_run_id'], run.id)
        self.assertEqual(node.response_data['last_run_status'], 'pending')
        self.assertIsNotNone(node.response_data['last_run_at'])

    def test_the_schedule_config_is_mirrored_onto_the_status_payload(self):
        node = self.scheduler_node(next_run_at=timezone.now() - timedelta(minutes=1))

        self.dispatch()

        node.refresh_from_db()
        self.assertTrue(node.response_data['enabled'])
        self.assertEqual(node.response_data['schedule_type'], 'interval')
        self.assertEqual(node.response_data['interval_seconds'], 900)

    def test_a_first_tick_computes_and_stores_next_run_without_firing(self):
        """A freshly enabled schedule should wait its interval, not fire at once."""
        node = self.scheduler_node(response_data={})

        result, task = self.dispatch()

        self.assertEqual(result['enqueued'], 0)
        task.delay.assert_not_called()
        node.refresh_from_db()
        self.assertIsNotNone(node.response_data['next_run_at'])

    def test_a_workflow_already_running_is_not_stacked_with_another_run(self):
        node = self.scheduler_node(next_run_at=timezone.now() - timedelta(minutes=1))
        WorkflowRun.objects.create(
            workflow=self.workflow, triggered_by='manual', status='running',
        )

        result, task = self.dispatch()

        self.assertEqual(result['enqueued'], 0)
        self.assertEqual(result['skipped_active'], 1)
        task.delay.assert_not_called()
        # ...but the clock still moves on, so the tick does not busy-loop.
        node.refresh_from_db()
        self.assertGreater(parse_iso_datetime(node.response_data['next_run_at']), timezone.now())

    def test_skipping_for_an_active_run_leaves_the_run_history_untouched(self):
        node = self.scheduler_node(
            response_data={
                'next_run_at': isoformat_utc(timezone.now() - timedelta(minutes=1)),
                'last_run_id': 4242,
                'last_run_status': 'success',
            },
        )
        WorkflowRun.objects.create(
            workflow=self.workflow, triggered_by='schedule', status='pending',
        )

        self.dispatch()

        node.refresh_from_db()
        self.assertEqual(node.response_data['last_run_id'], 4242)
        self.assertEqual(node.response_data['last_run_status'], 'success')

    def test_a_finished_run_does_not_block_the_next_dispatch(self):
        self.scheduler_node(next_run_at=timezone.now() - timedelta(minutes=1))
        WorkflowRun.objects.create(
            workflow=self.workflow, triggered_by='schedule', status='success',
        )

        result, _task = self.dispatch()
        self.assertEqual(result['enqueued'], 1)

    def test_a_node_with_a_broken_schedule_is_skipped_not_fatal(self):
        """One corrupt schedule must not stop every other workflow from running."""
        self.scheduler_node(
            form_data={'enabled': True, 'schedule_type': 'cron', 'cron': 'nonsense'},
            response_data={},
        )

        result, task = self.dispatch()

        self.assertEqual(result['enqueued'], 0)
        self.assertEqual(result['errors'], 0)
        task.delay.assert_not_called()

    def test_several_workflows_are_dispatched_in_one_tick(self):
        other = Workflow.objects.create(user=self.user, name="Beat WF 2")
        self.scheduler_node(next_run_at=timezone.now() - timedelta(minutes=1))
        self.scheduler_node(
            workflow=other, html_id=f"sch_wf_{other.id}",
            next_run_at=timezone.now() - timedelta(minutes=1),
        )

        result, task = self.dispatch()

        self.assertEqual(result['enqueued'], 2)
        self.assertEqual(task.delay.call_count, 2)

    def test_a_failure_dispatching_one_schedule_does_not_stop_the_others(self):
        other = Workflow.objects.create(user=self.user, name="Beat WF 3")
        self.scheduler_node(next_run_at=timezone.now() - timedelta(minutes=1))
        self.scheduler_node(
            workflow=other, html_id=f"sch_wf_{other.id}",
            next_run_at=timezone.now() - timedelta(minutes=1),
        )

        with patch('node_editor.tasks.run_workflow_task') as task:
            task.delay.side_effect = [RuntimeError('broker down'), None]
            result = dispatch_due_schedules()

        self.assertEqual(result['errors'], 1)
        self.assertEqual(result['enqueued'], 1)

    def test_the_tick_reports_when_it_checked(self):
        result, _task = self.dispatch()
        self.assertIsNotNone(parse_iso_datetime(result['checked_at']))

    def test_a_workflow_with_no_scheduler_node_is_not_considered(self):
        Workflow.objects.create(user=self.user, name="Unscheduled")
        result, task = self.dispatch()
        self.assertEqual(result['enqueued'], 0)
        task.delay.assert_not_called()
