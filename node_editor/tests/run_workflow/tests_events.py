"""
WebSocket run events.

The editor UI redraws node badges from these messages, so the group names and
the message envelope are a contract with the frontend. The other thing pinned
here is that publishing can never break a run: a dead channel layer during a
long workflow must cost the user the live updates, not the results.
"""
from unittest.mock import MagicMock, patch

from django.test import SimpleTestCase

from node_editor.run_workflow.events import (
    WS_NODE_DONE,
    WS_RUN_STARTED,
    make_run_event_callback,
    publish_workflow_run_event,
    workflow_live_group_name,
    workflow_run_group_name,
)

MODULE = 'node_editor.run_workflow.events'


class GroupNameTestCase(SimpleTestCase):
    def test_run_group_is_scoped_to_the_run(self):
        self.assertEqual(workflow_run_group_name(7), 'workflow_run_7')

    def test_live_group_is_scoped_to_the_workflow(self):
        """The open editor follows the workflow, not one particular run."""
        self.assertEqual(workflow_live_group_name(3), 'workflow_live_3')

    def test_the_two_groups_never_collide(self):
        self.assertNotEqual(workflow_run_group_name(1), workflow_live_group_name(1))


class PublishWorkflowRunEventTestCase(SimpleTestCase):
    def _publish(self, **kwargs):
        layer = MagicMock()
        layer.group_send = MagicMock()
        with patch('channels.layers.get_channel_layer', return_value=layer), \
                patch('asgiref.sync.async_to_sync', side_effect=lambda fn: fn):
            publish_workflow_run_event(**kwargs)
        return layer

    def test_the_run_group_gets_the_event(self):
        layer = self._publish(run_id=7, event=WS_NODE_DONE, payload={'html_id': 'read1'})

        group, message = layer.group_send.call_args_list[0].args
        self.assertEqual(group, 'workflow_run_7')
        self.assertEqual(message['type'], 'run.event')
        self.assertEqual(message['event'], WS_NODE_DONE)
        self.assertEqual(message['run_id'], 7)
        self.assertEqual(message['payload'], {'html_id': 'read1'})

    def test_the_workflow_group_also_gets_it_when_the_workflow_is_known(self):
        layer = self._publish(run_id=7, event=WS_RUN_STARTED, workflow_id=3)

        groups = [call.args[0] for call in layer.group_send.call_args_list]
        self.assertEqual(groups, ['workflow_run_7', 'workflow_live_3'])

    def test_without_a_workflow_id_only_the_run_group_is_notified(self):
        layer = self._publish(run_id=7, event=WS_RUN_STARTED)
        self.assertEqual(layer.group_send.call_count, 1)

    def test_a_missing_payload_is_sent_as_an_empty_dict(self):
        layer = self._publish(run_id=7, event=WS_RUN_STARTED)
        self.assertEqual(layer.group_send.call_args.args[1]['payload'], {})

    def test_no_channel_layer_configured_is_not_an_error(self):
        with patch('channels.layers.get_channel_layer', return_value=None):
            publish_workflow_run_event(7, WS_RUN_STARTED)

    def test_a_broken_channel_layer_never_interrupts_the_run(self):
        """Losing live updates is acceptable; losing the run is not."""
        layer = MagicMock()
        layer.group_send.side_effect = RuntimeError('redis is down')
        with patch('channels.layers.get_channel_layer', return_value=layer), \
                patch('asgiref.sync.async_to_sync', side_effect=lambda fn: fn):
            publish_workflow_run_event(7, WS_NODE_DONE, workflow_id=3)


class RunEventCallbackTestCase(SimpleTestCase):
    def test_the_callback_carries_the_run_and_workflow_it_was_built_for(self):
        with patch(f'{MODULE}.publish_workflow_run_event') as publish:
            callback = make_run_event_callback(7, 3)
            callback(WS_NODE_DONE, {'html_id': 'read1'})

        publish.assert_called_once_with(
            7, WS_NODE_DONE, workflow_id=3, payload={'html_id': 'read1'},
        )

    def test_the_callback_can_be_used_for_every_node_in_a_run(self):
        with patch(f'{MODULE}.publish_workflow_run_event') as publish:
            callback = make_run_event_callback(7, 3)
            callback(WS_RUN_STARTED, {})
            callback(WS_NODE_DONE, {'html_id': 'a'})
            callback(WS_NODE_DONE, {'html_id': 'b'})

        self.assertEqual(publish.call_count, 3)
