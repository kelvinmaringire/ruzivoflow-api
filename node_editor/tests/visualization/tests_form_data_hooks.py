"""
Coverage for the lifecycle hook registry the visualization nodes plug into.

`views.py` calls `form_data_update_context(original_id, ...)` for every
NodeItemUpdateFormData PUT, whatever the node. Nodes that want per-request
logging register a factory; everything else must get a context that silently
does nothing — a node with no hooks must never break the PUT.
"""
from unittest import mock

from django.test import SimpleTestCase

from node_editor.utils.visualization import form_data_hooks
from node_editor.utils.visualization.form_data_hooks import (
    PlotlyFormDataUpdateContext,
    form_data_update_context,
    register_form_data_hooks,
)


class RegistryTests(SimpleTestCase):
    def setUp(self):
        """Each test gets its own registry so registrations do not leak."""
        patcher = mock.patch.dict(form_data_hooks._REGISTRY, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_an_unregistered_node_gets_a_context_that_does_nothing(self):
        context = form_data_update_context("some_data_node")

        self.assertIsNone(context.reader_failed())
        self.assertIsNone(context.reader_success({}))
        self.assertIsNone(context.instance_saved())
        self.assertIsNone(context.response_ready({}))

    def test_the_same_no_op_context_is_reused_rather_than_rebuilt(self):
        self.assertIs(
            form_data_update_context("node_a"), form_data_update_context("node_b"),
        )

    def test_extra_arguments_are_ignored_for_an_unregistered_node(self):
        """views.py passes pk and form_data whether or not the node wants them."""
        context = form_data_update_context("some_data_node", pk=1, form_data={"a": 1})

        self.assertIsNone(context.instance_saved())

    def test_a_registered_factory_is_used_for_its_node(self):
        factory = mock.Mock(return_value="built")

        register_form_data_hooks("my_chart", factory)

        self.assertEqual(form_data_update_context("my_chart", pk=7), "built")
        factory.assert_called_once_with(pk=7)

    def test_a_registered_factory_is_not_used_for_another_node(self):
        register_form_data_hooks("my_chart", mock.Mock(return_value="built"))

        self.assertIsNot(form_data_update_context("other_chart"), "built")

    def test_registering_again_replaces_the_earlier_factory(self):
        register_form_data_hooks("my_chart", mock.Mock(return_value="first"))
        register_form_data_hooks("my_chart", mock.Mock(return_value="second"))

        self.assertEqual(form_data_update_context("my_chart"), "second")


class EveryChartNodeIsRegisteredTests(SimpleTestCase):
    def test_each_chart_node_registers_its_own_logging_context(self):
        """Importing the node module is what registers it, which is easy to drop."""
        for original_id in (
            "bar_chart", "box_plot", "heatmap", "line_chart",
            "pie_chart", "scatter_plot", "time_series", "treemap",
        ):
            with self.subTest(node=original_id):
                context = form_data_update_context(original_id, pk=1, form_data={})

                self.assertIsInstance(context, PlotlyFormDataUpdateContext)

    def test_the_context_is_tagged_with_the_node_it_belongs_to(self):
        context = form_data_update_context("bar_chart", pk=1, form_data={})

        self.assertEqual(context.tag, "BAR_CHART")

    def test_a_malformed_form_data_does_not_break_the_context(self):
        """The PUT body is user input; building the log line must not raise."""
        context = form_data_update_context("bar_chart", pk=1, form_data=None)

        self.assertIsInstance(context, PlotlyFormDataUpdateContext)


class PlotlyContextTests(SimpleTestCase):
    def build(self, **overrides):
        kwargs = {"tag": "BAR_CHART", "pk": 3, "log_start": mock.Mock()}
        kwargs.update(overrides)
        return PlotlyFormDataUpdateContext(**kwargs)

    def test_the_start_line_is_logged_as_soon_as_the_context_is_built(self):
        log_start = mock.Mock()

        self.build(log_start=log_start)

        log_start.assert_called_once_with()

    def test_the_lifecycle_callbacks_are_all_safe_to_call(self):
        context = self.build()

        with self.assertLogs("node_editor.utils.visualization.form_data_hooks"):
            context.reader_success({"plotly_figure": {"data": [{"type": "bar"}]}})
            context.instance_saved()
            context.response_ready({"response_data": {"plotly_figure": {"data": []}}})

    def test_a_response_with_no_figure_is_still_loggable(self):
        context = self.build()

        with self.assertLogs("node_editor.utils.visualization.form_data_hooks"):
            context.reader_success({"message": "Pick a column."})
            context.response_ready({})

    def test_a_reader_success_of_none_does_not_raise(self):
        context = self.build()

        with self.assertLogs("node_editor.utils.visualization.form_data_hooks"):
            context.reader_success(None)

    def test_a_reader_failure_is_logged_with_its_traceback(self):
        context = self.build()

        try:
            raise RuntimeError("boom")
        except RuntimeError:
            with self.assertLogs(
                "node_editor.utils.visualization.form_data_hooks", level="ERROR",
            ) as captured:
                context.reader_failed()

        self.assertIn("boom", "\n".join(captured.output))

    def test_the_elapsed_time_is_measured_from_when_the_put_started(self):
        context = self.build()

        self.assertGreaterEqual(context._elapsed_ms(), 0)
