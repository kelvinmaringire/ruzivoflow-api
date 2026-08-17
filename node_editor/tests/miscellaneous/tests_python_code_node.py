"""
Python Code node: dispatcher, input resolution and AI assistant tests.

The sandbox itself is covered in tests_python_code_sandbox.py. What is pinned
here is the layer around it: the node must never overwrite a good preview when
the user is only saving, must refuse unsafe code before spawning anything, and
must turn every failure into a response_data payload the panel can render
rather than an exception that kills the workflow run.
"""
from unittest.mock import MagicMock, patch

import pandas as pd
from django.test import SimpleTestCase
from wagtail.documents.models import Document

from node_editor.models import NodeItem
from node_editor.utils.miscellaneous.python_code.ai import (
    PythonCodeAiError,
    build_user_message,
    ensure_input_output_contract,
    expand_prompt_references,
    extract_python_code,
    generate_python_code,
)
from node_editor.utils.miscellaneous.python_code.limits import GuardedResult, GuardOutcome
from node_editor.utils.miscellaneous.python_code.node import (
    _error_response,
    _load_input_dataframe,
    python_code,
)

NODE_MODULE = 'node_editor.utils.miscellaneous.python_code.node'
AI_MODULE = 'node_editor.utils.miscellaneous.python_code.ai'

SAFE_CODE = "output_df = input_df.assign(total=input_df['a'] + input_df['b'])"
INPUT_DATA = {'parquet_file_id': 42}


def _fake_node(node_id=1, html_id='python_code1', parent=None):
    node = MagicMock()
    node.id = node_id
    node.html_id = html_id
    node.parent = parent
    return node


def _fake_parent(response_data=None):
    parent = MagicMock()
    parent.response_data = response_data
    return parent


class ErrorResponseTestCase(SimpleTestCase):
    def test_error_only(self):
        result = _error_response('boom')
        self.assertEqual(result['status'], 'error')
        self.assertEqual(result['error'], 'boom')
        self.assertEqual(result['execution_log'], 'boom')
        self.assertEqual(result['stdout'], '')

    def test_stdout_is_shown_when_there_is_no_stderr(self):
        result = _error_response('boom', stdout='partial output')
        self.assertEqual(result['execution_log'], 'partial output')

    def test_stderr_is_appended_under_a_header(self):
        result = _error_response('boom', stdout='hello', stderr='Traceback...')
        self.assertIn('hello', result['execution_log'])
        self.assertIn('[stderr]', result['execution_log'])
        self.assertIn('Traceback...', result['execution_log'])

    def test_stderr_alone_still_gets_the_header(self):
        result = _error_response('boom', stderr='Traceback...')
        self.assertEqual(result['execution_log'], '[stderr]\nTraceback...')

    def test_execution_time_is_carried_through(self):
        self.assertEqual(_error_response('boom', execution_time_ms=1234)['execution_time_ms'], 1234)


class LoadInputDataFrameTestCase(SimpleTestCase):
    def _load(self, form_data, node, document=None, document_missing=False):
        with patch(f'{NODE_MODULE}.NodeItem.objects') as node_objects, \
                patch(f'{NODE_MODULE}.Document.objects') as doc_objects:
            node_objects.get.return_value = node
            if document_missing:
                doc_objects.get.side_effect = Document.DoesNotExist
            else:
                doc_objects.get.return_value = document
            return _load_input_dataframe(form_data)

    def _document_for(self, df):
        doc = MagicMock()
        handle = MagicMock()
        handle.__enter__.return_value = 'file-handle'
        doc.file.open.return_value = handle
        self._df = df
        return doc

    def test_parent_parquet_is_preferred_over_the_posted_input_data(self):
        """The parent's latest run is the truth; input_data can be a stale snapshot."""
        node = _fake_node(parent=_fake_parent({'parquet_file_id': 7}))
        with patch(f'{NODE_MODULE}.NodeItem.objects') as node_objects, \
                patch(f'{NODE_MODULE}.Document.objects') as doc_objects, \
                patch(f'{NODE_MODULE}.pd.read_parquet', return_value=pd.DataFrame({'a': [1]})):
            node_objects.get.return_value = node
            doc_objects.get.return_value = MagicMock()
            df, err = _load_input_dataframe({'node_item_id': 1, 'input_data': INPUT_DATA})

        self.assertIsNone(err)
        self.assertEqual(len(df), 1)
        self.assertEqual(doc_objects.get.call_args.kwargs, {'id': 7})

    def test_falls_back_to_input_data_parquet_when_the_parent_has_none(self):
        node = _fake_node(parent=_fake_parent({}))
        with patch(f'{NODE_MODULE}.NodeItem.objects') as node_objects, \
                patch(f'{NODE_MODULE}.Document.objects') as doc_objects, \
                patch(f'{NODE_MODULE}.pd.read_parquet', return_value=pd.DataFrame({'a': [1]})):
            node_objects.get.return_value = node
            doc_objects.get.return_value = MagicMock()
            _df, err = _load_input_dataframe({'node_item_id': 1, 'input_data': INPUT_DATA})

        self.assertIsNone(err)
        self.assertEqual(doc_objects.get.call_args.kwargs, {'id': 42})

    def test_deleted_parquet_document_names_the_id(self):
        node = _fake_node(parent=_fake_parent({}))
        _df, err = self._load(
            {'node_item_id': 1, 'input_data': INPUT_DATA},
            node,
            document_missing=True,
        )
        self.assertIsNotNone(err)
        self.assertIn('42', err['error'])
        self.assertEqual(err['status'], 'error')

    def test_a_legacy_html_table_snapshot_is_not_treated_as_input(self):
        """
        Parquet is the only input contract. No node writes a populated
        html_table any more (every producer sets it to ""), so a stale snapshot
        carrying one must not be mistaken for runnable input — the user is told
        to run the parent instead.
        """
        node = _fake_node(parent=_fake_parent({}))
        html = pd.DataFrame({'a': [1, 2]}).to_html(index=False)
        _df, err = self._load({'node_item_id': 1, 'input_data': {'html_table': html}}, node)

        self.assertIsNotNone(err)
        self.assertEqual(err['error'], 'No input data. Run the parent node first.')

    def test_orphan_node_is_told_to_connect_a_source(self):
        node = _fake_node(parent=None)
        _df, err = self._load({'node_item_id': 1, 'input_data': {}}, node)
        self.assertIn('Connect this node', err['error'])

    def test_connected_node_is_told_to_run_the_parent(self):
        node = _fake_node(parent=_fake_parent({}))
        _df, err = self._load({'node_item_id': 1, 'input_data': {}}, node)
        self.assertEqual(err['error'], 'No input data. Run the parent node first.')


class PythonCodeDispatcherTestCase(SimpleTestCase):
    def test_saving_without_input_data_leaves_the_previous_output_alone(self):
        """Returning {} is what stops a save from wiping the last good preview."""
        self.assertEqual(python_code({'code': SAFE_CODE, 'node_item_id': 1}), {})

    def test_blank_code_is_rejected_before_anything_runs(self):
        result = python_code({'input_data': INPUT_DATA, 'code': '   ', 'node_item_id': 1})
        self.assertEqual(result['error'], 'No code provided.')
        self.assertEqual(result['status'], 'error')

    def test_missing_code_key_is_rejected(self):
        result = python_code({'input_data': INPUT_DATA, 'node_item_id': 1})
        self.assertEqual(result['error'], 'No code provided.')

    def test_unsafe_code_is_refused_without_spawning_a_subprocess(self):
        with patch(f'{NODE_MODULE}.limits_util.run_guarded') as run:
            result = python_code({
                'input_data': INPUT_DATA,
                'code': 'import os\noutput_df = input_df',
                'node_item_id': 1,
            })
        self.assertEqual(result['status'], 'error')
        self.assertIn('os', result['error'])
        run.assert_not_called()

    def test_missing_node_item_id_is_reported(self):
        result = python_code({'input_data': INPUT_DATA, 'code': SAFE_CODE})
        self.assertEqual(result['error'], 'node_item_id is required.')

    def test_unknown_node_item_names_the_id(self):
        with patch(f'{NODE_MODULE}.NodeItem.objects') as node_objects:
            node_objects.get.side_effect = NodeItem.DoesNotExist
            result = python_code({
                'input_data': INPUT_DATA, 'code': SAFE_CODE, 'node_item_id': 99,
            })
        self.assertIn('99', result['error'])
        self.assertEqual(result['status'], 'error')

    def test_input_resolution_failure_is_returned_as_is(self):
        failure = _error_response('No input data. Run the parent node first.')
        with patch(f'{NODE_MODULE}.NodeItem.objects') as node_objects, \
                patch(f'{NODE_MODULE}._load_input_dataframe', return_value=(None, failure)):
            node_objects.get.return_value = _fake_node()
            result = python_code({
                'input_data': INPUT_DATA, 'code': SAFE_CODE, 'node_item_id': 1,
            })
        self.assertIs(result, failure)

    def _run_with_guard_result(self, guard_result):
        """Drive the handler with the subprocess guard stubbed to one outcome."""
        with patch(f'{NODE_MODULE}.NodeItem.objects') as node_objects, \
                patch(f'{NODE_MODULE}._load_input_dataframe',
                      return_value=(pd.DataFrame({'a': [1], 'b': [2]}), None)), \
                patch(f'{NODE_MODULE}.limits_util.run_guarded', return_value=guard_result):
            node_objects.get.return_value = _fake_node()
            return python_code({
                'input_data': INPUT_DATA, 'code': SAFE_CODE, 'node_item_id': 1,
            })

    def test_timeout_is_reported_with_the_configured_limit(self):
        result = self._run_with_guard_result(GuardedResult(
            outcome=GuardOutcome.TIMED_OUT,
            returncode=-9, stdout='', stderr='', peak_rss_bytes=0,
        ))

        self.assertEqual(result['status'], 'error')
        self.assertIn('timed out', result['error'])

    def test_running_out_of_memory_names_the_limit_and_what_to_do(self):
        """
        The message a user sees after a memory bomb. It has to name the cap —
        the number is configurable per deployment — and suggest the fix, since
        "out of memory" alone tells nobody which of their lines to change.
        """
        result = self._run_with_guard_result(GuardedResult(
            outcome=GuardOutcome.OUT_OF_MEMORY,
            returncode=-9, stdout='', stderr='', peak_rss_bytes=600 * 1024 * 1024,
        ))

        self.assertEqual(result['status'], 'error')
        self.assertIn('Ran out of memory', result['error'])
        self.assertIn('MB', result['error'])
        self.assertIn('fewer rows', result['error'])

    def test_a_signal_kill_names_the_limit_rather_than_an_empty_stderr(self):
        """
        RLIMIT_CPU kills the child outright, so there is no traceback to
        report. Falling through to the stderr branch would surface "Process
        exited with code -24", which tells the user nothing.

        POSIX-only: signal numbers are not portable, and SIGXCPU does not
        exist on the Windows dev host where this suite also runs.
        """
        import signal

        if not hasattr(signal, 'SIGXCPU'):
            self.skipTest('SIGXCPU is POSIX-only')

        result = self._run_with_guard_result(GuardedResult(
            outcome=GuardOutcome.COMPLETED,
            returncode=-int(signal.SIGXCPU), stdout='', stderr='', peak_rss_bytes=0,
        ))

        self.assertEqual(result['status'], 'error')
        self.assertIn('CPU time limit', result['error'])

    def test_an_ordinary_failure_still_reports_the_last_stderr_line(self):
        """A plain exception in user code must not be relabelled as a limit."""
        result = self._run_with_guard_result(GuardedResult(
            outcome=GuardOutcome.COMPLETED,
            returncode=1, stdout='', stderr='Traceback...\nKeyError: "nope"',
            peak_rss_bytes=0,
        ))

        self.assertEqual(result['status'], 'error')
        self.assertIn('KeyError', result['error'])


class PythonCodeExecutionTestCase(SimpleTestCase):
    """Drives the real runner subprocess, stubbing only the DB touchpoints."""

    def _run(self, code):
        parquet_doc = MagicMock()
        parquet_doc.id = 555
        parquet_doc.file.url = '/media/documents/python_code1.parquet'
        parquet_doc.title = 'python_code1'

        with patch(f'{NODE_MODULE}.NodeItem.objects') as node_objects, \
                patch(f'{NODE_MODULE}._load_input_dataframe',
                      return_value=(pd.DataFrame({'a': [1, 2], 'b': [3, 4]}), None)), \
                patch(f'{NODE_MODULE}._persist_parquet', return_value=parquet_doc):
            node_objects.get.return_value = _fake_node()
            return python_code({
                'input_data': INPUT_DATA, 'code': code, 'node_item_id': 1,
            })

    def test_successful_run_returns_a_preview_and_the_persisted_parquet(self):
        result = self._run(SAFE_CODE)
        self.assertEqual(result['status'], 'success', msg=result.get('error'))
        self.assertEqual(result['stats']['rows'], 2)
        self.assertIn('total', result['stats']['column_names'])
        self.assertEqual(result['parquet_file_id'], 555)
        self.assertIsNotNone(result['plotly_figure'])

    def test_user_print_output_reaches_the_execution_log(self):
        result = self._run("print('hello from user code')\noutput_df = input_df")
        self.assertEqual(result['status'], 'success', msg=result.get('error'))
        self.assertIn('hello from user code', result['stdout'])
        self.assertIn('hello from user code', result['execution_log'])

    def test_a_crash_in_user_code_becomes_an_error_payload_not_an_exception(self):
        result = self._run("output_df = input_df['does_not_exist']")
        self.assertEqual(result['status'], 'error')
        self.assertTrue(result['error'])
        self.assertIn('does_not_exist', result['stderr'])


class ExtractPythonCodeTestCase(SimpleTestCase):
    def test_unfenced_text_is_returned_trimmed(self):
        self.assertEqual(extract_python_code('  output_df = input_df  '), 'output_df = input_df')

    def test_python_fence_is_stripped(self):
        self.assertEqual(
            extract_python_code('Here you go:\n```python\noutput_df = input_df\n```\nEnjoy!'),
            'output_df = input_df',
        )

    def test_bare_fence_is_stripped(self):
        self.assertEqual(
            extract_python_code('```\noutput_df = input_df\n```'),
            'output_df = input_df',
        )

    def test_first_fenced_block_wins(self):
        self.assertEqual(
            extract_python_code('```python\nfirst = 1\n```\ntext\n```python\nsecond = 2\n```'),
            'first = 1',
        )

    def test_empty_and_non_string_input(self):
        self.assertEqual(extract_python_code(''), '')
        self.assertEqual(extract_python_code(None), '')


class PromptReferenceTestCase(SimpleTestCase):
    def test_at_column_references_are_spelled_out_for_the_model(self):
        self.assertEqual(
            expand_prompt_references('sum @revenue by @region', ['revenue', 'region']),
            'sum column "revenue" in input_df by column "region" in input_df',
        )

    def test_dataframe_references_lose_the_at_sign(self):
        self.assertEqual(
            expand_prompt_references('write @output_df from @input_df'),
            'write output_df from input_df',
        )

    def test_unknown_references_are_left_alone(self):
        self.assertEqual(expand_prompt_references('drop @mystery', ['revenue']), 'drop @mystery')

    def test_no_columns_supplied(self):
        self.assertEqual(expand_prompt_references('do a thing'), 'do a thing')


class BuildUserMessageTestCase(SimpleTestCase):
    def test_context_shape_is_included(self):
        message = build_user_message('total the sales', {
            'rows': 120, 'columns': 3, 'column_names': ['a', 'b', 'c'],
        })
        self.assertIn('- rows: 120', message)
        self.assertIn('- columns: 3', message)
        self.assertIn('- column_names: a, b, c', message)
        self.assertIn('total the sales', message)

    def test_camel_case_column_names_accepted(self):
        message = build_user_message('x', {'columnNames': ['alpha']})
        self.assertIn('alpha', message)

    def test_missing_context_says_so_rather_than_printing_none(self):
        message = build_user_message('x', {})
        self.assertNotIn('rows: None', message)
        self.assertIn('not available', message)

    def test_column_references_in_the_prompt_are_expanded(self):
        message = build_user_message('sum @revenue', {'column_names': ['revenue']})
        self.assertIn('column "revenue" in input_df', message)

    def test_contract_reminder_is_always_appended(self):
        self.assertIn('assigns the result to output_df', build_user_message('x'))


class InputOutputContractTestCase(SimpleTestCase):
    def test_valid_code_is_returned_trimmed(self):
        self.assertEqual(
            ensure_input_output_contract('\noutput_df = input_df.copy()\n'),
            'output_df = input_df.copy()',
        )

    def test_empty_code_is_rejected(self):
        with self.assertRaises(PythonCodeAiError):
            ensure_input_output_contract('   ')

    def test_code_that_never_reads_the_upstream_frame_is_rejected(self):
        with self.assertRaises(PythonCodeAiError) as ctx:
            ensure_input_output_contract('output_df = pd.DataFrame()')
        self.assertIn('input_df', str(ctx.exception))

    def test_code_that_never_assigns_output_df_is_rejected(self):
        with self.assertRaises(PythonCodeAiError) as ctx:
            ensure_input_output_contract('print(input_df.head())')
        self.assertIn('output_df', str(ctx.exception))

    def test_mentioning_output_df_without_assigning_it_is_not_enough(self):
        with self.assertRaises(PythonCodeAiError):
            ensure_input_output_contract('print(input_df, output_df)')


class GeneratePythonCodeTestCase(SimpleTestCase):
    def test_blank_prompt_is_refused_before_calling_the_model(self):
        with patch(f'{AI_MODULE}._call_gemini') as call:
            with self.assertRaises(PythonCodeAiError):
                generate_python_code(user_prompt='   ')
        call.assert_not_called()

    def test_fenced_model_output_is_unwrapped_and_validated(self):
        reply = "Sure!\n```python\noutput_df = input_df.copy()\n```"
        with patch(f'{AI_MODULE}._call_gemini', return_value=reply):
            code = generate_python_code(user_prompt='copy the frame')
        self.assertEqual(code, 'output_df = input_df.copy()')

    def test_model_output_breaking_the_contract_is_rejected(self):
        with patch(f'{AI_MODULE}._call_gemini', return_value='```python\nx = 1\n```'):
            with self.assertRaises(PythonCodeAiError):
                generate_python_code(user_prompt='do something')

    def test_the_prompt_and_context_are_handed_to_the_model(self):
        with patch(f'{AI_MODULE}._call_gemini',
                   return_value='output_df = input_df') as call:
            generate_python_code(
                user_prompt='sum @revenue',
                context={'rows': 5, 'column_names': ['revenue']},
            )
        system_prompt, user_message = call.call_args.args
        self.assertTrue(system_prompt.strip())
        self.assertIn('- rows: 5', user_message)
        self.assertIn('column "revenue" in input_df', user_message)
