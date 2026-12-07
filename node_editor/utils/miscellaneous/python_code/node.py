"""
Python Code node: executes user Python code with input_df from upstream data.
Returns response_data with html_table, stats, parquet for pipeline compatibility.
"""
import io
import os
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
from django.conf import settings
from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.miscellaneous.python_code import limits as limits_util
from node_editor.utils.miscellaneous.python_code.sandbox import SecurityError, validate_user_code
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)
from node_editor.utils.parquet_io import get_parquet_collection

RUNNER_MODULE = 'node_editor.utils.miscellaneous.python_code.runner'


def _error_response(error_msg, stdout='', stderr='', execution_time_ms=0):
    """Build error response_data dict (no raise)."""
    execution_log = stdout
    if stderr:
        execution_log = f"{execution_log}\n[stderr]\n{stderr}".strip() if execution_log else f"[stderr]\n{stderr}"
    return {
        'stdout': stdout,
        'stderr': stderr,
        'error': error_msg,
        'execution_log': execution_log or error_msg,
        'execution_time_ms': execution_time_ms,
        'status': 'error',
    }


def _load_input_dataframe(form_data):
    """
    Resolve input DataFrame from parent's parquet (like save_file / schema_editor),
    then input_data.parquet_file_id.
    Returns (df, error_response) - if error_response is not None, df is None.
    """
    input_data = form_data.get('input_data') or {}
    node_item_id = form_data.get('node_item_id')
    node_item = NodeItem.objects.get(id=node_item_id)

    # Prefer parent's parquet first (same as save_file, schema_editor)
    parquet_file_id = None
    if node_item.parent:
        parent_response = node_item.parent.response_data or {}
        parquet_file_id = parent_response.get('parquet_file_id')
    if parquet_file_id is None:
        parquet_file_id = input_data.get('parquet_file_id')

    if parquet_file_id is not None:
        try:
            parquet_doc = Document.objects.get(id=parquet_file_id)
            with parquet_doc.file.open(mode='rb') as f:
                return pd.read_parquet(f), None
        except Document.DoesNotExist:
            return None, _error_response(
                f'Parquet document with id {parquet_file_id} does not exist.'
            )

    if not node_item.parent:
        return None, _error_response(
            'No input data. Connect this node to a data source (e.g. Read CSV, Read JSON) and run it first.'
        )
    return None, _error_response(
        'No input data. Run the parent node first.'
    )


def _persist_parquet(node_item, output_df):
    """Persist output_df to Wagtail Parquet collection (same pattern as read_csv)."""
    parquet_buffer = io.BytesIO()
    output_df.to_parquet(parquet_buffer, index=False, engine='pyarrow')
    parquet_buffer.seek(0)

    collection = get_parquet_collection()
    parquet_filename = f'{node_item.html_id}.parquet'

    existing_doc = Document.objects.filter(
        title=node_item.html_id,
        collection=collection
    ).first()

    parquet_file = ContentFile(parquet_buffer.read(), name=parquet_filename)

    if existing_doc:
        existing_doc.file.save(parquet_filename, parquet_file, save=True)
        parquet_doc = existing_doc
    else:
        parquet_doc = Document.objects.create(
            title=node_item.html_id,
            file=parquet_file,
            collection=collection
        )

    return parquet_doc


def python_code(form_data):
    """
    Execute user Python code with input_df from upstream data.
    - Save only (no input_data): return {} so response_data is not overwritten.
    - Run (with input_data): load input_df, execute code, return success or error payload.
    """
    input_data = form_data.get('input_data')
    if not input_data:
        return {}

    code = form_data.get('code', '')
    if not code or not code.strip():
        return _error_response('No code provided.')

    try:
        validate_user_code(code)
    except SecurityError as exc:
        return _error_response(str(exc))

    node_item_id = form_data.get('node_item_id')
    if node_item_id is None:
        return _error_response('node_item_id is required.')

    try:
        node_item = NodeItem.objects.get(id=node_item_id)
    except NodeItem.DoesNotExist:
        return _error_response(f'NodeItem with id {node_item_id} does not exist.')

    input_df, err = _load_input_dataframe(form_data)
    if err is not None:
        return err

    limits = limits_util.resolve_limits(settings)
    timeout_seconds = limits.wall_seconds

    start = time.perf_counter()
    stdout = ''
    stderr = ''

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        input_path = tmp / 'input.parquet'
        output_path = tmp / 'output.parquet'
        code_path = tmp / 'code.py'

        env = os.environ.copy()
        project_root = str(settings.BASE_DIR)
        existing_pythonpath = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = (
            project_root
            if not existing_pythonpath
            else f'{project_root}{os.pathsep}{existing_pythonpath}'
        )
        limits_util.child_env(env, limits)

        try:
            input_df.to_parquet(input_path, index=False, engine='pyarrow')
            code_path.write_text(code, encoding='utf-8')

            result = limits_util.run_guarded(
                [
                    sys.executable,
                    '-m',
                    RUNNER_MODULE,
                    str(input_path),
                    str(output_path),
                    str(code_path),
                ],
                limits=limits,
                cwd=str(tmp),
                env=env,
            )
            stdout = result.stdout or ''
            stderr = result.stderr or ''
        except Exception as e:
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            return _error_response(str(e), execution_time_ms=elapsed_ms)

        elapsed_ms = int((time.perf_counter() - start) * 1000)

        if result.outcome == limits_util.GuardOutcome.OUT_OF_MEMORY:
            return _error_response(
                f'Ran out of memory: the code used more than the '
                f'{limits.memory_mb} MB allowed for a Python Code node. '
                'Work on fewer rows at a time, or drop columns you do not need.',
                stdout=stdout,
                stderr=stderr,
                execution_time_ms=elapsed_ms,
            )

        if result.outcome == limits_util.GuardOutcome.TIMED_OUT:
            return _error_response(
                f'Execution timed out after {timeout_seconds} seconds.',
                stdout=stdout,
                stderr=stderr,
                execution_time_ms=elapsed_ms,
            )

        if result.returncode != 0:
            # A signal means a limit did the killing, and the child got no
            # chance to write a traceback — so say what killed it rather than
            # reporting an empty stderr as the error.
            killed_by = limits_util.describe_signal(result.returncode)
            if killed_by:
                error_msg = f'The code was stopped by {killed_by}.'
            elif stderr:
                error_msg = stderr.strip().split('\n')[-1]
            else:
                error_msg = f'Process exited with code {result.returncode}'
            return _error_response(
                error_msg,
                stdout=stdout,
                stderr=stderr,
                execution_time_ms=elapsed_ms,
            )

        # Read output BEFORE exiting the with block (temp dir is deleted on exit)
        try:
            output_df = pd.read_parquet(output_path)
        except Exception as e:
            return _error_response(
                f'Failed to read output: {e}',
                stdout=stdout,
                stderr=stderr,
                execution_time_ms=elapsed_ms,
            )

        parquet_doc = _persist_parquet(node_item, output_df)

        execution_log = stdout
        if stderr:
            execution_log = f"{stdout}\n[stderr]\n{stderr}".strip() if stdout else f"[stderr]\n{stderr}"

        preview_max_rows = resolve_preview_max_rows(form_data)
        plotly_figure = dataframe_to_plotly_table(output_df, max_rows=preview_max_rows)

        return {
            'plotly_figure': plotly_figure,
            'figure': plotly_figure,
            'preview_max_rows': preview_max_rows,
            'max_rows': preview_max_rows,
            'stats': {
                'rows': len(output_df),
                'columns': len(output_df.columns),
                'column_names': list(output_df.columns),
            },
            'parquet_file_id': parquet_doc.id,
            'parquet_file_url': parquet_doc.file.url,
            'parquet_file_title': parquet_doc.title,
            'stdout': stdout,
            'stderr': stderr,
            'execution_log': execution_log,
            'execution_time_ms': elapsed_ms,
            'status': 'success',
        }
