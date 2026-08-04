import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from django.test import SimpleTestCase

import node_editor
from node_editor.utils.miscellaneous.python_code.sandbox import (
    _BLOCKED_NUMPY_IO,
    _BLOCKED_PANDAS_IO,
    SecurityError,
    execute_user_code,
    validate_user_code,
)

# The directory the runner subprocess needs on PYTHONPATH to import
# node_editor. Anchored on the package so moving this test between test
# subpackages cannot silently break the subprocess run.
PROJECT_ROOT = Path(node_editor.__file__).resolve().parent.parent
RUNNER_MODULE = 'node_editor.utils.miscellaneous.python_code.runner'


class PythonCodeSandboxTestCase(SimpleTestCase):
    def setUp(self):
        """Undo the sandbox's in-place patching of pandas/numpy after each test.

        build_safe_globals() blocks the IO entry points by setattr-ing guards
        onto the real, shared pandas and numpy modules. In production that is
        harmless because user code only ever runs inside the runner subprocess
        (runner.py), which exits straight afterwards. These tests call
        execute_user_code() in-process, so without this the guards outlive the
        test that installed them: pd.read_parquet below would raise, and
        np.memmap would no longer be a type, which breaks isinstance() checks
        deep inside sklearn for every later test in the run.
        """
        super().setUp()
        original = [
            (module, name, getattr(module, name))
            for module, blocked in ((pd, _BLOCKED_PANDAS_IO), (np, _BLOCKED_NUMPY_IO))
            for name in blocked
            if hasattr(module, name)
        ]

        def restore():
            for module, name, value in original:
                setattr(module, name, value)

        self.addCleanup(restore)

    def _sample_df(self):
        return pd.DataFrame({'a': [1, 2], 'b': [3, 4]})

    def test_allows_basic_pandas_transform(self):
        code = "output_df = input_df.copy()\noutput_df['c'] = input_df['a'] + input_df['b']"
        validate_user_code(code)
        output_df = execute_user_code(code, self._sample_df())
        self.assertEqual(list(output_df['c']), [4, 6])

    def test_allows_numpy_and_pandas_imports(self):
        code = (
            "import numpy as np\n"
            "import pandas as pd\n"
            "output_df = input_df.assign(mean=input_df['a'].mean())\n"
        )
        output_df = execute_user_code(code, self._sample_df())
        self.assertEqual(output_df['mean'].iloc[0], 1.5)

    def test_blocks_os_import(self):
        with self.assertRaises(SecurityError):
            validate_user_code("import os\noutput_df = input_df")

    def test_blocks_subprocess(self):
        with self.assertRaises(SecurityError):
            validate_user_code("import subprocess\noutput_df = input_df")

    def test_blocks_open_call(self):
        with self.assertRaises(SecurityError):
            validate_user_code("open('/etc/passwd')\noutput_df = input_df")

    def test_blocks_dunder_escape(self):
        with self.assertRaises(SecurityError):
            validate_user_code("output_df = ().__class__")

    def test_blocks_pandas_read_csv(self):
        with self.assertRaises(SecurityError):
            validate_user_code("import pandas as pd\noutput_df = pd.read_csv('/etc/passwd')")

    def test_runner_rejects_dangerous_code_in_subprocess(self):
        code = "import os\noutput_df = input_df\nprint(os.listdir('/'))"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            input_path = tmp / 'input.parquet'
            output_path = tmp / 'output.parquet'
            code_path = tmp / 'code.py'
            self._sample_df().to_parquet(input_path, index=False)
            code_path.write_text(code, encoding='utf-8')

            import os
            env = os.environ.copy()
            env['PYTHONPATH'] = str(PROJECT_ROOT)

            result = subprocess.run(
                [sys.executable, '-m', RUNNER_MODULE, str(input_path), str(output_path), str(code_path)],
                capture_output=True,
                text=True,
                env=env,
                cwd=str(tmp),
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Import of "os" is not allowed', result.stderr)

    def test_runner_executes_safe_code_in_subprocess(self):
        code = "output_df = input_df.assign(total=input_df['a'] + input_df['b'])"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            input_path = tmp / 'input.parquet'
            output_path = tmp / 'output.parquet'
            code_path = tmp / 'code.py'
            self._sample_df().to_parquet(input_path, index=False)
            code_path.write_text(code, encoding='utf-8')

            import os
            env = os.environ.copy()
            env['PYTHONPATH'] = str(PROJECT_ROOT)

            result = subprocess.run(
                [sys.executable, '-m', RUNNER_MODULE, str(input_path), str(output_path), str(code_path)],
                capture_output=True,
                text=True,
                env=env,
                cwd=str(tmp),
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            output_df = pd.read_parquet(output_path)
            self.assertEqual(list(output_df['total']), [4, 6])
