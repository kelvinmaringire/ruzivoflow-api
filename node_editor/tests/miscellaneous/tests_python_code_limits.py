"""
Resource limits for the Python Code node.

What is being defended against is a shared host: one user's `[0] * 10**10` on
a VPS with no cgroup limit exhausts the box, and the kernel's OOM killer then
picks a victim that is as likely to be Postgres as the runaway itself. So the
assertions here are about the guard firing, not about the user's code failing
gracefully — by the time memory is gone, nothing is graceful.

The subprocess tests drive real child processes but never rely on /proc:
``read_rss_bytes`` is stubbed so the watchdog's decision can be exercised on
any platform, including the Windows dev host where /proc does not exist and
the real watchdog is inert.
"""
import json
import os
import signal
import subprocess
import sys
from unittest.mock import patch

from django.conf import settings
from django.test import SimpleTestCase

from node_editor.utils.miscellaneous.python_code import limits as L

LIMITS_MODULE = 'node_editor.utils.miscellaneous.python_code.limits'


class _Settings:
    """Stands in for django.conf.settings with only the keys under test."""

    def __init__(self, **values):
        for key, value in values.items():
            setattr(self, key, value)


def _sleeper(seconds: float):
    return [sys.executable, '-c', f'import time; time.sleep({seconds})']


class ResolveLimitsTestCase(SimpleTestCase):
    def test_defaults_apply_when_nothing_is_configured(self):
        limits = L.resolve_limits(_Settings())

        self.assertEqual(limits.memory_mb, L.DEFAULT_MEMORY_LIMIT_MB)
        self.assertEqual(limits.cpu_seconds, L.DEFAULT_CPU_SECONDS)
        self.assertEqual(limits.wall_seconds, 60)

    def test_configured_values_are_honoured(self):
        limits = L.resolve_limits(_Settings(
            PYTHON_NODE_MEMORY_LIMIT_MB=256,
            PYTHON_NODE_CPU_SECONDS=30,
            PYTHON_NODE_TIMEOUT_SECONDS=15,
        ))

        self.assertEqual(limits.memory_mb, 256)
        self.assertEqual(limits.memory_bytes, 256 * 1024 * 1024)
        self.assertEqual(limits.cpu_seconds, 30)
        self.assertEqual(limits.wall_seconds, 15)

    def test_a_nonsense_value_falls_back_rather_than_crashing_the_node(self):
        """
        A typo in .env must not take the node down, and must not silently
        become "no limit" either — that is the failure this whole module
        exists to prevent.
        """
        limits = L.resolve_limits(_Settings(PYTHON_NODE_MEMORY_LIMIT_MB='lots'))

        self.assertEqual(limits.memory_mb, L.DEFAULT_MEMORY_LIMIT_MB)

    def test_zero_and_negative_limits_are_refused(self):
        for value in (0, -1):
            with self.subTest(value=value):
                limits = L.resolve_limits(_Settings(PYTHON_NODE_MEMORY_LIMIT_MB=value))
                self.assertEqual(limits.memory_mb, L.DEFAULT_MEMORY_LIMIT_MB)


class ChildEnvTestCase(SimpleTestCase):
    def test_both_limits_travel_to_the_child(self):
        """
        The runner is launched as a bare `python -m` with no Django settings
        of its own, so the environment is the only channel.
        """
        limits = L.Limits(memory_bytes=256 * 1024 * 1024, cpu_seconds=30, wall_seconds=15)
        env = L.child_env({}, limits)

        self.assertEqual(env[L.MEMORY_ENV_VAR], '256')
        self.assertEqual(env[L.CPU_ENV_VAR], '30')

    def test_existing_environment_is_preserved(self):
        env = L.child_env({'PYTHONPATH': '/app'}, L.resolve_limits(_Settings()))

        self.assertEqual(env['PYTHONPATH'], '/app')


class ReadRssTestCase(SimpleTestCase):
    def test_an_unreadable_process_is_none_not_zero(self):
        """
        None means "cannot measure" and must not be confused with "using no
        memory" — treating it as zero would disable the guard silently.
        """
        self.assertIsNone(L.read_rss_bytes(-1))

    def test_the_current_process_reports_something_on_linux(self):
        if not L.memory_watchdog_available():
            self.skipTest('no /proc on this platform')

        self.assertGreater(L.read_rss_bytes(os.getpid()), 0)


class DescribeSignalTestCase(SimpleTestCase):
    def test_a_clean_exit_has_no_signal_description(self):
        for returncode in (0, 1, None):
            with self.subTest(returncode=returncode):
                self.assertEqual(L.describe_signal(returncode), '')

    def test_the_cpu_limit_is_named_in_words(self):
        if not hasattr(signal, 'SIGXCPU'):
            self.skipTest('SIGXCPU is POSIX-only')

        self.assertEqual(
            L.describe_signal(-int(signal.SIGXCPU)), 'the CPU time limit'
        )

    def test_a_kill_is_described_without_guessing_the_cause(self):
        if not hasattr(signal, 'SIGKILL'):
            self.skipTest('SIGKILL is POSIX-only')

        self.assertIn('killed', L.describe_signal(-int(signal.SIGKILL)))


class RunGuardedTestCase(SimpleTestCase):
    """The parent-side watchdog, with RSS readings stubbed."""

    def _limits(self, *, memory_mb=512, wall_seconds=30):
        return L.Limits(
            memory_bytes=memory_mb * 1024 * 1024,
            cpu_seconds=90,
            wall_seconds=wall_seconds,
        )

    def test_a_process_that_finishes_is_left_alone(self):
        argv = [sys.executable, '-c', 'print("hello")']

        with patch(f'{LIMITS_MODULE}.read_rss_bytes', return_value=1024):
            result = L.run_guarded(argv, limits=self._limits(), cwd=os.getcwd(), env=os.environ.copy())

        self.assertEqual(result.outcome, L.GuardOutcome.COMPLETED)
        self.assertEqual(result.returncode, 0)
        self.assertIn('hello', result.stdout)

    def test_a_process_over_the_memory_limit_is_killed(self):
        with patch(f'{LIMITS_MODULE}.read_rss_bytes', return_value=900 * 1024 * 1024):
            result = L.run_guarded(
                _sleeper(30), limits=self._limits(memory_mb=512),
                cwd=os.getcwd(), env=os.environ.copy(),
            )

        self.assertEqual(result.outcome, L.GuardOutcome.OUT_OF_MEMORY)
        self.assertNotEqual(result.returncode, 0)

    def test_the_peak_reading_is_reported(self):
        readings = iter([10 * 1024 * 1024, 900 * 1024 * 1024])

        def _reading(_pid):
            try:
                return next(readings)
            except StopIteration:
                return 900 * 1024 * 1024

        with patch(f'{LIMITS_MODULE}.read_rss_bytes', side_effect=_reading):
            result = L.run_guarded(
                _sleeper(30), limits=self._limits(memory_mb=512),
                cwd=os.getcwd(), env=os.environ.copy(),
            )

        self.assertEqual(L.rss_mb(result.peak_rss_bytes), 900)

    def test_a_process_past_the_wall_clock_is_killed(self):
        with patch(f'{LIMITS_MODULE}.read_rss_bytes', return_value=1024):
            result = L.run_guarded(
                _sleeper(30), limits=self._limits(wall_seconds=1),
                cwd=os.getcwd(), env=os.environ.copy(),
            )

        self.assertEqual(result.outcome, L.GuardOutcome.TIMED_OUT)

    def test_an_unmeasurable_process_is_not_killed_for_it(self):
        """
        On a platform with no /proc the watchdog is inert. It must fall back
        to the wall clock rather than treating "unknown" as "over the limit"
        and killing every run.
        """
        argv = [sys.executable, '-c', 'print("done")']

        with patch(f'{LIMITS_MODULE}.read_rss_bytes', return_value=None):
            result = L.run_guarded(argv, limits=self._limits(), cwd=os.getcwd(), env=os.environ.copy())

        self.assertEqual(result.outcome, L.GuardOutcome.COMPLETED)
        self.assertIn('done', result.stdout)

    def test_a_chatty_process_does_not_deadlock_the_watchdog(self):
        """
        Output is drained on its own thread. A child that fills the stdout
        pipe while the parent is polling instead of reading would block on
        write, and the parent would sit there until the timeout — an
        apparent hang that looks exactly like an infinite loop.
        """
        argv = [
            sys.executable, '-c',
            'import sys\n'
            'for i in range(20000): sys.stdout.write("x" * 100 + "\\n")\n',
        ]

        with patch(f'{LIMITS_MODULE}.read_rss_bytes', return_value=1024):
            result = L.run_guarded(
                argv, limits=self._limits(wall_seconds=60),
                cwd=os.getcwd(), env=os.environ.copy(),
            )

        self.assertEqual(result.outcome, L.GuardOutcome.COMPLETED)
        self.assertEqual(result.returncode, 0)
        self.assertGreater(len(result.stdout), 2_000_000)


class ApplyChildLimitsTestCase(SimpleTestCase):
    """
    Exercised in a subprocess, never in-process.

    ``apply_child_limits`` lowers the *hard* RLIMIT_CPU, which an unprivileged
    process cannot raise again. Calling it here would cap the test runner
    itself at the runner's CPU budget for the rest of the session — the suite
    then dies partway through with no useful message. It also cannot be undone
    in a tearDown, which is the whole reason the limit is worth having.
    """

    def _child_rlimit(self, cpu_env=None):
        """Return the child's (soft, hard) RLIMIT_CPU, or None without resource."""
        code = (
            'import json\n'
            'from node_editor.utils.miscellaneous.python_code.limits '
            'import apply_child_limits\n'
            'apply_child_limits()\n'
            'try:\n'
            '    import resource\n'
            '    print(json.dumps(list(resource.getrlimit(resource.RLIMIT_CPU))))\n'
            'except ImportError:\n'
            '    print(json.dumps(None))\n'
        )
        env = os.environ.copy()
        env['PYTHONPATH'] = str(settings.BASE_DIR)
        env.pop(L.CPU_ENV_VAR, None)
        if cpu_env is not None:
            env[L.CPU_ENV_VAR] = cpu_env

        completed = subprocess.run(
            [sys.executable, '-c', code],
            capture_output=True, text=True, env=env, timeout=120, check=False,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        return json.loads(completed.stdout.strip().splitlines()[-1])

    def test_the_configured_budget_becomes_the_soft_limit(self):
        limit = self._child_rlimit('1234')
        if limit is None:
            self.skipTest('resource is POSIX-only')

        soft, hard = limit
        self.assertEqual(soft, 1234)

    def test_the_hard_limit_sits_just_above_the_soft_one(self):
        """
        The gap is what turns a bare SIGKILL into a SIGXCPU the node can name.
        """
        limit = self._child_rlimit('1234')
        if limit is None:
            self.skipTest('resource is POSIX-only')

        soft, hard = limit
        self.assertEqual(hard, soft + L.CPU_HARD_LIMIT_GRACE)

    def test_a_junk_value_falls_back_to_the_default_rather_than_no_limit(self):
        limit = self._child_rlimit('forever')
        if limit is None:
            self.skipTest('resource is POSIX-only')

        soft, _hard = limit
        self.assertEqual(soft, L.DEFAULT_CPU_SECONDS)

    def test_an_unset_budget_still_applies_the_default(self):
        limit = self._child_rlimit(None)
        if limit is None:
            self.skipTest('resource is POSIX-only')

        soft, _hard = limit
        self.assertEqual(soft, L.DEFAULT_CPU_SECONDS)
