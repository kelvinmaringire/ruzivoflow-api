"""
Resource limits for the Python Code node's subprocess.

Three separate failure modes, three separate guards, because no one mechanism
covers them all:

- **Wall clock** — ``while True: time.sleep(1)`` burns no CPU and allocates
  nothing. Only a wall-clock timeout ends it. That is node.py's existing
  ``subprocess.run(timeout=...)``, kept as-is.
- **CPU** — ``while True: pass`` pins a core. RLIMIT_CPU is enforced by the
  kernel with no polling: the process gets SIGXCPU at the soft limit and
  SIGKILL at the hard one, even if the parent is wedged.
- **Memory** — ``[0] * 10**10`` can exhaust the box in the seconds before any
  timeout fires, and on a VPS with no cgroup limit the kernel's OOM killer
  then picks a victim, which is as likely to be Postgres as the runaway. This
  is the one that takes the whole server down, and it is guarded by an RSS
  watchdog in the parent (see ``run_guarded``).

WHY NOT RLIMIT_AS
-----------------
The obvious answer — cap address space and let malloc fail — does not work
here. Measured inside the web container, a *trivial* run already reserves this
much virtual memory:

    bare interpreter        VmSize    14 MB
    after import pandas     VmSize   877 MB
    after one to_parquet    VmSize  1932 MB   (VmRSS only 124 MB)

pyarrow's allocator reserves address space in huge PROT_NONE mappings it never
commits, so RLIMIT_AS would have to be set above ~2 GB to let a hello-world
run finish — by which point it is not a limit any more. RSS is what actually
consumes the machine, so RSS is what is measured.

RLIMIT_DATA is rejected for the same reason: since Linux 4.7 it counts private
anonymous mappings, which is exactly what pyarrow is reserving.

WHY THE CHILD SETS ITS OWN CPU LIMIT
------------------------------------
``subprocess``'s ``preexec_fn`` is the usual place for setrlimit, but the
standard library documents it as unsafe in the presence of threads, and this
runs on Celery worker threads and in Daphne's thread pool. The child is our
own code, so it can set the limit on itself in runner.py before it touches
anything the user wrote — no fork-time callback needed. User code cannot raise
it again: ``resource`` is not an importable module inside the sandbox, and the
hard limit is lowered alongside the soft one, which is irreversible for an
unprivileged process.
"""
from __future__ import annotations

import logging
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

#: Resident memory the runner may use, over and above the interpreter and its
#: imports. The measured baseline for pandas + pyarrow + one parquet write is
#: ~124 MB RSS, so the default leaves roughly 380 MB for the user's own data
#: before the watchdog fires.
DEFAULT_MEMORY_LIMIT_MB = 512

#: CPU seconds. Deliberately above the 60 s wall clock: a job that spends its
#: whole wall-clock budget on CPU should be ended by the timeout, with its
#: clearer message, and RLIMIT_CPU should only catch the case where the
#: timeout did not work.
DEFAULT_CPU_SECONDS = 90

#: Seconds between the SIGXCPU that names the cause and the SIGKILL that
#: guarantees the end. Only reached if something swallowed the first signal.
CPU_HARD_LIMIT_GRACE = 5

#: How often the parent samples the child's RSS. Short enough that a fast
#: allocator cannot get far past the limit between samples, long enough that
#: the poll costs nothing measurable — one small read from /proc.
POLL_INTERVAL_SECONDS = 0.05

#: Env vars carrying the limits into the child. The runner is launched as a
#: bare ``python -m``, with no Django settings of its own, so the parent's
#: configuration has to travel in the environment.
MEMORY_ENV_VAR = 'RUZIVOFLOW_PY_MEMORY_LIMIT_MB'
CPU_ENV_VAR = 'RUZIVOFLOW_PY_CPU_SECONDS'


@dataclass(frozen=True)
class Limits:
    memory_bytes: int
    cpu_seconds: int
    wall_seconds: int

    @property
    def memory_mb(self) -> int:
        return self.memory_bytes // (1024 * 1024)


def resolve_limits(settings_obj=None) -> Limits:
    """Read the configured limits, falling back to the defaults above."""
    def _setting(name: str, default: int) -> int:
        value = getattr(settings_obj, name, default) if settings_obj is not None else default
        try:
            value = int(value)
        except (TypeError, ValueError):
            return default
        return value if value > 0 else default

    return Limits(
        memory_bytes=_setting('PYTHON_NODE_MEMORY_LIMIT_MB', DEFAULT_MEMORY_LIMIT_MB) * 1024 * 1024,
        cpu_seconds=_setting('PYTHON_NODE_CPU_SECONDS', DEFAULT_CPU_SECONDS),
        wall_seconds=_setting('PYTHON_NODE_TIMEOUT_SECONDS', 60),
    )


def child_env(env: dict, limits: Limits) -> dict:
    """Add the limit variables the runner reads on startup."""
    env[MEMORY_ENV_VAR] = str(limits.memory_mb)
    env[CPU_ENV_VAR] = str(limits.cpu_seconds)
    return env


# --------------------------------------------------------------------------
# Applied inside the child (runner.py)
# --------------------------------------------------------------------------

def apply_child_limits() -> None:
    """
    Cap CPU time on the current process.

    **Only ever call this in the runner subprocess.** It lowers the *hard*
    RLIMIT_CPU, and an unprivileged process cannot raise a hard limit again —
    there is no undo, and no tearDown that can restore it. Called from
    anything long-lived (a Celery worker, a test runner) it caps that process
    for the rest of its life, which surfaces later as an unexplained SIGKILL.

    A no-op where ``resource`` does not exist (Windows dev machines). The
    deployment is Linux containers, and the memory watchdog in the parent is
    the guard that actually protects the host — this one is a backstop.
    """
    try:
        import resource  # noqa: PLC0415 — absent on Windows, imported on use
    except ImportError:
        return

    try:
        cpu_seconds = int(os.environ.get(CPU_ENV_VAR) or DEFAULT_CPU_SECONDS)
    except ValueError:
        cpu_seconds = DEFAULT_CPU_SECONDS

    try:
        # Soft below hard on purpose. At the soft limit the kernel sends
        # SIGXCPU, whose default action terminates the process and leaves a
        # returncode that names the cause, so the node can say "the CPU time
        # limit" instead of the bare SIGKILL it would get if the two were
        # equal. The gap is not a grace period the user can sit in: installing
        # a SIGXCPU handler needs the signal module, which the sandbox does not
        # allow importing. The hard limit is the backstop if that ever changes.
        resource.setrlimit(
            resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + CPU_HARD_LIMIT_GRACE)
        )
    except (ValueError, OSError):  # pragma: no cover — kernel refused
        logger.warning('Could not set RLIMIT_CPU for the Python Code runner', exc_info=True)


# --------------------------------------------------------------------------
# The RSS watchdog (parent side)
# --------------------------------------------------------------------------

def read_rss_bytes(pid: int) -> Optional[int]:
    """
    Resident set size of ``pid``, or None when it cannot be read.

    Reads /proc directly rather than taking a psutil dependency: this is one
    line of one file, and the deployment is Linux. None means "cannot measure"
    — on Windows, or once the process has exited — and callers treat that as
    "do not enforce" rather than as zero.
    """
    try:
        with open(f'/proc/{pid}/status', encoding='ascii') as handle:
            for line in handle:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def memory_watchdog_available() -> bool:
    return os.path.isdir('/proc/self')


class GuardOutcome:
    """Why ``run_guarded`` stopped. Mirrors the node's error vocabulary."""

    COMPLETED = 'completed'
    OUT_OF_MEMORY = 'out_of_memory'
    TIMED_OUT = 'timed_out'


@dataclass
class GuardedResult:
    outcome: str
    returncode: Optional[int]
    stdout: str
    stderr: str
    peak_rss_bytes: int


def run_guarded(argv, *, limits: Limits, cwd: str, env: dict) -> GuardedResult:
    """
    Run the runner subprocess under the wall-clock and RSS limits.

    Output is drained on a separate thread while this one samples RSS.
    Draining has to happen concurrently: a child that fills the stdout pipe
    blocks on write, and a parent that is polling instead of reading would
    then watch it sit there until the timeout — a deadlock that looks exactly
    like an infinite loop.
    """
    process = subprocess.Popen(  # noqa: S603 — argv is built from sys.executable
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        env=env,
    )

    captured: dict = {}

    def _drain() -> None:
        captured['stdout'], captured['stderr'] = process.communicate()

    drainer = threading.Thread(target=_drain, daemon=True)
    drainer.start()

    deadline = time.monotonic() + limits.wall_seconds
    peak_rss = 0
    outcome = GuardOutcome.COMPLETED

    while drainer.is_alive():
        if time.monotonic() > deadline:
            outcome = GuardOutcome.TIMED_OUT
            break

        rss = read_rss_bytes(process.pid)
        if rss is not None:
            peak_rss = max(peak_rss, rss)
            if rss > limits.memory_bytes:
                outcome = GuardOutcome.OUT_OF_MEMORY
                break

        drainer.join(POLL_INTERVAL_SECONDS)

    if outcome != GuardOutcome.COMPLETED:
        _terminate(process)
        # The drain thread returns as soon as the pipes close on exit. Bounded
        # so a wedged child cannot hold the request open indefinitely.
        drainer.join(timeout=5)

    return GuardedResult(
        outcome=outcome,
        returncode=process.returncode,
        stdout=captured.get('stdout') or '',
        stderr=captured.get('stderr') or '',
        peak_rss_bytes=peak_rss,
    )


def _terminate(process: subprocess.Popen) -> None:
    """
    End the child, hard.

    SIGKILL rather than SIGTERM: the process being stopped is either out of
    memory or ignoring the clock, and in both cases user code is on the stack
    — a signal it could catch is a signal it could sit in.
    """
    try:
        process.kill()
    except OSError:  # pragma: no cover — already reaped
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:  # pragma: no cover — uninterruptible
        logger.error('Python Code runner pid=%s did not die after SIGKILL', process.pid)


def describe_signal(returncode: Optional[int]) -> str:
    """A readable cause for a process killed by a signal, or ''."""
    if returncode is None or returncode >= 0:
        return ''
    try:
        name = signal.Signals(-returncode).name
    except ValueError:
        return f'signal {-returncode}'
    if name == 'SIGXCPU':
        return 'the CPU time limit'
    if name == 'SIGKILL':
        return 'being killed (usually the memory or CPU limit)'
    return name


def rss_mb(value: int) -> int:
    return value // (1024 * 1024)
