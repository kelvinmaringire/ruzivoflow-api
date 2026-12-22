"""Check the LangSmith connection, and optionally send a test trace.

    python manage.py check_langsmith
    python manage.py check_langsmith --trace

``--trace`` sends a small trace (root run + a child run), waits for it, then
reads it back from the API, which proves the whole path: key, endpoint,
workspace, project and the background sender.
"""
import time
import uuid
import warnings

import langsmith as ls
from django.core.management.base import BaseCommand, CommandError

from node_editor.ai_assistant.config import get_settings
from node_editor.ai_assistant.observability.monitoring import check_connection
from node_editor.ai_assistant.observability.tracing import get_client


class Command(BaseCommand):
    help = "Check that the AI assistant can reach LangSmith."

    def add_arguments(self, parser):
        parser.add_argument("--trace", action="store_true", help="Also send a test trace and read it back.")

    def handle(self, *args, **options):
        report = check_connection()
        for key in ("tracing_enabled", "endpoint", "workspace_id", "project", "api_key_set", "project_exists"):
            if key in report:
                self.stdout.write(f"{key:16} {report[key]}")
        if not report["ok"]:
            raise CommandError(f"LangSmith is not reachable: {report['error']}")
        self.stdout.write(self.style.SUCCESS("Connected to LangSmith."))
        if not report["tracing_enabled"]:
            self.stdout.write(self.style.WARNING("LANGSMITH_TRACING is off: requests will not be traced."))
        if options["trace"]:
            self._send_test_trace()

    def _send_test_trace(self):
        client, project = get_client(), get_settings().langsmith_project
        run_id = uuid.uuid4()
        with ls.tracing_context(enabled=True, client=client, project_name=project):
            with ls.trace("check_langsmith", "chain", inputs={"ping": "hello"}, run_id=run_id,
                          tags=["ai_assistant", "healthcheck"], client=client, project_name=project) as root:
                with ls.trace("child_step", "tool", inputs={"x": 1}, client=client) as child:
                    child.end(outputs={"y": 2})
                root.end(outputs={"pong": "ok"})
        client.flush()

        for _ in range(15):  # ingestion is asynchronous on LangSmith's side
            try:
                with warnings.catch_warnings():  # read_run is deprecated (2027); fine for a check
                    warnings.simplefilter("ignore")
                    run = client.read_run(run_id, load_child_runs=True)
                break
            except Exception:
                time.sleep(2)
        else:
            raise CommandError(f"Sent trace {run_id} but could not read it back after 30 s.")

        children = [c.name for c in (run.child_runs or [])]
        self.stdout.write(f"trace id         {run_id}")
        self.stdout.write(f"read back        name={run.name} outputs={run.outputs} children={children}")
        self.stdout.write(self.style.SUCCESS(f"Test trace recorded in project {project!r}."))
