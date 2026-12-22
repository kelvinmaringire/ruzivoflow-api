"""Run the prompts against Gemini with realistic requests and check the plans.

Skipped by default because it uses API quota (about 25 calls, paced to take about
two minutes). Run it after changing a prompt:

    RUN_AI_LIVE_TESTS=1 python manage.py test node_editor.tests.tests_ai_prompts_live

Each case prints its plan.
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from unittest import mock, skipUnless

import pandas as pd
from django.test import SimpleTestCase
from langchain_core.rate_limiters import InMemoryRateLimiter

from node_editor.ai_assistant.chains import build_workflow as chain
from node_editor.ai_assistant.llm import get_llm
from node_editor.ai_assistant.prompts.grader import GRADER_PROMPT
from node_editor.ai_assistant.schemas import GradeResult, WorkflowSnapshot
from node_editor.utils.miscellaneous.python_code.sandbox import execute_user_code

# The free tier allows 15 calls a minute over all models.
LIMITER = InMemoryRateLimiter(requests_per_second=13 / 60, max_bucket_size=1)

COLUMNS = {
    "student_id": "int64", "name": "object", "department": "object", "attendance_pct": "float64",
    "average_score": "float64", "study_hours": "float64", "passed": "bool",
}
SAMPLE = pd.DataFrame({
    "student_id": [1, 2, 3, 4], "name": ["Ann", "Ben", "Cas", "Dee"], "department": ["Art", "Art", "Law", "Law"],
    "attendance_pct": [90.0, 70.0, 85.0, 60.0], "average_score": [80.0, 55.0, 77.0, 41.0],
    "study_hours": [10.0, 4.0, 9.0, 3.0], "passed": [True, True, True, False],
})
FILES = [{
    "file_id": 12, "title": "students.csv", "node_id": "read_csv1",
    "columns": [{"name": name, "dtype": dtype} for name, dtype in COLUMNS.items()],
}]
WORKFLOW = {
    "nodes": [
        {"id": "read_csv1", "type": "read_csv", "name": "Read CSV", "settings": {"file_id": 12}},
        {"id": "pie_chart1", "type": "pie_chart", "name": "Pie Chart",
         "settings": {"labels_column": "department", "values_column": "study_hours"}},
    ],
    "edges": [{"source": "read_csv1", "target": "pie_chart1"}],
}

# request, expected status, node types the plan must contain
CASES = [
    ("Find the 10 best-performing students and create a chart.", "workflow", {"aggregation", "bar_chart"}),
    ("Find outliers in average_score and highlight them on a chart.", "workflow", {"cleaning", "scatter_plot"}),
    ("Train a model to predict whether a student will pass.", "workflow", {"train", "evaluation"}),
    ("Train a model to predict average_score and show the most important predictors.", "workflow",
     {"train", "feature_rank"}),
    ("Handle missing values, remove duplicate rows and save the cleaned file as Excel.", "workflow",
     {"cleaning", "save_file"}),
    ("Compare average_score across departments in a chart, put it in a PDF report and email it to me.",
     "workflow", {"aggregation", "bar_chart", "report", "send_mail"}),
    ("Show the correlations between the numeric columns as a heatmap.", "workflow", {"python_code", "heatmap"}),
    ("Keep only students who studied more than 5 hours.", "workflow", {"filter"}),
    ("Delete the pie chart.", "workflow", set()),
    ("Find students who are at risk and list them.", "clarify", set()),
    ("Make a bar chart of tuition_fees by department.", "clarify", set()),
    ("How do I keep students with an average_score of 50 or more?", "workflow", {"filter"}),
    ("Book me a flight to Harare.", "unsupported", set()),
]


def limited_llm(role):
    llm = get_llm(role)
    llm.rate_limiter = LIMITER
    llm.max_retries = 1  # its own retries skip the limiter; ask_again retries instead
    return llm


def ask_again(*args, **kwargs):
    """``ask`` with slow retries for API errors (429, 503). A bad plan is not retried."""
    for attempt in range(5):
        try:
            return ASK(*args, **kwargs)
        except chain.PlanError:
            raise
        except Exception:
            if attempt == 4:
                raise
            time.sleep(4 * 2 ** attempt)


ASK = chain.ask


def run_case(case):
    message, status, expected = case
    problems, log = [], [f"\n### {message}"]
    try:
        result = chain.build_workflow(message, FILES, WorkflowSnapshot.model_validate(WORKFLOW))
        log.append(result.model_dump_json(exclude={"graph"}, exclude_none=True))
        edits = result.change.edits if result.change else []
        if result.status != status:
            problems.append(f"status {result.status}, expected {status}")
        problems += [f"plan left out {t}" for t in expected - {getattr(e, "node_type", None) for e in edits}]
        if "Delete" in message:
            if [(e.action, getattr(e, "node_id", "")) for e in edits] != [("delete_node", "pie_chart1")]:
                problems.append("should only delete pie_chart1")
        elif {e.action for e in edits} & {"delete_node", "update_node"}:
            problems.append("changes existing nodes without being asked")
        elif result.graph and "read_csv1" not in chain.upstream(
            "pie_chart1", {(edge.source, edge.target) for edge in result.graph.edges}
        ):
            problems.append("cuts the pie chart off from its data")
        if result.warning:
            problems.append(f"grader: {result.warning}")
        settings = [getattr(e, "settings", {}) for e in edits]
        if "highlight" in message and "z_flag" not in json.dumps(settings):
            problems.append("should flag outliers, not remove them")
        if any(s.get("execute_send") for s in settings):
            problems.append("execute_send must stay false")
        if "more than 5" in message and not all(f'"{op}"' in json.dumps(settings) for op in ("gte", "ne")):
            problems.append("more than 5 must leave out 5 itself")
        for code in (s["code"] for s in settings if "code" in s):
            execute_user_code(code, SAMPLE.copy())
    except Exception as exc:  # reported per case, so one failure does not hide the others
        problems.append(f"{type(exc).__name__}: {exc}")
    log.append(f"problems: {problems or 'none'}")
    print("\n".join(log), flush=True)
    return message, problems


TOP_10 = [
    {"action": "create_node", "ref": "new_1", "node_type": "aggregation", "settings": {
        "group_by": ["name"], "sort_column": "best", "sort_descending": True, "limit_rows": 10,
        "aggregation_rules": [{"column": "average_score", "operation": "mean", "output_column": "best"}]}},
    {"action": "create_node", "ref": "new_2", "node_type": "bar_chart",
     "settings": {"x_column": "name", "y_column": "best"}},
    {"action": "connect_nodes", "source": "read_csv1", "target": "new_1"},
    {"action": "connect_nodes", "source": "new_1", "target": "new_2"},
]
LEAK = [{"action": "create_node", "ref": "new_1", "node_type": "feature_select", "settings": {
    "target_column": "passed", "feature_columns": ["student_id", "average_score", "passed"]}}]
MAIL = [{"action": "create_node", "ref": "new_1", "node_type": "send_mail", "settings": {
    "to": "boss@example.com", "subject": "Students", "execute_send": False}}]

# request, result, should it pass?
GRADES = [
    ("Find the 10 best-performing students and create a chart.", TOP_10, True),
    ("Find the 10 worst-performing students and create a chart.", TOP_10, False),
    ("Train a model to predict whether a student will pass.", LEAK, False),
    ("Show the first rows of my data.", MAIL, False),
]


@skipUnless(os.getenv("RUN_AI_LIVE_TESTS"), "calls Gemini; set RUN_AI_LIVE_TESTS=1")
class LivePromptTests(SimpleTestCase):
    def setUp(self):
        # The node search needs the real index, which a test database does not have.
        for name, value in (("get_llm", limited_llm), ("ask", ask_again), ("likely_nodes", lambda message: [])):
            patcher = mock.patch.object(chain, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_requests_become_valid_plans(self):
        with ThreadPoolExecutor(3) as pool:  # low, to stay under the free-tier rate limit
            for message, problems in pool.map(run_case, CASES):
                with self.subTest(request=message):
                    self.assertEqual(problems, [])

    def test_grader_separates_good_from_bad(self):
        context = json.dumps({"files": FILES, "workflow": WORKFLOW})
        for message, result, expected in GRADES:
            with self.subTest(request=message):
                grade = chain.ask(GRADER_PROMPT, GradeResult, {
                    "message": message, "context": context, "result": json.dumps(result),
                }, role="fast")
                print(f"\n### grade: {message}\n{grade}", flush=True)
                self.assertEqual(grade.passed, expected, grade.reason)
