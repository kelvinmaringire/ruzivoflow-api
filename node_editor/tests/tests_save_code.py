"""Unit tests for Save Code readable compiler."""
import unittest

from node_editor.save_code.constants import normalize_type
from node_editor.save_code.emitters import emit_plan, emit_step
from node_editor.save_code.form_utils import pick, truthy
from node_editor.save_code.generate import (
    build_generated_python,
    build_notebook,
    requirements_for_types,
)


ALL_TYPES = [
    "read_csv", "read_json", "read_excel", "save_file", "python_code", "get_api",
    "filter", "cleaning", "aggregation", "bar_chart", "line_chart", "scatter_plot",
    "pie_chart", "heatmap", "time_series", "box_plot", "treemap", "flatten", "inspect",
    "schema_editor", "merge", "fuzzy_join", "rest_api", "save_code", "condition_router",
    "feature_select", "split_data", "preprocess", "train", "evaluation", "predict",
    "feature_rank", "clustering",
    "api", "join", "join_merge", "REST_API", "saveCode", "conditional", "if_else",
    "branch", "feature_selection", "Preprocess", "preprocessing", "evaluate",
    "feature_importance", "cluster",
]


class SaveCodeCompilerTests(unittest.TestCase):
    def test_emitters_cover_all_dispatcher_types(self):
        missing = []
        for t in ALL_TYPES:
            lines = emit_step({"id": f"n_{t}", "type": t, "name": t}, params={}, incoming=["u"])
            joined = "\n".join(lines)
            if "Unsupported node type" in joined and t not in ("save_code", "saveCode"):
                missing.append(t)
        self.assertEqual(missing, [])

    def test_read_json_export_is_plain_readable(self):
        ir = {
            "workflow_id": 24,
            "workflow_name": "zzz",
            "graph": {
                "nodes": [{
                    "id": "read_json1",
                    "type": "read_json",
                    "name": "Read JSON",
                    "node_id": 1,
                    "node_type": "sourceAnchor",
                    "position": {"x": 0, "y": 0},
                }],
                "edges": [],
            },
            "order": ["read_json1"],
            "parameters": {
                "read_json1": {"filepath": "fuzzy_join_test_01_teams_primary.json", "file_id": 562},
            },
            "incoming": {},
        }
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("import numpy as np", code)
        self.assertIn("import pandas as pd", code)
        self.assertIn("import json", code)
        self.assertIn('filepath = "fuzzy_join_test_01_teams_primary.json"', code)
        # read_json.py builds the DataFrame from json.load(...), not
        # pd.read_json() (which auto-converts date-like/numeric-looking
        # strings and can silently diverge from the real node's output).
        self.assertIn("json_data = json.load(f)", code)
        self.assertIn("df = pd.DataFrame(json_data)", code)
        self.assertIn("print(df.head())", code)
        self.assertNotIn("GRAPH_NODES", code)
        self.assertNotIn("PARAMETERS", code)
        self.assertNotIn("rf_read_json", code)
        self.assertNotIn("standalone runtime", code.lower())
        self.assertLess(len(code), 900)

        nb = build_notebook(ir, emit_plan(ir))
        self.assertEqual(len([c for c in nb["cells"] if c["cell_type"] == "code"]), 1)

    def test_generated_python_linear_chain(self):
        ir = {
            "workflow_id": 1,
            "workflow_name": "demo",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "filter", "name": "Filter", "node_id": 2, "node_type": "data", "position": {"x": 1, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}],
            },
            "order": ["a", "b"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {"filter_column": "x", "filter_operator": "eq", "filter_value": 1},
            },
            "incoming": {"b": ["a"]},
        }
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("df = pd.read_csv(filepath)", code)
        # filter.py's apply_filter_pipeline (embedded verbatim) replaces the
        # old hand-rolled df.loc[...] == comparison, which didn't match the
        # real node's dtype-aware equals/compare semantics.
        self.assertIn("def apply_filter_pipeline(", code)
        self.assertIn("df = apply_filter_pipeline(df, filter_conditions)", code)
        self.assertNotIn("rf_filter", code)

    def test_requirements_include_plotly_and_lgbm(self):
        reqs = requirements_for_types(["bar_chart", "train", "fuzzy_join"])
        joined = "\n".join(reqs)
        self.assertIn("plotly", joined)
        self.assertIn("lightgbm", joined)
        self.assertIn("rapidfuzz", joined)
        self.assertEqual(normalize_type("if_else"), "condition_router")

    def test_pick_and_truthy(self):
        self.assertEqual(pick({"a": 1}, "missing", "a"), 1)
        self.assertTrue(truthy("yes"))
        self.assertFalse(truthy(None, default=False))


if __name__ == "__main__":
    unittest.main()
