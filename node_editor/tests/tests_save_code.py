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
        # numpy is only pulled in for node types whose embedded helpers use
        # it (filter/cleaning/schema_editor/condition_router) — a lone
        # read_json node has no use for it, so it must not appear.
        self.assertNotIn("import numpy as np", code)
        self.assertIn("import pandas as pd", code)
        self.assertIn("import json", code)
        # Each node gets its own uniquely-named dataframe variable (derived
        # from its display name) instead of a single shared "df" — this is
        # what lets merge/fuzzy_join reference a real, defined variable for
        # each upstream branch instead of an undefined synthesized name.
        self.assertIn('read_json_filepath = "fuzzy_join_test_01_teams_primary.json"', code)
        # read_json.py builds the DataFrame from json.load(...), not
        # pd.read_json() (which auto-converts date-like/numeric-looking
        # strings and can silently diverge from the real node's output).
        self.assertIn("read_json_json_data = json.load(read_json_f)", code)
        self.assertIn("read_json_df = pd.DataFrame(read_json_json_data)", code)
        self.assertIn("print(read_json_df.head())", code)
        self.assertNotIn("GRAPH_NODES", code)
        self.assertNotIn("PARAMETERS", code)
        self.assertNotIn("rf_read_json", code)
        self.assertNotIn("standalone runtime", code.lower())
        self.assertLess(len(code), 900)

        nb = build_notebook(ir, emit_plan(ir))
        # A single node_item's cell carries its own imports (nothing useful
        # lives in an imports-only cell before any real code runs) and ends
        # with a bare `.head()` (not print(...), so Jupyter renders it as a
        # rich table) — no separate imports cell, no separate print cell.
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 1)
        cell_src = "".join(code_cells[0]["source"])
        self.assertIn("import json", cell_src)
        self.assertNotIn("import numpy as np", cell_src)
        self.assertIn("read_json_df = pd.DataFrame(read_json_json_data)", cell_src)
        self.assertIn("read_json_df.head()", cell_src)
        self.assertNotIn("print(", cell_src)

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
        # Node "CSV" -> csv_df / csv_filepath; node "Filter" -> filter_df,
        # reading directly from csv_df (its actual upstream variable), not a
        # shared generic "df".
        self.assertIn("csv_df = pd.read_csv(csv_filepath)", code)
        # filter.py's apply_filter_pipeline (embedded verbatim) replaces the
        # old hand-rolled df.loc[...] == comparison, which didn't match the
        # real node's dtype-aware equals/compare semantics.
        self.assertIn("def apply_filter_pipeline(", code)
        self.assertIn("filter_df = apply_filter_pipeline(csv_df, filter_filter_conditions)", code)
        self.assertNotIn("rf_filter", code)

    def test_py_export_hoists_and_dedupes_chart_imports(self):
        ir = {
            "workflow_id": 2,
            "workflow_name": "charts",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "bar_chart", "name": "Bar 1", "node_id": 2, "node_type": "viz", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": "pie_chart", "name": "Pie 1", "node_id": 3, "node_type": "viz", "position": {"x": 1, "y": 1}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "a", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {"x_column": "x", "y_column": "y"},
                "c": {"labels_column": "x", "values_column": "y"},
            },
            "incoming": {"b": ["a"], "c": ["a"]},
        }
        code = build_generated_python(ir, emit_plan(ir))
        # Hoisted once at the top for the flat script...
        self.assertEqual(code.count("import plotly.express as px"), 1)
        # ...not once per chart node in the body.
        self.assertNotIn("# Bar 1\nimport plotly.express as px", code)

    def test_notebook_has_one_cell_per_node_plus_helpers(self):
        ir = {
            "workflow_id": 3,
            "workflow_name": "chart-notebook",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "filter", "name": "Filter", "node_id": 2, "node_type": "data", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": "bar_chart", "name": "Bar 1", "node_id": 3, "node_type": "viz", "position": {"x": 2, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {"filter_column": "x", "filter_operator": "eq", "filter_value": 1},
                "c": {"x_column": "x", "y_column": "y"},
            },
            "incoming": {"b": ["a"], "c": ["b"]},
        }
        nb = build_notebook(ir, emit_plan(ir))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        # One cell per node_item: CSV, Filter, Bar 1 (with the final
        # `.head()` preview appended, since it's last) — no separate
        # imports-only, helpers-only, or print-only cells.
        self.assertEqual(len(code_cells), 3)
        # Setup lands on the node that needs it, not all on cell 1: the CSV
        # cell gets pandas and nothing else, the filter helper block sits
        # with the filter call, and plotly is imported in the chart's cell.
        csv_cell_src = "".join(code_cells[0]["source"])
        self.assertIn("import pandas as pd", csv_cell_src)
        self.assertIn("csv_df = pd.read_csv(csv_filepath)", csv_cell_src)
        self.assertNotIn("import plotly", csv_cell_src)
        self.assertNotIn("def apply_filter_pipeline(", csv_cell_src)
        filter_cell_src = "".join(code_cells[1]["source"])
        self.assertIn("def apply_filter_pipeline(", filter_cell_src)
        self.assertIn("apply_filter_pipeline(csv_df,", filter_cell_src)
        self.assertNotIn("import plotly", filter_cell_src)
        bar_cell_src = "".join(code_cells[2]["source"])
        self.assertIn("import plotly.express as px", bar_cell_src)
        self.assertIn("px.bar(", bar_cell_src)
        self.assertIn("bar_1_df.head()", bar_cell_src)
        self.assertNotIn("print(", bar_cell_src)

    def _merge_ir(self, merge_params):
        return {
            "workflow_id": 5,
            "workflow_name": "merge-demo",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_json", "name": "Orders", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "read_json", "name": "Customers", "node_id": 2, "node_type": "data", "position": {"x": 0, "y": 100}},
                    {"id": "m", "type": "merge", "name": "Merge", "node_id": 3, "node_type": "data", "position": {"x": 1, "y": 50}},
                ],
                "edges": [{"source": "a", "target": "m"}, {"source": "b", "target": "m"}],
            },
            "order": ["a", "b", "m"],
            "parameters": {
                "a": {"filepath": "orders.json"},
                "b": {"filepath": "customers.json"},
                "m": {**merge_params, "_left_html_id": "a", "_right_html_id": "b"},
            },
            "incoming": {"m": ["a", "b"]},
        }

    def test_simple_merge_skips_embedded_helper(self):
        # Default config (suffix resolution, every column kept) is exactly
        # what a plain df.merge() call already does — dragging in the
        # ~150-line merge_pair helper (and the "typing" import it needs)
        # for a node that never calls anything but suffix-merge is dead
        # weight the export shouldn't carry.
        ir = self._merge_ir({
            "how": "inner",
            "suffixes": ["_x", "_y"],
            "join_keys": {"left": ["customer_name"], "right": ["customer_name"]},
            "conflict_resolution": "suffix",
            "keep_all_columns": True,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("def merge_pair(", code)
        self.assertNotIn("from typing import", code)
        self.assertIn(
            "merge_df = orders_df.merge(customers_df, how=\"inner\", "
            "left_on=['customer_name'], right_on=['customer_name'], suffixes=('_x', '_y'))",
            code,
        )

    def test_complex_merge_still_uses_embedded_helper(self):
        # keep_all_columns=False (output-column filtering) has no plain
        # df.merge() equivalent — must still go through the real merge_pair.
        ir = self._merge_ir({
            "how": "inner",
            "join_keys": {"left": ["customer_name"], "right": ["customer_name"]},
            "conflict_resolution": "suffix",
            "keep_all_columns": False,
            "output_columns": ["customer_name", "amount"],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def merge_pair(", code)
        self.assertIn("from typing import", code)
        self.assertIn("merge_df = merge_pair(orders_df, customers_df,", code)

        # Same for manual conflict resolution — no plain-merge equivalent.
        ir2 = self._merge_ir({
            "how": "inner",
            "join_keys": {"left": ["customer_name"], "right": ["customer_name"]},
            "conflict_resolution": "manual",
            "manual_renames": {"amount": "customer_amount"},
        })
        code2 = build_generated_python(ir2, emit_plan(ir2))
        self.assertIn("def merge_pair(", code2)

    def test_filter_without_conditions_skips_embedded_helper(self):
        ir = {
            "workflow_id": 6,
            "workflow_name": "filter-demo",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "filter", "name": "Filter", "node_id": 2, "node_type": "data", "position": {"x": 1, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}],
            },
            "order": ["a", "b"],
            "parameters": {"a": {"filepath": "one.csv"}, "b": {}},
            "incoming": {"b": ["a"]},
        }
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("def apply_filter_pipeline(", code)
        self.assertNotIn("import numpy as np", code)
        self.assertNotIn("import re", code)
        self.assertIn("filter_df = csv_df  # No filter conditions configured", code)

    def _collision_ir(self, second_type, second_params):
        """read_csv -> aggregation (full helper) -> a type that clashes with it."""
        return {
            "workflow_id": 42,
            "workflow_name": "collision-demo",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "aggregation", "name": "Agg", "node_id": 2, "node_type": "data", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": second_type, "name": "Second", "node_id": 3, "node_type": "data", "position": {"x": 2, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                # limit_rows forces the real aggregation helper, not the bypass.
                "b": {
                    "group_by": ["region"],
                    "aggregation_rules": [{"column": "qty", "operation": "sum", "output_column": "total"}],
                    "limit_rows": 10,
                },
                "c": second_params,
            },
            "incoming": {"b": ["a"], "c": ["b"]},
        }

    def test_clashing_helper_names_are_qualified_per_type(self):
        # aggregation._normalize_op(raw: str) and schema_editor._normalize_op(op: dict)
        # are unrelated functions that happen to share a name in their own
        # modules. Concatenated into one script the later definition used to
        # win, so run_aggregation() called schema_editor's and crashed with
        # "dictionary update sequence element #0 has length 1".
        ir = self._collision_ir("schema_editor", {
            "compiled": [{"op": "sort", "strict": False, "by": ["total"], "ascending": [False]}],
            "schema_version": 1,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def _aggregation_normalize_op(", code)
        self.assertIn("def _schema_editor_normalize_op(", code)
        self.assertNotIn("def _normalize_op(", code)
        # Each block calls its own, and the entry points keep their real names.
        self.assertIn("op = _aggregation_normalize_op(rule.get(\"operation\"))", code)
        self.assertIn("normalized = _schema_editor_normalize_op(op)", code)
        self.assertIn("def run_aggregation(", code)
        self.assertIn("def execute_schema_editor(", code)
        compile(code, "<generated>", "exec")

    def test_filter_and_router_keep_their_own_operator_tables(self):
        # The quieter half of the same bug: filter and condition_router both
        # define _OPERATOR_ALIASES/_SUPPORTED_OPS/_try_parse_number with
        # DIFFERENT contents, so one silently rebinding the other's table
        # produced wrong rows rather than an error.
        ir = {
            "workflow_id": 43,
            "workflow_name": "operator-tables",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "filter", "name": "Filter", "node_id": 2, "node_type": "data", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": "condition_router", "name": "Route", "node_id": 3, "node_type": "misc", "position": {"x": 2, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {"filter_pipeline": [{"column": "qty", "operator": "gt", "value": "3"}]},
                "c": {"column": "qty", "operator": "gt", "value": "4", "aggregate": "max"},
            },
            "incoming": {"b": ["a"], "c": ["b"]},
        }
        code = build_generated_python(ir, emit_plan(ir))
        for name in ("_OPERATOR_ALIASES", "_SUPPORTED_OPS"):
            self.assertIn(f"_filter{name} = ", code)
            self.assertIn(f"_condition_router{name} = ", code)
            self.assertNotIn(f"\n{name} = ", code)
        self.assertIn("def _filter_try_parse_number(", code)
        self.assertIn("def _condition_router_try_parse_number(", code)
        compile(code, "<generated>", "exec")

    def test_identical_shared_helper_is_defined_once(self):
        # _pick is byte-identical in aggregation and merge — a hand-written
        # script would define it once, so renaming both would just be noise.
        ir = self._collision_ir("merge", {"join_type": "cross"})
        code = build_generated_python(ir, emit_plan(ir))
        self.assertEqual(code.count("def _pick("), 1)
        self.assertNotIn("def _aggregation_pick(", code)
        self.assertNotIn("def _merge_pick(", code)
        compile(code, "<generated>", "exec")

    def test_imports_are_narrowed_to_the_embedded_slice(self):
        # A schema_editor node that only sorts uses neither `ast` (the
        # "calculate" op's expression parser) nor `re` ("rank"/"calculate"),
        # so gating those on the node type — or even on the helper key —
        # imported modules the script never touches.
        ir = self._single_node_ir("schema_editor", "Sort", {
            "compiled": [{"op": "sort", "strict": False, "by": ["x"], "ascending": [False]}],
            "schema_version": 1,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("import ast", code)
        self.assertNotIn("import re", code)
        # np survives: _coerce_bool checks np.integer.
        self.assertIn("import numpy as np", code)
        # typing narrows to the names the embedded slice actually annotates —
        # Callable/Optional/Tuple/Union appear nowhere in a sort-only block.
        self.assertIn("from typing import Any, Dict, List, Sequence\n", code)

    def test_schema_editor_fallback_embeds_the_ui_step_compiler(self):
        # An empty (or unparseable) schema_pipeline can't be resolved at
        # export time, so the raw config is passed through and
        # resolve_compiled_ops falls through to compile_schema_pipeline at
        # runtime. That name used to be left out of the block entirely, so
        # the exported script died on NameError instead of behaving like the
        # live node (which passes the frame through unchanged).
        for label, params in (
            ("empty", {"schema_pipeline": [], "schema_version": 1}),
            ("unparseable", {"schema_pipeline": [{"type": "not_a_real_step"}], "schema_version": 1}),
        ):
            with self.subTest(label):
                ir = self._single_node_ir("schema_editor", "Edit", params)
                code = build_generated_python(ir, emit_plan(ir))
                self.assertIn("def compile_schema_pipeline(", code)
                self.assertIn("def _compile_ui_step(", code)
                ns = {}
                exec(compile(code.replace('pd.read_csv(csv_filepath)', 'pd.DataFrame({"x": [1, 3]})'),
                             "<generated>", "exec"), ns)
                self.assertEqual(list(ns["edit_df"]["x"]), [1, 3])

    def test_schema_editor_resolved_ops_skip_the_ui_step_compiler(self):
        # The flip side: when ops DO resolve at export time they're baked in,
        # resolve_compiled_ops returns on the "compiled" branch, and the
        # ~100-line compiler stays out of the script.
        ir = self._single_node_ir("schema_editor", "Sort", {
            "compiled": [{"op": "sort", "strict": False, "by": ["x"], "ascending": [False]}],
            "schema_version": 1,
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("def compile_schema_pipeline(", code)
        self.assertNotIn("def _compile_ui_step(", code)

    def test_notebook_puts_helper_block_in_its_own_node_cell(self):
        # The schema editor is the only caller of execute_schema_editor, so
        # its ~150 lines belong in ITS cell — not buried on top of the
        # unrelated read_csv that happens to come first.
        ir = self._single_node_ir("schema_editor", "Sort", {
            "compiled": [{"op": "sort", "strict": False, "by": ["x"], "ascending": [False]}],
            "schema_version": 1,
        })
        cells = [c for c in build_notebook(ir, emit_plan(ir))["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(cells), 2)
        csv_src = "".join(cells[0]["source"])
        self.assertNotIn("def execute_schema_editor(", csv_src)
        self.assertNotIn("import numpy as np", csv_src)
        self.assertLess(len(csv_src.splitlines()), 8)
        schema_src = "".join(cells[1]["source"])
        self.assertIn("import numpy as np", schema_src)
        self.assertIn("def execute_schema_editor(", schema_src)
        self.assertIn("sort_df = execute_schema_editor(csv_df,", schema_src)

    def _single_node_ir(self, ntype, name, params, *, workflow_id=100):
        return {
            "workflow_id": workflow_id,
            "workflow_name": f"{ntype}-demo",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": ntype, "name": name, "node_id": 2, "node_type": "data", "position": {"x": 1, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}],
            },
            "order": ["a", "b"],
            "parameters": {"a": {"filepath": "one.csv"}, "b": params},
            "incoming": {"b": ["a"]},
        }

    def test_cleaning_single_step_skips_unused_step_helpers(self):
        # A cleaning node using only "duplicates" has no business dragging in
        # the text-clean/outlier/value-mapping/validation machinery it never
        # calls (cleaning.py's own bug report: "unnecessary helper functions").
        ir = self._single_node_ir("cleaning", "Cleaning", {
            "cleaning_pipeline": [{"step": "duplicates", "enabled": True, "config": {"mode": "all"}}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def _step_duplicates(", code)
        self.assertIn("def _run_pipeline(", code)
        for unused in (
            "_step_text_clean", "_step_outliers", "_step_value_mapping",
            "_step_validation", "_step_column_names", "_to_snake_case",
            "_iqr_mask", "_clean_text_series",
        ):
            self.assertNotIn(f"def {unused}(", code)

    def test_cleaning_two_nodes_union_selectors(self):
        # Two cleaning nodes with different single steps share one embedded
        # block covering the union of both — not the full 7-step machinery.
        ir = {
            "workflow_id": 101,
            "workflow_name": "cleaning-union",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "cleaning", "name": "Dedup", "node_id": 2, "node_type": "data", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": "cleaning", "name": "Validate", "node_id": 3, "node_type": "data", "position": {"x": 2, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {"cleaning_pipeline": [{"step": "duplicates", "enabled": True, "config": {}}]},
                "c": {"cleaning_pipeline": [{"step": "validation", "enabled": True, "config": {"rules": []}}]},
            },
            "incoming": {"b": ["a"], "c": ["b"]},
        }
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def _step_duplicates(", code)
        self.assertIn("def _step_validation(", code)
        self.assertNotIn("def _step_text_clean(", code)
        self.assertNotIn("def _step_outliers(", code)
        # Only one _run_pipeline definition — the block is shared, not duplicated.
        self.assertEqual(code.count("def _run_pipeline("), 1)

    def test_schema_editor_rename_only_skips_cast_and_calculate(self):
        ir = self._single_node_ir("schema_editor", "Schema", {
            "compiled": [{"op": "rename", "mapping": {"old": "new"}}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def _apply_rename(", code)
        self.assertIn('_OP_HANDLERS = {"rename": _apply_rename}', code)
        # Their *definitions* must be omitted. resolve_compiled_ops's own
        # body still textually references compile_schema_pipeline in its
        # dead fallback branch (never reached, since "compiled" is always
        # baked in non-empty) — that's expected, not a leftover dependency.
        self.assertNotIn("def _apply_cast(", code)
        self.assertNotIn("def _apply_calculate(", code)
        self.assertNotIn("def _compile_ui_step(", code)
        self.assertNotIn("def compile_schema_pipeline(", code)
        self.assertNotIn("UI_DTYPE_ALIASES =", code)

    def test_schema_editor_cast_pulls_in_ui_dtype_aliases(self):
        # Regression: _map_ui_dtype (called from both _normalize_op's cast
        # branch and _apply_cast itself) depends on UI_DTYPE_ALIASES — both
        # must travel together whenever "cast" is active, or this is a
        # NameError waiting to happen the moment cast actually runs.
        ir = self._single_node_ir("schema_editor", "Schema", {
            "compiled": [{"op": "cast", "dtypes": [{"column": "amount", "dtype": "int64"}]}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def _apply_cast(", code)
        self.assertIn("UI_DTYPE_ALIASES", code)
        self.assertIn("def _map_ui_dtype(", code)
        self.assertNotIn("def _apply_rename(", code)

    def test_simple_aggregation_skips_embedded_helper(self):
        ir = self._single_node_ir("aggregation", "Agg", {
            "group_by": ["grp"],
            "aggregation_rules": [{"column": "val", "operation": "avg", "output_column": "val_avg"}],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("def run_aggregation(", code)
        self.assertIn(
            'agg_df = csv_df.groupby([\'grp\'], dropna=False).agg(**{\n'
            '    "val_avg": pd.NamedAgg(column="val", aggfunc="mean"),\n'
            '}).reset_index()',
            code,
        )

    def test_complex_aggregation_still_uses_embedded_helper(self):
        # Pivot mode has no plain-groupby equivalent.
        ir = self._single_node_ir("aggregation", "Agg", {
            "pivot_mode": True,
            "pivot_rows": ["grp"], "pivot_columns": ["cat"], "pivot_values": ["val"],
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def run_aggregation(", code)
        self.assertIn("agg_df = run_aggregation(csv_df,", code)

    def test_simple_split_data_skips_embedded_helper(self):
        ir = self._single_node_ir("split_data", "Split", {"test_size": 0.3, "random_state": 7})
        code = build_generated_python(ir, emit_plan(ir))
        self.assertNotIn("def run_split_data(", code)
        self.assertIn("from sklearn.model_selection import train_test_split", code)
        self.assertIn("split_train_df, split_test_df = train_test_split(csv_df,", code)

    def test_complex_split_data_still_uses_embedded_helper(self):
        ir = self._single_node_ir("split_data", "Split", {
            "stratify_mode": "column", "stratify_column": "label",
        })
        code = build_generated_python(ir, emit_plan(ir))
        self.assertIn("def run_split_data(", code)
        self.assertIn("split_train_df, split_test_df = run_split_data(csv_df,", code)

    def test_unsupported_node_type_is_dropped_not_placeholdered(self):
        # An "AI Assistant" utility node (or any node type emit_step doesn't
        # recognize) has no data effect worth exporting — it must disappear
        # from the plan entirely, and downstream nodes must see straight
        # through to its own upstream variable instead of an undefined one.
        ir = {
            "workflow_id": 4,
            "workflow_name": "with-ai-assistant",
            "graph": {
                "nodes": [
                    {"id": "a", "type": "read_csv", "name": "CSV", "node_id": 1, "node_type": "data", "position": {"x": 0, "y": 0}},
                    {"id": "b", "type": "ai_assistant", "name": "AI Assistant", "node_id": 2, "node_type": "util", "position": {"x": 1, "y": 0}},
                    {"id": "c", "type": "filter", "name": "Filter", "node_id": 3, "node_type": "data", "position": {"x": 2, "y": 0}},
                ],
                "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}],
            },
            "order": ["a", "b", "c"],
            "parameters": {
                "a": {"filepath": "one.csv"},
                "b": {},
                "c": {"filter_column": "x", "filter_operator": "eq", "filter_value": 1},
            },
            "incoming": {"b": ["a"], "c": ["b"]},
        }
        plan = emit_plan(ir)
        types_in_plan = [step["type"] for step in plan]
        self.assertNotIn("ai_assistant", types_in_plan)
        self.assertEqual(len(plan), 2)

        code = build_generated_python(ir, plan)
        self.assertNotIn("Unsupported node type", code)
        self.assertNotIn("ai_assistant", code)
        # Filter reads straight from csv_df — the AI Assistant node in
        # between produced no variable of its own to reference.
        self.assertIn("apply_filter_pipeline(csv_df,", code)

        nb = build_notebook(ir, plan)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 2)

    def test_read_document_export_path_prefers_title_over_storage_name(self):
        from unittest.mock import MagicMock, patch

        from node_editor.save_code.ir import resolve_document_export_path

        fake_doc = MagicMock()
        fake_doc.title = "orders.json"
        fake_doc.file.name = "documents/orders_i7milRD.json"

        # The physical storage filename has a Django/Wagtail collision-
        # avoidance suffix baked in ("_i7milRD") — meaningless (and actively
        # misleading) once the file is re-placed locally next to the
        # exported script. The Document's title is the clean, original name
        # the user actually uploaded, and is what the export should use.
        with patch("wagtail.documents.models.Document.objects.get", return_value=fake_doc):
            path = resolve_document_export_path(123)
        self.assertEqual(path, "orders.json")

        fake_doc.title = ""
        with patch("wagtail.documents.models.Document.objects.get", return_value=fake_doc):
            path_without_title = resolve_document_export_path(123)
        self.assertEqual(path_without_title, "orders_i7milRD.json")

        # Wagtail's title field doesn't always keep the extension (a
        # document titled just "orders" is common) — the stored file's
        # extension must be reattached, or pd.read_json() gets a path with
        # no extension that won't match the real file sitting next to it.
        fake_doc.title = "orders"
        with patch("wagtail.documents.models.Document.objects.get", return_value=fake_doc):
            path_no_ext_title = resolve_document_export_path(123)
        self.assertEqual(path_no_ext_title, "orders.json")

    def test_ai_assistant_is_excluded_from_graph_stats_not_just_code(self):
        # The hidden system "ai_assistant" NodeItem (every workflow has one
        # for the chat AI Assistant feature, regardless of what the user put
        # on the canvas) must be excluded at the IR level — build_export_ir's
        # graph/order feed the "Nodes"/"Execution steps" counts shown in the
        # Save Code summary UI, so filtering it only in emit_plan (as done
        # for other unsupported node types) would still leave those counts
        # inflated and confusing even though the generated code was already
        # correct.
        from node_editor.save_code.constants import SKIP_TYPES, normalize_type

        self.assertIn("ai_assistant", SKIP_TYPES)
        self.assertIn(normalize_type("aiAssistant"), SKIP_TYPES)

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
