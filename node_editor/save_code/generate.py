"""
Generate plain, readable Python / Jupyter from a workflow export IR.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from node_editor.save_code.constants import normalize_type
from node_editor.save_code.emitters import emit_plan


def requirements_for_types(node_types: Sequence[str]) -> List[str]:
    types = {normalize_type(t) for t in node_types}
    req = {"pandas>=2.0.0", "numpy>=1.24.0"}
    if {"read_excel", "save_file"} & types:
        req.add("openpyxl>=3.1.0")
    if {"read_csv", "save_file", "python_code"} & types:
        req.add("pyarrow>=12.0.0")
    if {"rest_api", "get_api"} & types:
        req.add("requests>=2.31.0")
    if "read_sql" in types:
        req.add("sqlalchemy>=2.0.0")
        req.add("psycopg2-binary>=2.9.0")
        req.add("pymysql>=1.1.0")
    if types & {
        "bar_chart", "line_chart", "scatter_plot", "pie_chart", "heatmap",
        "time_series", "box_plot", "treemap", "feature_rank", "evaluation", "clustering",
    }:
        req.add("plotly>=5.18.0")
    if types & {"split_data", "preprocess", "train", "evaluation", "predict", "clustering", "feature_rank"}:
        req.add("scikit-learn>=1.3.0")
    if types & {"train", "predict", "evaluation", "feature_rank"}:
        req.add("lightgbm>=4.0.0")
    if "fuzzy_join" in types:
        req.add("rapidfuzz>=3.0.0")
    if "aggregation" in types:
        req.add("numexpr>=2.8.0")
    return sorted(req)


def _collect_imports(plan: List[Dict[str, Any]]) -> List[str]:
    types = {step["type"] for step in plan}
    # Embedded helper blocks (cleaning.py, aggregation.py) carry bare typing
    # annotations (List[str], Dict[str, ...]) with no local "from typing
    # import ..." — this future-import makes every annotation a lazy string
    # instead of evaluating names that would otherwise be undefined here.
    lines = ["from __future__ import annotations", "", "import numpy as np", "import pandas as pd"]
    if "read_json" in types:
        lines.append("import json")
    if {"rest_api", "get_api"} & types:
        lines.append("import requests")
    if "read_sql" in types:
        lines.append("from sqlalchemy import create_engine")
        lines.append("from sqlalchemy.engine import URL")
    if {"filter", "cleaning", "schema_editor", "fuzzy_join"} & types:
        lines.append("import re")
    if "schema_editor" in types:
        lines.append("import ast")
    if "fuzzy_join" in types:
        lines.append("import unicodedata")
        lines.append("from collections import defaultdict")
        lines.append("from rapidfuzz import fuzz, process, utils")
    if "split_data" in types:
        lines.append("from sklearn.model_selection import train_test_split")
    return lines


def _collect_helper_blocks(plan: List[Dict[str, Any]]) -> List[str]:
    """Embedded verbatim-source blocks (see embedded_helpers.py), one per node
    type that needs them, in first-appearance order, deduplicated."""
    from node_editor.save_code.embedded_helpers import helper_blocks_for_types

    types_in_order = [step["type"] for step in plan]
    blocks = helper_blocks_for_types(types_in_order)
    ordered_types = [t for t in dict.fromkeys(types_in_order) if t in blocks]
    return [blocks[t] for t in ordered_types]


def build_generated_python(ir: Dict[str, Any], plan: Optional[List[Dict[str, Any]]] = None) -> str:
    if plan is None:
        plan = emit_plan(ir)

    lines: List[str] = []
    lines.extend(_collect_imports(plan))
    lines.append("")

    for block in _collect_helper_blocks(plan):
        lines.append(block)
        lines.append("")

    for step in plan:
        step_lines = list(step["lines"])
        if len(plan) == 1 and step_lines and step_lines[0].startswith("# "):
            step_lines = step_lines[1:]
        lines.extend(step_lines)
        lines.append("")

    if plan:
        lines.extend([
            "print(df.head())",
            "",
        ])

    return "\n".join(lines).rstrip() + "\n"


def build_notebook(ir: Dict[str, Any], plan: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    if plan is None:
        plan = emit_plan(ir)

    script = build_generated_python(ir, plan)
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# {ir['workflow_name']}\n",
                    "Readable code export from Ruzivoflow.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in script.splitlines()],
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
            "ruzivoflow": {
                "schema_version": 3,
                "workflow_id": ir["workflow_id"],
                "workflow_name": ir["workflow_name"],
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
