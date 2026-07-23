"""
Per-node emitters that produce plain, readable Python (not a mini runtime).
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from node_editor.save_code.constants import SKIP_TYPES, normalize_type
from node_editor.save_code.form_utils import pick


def _py(value: Any) -> str:
    """Emit a Python literal; strings use double quotes for readable exports."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return repr(value)


def _safe_name(node_id: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z_]+", "_", str(node_id)).strip("_")
    if not name or name[0].isdigit():
        name = f"n_{name}"
    return name


def _filepath(params: dict, *, default: str = "data.json") -> str:
    path = pick(params, "filepath", "path", "file_path", "filePath", default=default)
    return str(path or default)


def _filter_expr(params: dict) -> Optional[str]:
    pipeline = pick(params, "filter_pipeline", "filterPipeline", default=[]) or []
    conditions: List[dict] = []
    if isinstance(pipeline, list):
        for item in pipeline:
            if not isinstance(item, dict):
                continue
            col = item.get("column") or item.get("filter_column")
            if not col:
                continue
            conditions.append({
                "column": col,
                "operator": item.get("operator") or item.get("filter_operator") or "equals",
                "value": item["value"] if "value" in item else item.get("filter_value"),
            })
    if not conditions:
        col = pick(params, "filter_column", "column")
        if col:
            conditions = [{
                "column": col,
                "operator": pick(params, "filter_operator", "operator", default="equals"),
                "value": pick(params, "filter_value", "value"),
            }]
    if not conditions:
        return None

    op_map = {
        "equals": "==", "eq": "==", "==": "==",
        "not_equals": "!=", "ne": "!=", "!=": "!=",
        "greater_than_or_equal": ">=", "gte": ">=", ">=": ">=", "gt": ">", ">": ">",
        "less_than_or_equal": "<=", "lte": "<=", "<=": "<=", "lt": "<", "<": "<",
    }
    parts = []
    for c in conditions:
        col = str(c["column"])
        op_raw = str(c.get("operator") or "equals").strip().lower().replace(" ", "_")
        if op_raw in {"contains", "starts_with", "endswith", "ends_with"}:
            val = "" if c.get("value") is None else str(c.get("value"))
            if op_raw == "contains":
                parts.append(f"df[{_py(col)}].astype(str).str.contains({_py(val)}, case=False, na=False)")
            elif op_raw == "starts_with":
                parts.append(f"df[{_py(col)}].astype(str).str.startswith({_py(val)}, na=False)")
            else:
                parts.append(f"df[{_py(col)}].astype(str).str.endswith({_py(val)}, na=False)")
            continue
        op = op_map.get(op_raw, "==")
        parts.append(f"(df[{_py(col)}] {op} {_py(c.get('value'))})")
    if len(parts) == 1:
        return parts[0]
    return " & ".join(parts)


def emit_step(
    node: dict,
    *,
    params: Optional[dict] = None,
    incoming: Optional[List[str]] = None,
) -> List[str]:
    """Emit readable lines for one step."""
    params = params or {}
    incoming = incoming or []
    ntype = normalize_type(node.get("type", ""))
    label = node.get("name") or node.get("id") or ntype
    lines: List[str] = [f"# {label}"]

    if ntype == "read_csv":
        path = _filepath(params, default="data.csv")
        lines += [
            f"filepath = {_py(path)}",
            "df = pd.read_csv(filepath)",
        ]
    elif ntype == "read_excel":
        path = _filepath(params, default="data.xlsx")
        lines += [
            f"filepath = {_py(path)}",
            "df = pd.read_excel(filepath)",
        ]
    elif ntype == "read_json":
        path = _filepath(params, default="data.json")
        lines += [
            f"filepath = {_py(path)}",
            "df = pd.read_json(filepath)",
        ]
    elif ntype == "read_sql":
        db_type = pick(params, "db_type", default="postgresql")
        drivername = {"postgresql": "postgresql+psycopg2", "mysql": "mysql+pymysql"}.get(
            db_type, "postgresql+psycopg2"
        )
        default_port = {"postgresql": 5432, "mysql": 3306}.get(db_type, 5432)
        host = pick(params, "host", default="localhost")
        port = pick(params, "port", default=default_port)
        database = pick(params, "database", default="")
        username = pick(params, "username", default="")
        query = pick(params, "query", default="")
        table = pick(params, "table", default="")
        # password is already redacted to "${ENV:password}" by ir.py's redact()
        # before params reach this emitter, same as every other secret-like field.
        password = pick(params, "password", default="")
        lines += [
            f"host = {_py(host)}",
            f"port = {_py(port)}",
            f"database = {_py(database)}",
            f"username = {_py(username)}",
            f"password = {_py(password)}  # fill in your password",
            "engine = create_engine(",
            "    URL.create(",
            f"        drivername={_py(drivername)},",
            "        username=username,",
            "        password=password,",
            "        host=host,",
            "        port=port,",
            "        database=database,",
            "    )",
            ")",
        ]
        if query:
            lines.append(f"df = pd.read_sql({_py(query)}, con=engine)")
        else:
            lines.append(f"df = pd.read_sql_table({_py(table or 'table_name')}, con=engine)")
    elif ntype == "get_api":
        response = pick(params, "response", default={}) or {}
        data = response.get("data") if isinstance(response, dict) else None
        lines += [
            f"data = {json.dumps(data, indent=2) if data is not None else '[]'}",
            "df = pd.json_normalize(data) if isinstance(data, (list, dict)) else pd.DataFrame({'value': [data]})",
        ]
    elif ntype == "filter":
        expr = _filter_expr(params)
        if expr:
            lines.append(f"df = df.loc[{expr}].copy()")
        else:
            lines.append("# No filter conditions configured — df unchanged")
    elif ntype == "cleaning":
        lines += [
            "# Cleaning pipeline (simplified export)",
            "df = df.drop_duplicates()",
            "df = df.dropna(how='all')",
        ]
    elif ntype == "aggregation":
        group_by = pick(params, "group_by", "groupBy", default=[]) or []
        if isinstance(group_by, str):
            group_by = [c.strip() for c in group_by.split(",") if c.strip()]
        rules = pick(params, "aggregation_rules", "aggregationRules", default=[]) or []
        if group_by and isinstance(rules, list) and rules:
            named = {}
            for rule in rules:
                if not isinstance(rule, dict):
                    continue
                col = pick(rule, "column", "col")
                op = str(pick(rule, "operation", "agg", "func", default="sum") or "sum")
                out = pick(rule, "output_column", "outputColumn", default=f"{col}_{op}")
                if col:
                    named[str(out)] = (col, op)
            if named:
                lines.append(f"df = df.groupby({_py(list(group_by))}).agg({{")
                for out, (col, op) in named.items():
                    lines.append(f"    {_py(out)}: ({_py(col)}, {_py(op)}),")
                lines.append("}).reset_index()")
            else:
                lines.append(f"df = df.groupby({_py(list(group_by))}).size().reset_index(name='count')")
        else:
            lines.append("# Aggregation not fully configured — df unchanged")
    elif ntype == "flatten":
        cols = pick(params, "nested_columns", "nestedColumns", default=[]) or []
        if isinstance(cols, str):
            cols = [c.strip() for c in cols.split(",") if c.strip()]
        if cols:
            lines.append(f"for col in {_py(list(cols))}:")
            lines.append("    if col in df.columns:")
            lines.append("        df = df.explode(col, ignore_index=True)")
        else:
            lines.append("# No nested_columns configured — df unchanged")
    elif ntype == "inspect":
        lines += [
            "print('shape:', df.shape)",
            "print(df.dtypes)",
            "print(df.head())",
        ]
    elif ntype == "schema_editor":
        lines.append("# Schema editor steps applied in-app; export keeps current df")
    elif ntype == "merge":
        how = pick(params, "how", "join_type", "joinType", default="inner") or "inner"
        keys = pick(params, "join_keys", "joinKeys", default={}) or {}
        left_on = keys.get("left") if isinstance(keys, dict) else None
        right_on = keys.get("right") if isinstance(keys, dict) else None
        left_id = pick(params, "_left_html_id") or (incoming[0] if incoming else None)
        right_id = pick(params, "_right_html_id") or (incoming[1] if len(incoming) > 1 else None)
        left_var = f"df_{_safe_name(left_id)}" if left_id else "df_left"
        right_var = f"df_{_safe_name(right_id)}" if right_id else "df_right"
        lines += [
            f"# Merge uses upstream frames ({left_var}, {right_var})",
            f"df = pd.merge({left_var}, {right_var}, how={_py(how)}"
            + (f", left_on={_py(left_on)}, right_on={_py(right_on)}" if left_on and right_on else "")
            + ")",
        ]
    elif ntype == "fuzzy_join":
        lines += [
            "# Fuzzy join requires rapidfuzz; simplified export keeps left df",
            "df = df.copy()",
        ]
    elif ntype == "save_file":
        fmt = str(pick(params, "format", default="csv") or "csv").lower()
        stem = pick(params, "file_name", "filename", "filepath", default="workflow_output") or "workflow_output"
        stem = str(stem)
        for ext in (".csv", ".json", ".xlsx", ".xls"):
            if stem.lower().endswith(ext):
                stem = stem[: -len(ext)]
                break
        if fmt in {"excel", "xlsx", "xls"}:
            lines.append(f"df.to_excel({_py(stem + '.xlsx')}, index=False)")
        elif fmt == "json":
            lines.append(f"df.to_json({_py(stem + '.json')}, orient='records', indent=2)")
        else:
            lines.append(f"df.to_csv({_py(stem + '.csv')}, index=False)")
    elif ntype == "python_code":
        user_code = pick(params, "code", default="") or ""
        lines.append("input_df = df")
        if str(user_code).strip():
            lines.append("# --- user code ---")
            lines.extend(str(user_code).splitlines())
            lines.append("# --- end user code ---")
            lines.append("df = output_df if 'output_df' in dir() else input_df")
        else:
            lines.append("# No user code configured")
    elif ntype == "rest_api":
        url = pick(params, "url", default="")
        method = str(pick(params, "method", default="GET") or "GET").upper()
        lines += [
            f"response = requests.request({_py(method)}, {_py(url)}, timeout=60)",
            "response.raise_for_status()",
            "payload = response.json()",
            "df = pd.json_normalize(payload) if isinstance(payload, (list, dict)) else pd.DataFrame({'value': [payload]})",
        ]
    elif ntype == "condition_router":
        col = pick(params, "column", "filter_column", "filterColumn")
        op = pick(params, "operator", default="eq")
        threshold = pick(params, "threshold", "value", "filter_value")
        lines += [
            f"# Condition router on column={_py(col)} {op} {_py(threshold)}",
            "# (branching is decided at runtime in Ruzivoflow; export continues with df)",
            "df = df.copy()",
        ]
    elif ntype in {
        "bar_chart", "line_chart", "scatter_plot", "pie_chart",
        "heatmap", "time_series", "box_plot", "treemap",
    }:
        x = pick(params, "x_column", "xColumn", "date_column", "dateColumn", "labels_column", "labelsColumn")
        y = pick(params, "y_column", "yColumn", "values_column", "valuesColumn")
        if ntype == "bar_chart":
            lines += ["import plotly.express as px", f"fig = px.bar(df, x={_py(x)}, y={_py(y)})", "fig.show()"]
        elif ntype == "line_chart":
            lines += ["import plotly.express as px", f"fig = px.line(df, x={_py(x)}, y={_py(y)})", "fig.show()"]
        elif ntype == "scatter_plot":
            lines += ["import plotly.express as px", f"fig = px.scatter(df, x={_py(x)}, y={_py(y)})", "fig.show()"]
        elif ntype == "pie_chart":
            lines += [
                "import plotly.express as px",
                f"fig = px.pie(df, names={_py(x)}, values={_py(y)})",
                "fig.show()",
            ]
        else:
            lines += [
                "import plotly.express as px",
                "fig = px.scatter(df)  # chart type export simplified",
                "fig.show()",
            ]
    elif ntype == "feature_select":
        target = pick(params, "target_column", "targetColumn")
        features = pick(params, "feature_columns", "featureColumns", default=[]) or []
        lines += [
            f"target_column = {_py(target)}",
            f"feature_columns = {_py(list(features) if not isinstance(features, str) else features)}",
            "df = df.copy()  # schema only — no row transform",
        ]
    elif ntype == "split_data":
        test_size = pick(params, "test_size", "testSize", default=0.25) or 0.25
        random_state = pick(params, "random_state", "randomState", default=42) or 42
        lines += [
            "from sklearn.model_selection import train_test_split",
            f"train_df, test_df = train_test_split(df, test_size={_py(float(test_size) if float(test_size) <= 1 else float(test_size)/100)}, random_state={_py(int(random_state))})",
            "df = train_df.reset_index(drop=True)",
        ]
    elif ntype in {"preprocess", "train", "predict", "evaluation", "feature_rank", "clustering"}:
        lines += [
            f"# {ntype}: exported as a placeholder — refine using your local sklearn/lightgbm setup",
            "df = df.copy()",
        ]
    elif ntype in SKIP_TYPES:
        return []
    else:
        lines.append(f"# Unsupported node type in readable export: {ntype}")
        lines.append("df = df.copy()")

    return lines


def emit_plan(ir: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Walk execution order once; shared by .py and notebook builders."""
    graph = ir["graph"]
    incoming = ir["incoming"]
    parameters = ir.get("parameters") or {}
    node_by_id = {n["id"]: n for n in graph.get("nodes", [])}
    plan: List[Dict[str, Any]] = []
    for nid in ir["order"]:
        node = node_by_id.get(nid)
        if not node:
            continue
        ntype = normalize_type(node.get("type", ""))
        if ntype in SKIP_TYPES:
            continue
        lines = emit_step(
            node,
            params=parameters.get(nid, {}),
            incoming=incoming.get(nid, []),
        )
        if not lines:
            continue
        plan.append({
            "id": nid,
            "type": ntype,
            "name": node.get("name") or nid,
            "lines": lines,
        })
    return plan
